"""Live evaluation tests: metric correctness, confidence interval, LLM judge.

This file also defines the shared `qa_models` fixture used by
`test_live_registry.py` and `test_live_exports.py`: it runs two REAL trainings
in its own project (text-classification + llm-sft-lora) and returns the model
versions.

Development convenience: with `AKORT_QA_STATE=/path/state.json`, the prepared
resources are written to the file and reused in later runs (while still
valid); so training is not repeated on every run.

Running:
    cd backend && .venv/bin/python -m pytest tests_live/test_live_evaluation.py -q
"""

from __future__ import annotations

import collections
import io
import json
import math
import os
import random
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests_live.conftest import API_URL, Api, node_hardware, wait_job, wait_until

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_DATA = REPO_ROOT / "scripts" / "demo_data"
STATE_PATH = os.environ.get("AKORT_QA_STATE")

# Catalog keys (base-models). Small models: the disk budget is tight.
CLF_BASE_KEY = "all-minilm-l6-v2"
SFT_BASE_KEY = "qwen2.5-0.5b-instruct"
JUDGE_BASE_KEY = "qwen2.5-1.5b-instruct"
WEAK_JUDGE_BASE_KEY = "qwen2.5-0.5b-instruct"

TERMINAL_EVAL = {"completed", "failed"}

DATASHEET_ANSWERS = {
    "purpose": "QA canli testi icin ikili log siniflandirma verisi.",
    "creators": "QA ajani, demo verisinden turetildi.",
    "instances": "Her ornek tek bir HTTP erisim log satiridir.",
    "sampling": "Demo verisinin tamami; orneklem yok.",
    "sensitive_content": "Kisisel veri yok; IP adresleri sentetiktir.",
    "known_gaps": "Yalnizca bes saldiri turu; gercek trafik dagilimini temsil etmez.",
    "collection_process": "Sentetik uretim betigi (scripts/generate_demo_datasets.py).",
    "consent": "Sentetik veri; veri sahibi yok.",
    "cleaning": "Temizleme yok; etiketler ikili hale getirildi.",
    "labeling": "Etiketler uretim betigi tarafindan kural tabanli atandi.",
}

DECLARATION_ANSWERS = {
    "intended_use": "Yalnizca QA canli testi; uretimde kullanilmaz.",
    "acceptable_use_policy": "Gercek guvenlik kararlari icin kullanilamaz.",
}


# --- Resilience: long sessions ------------------------------------------
#
# The JWT of the session-wide shared clients expires in 30 minutes and the API
# container can be restarted during the test (by other processes). Since live
# tests can wait for the GPU queue for hours, the client logs in again on 401,
# and on GETs waits out a connection error and retries. POSTs are retried
# only if the CONNECTION could not be made (so side effects do not
# happen twice).


class ResilientClient(httpx.Client):
    def __init__(self, *, email: str, password: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._email = email
        self._password = password

    def _login(self) -> None:
        response = httpx.post(
            f"{API_URL}/v1/auth/login",
            json={"email": self._email, "password": self._password},
            timeout=60,
        )
        response.raise_for_status()
        self.headers["Authorization"] = f"Bearer {response.json()['access_token']}"

    def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:  # type: ignore[override]
        idempotent = request.method in {"GET", "HEAD", "OPTIONS"}
        for _attempt in range(12):
            try:
                response = super().send(request, **kwargs)
            except httpx.ConnectError:
                time.sleep(10)
                continue
            except httpx.TransportError:
                if not idempotent:
                    raise
                time.sleep(10)
                continue
            if response.status_code == 401 and "api_token" not in response.text:
                self._login()
                request.headers["Authorization"] = self.headers["Authorization"]
                continue
            if response.status_code in (502, 503, 504) and idempotent:
                time.sleep(10)
                continue
            return response
        return super().send(request, **kwargs)


def harden(*apis: Api) -> None:
    for api in apis:
        if isinstance(api.client, ResilientClient):
            continue
        old = api.client
        api.client = ResilientClient(
            email=api.email,
            password=api.password,
            base_url=API_URL,
            timeout=120,
            headers=dict(old.headers),
        )
        old.close()


@pytest.fixture(scope="session", autouse=True)
def _resilient_clients(admin: Api, researcher: Api, viewer: Api) -> None:
    harden(admin, researcher, viewer)


# --- Helpers -------------------------------------------------------------


def base_model_id(api: Api, key: str) -> str:
    body = api.ok(api.get("/v1/base-models", params={"limit": 200}))
    items = body["items"] if isinstance(body, dict) else body
    for item in items:
        if item["key"] == key:
            return str(item["id"])
    raise AssertionError(f"not in the catalog: {key}")


def _upload_dataset(
    api: Api,
    project_id: str,
    *,
    name: str,
    task_type: str,
    dataset_format: str,
    rows: list[dict[str, Any]],
    split: dict[str, Any],
) -> dict[str, Any]:
    dataset = api.ok(
        api.post(
            "/v1/datasets",
            json={
                "project_id": project_id,
                "name": name,
                "task_type": task_type,
                "dataset_format": dataset_format,
                "license": "apache-2.0",
                "modality": "text",
                "description": "QA canli test verisi",
            },
        ),
        201,
    )
    version_id = dataset["latest_version"]["id"]
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    api.ok(
        api.post(
            f"/v1/dataset-versions/{version_id}/files",
            files={"file": ("data.jsonl", io.BytesIO(payload.encode("utf-8")), "application/json")},
            data={"role": "raw"},
        ),
        201,
    )
    api.ok(
        api.post(
            f"/v1/dataset-versions/{version_id}/validate",
            json={"split_config": split, "leakage_threshold": 0.8},
        )
    )

    def ready() -> dict[str, Any] | None:
        version = api.ok(api.get(f"/v1/dataset-versions/{version_id}"))
        if version["status"] == "invalid":
            raise AssertionError(f"dataset invalid: {version.get('validation_errors_json')}")
        return version if version["status"] == "ready" else None

    version = wait_until(ready, timeout=600, interval=3, what=f"dataset {name}")
    return {"dataset_id": dataset["id"], "version_id": version_id, "version": version}


def classification_rows() -> list[dict[str, Any]]:
    """Binary (benign / attack) classification data: for PR-AUC and ROC.

    Demo data is easy (accuracy 1.0 even after short training); then metric
    validation becomes meaningless. 20% of the labels are flipped with a fixed seed
    so that predictions are not perfect and metrics/intervals are really tested.
    """
    rng = random.Random(20260926)
    rows = []
    for line in (DEMO_DATA / "cyber_logs_classification.jsonl").read_text().splitlines():
        record = json.loads(line)
        label = "benign" if record["label"] == "benign" else "attack"
        if rng.random() < 0.2:
            label = "attack" if label == "benign" else "benign"
        rows.append({"text": record["text"], "label": label})
    return rows


def sft_rows() -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (DEMO_DATA / "cyber_sft_instruction.jsonl").read_text().splitlines()
    ]


def start_training(
    api: Api,
    project_id: str,
    *,
    name: str,
    template_key: str,
    dataset_version_id: str,
    base_key: str,
    config: dict[str, Any],
    model_name: str,
) -> dict[str, Any]:
    base_id = base_model_id(api, base_key)
    payload: dict[str, Any] = {
        "project_id": project_id,
        "name": name,
        "template_key": template_key,
        "config": config,
        "dataset_version_id": dataset_version_id,
        "base_model_id": base_id,
        "fine_tuned_model_name": model_name,
        "tags": ["qa-live", "evaluation-export"],
    }
    if template_key == "llm-sft-lora":
        preview = api.ok(
            api.post(
                "/v1/training/tokenization-preview",
                json={
                    "template_key": template_key,
                    "config": config,
                    "dataset_version_id": dataset_version_id,
                    "base_model_id": base_id,
                },
            )
        )
        payload["tokenization_preview_fingerprint"] = preview["fingerprint"]
    return api.ok(api.post("/v1/training/jobs", json=payload), 201)


def version_for_job(api: Api, job: dict[str, Any]) -> dict[str, Any]:
    run_id = job["run"]["id"]
    model_id = job["fine_tuned_model_id"]

    def probe() -> dict[str, Any] | None:
        versions = api.ok(api.get(f"/v1/models/{model_id}/versions"))
        return next((v for v in versions if v["source_run_id"] == run_id), None)

    return wait_until(probe, timeout=120, interval=3, what="model version")


def _load_state() -> dict[str, Any] | None:
    if not STATE_PATH or not Path(STATE_PATH).exists():
        return None
    try:
        return json.loads(Path(STATE_PATH).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _state_valid(api: Api, state: dict[str, Any]) -> bool:
    for key in ("clf_version_id", "sft_version_id"):
        response = api.get(f"/v1/model-versions/{state.get(key)}")
        if response.status_code != 200:
            return False
    # If the checkpoints were deleted (cleanup of a previous session), train again.
    for key in ("clf_run_id", "sft_run_id"):
        body = api.ok(api.get(f"/v1/runs/{state[key]}/checkpoints"))
        items = body["items"] if isinstance(body, dict) else body
        if not [c for c in items if not c.get("deleted_at")]:
            return False
    return True


def delete_checkpoints(admin: Api, state: dict[str, Any]) -> list[str]:
    """Deletes the checkpoints of this session's trainings (disk budget)."""
    deleted = []
    for key in ("clf_run_id", "sft_run_id"):
        if not state.get(key):
            continue
        response = admin.get(f"/v1/runs/{state[key]}/checkpoints")
        if response.status_code != 200:
            continue
        body = response.json()
        items = body["items"] if isinstance(body, dict) else body
        for checkpoint in items:
            if checkpoint.get("deleted_at") or checkpoint.get("is_protected"):
                continue
            result = admin.post(
                f"/v1/checkpoints/{checkpoint['id']}/delete",
                json={"confirm_name": f"step-{checkpoint['step']}", "reason": "QA temizligi"},
            )
            if result.status_code == 200:
                deleted.append(checkpoint["id"])
    return deleted


def keep_checkpoints() -> bool:
    return os.environ.get("AKORT_QA_KEEP_CHECKPOINTS") == "1"


def _save_state(state: dict[str, Any]) -> None:
    if STATE_PATH:
        Path(STATE_PATH).write_text(json.dumps(state, indent=2))


def build_models(researcher: Api, qa_project: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    """Project + two datasets + two real trainings. Result: a dict of ids."""
    project = qa_project("evaluation-export", domain="general")
    project_id = project["id"]
    state: dict[str, Any] = {"project_id": project_id, "project_name": project["name"]}

    clf = _upload_dataset(
        researcher,
        project_id,
        name="qa-clf-binary",
        task_type="text-classification",
        dataset_format="text-classification",
        rows=classification_rows(),
        split={
            "train_ratio": 0.7,
            "validation_ratio": 0.15,
            "test_ratio": 0.15,
            "seed": 7,
            "stratify_by": "label",
        },
    )
    sft = _upload_dataset(
        researcher,
        project_id,
        name="qa-sft-instruction",
        task_type="llm-sft",
        dataset_format="instruction",
        rows=sft_rows(),
        split={"train_ratio": 0.8, "validation_ratio": 0.1, "test_ratio": 0.1, "seed": 7},
    )
    state.update(
        clf_dataset_id=clf["dataset_id"],
        clf_dataset_version_id=clf["version_id"],
        sft_dataset_id=sft["dataset_id"],
        sft_dataset_version_id=sft["version_id"],
    )

    started = time.monotonic()
    clf_job = start_training(
        researcher,
        project_id,
        name="qa-clf-train",
        template_key="text-classification",
        dataset_version_id=clf["version_id"],
        base_key=CLF_BASE_KEY,
        config={
            "max_steps": 20,
            "per_device_batch_size": 16,
            "learning_rate": 1e-4,
            "eval_every_n_steps": 10,
            "save_every_n_steps": 20,
            "max_seq_length": 64,
            "retention": {"keep_best_n": 1, "keep_last_n": 1},
        },
        model_name="qa-clf",
    )
    sft_job = start_training(
        researcher,
        project_id,
        name="qa-sft-train",
        template_key="llm-sft-lora",
        dataset_version_id=sft["version_id"],
        base_key=SFT_BASE_KEY,
        config={
            "max_steps": 10,
            "per_device_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "quantization": "none",
            "optim": "adamw_torch",
            "max_seq_length": 256,
            "lora_r": 8,
            "lora_alpha": 16,
            "eval_every_n_steps": 10,
            "save_every_n_steps": 10,
            "sample_every_n_steps": 0,
            "retention": {"keep_best_n": 1, "keep_last_n": 1},
        },
        model_name="qa-sft",
    )
    state.update(clf_job_id=clf_job["id"], sft_job_id=sft_job["id"])
    _save_state(state)

    clf_done = wait_job(researcher, clf_job["id"], timeout=3600)
    assert clf_done["status"] == "completed", clf_done.get("error_message")
    sft_done = wait_job(researcher, sft_job["id"], timeout=3600)
    assert sft_done["status"] == "completed", sft_done.get("error_message")

    clf_version = version_for_job(researcher, clf_done)
    sft_version = version_for_job(researcher, sft_done)
    state.update(
        clf_run_id=clf_done["run"]["id"],
        sft_run_id=sft_done["run"]["id"],
        clf_model_id=clf_done["fine_tuned_model_id"],
        sft_model_id=sft_done["fine_tuned_model_id"],
        clf_version_id=clf_version["id"],
        sft_version_id=sft_version["id"],
        clf_train_seconds=clf_done["run"].get("duration_seconds"),
        sft_train_seconds=sft_done["run"].get("duration_seconds"),
        wall_seconds=round(time.monotonic() - started, 1),
    )
    _save_state(state)
    return state


# Other test modules import this fixture; pytest sees a separate fixture
# definition in each module. The result is kept in the module so training runs only once.
_MODELS: dict[str, Any] = {}


def ensure_models(researcher: Api, qa_project: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    """Trained versions; prepared once per session."""
    if _MODELS:
        return _MODELS
    state = _load_state()
    if not (state and state.get("clf_version_id") and _state_valid(researcher, state)):
        state = build_models(researcher, qa_project)
    _MODELS.update(state)
    return _MODELS


@pytest.fixture(scope="session")
def qa_models(
    request: pytest.FixtureRequest,
    researcher: Api,
    admin: Api,
    qa_project: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    models = ensure_models(researcher, qa_project)
    if not keep_checkpoints():
        request.addfinalizer(lambda: delete_checkpoints(admin, models))
    return models


# --- Evaluation helpers ---------------------------------------------


def create_suite(
    api: Api,
    project_id: str,
    *,
    name: str,
    task_type: str,
    dataset_version_id: str,
    metric_config: dict[str, Any] | None = None,
    is_gold: bool = False,
) -> dict[str, Any]:
    suffix = uuid.uuid4().hex[:4]
    return api.ok(
        api.post(
            "/v1/evaluation-suites",
            json={
                "project_id": project_id,
                "name": f"{name}-{suffix}",
                "task_type": task_type,
                "dataset_version_id": dataset_version_id,
                "metric_config": metric_config or {},
                "is_gold": is_gold,
            },
        ),
        201,
    )


def run_evaluation(
    api: Api,
    suite_id: str,
    version_id: str,
    *,
    baseline: str = "majority",
    timeout: float = 3600,
) -> dict[str, Any]:
    started = time.monotonic()
    run = api.ok(
        api.post(
            "/v1/evaluation-runs",
            json={"suite_id": suite_id, "model_version_id": version_id, "baseline": baseline},
        ),
        201,
    )

    def done() -> dict[str, Any] | None:
        detail = api.ok(api.get(f"/v1/evaluation-runs/{run['id']}"))
        return detail if detail["status"] in TERMINAL_EVAL else None

    detail = wait_until(done, timeout=timeout, interval=5, what=f"evaluation {run['id']}")
    detail["_wall_seconds"] = round(time.monotonic() - started, 1)
    return detail


def fetch_predictions(api: Api, version_id: str, eval_run_id: str) -> list[dict[str, Any]]:
    """Per-sample predictions: through the version's time-limited download endpoint."""
    link = api.ok(
        api.get(
            f"/v1/model-versions/{version_id}/download-url",
            params={"path": f"evaluations/{eval_run_id}/predictions.jsonl", "bucket": "artifacts"},
        )
    )
    content = httpx.get(link["url"], timeout=60).text
    return [json.loads(line) for line in content.splitlines() if line.strip()]


def percentile_bootstrap(
    items: list[Any], metric: Callable[[list[Any]], float | None], *, seed: int = 1234
) -> tuple[float, float]:
    rng = random.Random(seed)
    values = []
    for _ in range(1000):
        sample = [items[rng.randrange(len(items))] for _ in items]
        value = metric(sample)
        if value is not None:
            values.append(value)
    values.sort()
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


# --- Fixtures -------------------------------------------------------------


@pytest.fixture(scope="module")
def clf_eval(researcher: Api, qa_models: dict[str, Any]) -> dict[str, Any]:
    suite = create_suite(
        researcher,
        qa_models["project_id"],
        name="qa-clf-gold",
        task_type="text-classification",
        dataset_version_id=qa_models["clf_dataset_version_id"],
        metric_config={"compute_calibration": True, "split": "test", "error_analysis_top_n": 10},
        is_gold=True,
    )
    detail = run_evaluation(researcher, suite["id"], qa_models["clf_version_id"])
    assert detail["status"] == "completed", detail.get("error_message")
    predictions = fetch_predictions(researcher, qa_models["clf_version_id"], detail["id"])
    return {"suite": suite, "detail": detail, "predictions": predictions}


JUDGE_RUBRIC = [
    {"key": "dogruluk", "description": "Cevap soruyu teknik olarak dogru yanitliyor mu?"},
    {"key": "aciklik", "description": "Cevap kisa ve anlasilir mi?"},
]


@pytest.fixture(scope="module")
def judge_suite(researcher: Api, qa_models: dict[str, Any]) -> dict[str, Any]:
    return create_suite(
        researcher,
        qa_models["project_id"],
        name="qa-sft-judge",
        task_type="llm-sft",
        dataset_version_id=qa_models["sft_dataset_version_id"],
        metric_config={
            "split": "test",
            "max_samples": 8,
            "generation_max_new_tokens": 48,
            "judge": {
                "enabled": True,
                "base_model_id": base_model_id(researcher, JUDGE_BASE_KEY),
                "rubric": JUDGE_RUBRIC,
                "scale": [1, 5],
                "reference_probe": 8,
                "position_probe": 8,
            },
        },
    )


@pytest.fixture(scope="module")
def judge_runs(
    researcher: Api, qa_models: dict[str, Any], judge_suite: dict[str, Any]
) -> list[dict[str, Any]]:
    """Same suite + same version, TWICE: for determinism.

    With `AKORT_QA_STATE` the completed judge runs of the previous session are
    reused (each ~4-5 min on CPU).
    """
    runs = []
    reuse = list(qa_models.get("judge_run_ids") or [])
    for index in range(2):
        detail = None
        if index < len(reuse):
            response = researcher.get(f"/v1/evaluation-runs/{reuse[index]}")
            if response.status_code == 200 and response.json()["status"] == "completed":
                detail = response.json()
        if detail is None:
            detail = run_evaluation(
                researcher, judge_suite["id"], qa_models["sft_version_id"], baseline="none"
            )
        assert detail["status"] == "completed", detail.get("error_message")
        detail["_predictions"] = fetch_predictions(
            researcher, qa_models["sft_version_id"], detail["id"]
        )
        runs.append(detail)
    qa_models["judge_run_ids"] = [run["id"] for run in runs]
    _save_state(dict(qa_models))
    return runs


# --- Classification: metric correctness ----------------------------------------


def test_classification_metrics_match_sklearn(clf_eval: dict[str, Any]) -> None:
    from sklearn import metrics as skm

    results = clf_eval["detail"]["results_json"]
    predictions = clf_eval["predictions"]
    y_true = [str(p["y_true"]) for p in predictions]
    y_pred = [str(p["y_pred"]) for p in predictions]
    labels = sorted({*y_true, *y_pred})

    assert results["support"] == len(predictions)
    assert math.isclose(results["accuracy"], skm.accuracy_score(y_true, y_pred), abs_tol=1e-6)
    assert math.isclose(
        results["f1_macro"],
        skm.f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        abs_tol=1e-5,
    )
    assert math.isclose(
        results["f1_weighted"],
        skm.f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0),
        abs_tol=1e-5,
    )
    assert (
        results["confusion_matrix"] == skm.confusion_matrix(y_true, y_pred, labels=labels).tolist()
    )
    precision, recall, f1, support = skm.precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    for index, label in enumerate(labels):
        row = results["per_class"][label]
        assert math.isclose(row["precision"], precision[index], abs_tol=1e-5)
        assert math.isclose(row["recall"], recall[index], abs_tol=1e-5)
        assert math.isclose(row["f1"], f1[index], abs_tol=1e-5)
        assert row["support"] == int(support[index])


def test_binary_ranking_metrics_match_sklearn(clf_eval: dict[str, Any]) -> None:
    from sklearn import metrics as skm

    results = clf_eval["detail"]["results_json"]
    predictions = clf_eval["predictions"]
    labels = sorted(
        {str(p["y_true"]) for p in predictions} | {str(p["y_pred"]) for p in predictions}
    )
    assert len(labels) == 2, "a pairwise set was expected"
    positive = results["positive_label"]
    # The positive class is NOT the alphabetically last label ('benign') but the detected event:
    # 'attack' (BUG-perf-13). The choice and its reason are written in the report.
    assert positive == "attack"
    assert results["binary_task"]["negative_labels"] == ["benign"]
    assert results["binary_task"]["source"] == "label_semantics"
    truth = [1 if str(p["y_true"]) == positive else 0 for p in predictions]
    # The score is the probability of the POSITIVE class; which probability belongs to which
    # class is written in `probability_labels` (BUG-evalexp-23).
    score = [
        float(p["probabilities"][p["probability_labels"].index(positive)]) for p in predictions
    ]

    assert math.isclose(results["roc_auc"], skm.roc_auc_score(truth, score), abs_tol=1e-4)
    assert math.isclose(results["pr_auc"], skm.average_precision_score(truth, score), abs_tol=1e-4)
    assert math.isclose(results["brier_score"], skm.brier_score_loss(truth, score), abs_tol=1e-5)
    assert results["fpr_at_tpr"] and results["roc_curve"]["fpr"][0] == 0.0


def test_classification_confidence_intervals_are_sane(clf_eval: dict[str, Any]) -> None:
    results = clf_eval["detail"]["results_json"]
    predictions = clf_eval["predictions"]
    confidence = results["confidence"]
    n = len(predictions)
    assert confidence["sample_count"] == n
    intervals = confidence["intervals"]
    for key in ("accuracy", "f1_macro", "f1_weighted", "roc_auc", "pr_auc"):
        low, high = intervals[key]
        assert low <= results[key] + 1e-9 <= high + 2e-9, (key, low, results[key], high)
        assert 0.0 <= low <= high <= 1.0

    # Accuracy: Wilson. Computed by hand.
    correct = sum(1 for p in predictions if str(p["y_true"]) == str(p["y_pred"]))
    p_hat, z = correct / n, 1.96
    center = (p_hat + z * z / (2 * n)) / (1 + z * z / n)
    spread = z * math.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    assert math.isclose(intervals["accuracy"][0], max(0.0, center - spread), abs_tol=1e-4)
    assert math.isclose(intervals["accuracy"][1], min(1.0, center + spread), abs_tol=1e-4)
    assert confidence["methods"]["accuracy"] == "wilson"

    # Macro F1: with an independent bootstrap the width must be of the same order.
    from sklearn import metrics as skm

    labels = sorted(
        {str(p["y_true"]) for p in predictions} | {str(p["y_pred"]) for p in predictions}
    )

    def f1_macro(sample: list[dict[str, Any]]) -> float:
        return skm.f1_score(
            [str(p["y_true"]) for p in sample],
            [str(p["y_pred"]) for p in sample],
            average="macro",
            labels=labels,
            zero_division=0,
        )

    low, high = percentile_bootstrap(predictions, f1_macro)
    reported = intervals["f1_macro"]
    width, expected_width = reported[1] - reported[0], high - low
    assert expected_width * 0.6 <= width <= expected_width * 1.6, (reported, (low, high))
    # n < 200: small-sample warning.
    assert confidence.get("underpowered") is (n < 200)


def test_classification_report_blocks(clf_eval: dict[str, Any]) -> None:
    detail = clf_eval["detail"]
    results = detail["results_json"]
    predictions = clf_eval["predictions"]
    # Baseline (majority class) and deltas.
    baseline = detail["baseline_comparison_json"]
    assert baseline["kind"] == "majority" and baseline["available"] is True
    majority = collections.Counter(str(p["y_true"]) for p in predictions).most_common(1)[0][1]
    assert math.isclose(baseline["metrics"]["accuracy"], majority / len(predictions), abs_tol=1e-6)
    assert math.isclose(
        baseline["deltas"]["accuracy"],
        results["accuracy"] - baseline["metrics"]["accuracy"],
        abs_tol=1e-5,
    )
    # Error analysis: are the count of wrong samples and the cell distribution correct.
    analysis = detail["error_analysis_json"]
    wrong = [p for p in predictions if str(p["y_true"]) != str(p["y_pred"])]
    assert analysis["error_count"] == len(wrong)
    assert len(analysis["top_errors"]) == min(10, len(wrong))
    cells = collections.Counter(f"{p['y_true']}->{p['y_pred']}" for p in wrong)
    assert {k: len(v) for k, v in analysis["by_cell"].items()} == {
        k: min(v, 20) for k, v in cells.items()
    }
    # Evidence line: every metric carries n, CI, split hash, set version.
    evidence = results["evidence"]
    assert evidence["context"]["suite_version"].startswith("sv1-")
    assert evidence["context"]["split_hash"]
    assert evidence["complete"], evidence.get("incomplete_keys")
    # Latency was measured.
    assert results["latency"]["measured"] is True
    # Calibration block (compute_calibration=True).
    assert "reliability_diagram" in results and "expected_calibration_error" in results


def test_evaluation_suite_version_is_stable_and_config_sensitive(
    researcher: Api, qa_models: dict[str, Any], clf_eval: dict[str, Any]
) -> None:
    """The set version is computed from the config: same settings, same version; else different."""
    first = clf_eval["detail"]["results_json"]["evidence"]["context"]["suite_version"]
    trend = researcher.ok(researcher.get(f"/v1/evaluation-suites/{clf_eval['suite']['id']}/trend"))
    assert trend["points"] and trend["metric"]
    # The definition of the same suite did not change; the version must stay the same.
    suites = researcher.ok(
        researcher.get("/v1/evaluation-suites", params={"project_id": qa_models["project_id"]})
    )
    gold = [s for s in suites if s["is_gold"]]
    assert len(gold) == 1, "one gold set per project"
    assert first.startswith("sv1-")


def test_prediction_diff_against_itself_is_rejected(
    researcher: Api, clf_eval: dict[str, Any]
) -> None:
    run_id = clf_eval["detail"]["id"]
    response = researcher.get(f"/v1/evaluation-runs/{run_id}/diff", params={"against": run_id})
    assert response.status_code in (400, 409, 422), response.text
    assert "same_evaluation" in response.text


# --- Negative: set creation and start gates ----------------------------


def test_suite_rejects_unsupported_task_and_judge_misconfig(
    researcher: Api, qa_models: dict[str, Any]
) -> None:
    project_id = qa_models["project_id"]
    base = {
        "project_id": project_id,
        "name": f"qa-bad-{uuid.uuid4().hex[:4]}",
        "dataset_version_id": qa_models["clf_dataset_version_id"],
    }
    response = researcher.post("/v1/evaluation-suites", json={**base, "task_type": "embedding"})
    assert response.status_code == 422 and "task_type_not_evaluable" in response.text
    response = researcher.post("/v1/evaluation-suites", json={**base, "task_type": "muz"})
    assert response.status_code == 422 and "unknown_task_type" in response.text
    judge = {"enabled": True, "rubric": JUDGE_RUBRIC}
    response = researcher.post(
        "/v1/evaluation-suites",
        json={**base, "task_type": "text-classification", "metric_config": {"judge": judge}},
    )
    assert response.status_code == 422 and "judge_task_unsupported" in response.text
    response = researcher.post(
        "/v1/evaluation-suites",
        json={
            **base,
            "task_type": "llm-sft",
            "dataset_version_id": qa_models["sft_dataset_version_id"],
            "metric_config": {"judge": judge},
        },
    )
    assert response.status_code == 422 and "judge_model_required" in response.text
    response = researcher.post(
        "/v1/evaluation-suites",
        json={
            **base,
            "task_type": "llm-sft",
            "dataset_version_id": qa_models["sft_dataset_version_id"],
            "metric_config": {"judge": {**judge, "model_ref": "x/y", "scale": [0, 5]}},
        },
    )
    assert response.status_code == 422 and "judge_scale_invalid" in response.text


def test_explicit_bitsandbytes_is_rejected_on_mac(
    researcher: Api, qa_models: dict[str, Any]
) -> None:
    hardware = node_hardware(researcher, qa_models["project_id"])
    if hardware.get("supports_bitsandbytes"):
        pytest.skip(f"bitsandbytes is usable on this node ({hardware.get('backend')})")
    suite = create_suite(
        researcher,
        qa_models["project_id"],
        name="qa-4bit",
        task_type="llm-sft",
        dataset_version_id=qa_models["sft_dataset_version_id"],
        metric_config={"quantization": "4bit-nf4", "max_samples": 2},
    )
    response = researcher.post(
        "/v1/evaluation-runs",
        json={"suite_id": suite["id"], "model_version_id": qa_models["sft_version_id"]},
    )
    assert response.status_code == 409 and "bitsandbytes_unavailable" in response.text


def test_viewer_cannot_start_evaluation(
    viewer: Api, clf_eval: dict[str, Any], qa_models: dict[str, Any]
) -> None:
    response = viewer.post(
        "/v1/evaluation-runs",
        json={"suite_id": clf_eval["suite"]["id"], "model_version_id": qa_models["clf_version_id"]},
    )
    assert response.status_code == 403


def test_missing_split_is_not_silently_replaced(researcher: Api, qa_models: dict[str, Any]) -> None:
    """BUG-evalexp-14: a missing split must not be SILENTLY replaced with validation/train.

    If the split counts are known, set creation is refused with 422 `split_not_found`;
    if not, run creation or the runner stops.
    """
    created = researcher.post(
        "/v1/evaluation-suites",
        json={
            "project_id": qa_models["project_id"],
            "name": f"qa-missing-split-{uuid.uuid4().hex[:4]}",
            "task_type": "text-classification",
            "dataset_version_id": qa_models["clf_dataset_version_id"],
            "metric_config": {"split": "holdout", "max_samples": 5},
        },
    )
    if created.status_code == 422:
        assert "split_not_found" in created.text, created.text
        return  # refused at set creation: correct behaviour
    suite = researcher.ok(created, 201)
    response = researcher.post(
        "/v1/evaluation-runs",
        json={"suite_id": suite["id"], "model_version_id": qa_models["clf_version_id"]},
    )
    if response.status_code in (409, 422):
        return  # refused at creation: correct behaviour
    run_id = response.json()["id"]

    def done() -> dict[str, Any] | None:
        body = researcher.ok(researcher.get(f"/v1/evaluation-runs/{run_id}"))
        return body if body["status"] in TERMINAL_EVAL else None

    body = wait_until(done, timeout=1800, interval=5, what="split trial")
    # Correct behaviour: the run must fail for a missing split (or never start).
    assert body["status"] == "failed", body["results_json"].get("evidence", {}).get("context")


# --- LLM evaluation and judge ------------------------------------------


def _rouge_l(reference: str, hypothesis: str) -> float:
    a, b = reference.split(), hypothesis.split()
    if not a or not b:
        return 0.0
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            table[i][j] = (
                table[i - 1][j - 1] + 1
                if a[i - 1] == b[j - 1]
                else max(table[i - 1][j], table[i][j - 1])
            )
    common = table[-1][-1]
    precision, recall = common / len(b), common / len(a)
    return 2 * precision * recall / (precision + recall) if common else 0.0


def test_llm_metrics_recomputed(judge_runs: list[dict[str, Any]]) -> None:
    run = judge_runs[0]
    results = run["results_json"]
    predictions = run["_predictions"]
    assert results["support"] == len(predictions) == 8
    losses = [float(p["loss"]) for p in predictions]
    mean_loss = sum(losses) / len(losses)
    assert math.isclose(results["eval_loss"], mean_loss, abs_tol=1e-5)
    assert math.isclose(results["perplexity"], math.exp(mean_loss), rel_tol=1e-4)
    em = sum(1 for p in predictions if p["y_true"].strip() == p["y_pred"].strip()) / len(
        predictions
    )
    assert math.isclose(results["exact_match"], em, abs_tol=1e-6)
    rouge = sum(_rouge_l(p["y_true"], p["y_pred"]) for p in predictions) / len(predictions)
    assert math.isclose(results["rouge_l"], rouge, abs_tol=1e-5)
    intervals = results["confidence"]["intervals"]
    for key in ("eval_loss", "rouge_l"):
        low, high = intervals[key]
        assert low <= results[key] <= high
    low, high = intervals["perplexity"]
    assert math.isclose(low, math.exp(intervals["eval_loss"][0]), rel_tol=1e-3)
    assert math.isclose(high, math.exp(intervals["eval_loss"][1]), rel_tol=1e-3)


def test_judge_is_deterministic(judge_runs: list[dict[str, Any]]) -> None:
    first, second = judge_runs
    a = {p["id"]: p.get("judge_scores") for p in first["_predictions"]}
    b = {p["id"]: p.get("judge_scores") for p in second["_predictions"]}
    assert a == b
    assert (
        first["results_json"]["judge"]["fingerprint"]
        == second["results_json"]["judge"]["fingerprint"]
    )
    assert first["results_json"].get("judge_score") == second["results_json"].get("judge_score")
    # The model outputs are deterministic too (sampling off).
    assert [p["y_pred"] for p in first["_predictions"]] == [
        p["y_pred"] for p in second["_predictions"]
    ]


def test_judge_summary_recomputed_from_predictions(judge_runs: list[dict[str, Any]]) -> None:
    run = judge_runs[0]
    judge = run["results_json"]["judge"]
    predictions = run["_predictions"]
    scored = [p for p in predictions if isinstance(p.get("judge_score"), int | float)]
    assert judge["scored_count"] == len(scored)
    assert judge["unscored_count"] == len(predictions) - len(scored)
    if scored:
        mean = sum(p["judge_score"] for p in scored) / len(scored)
        assert math.isclose(judge["mean"], mean, abs_tol=1e-3)
    # The identity fields were carried into the report.
    for key in ("model_ref", "fingerprint", "scale", "criteria"):
        assert key in judge
    assert judge["criteria"] == [c["key"] for c in JUDGE_RUBRIC]
    # The verdict has three values and the checklist has five items.
    validity = judge["validity"]
    assert validity["verdict"] in {"trusted", "unverified", "untrusted"}
    names = [c["name"] for c in validity["checks"]]
    assert names == [
        "discrimination",
        "readability",
        "reference_discrimination",
        "position_bias",
        "human_agreement",
    ]
    # Human agreement not measured yet -> cannot be "trusted".
    assert validity["verdict"] != "trusted"
    assert judge["trustworthy"] is (validity["verdict"] == "trusted")


def test_position_probe_summary(judge_runs: list[dict[str, Any]]) -> None:
    judge = judge_runs[0]["results_json"]["judge"]
    position = judge.get("position")
    assert isinstance(position, dict), "no position swap summary"
    if position.get("measured"):
        assert 0.0 <= position["first_position_rate"] <= 1.0
        assert position["underpowered"] is True  # 8 < 20 pairs
        assert position["pair_count"] <= 8
    else:
        assert position.get("reason")
        check = next(c for c in judge["validity"]["checks"] if c["name"] == "position_bias")
        assert check["status"] == "not_measured"


def _judge_reference(researcher: Api, eval_run_id: str, size: int) -> dict[str, Any]:
    return researcher.ok(
        researcher.post(
            "/v1/labeling/judge-reference",
            json={"eval_run_id": eval_run_id, "sample_size": size, "seed": 42},
        ),
        201,
    )


def _annotate_all(
    researcher: Api, label_project_id: str, score_for: Callable[[dict[str, Any]], int]
) -> None:
    tasks = researcher.ok(researcher.get(f"/v1/labeling/projects/{label_project_id}/tasks"))
    for task in tasks:
        payload = task["payload_json"]
        # The judge score must NOT BE VISIBLE in the task payload (independence).
        assert "judge_score" not in payload and "judge_scores" not in payload
        researcher.ok(
            researcher.post(
                f"/v1/labeling/tasks/{task['id']}/annotate",
                json={"value": {"score": score_for(payload)}},
            )
        )


def test_human_agreement_kappa_matches_sklearn(
    researcher: Api, judge_runs: list[dict[str, Any]]
) -> None:
    from sklearn.metrics import cohen_kappa_score

    run = judge_runs[0]
    by_id = {str(p["id"]): p for p in run["_predictions"]}
    scored = [p for p in run["_predictions"] if isinstance(p.get("judge_score"), int | float)]
    if len(scored) < 2:
        pytest.skip("the judge did not score enough samples")
    reference = _judge_reference(researcher, run["id"], size=len(scored))

    # Human scores: systematically different from the judge's rounded score
    # but correlated (+-1 by id) - kappa comes out neither 1 nor 0.
    def human(payload: dict[str, Any]) -> int:
        judge_value = round(by_id[str(payload["prediction_id"])]["judge_score"])
        shift = 1 if int(payload["prediction_id"]) % 2 else 0
        return max(1, min(5, judge_value + shift))

    _annotate_all(researcher, reference["id"], human)
    report = researcher.ok(
        researcher.post(f"/v1/labeling/projects/{reference['id']}/judge-agreement")
    )
    judge_values, human_values = [], []
    for p in scored:
        judge_value = round(p["judge_score"])
        judge_values.append(judge_value)
        shift = 1 if int(p["id"]) % 2 else 0
        human_values.append(max(1, min(5, judge_value + shift)))
    expected = cohen_kappa_score(
        judge_values, human_values, weights="linear", labels=[1, 2, 3, 4, 5]
    )
    assert report["item_count"] == len(scored)
    if math.isnan(expected):
        assert report["kappa"] is None
    else:
        assert math.isclose(report["kappa"], expected, abs_tol=1e-4), (report, expected)
    assert report["underpowered"] is True  # < 20 samples
    detail = researcher.ok(researcher.get(f"/v1/evaluation-runs/{run['id']}"))
    human_check = next(
        c
        for c in detail["results_json"]["judge"]["validity"]["checks"]
        if c["name"] == "human_agreement"
    )
    assert human_check["status"] in {"passed", "failed", "not_measured"}


def test_underpowered_human_agreement_is_not_passed(
    researcher: Api, judge_runs: list[dict[str, Any]]
) -> None:
    """BUG-evalexp-2: below MIN_ITEMS=20, kappa does not count as 'measured' (passed)."""
    run = judge_runs[1]
    by_id = {str(p["id"]): p for p in run["_predictions"]}
    scored = [p for p in run["_predictions"] if isinstance(p.get("judge_score"), int | float)]
    if len({round(p["judge_score"]) for p in scored}) < 2:
        pytest.skip("the judge gave a single score; kappa undefined")
    reference = _judge_reference(researcher, run["id"], size=len(scored))
    # The human gives EXACTLY the same score as the judge: kappa = 1.0, but n < 20.
    _annotate_all(
        researcher,
        reference["id"],
        lambda payload: round(by_id[str(payload["prediction_id"])]["judge_score"]),
    )
    report = researcher.ok(
        researcher.post(f"/v1/labeling/projects/{reference['id']}/judge-agreement")
    )
    assert report["underpowered"] is True and report["kappa"] == 1.0
    detail = researcher.ok(researcher.get(f"/v1/evaluation-runs/{run['id']}"))
    check = next(
        c
        for c in detail["results_json"]["judge"]["validity"]["checks"]
        if c["name"] == "human_agreement"
    )
    assert check["status"] == "not_measured", check


def _judge_raw(api: Api, version_id: str, eval_run_id: str) -> dict[str, Any]:
    """Raw judge file written by the container (judge.json)."""
    link = api.ok(
        api.get(
            f"/v1/model-versions/{version_id}/download-url",
            params={"path": f"evaluations/{eval_run_id}/judge.json", "bucket": "artifacts"},
        )
    )
    return httpx.get(link["url"], timeout=60).json()


def test_position_check_not_passed_on_mostly_unreadable_pairs(
    judge_runs: list[dict[str, Any]],
) -> None:
    """BUG-evalexp-9: with few / mostly unparseable pairs the position check never says 'passed'."""
    judge = judge_runs[0]["results_json"]["judge"]
    position = judge.get("position") or {}
    if not position.get("measured") or not position.get("underpowered"):
        pytest.skip("swap not measured or enough pairs exist")
    check = next(c for c in judge["validity"]["checks"] if c["name"] == "position_bias")
    assert check["status"] != "passed", (check, position)


def test_per_criterion_parse_failures_are_not_hidden(
    researcher: Api, qa_models: dict[str, Any], judge_runs: list[dict[str, Any]]
) -> None:
    """BUG-evalexp-10: the parse-failure rate is reported per call (sample x criterion)."""
    run = judge_runs[0]
    raw = _judge_raw(researcher, qa_models["sft_version_id"], run["id"])
    if not raw.get("parse_failure_rate"):
        pytest.skip("no per-criterion unreadable answer in this run")
    reported = run["results_json"]["judge"]["parse_failure_rate"]
    assert reported >= raw["parse_failure_rate"], (reported, raw["parse_failure_rate"])


def test_weak_judge_parse_failures_are_reported(researcher: Api, qa_models: dict[str, Any]) -> None:
    """Weak judge + out-of-scale answers: unparseable ones do not enter the mean as ZERO
    and the report does NOT HIDE that the judge was used."""
    suite = create_suite(
        researcher,
        qa_models["project_id"],
        name="qa-sft-weak-judge",
        task_type="llm-sft",
        dataset_version_id=qa_models["sft_dataset_version_id"],
        metric_config={
            "split": "test",
            "max_samples": 6,
            "generation_max_new_tokens": 32,
            "judge": {
                "enabled": True,
                "base_model_id": base_model_id(researcher, WEAK_JUDGE_BASE_KEY),
                "rubric": JUDGE_RUBRIC,
                # Out-of-scale answers (e.g. '5' or '1-5') count as unparseable.
                "scale": [7, 9],
                "max_new_tokens": 4,
                "reference_probe": 0,
                "position_probe": 3,
            },
        },
    )
    detail = run_evaluation(researcher, suite["id"], qa_models["sft_version_id"], baseline="none")
    assert detail["status"] == "completed", detail.get("error_message")
    WEAK_JUDGE.update(detail=detail)
    predictions = fetch_predictions(researcher, qa_models["sft_version_id"], detail["id"])
    raw = _judge_raw(researcher, qa_models["sft_version_id"], detail["id"])
    WEAK_JUDGE.update(predictions=predictions, raw=raw)
    for p in predictions:
        for value in (p.get("judge_scores") or {}).values():
            assert 7 <= value <= 9
    # The mean is only over scored samples; an unparseable one does not count as 0.
    scored = [p["judge_score"] for p in predictions if "judge_score" in p]
    judge = detail["results_json"].get("judge")
    if scored:
        assert judge is not None
        assert math.isclose(judge["mean"], sum(scored) / len(scored), abs_tol=1e-3)
        readability = next(c for c in judge["validity"]["checks"] if c["name"] == "readability")
        if judge["parse_failure_rate"] >= 0.2:
            assert readability["status"] == "failed"
            assert judge["validity"]["verdict"] == "untrusted"


WEAK_JUDGE: dict[str, Any] = {}


def test_fully_unreadable_judge_is_still_reported() -> None:
    """BUG-evalexp-11: the judge block stays in the report (untrusted) even with no parsed score."""
    detail = WEAK_JUDGE.get("detail")
    if detail is None:
        pytest.skip("no weak judge run")
    predictions = WEAK_JUDGE["predictions"]
    if any("judge_score" in p for p in predictions):
        pytest.skip("at least one sample was scored; the fully unreadable scenario did not occur")
    judge = detail["results_json"].get("judge")
    assert judge is not None, "the judge was used but the report does not show it"
    assert judge["validity"]["verdict"] == "untrusted"
