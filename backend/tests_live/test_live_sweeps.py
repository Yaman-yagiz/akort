"""Live: hyperparameter sweep (grid / random), budget, rejected trials, ranking.

Trials are NORMAL training jobs and go through the same GPU queue. To protect
the disk and queue budget, sweeps run with the tabular template (LightGBM, CPU,
checkpoint of a few KB). LoRA SFT is used for the VRAM rejection: the rejected
combination never runs, the accepted one (if any) produces an adapter of a few MB.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Iterator
from typing import Any

import pytest

from tests_live.conftest import TERMINAL, Api, wait_until
from tests_live.test_live_training import (
    DEMO,
    PERF,
    QWEN_SMALL,
    _dump_perf,
    cancel_and_clean_project,
    delete_run_checkpoints,
    guard_disk,
    llm_config,
    make_dataset,
    read_jsonl,
    robust_get,
    wait_version_ready,
)

TAB_BASE = {"algorithm": "lightgbm", "n_estimators": 30, "early_stopping_rounds": 10}


@pytest.fixture(scope="module")
def project(qa_project: Any) -> dict[str, Any]:
    return qa_project("sweeps")


@pytest.fixture(scope="module")
def tab_version(researcher: Api, project: dict[str, Any]) -> str:
    item = make_dataset(
        researcher,
        project["id"],
        name=f"qa-sweep-tab-{uuid.uuid4().hex[:5]}",
        modality="tabular",
        task_type="tabular-classification",
        dataset_format="tabular",
        rows=read_jsonl(DEMO / "network_flows_tabular.jsonl", 500),
    )
    wait_version_ready(researcher, item["version_id"])
    return item["version_id"]


@pytest.fixture(scope="module")
def sweep_runs(admin: Api, researcher: Api, project: dict[str, Any]) -> Iterator[list[str]]:
    run_ids: list[str] = []
    yield run_ids
    for run_id in run_ids:
        delete_run_checkpoints(admin, run_id)
    cancel_and_clean_project(researcher, admin, project["id"])
    _dump_perf()


def create_sweep(api: Api, body: dict[str, Any]) -> Any:
    return api.post("/v1/training/sweeps", json=body)


def wait_sweep(api: Api, sweep_id: str, timeout: float = 2400) -> dict[str, Any]:
    def probe() -> dict[str, Any] | None:
        detail = robust_get(api, f"/v1/training/sweeps/{sweep_id}")
        trials = detail["summary"]["trials"]
        if trials and all(t["status"] in TERMINAL for t in trials):
            return detail
        return None

    return wait_until(probe, timeout=timeout, interval=5, what=f"sweep {sweep_id}")


def collect_runs(api: Api, detail: dict[str, Any], into: list[str]) -> None:
    for trial in detail["summary"]["trials"]:
        job = robust_get(api, f"/v1/training/jobs/{trial['job_id']}")
        if job.get("run"):
            into.append(job["run"]["id"])


# ---------------------------------------------------------------------------
# Validation (nothing enters the queue)
# ---------------------------------------------------------------------------


def test_sweep_validation_errors(
    researcher: Api, project: dict[str, Any], tab_version: str
) -> None:
    base = {
        "project_id": project["id"],
        "name": "qa-invalid",
        "template_key": "tabular-classification",
        "base_config": TAB_BASE,
        "dataset_version_id": tab_version,
        "metric_key": "eval/f1_macro",
    }
    cases = [
        ({"search_space": {"not_a_field": [1, 2]}}, 422, "sweep_unknown_field"),
        (
            {"search_space": {"n_estimators": [10, 20, 30], "num_leaves": [4, 8, 16]}},
            422,
            "sweep_grid_too_large",
        ),
        ({"search_space": {"num_leaves": {"min": 4, "max": 8, "count": 1}}}, 422, None),
        ({"search_space": {"num_leaves": {"min": 8, "max": 4, "count": 3}}}, 422, None),
        ({"search_space": {"num_leaves": "4..8"}}, 422, "sweep_space_invalid"),
        ({"search_space": {"num_leaves": list(range(4, 20))}, "max_trials": 50}, 422, None),
        ({"search_space": {}}, 422, None),
        ({"search_space": {"num_leaves": [4, 8]}, "strategy": "bayes"}, 422, None),
        # An error in the value itself never creates the sweep and names the field.
        ({"search_space": {"num_leaves": [4, 5000]}}, 422, "sweep_value_invalid"),
        ({"search_space": {"num_leaves": [8, 8]}}, 422, "sweep_duplicate_values"),
        # A non-numeric range bound used to return 500.
        (
            {"search_space": {"num_leaves": {"min": 4, "max": 8, "count": "abc"}}},
            422,
            "sweep_range_invalid",
        ),
        ({"search_space": {"num_leaves": [4, 8]}, "base_config": {"yok": 1}}, 422, None),
        # The tabular template does not produce `eval/loss` (the old default).
        (
            {"search_space": {"num_leaves": [4, 8]}, "metric_key": "eval/loss"},
            422,
            "sweep_metric_unknown",
        ),
    ]
    before = len(
        researcher.ok(researcher.get("/v1/training/sweeps", params={"project_id": project["id"]}))
    )
    for extra, status, code in cases:
        body = {**base, "max_trials": 4, **extra}
        # Plan (writes no record) and create apply the same rule.
        for response in (
            researcher.post("/v1/training/sweeps/plan", json=body),
            create_sweep(researcher, body),
        ):
            assert response.status_code == status, (
                extra,
                response.status_code,
                response.text[:200],
            )
            if code:
                assert response.json().get("code") == code, (extra, response.json())
    after = len(
        researcher.ok(researcher.get("/v1/training/sweeps", params={"project_id": project["id"]}))
    )
    assert after == before, "an invalid sweep record was created"


def test_sweep_range_spec_expands_integers() -> None:
    from app.services.sweeps import expand

    trials = expand({"num_leaves": {"min": 4, "max": 12, "count": 3}}, strategy="grid")
    assert [t["num_leaves"] for t in trials] == [4, 8, 12]
    assert all(isinstance(t["num_leaves"], int) for t in trials)


# ---------------------------------------------------------------------------
# Grid: 2 real trials + 1 rejected, picking the best
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def grid_sweep(
    researcher: Api, project: dict[str, Any], tab_version: str, sweep_runs: list[str]
) -> dict[str, Any]:
    guard_disk(researcher, footprint_mb=5)
    response = create_sweep(
        researcher,
        {
            "project_id": project["id"],
            "name": f"qa-grid-{uuid.uuid4().hex[:4]}",
            "template_key": "tabular-classification",
            "base_config": TAB_BASE,
            "search_space": {"num_leaves": [4, 31]},
            "strategy": "grid",
            "max_trials": 50,
            # Without a metric, the template's natural metric (tabular: eval/pr_auc).
            "dataset_version_id": tab_version,
        },
    )
    assert response.status_code == 201, response.text[:400]
    sweep = response.json()
    detail = wait_sweep(researcher, sweep["id"])
    collect_runs(researcher, detail, sweep_runs)
    return {"created": sweep, "detail": detail}


def test_grid_budget_and_default_metric(grid_sweep: dict[str, Any]) -> None:
    created = grid_sweep["created"]
    assert created["requested_trials"] == 2
    assert created["queued_trials"] == 2
    assert created["rejected_json"] == []
    assert created["metric_key"] == "eval/pr_auc"
    summary = grid_sweep["detail"]["summary"]
    reproduction = summary["reproduction"]
    assert reproduction["rejected_count"] == 0
    assert reproduction["strategy"] == "grid"
    assert math.isclose(reproduction["coverage"], 1.0, abs_tol=1e-3)
    assert summary["budget"]["measured_trials"] == 2
    assert summary["budget"]["total_seconds"] is not None
    assert summary["metric_missing"] is False
    assert "eval/logloss" in summary["reported_metrics"]
    PERF["sweep_grid"] = {"budget": summary["budget"], "statuses": summary["statuses"]}
    _dump_perf()


def test_grid_trials_completed_and_ranked(grid_sweep: dict[str, Any]) -> None:
    summary = grid_sweep["detail"]["summary"]
    assert summary["statuses"] == {"completed": 2}, summary["statuses"]
    assert summary["scored_count"] == 2
    assert summary["lower_is_better"] is False
    trials = summary["trials"]
    values = [t["metric_value"] for t in trials]
    assert values == sorted(values, reverse=True), values
    assert trials[0]["rank"] == 1 and trials[1]["rank"] == 2
    best = summary["best"]
    assert best["job_id"] == trials[0]["job_id"]
    assert best["metric_value"] == max(values)
    assert "margin" in summary and "range" in summary


def test_grid_can_be_re_ranked_without_rerunning(
    researcher: Api, grid_sweep: dict[str, Any]
) -> None:
    """The ranking metric changes afterwards; the trials do not run again."""
    sweep_id = grid_sweep["created"]["id"]
    detail = researcher.ok(
        researcher.patch(f"/v1/training/sweeps/{sweep_id}", json={"metric_key": "logloss"})
    )
    summary = detail["summary"]
    assert detail["metric_key"] == summary["metric_key"] == "eval/logloss"
    assert summary["lower_is_better"] is True
    values = [t["metric_value"] for t in summary["trials"]]
    assert values == sorted(values), values
    assert {t["job_id"] for t in summary["trials"]} == {
        t["job_id"] for t in grid_sweep["detail"]["summary"]["trials"]
    }


def test_grid_parallel_coordinates_data(grid_sweep: dict[str, Any]) -> None:
    """Parallel coordinates: every trial must have its swept fields and its metric."""
    detail = grid_sweep["detail"]
    swept = list(detail["search_space_json"])
    assert swept == ["num_leaves"]
    for trial in detail["summary"]["trials"]:
        assert trial["config"]["num_leaves"] in {4, 31}
        assert isinstance(trial["metric_value"], float)
        assert trial["duration_seconds"] is not None


def test_grid_trials_use_the_normal_job_path(researcher: Api, grid_sweep: dict[str, Any]) -> None:
    for trial in grid_sweep["detail"]["summary"]["trials"]:
        job = researcher.ok(researcher.get(f"/v1/training/jobs/{trial['job_id']}"))
        assert "sweep" in job["tags"]
        assert job["template_key"] == "tabular-classification"
        assert job["config_json"]["n_estimators"] == 30  # base_config applied
        metric_key = grid_sweep["created"]["metric_key"]
        assert job["run"]["final_metrics_json"].get(metric_key) == trial["metric_value"]


def test_sweep_status_reflects_completion(researcher: Api, grid_sweep: dict[str, Any]) -> None:
    detail = researcher.ok(researcher.get(f"/v1/training/sweeps/{grid_sweep['created']['id']}"))
    assert detail["status"] != "running", detail["status"]


# ---------------------------------------------------------------------------
# Random: seeded, no repeats; a lower_is_better metric
# ---------------------------------------------------------------------------


def test_random_sweep_lower_is_better(
    researcher: Api, project: dict[str, Any], tab_version: str, sweep_runs: list[str]
) -> None:
    from app.services.sweeps import expand

    guard_disk(researcher, footprint_mb=5)
    space = {"n_estimators": [20, 40, 80], "learning_rate": [0.05, 0.2]}
    response = create_sweep(
        researcher,
        {
            "project_id": project["id"],
            "name": f"qa-random-{uuid.uuid4().hex[:4]}",
            "template_key": "tabular-classification",
            "base_config": {**TAB_BASE, "metric_for_best_model": "logloss"},
            "search_space": space,
            "strategy": "random",
            "max_trials": 2,
            "seed": 11,
            "metric_key": "eval/logloss",
            "dataset_version_id": tab_version,
        },
    )
    assert response.status_code == 201, response.text[:400]
    sweep = response.json()
    assert sweep["requested_trials"] == 2 and sweep["queued_trials"] == 2
    detail = wait_sweep(researcher, sweep["id"])
    collect_runs(researcher, detail, sweep_runs)
    summary = detail["summary"]
    assert summary["lower_is_better"] is True
    assert summary["statuses"] == {"completed": 2}, summary["statuses"]
    values = [t["metric_value"] for t in summary["trials"]]
    assert all(isinstance(v, float) for v in values), values
    assert values == sorted(values), f"lower_is_better ordering is wrong: {values}"
    assert summary["best"]["metric_value"] == min(values)
    # Seeded sampling is reproducible: the same seed gives the same combinations.
    expected = expand(space, strategy="random", max_trials=2, seed=11)
    observed = sorted(
        (t["config"]["learning_rate"], t["config"]["n_estimators"]) for t in summary["trials"]
    )
    assert observed == sorted((e["learning_rate"], e["n_estimators"]) for e in expected)
    assert summary["reproduction"]["seed"] == 11
    PERF["sweep_random"] = {"budget": summary["budget"], "values": values}
    _dump_perf()


# ---------------------------------------------------------------------------
# A trial rejected by the (VRAM) preflight
# ---------------------------------------------------------------------------


# BUG-training-19 (fixed): a trial that failed the VRAM preflight used to fail the WHOLE
# sweep with 409. Now that trial is written to `rejected_json` and the others run.
# The marker had not been removed: on NVIDIA, where the precondition holds, the test went
# red with "unexpected pass" (on Mac it was skipped because the precondition did not hold).
def test_sweep_records_vram_rejected_trial(
    researcher: Api, project: dict[str, Any], sweep_runs: list[str]
) -> None:
    models = {m["hf_id"]: m for m in researcher.ok(researcher.get("/v1/base-models"))["items"]}
    sft = make_dataset(
        researcher,
        project["id"],
        name=f"qa-sweep-sft-{uuid.uuid4().hex[:5]}",
        modality="text",
        task_type="llm-sft",
        dataset_format="instruction",
        rows=read_jsonl(DEMO / "cyber_sft_instruction.jsonl", 40),
    )
    wait_version_ready(researcher, sft["version_id"])
    base = llm_config(max_steps=2, per_device_batch_size=8, save_every_n_steps=2)
    preview = researcher.ok(
        researcher.post(
            "/v1/training/tokenization-preview",
            json={
                "template_key": "llm-sft-lora",
                "config": base,
                "dataset_version_id": sft["version_id"],
                "base_model_id": models[QWEN_SMALL]["id"],
                "sample_count": 1,
            },
        )
    )
    # Precondition: 4096 red, 128 green.
    for seq, expect_ok in ((128, True), (4096, False)):
        result = researcher.ok(
            researcher.post(
                "/v1/training/preflight",
                json={
                    "project_id": project["id"],
                    "template_key": "llm-sft-lora",
                    "config": {**base, "max_seq_length": seq},
                    "dataset_version_id": sft["version_id"],
                    "base_model_id": models[QWEN_SMALL]["id"],
                },
            )
        )
        if result["can_queue"] is not expect_ok:
            pytest.skip(f"precondition not met (seq={seq}, can_queue={result['can_queue']})")
    guard_disk(researcher, footprint_mb=100)
    response = create_sweep(
        researcher,
        {
            "project_id": project["id"],
            "name": f"qa-vram-{uuid.uuid4().hex[:4]}",
            "template_key": "llm-sft-lora",
            "base_config": base,
            "search_space": {"max_seq_length": [128, 4096]},
            "strategy": "grid",
            "max_trials": 2,
            "metric_key": "eval/loss",
            "dataset_version_id": sft["version_id"],
            "base_model_id": models[QWEN_SMALL]["id"],
            "tokenization_preview_fingerprint": preview["fingerprint"],
        },
    )
    PERF["sweep_vram_reject"] = {"status": response.status_code, "body": response.text[:300]}
    _dump_perf()
    if response.status_code == 201:
        # The accepted trial is a small LoRA run; its checkpoint is deleted when it ends.
        detail = wait_sweep(researcher, response.json()["id"], timeout=1800)
        collect_runs(researcher, detail, sweep_runs)
    assert response.status_code == 201, response.text[:300]
    sweep = response.json()
    assert sweep["queued_trials"] == 1
    assert [r["overrides"] for r in sweep["rejected_json"]] == [{"max_seq_length": 4096}]


# ---------------------------------------------------------------------------
# Plan -> create: text classification (real training), logarithmic range
# ---------------------------------------------------------------------------

MINILM = "sentence-transformers/all-MiniLM-L6-v2"


def _model_id(api: Api, hf_id: str) -> str:
    models = api.ok(api.get("/v1/base-models", params={"limit": 200}))["items"]
    return next(model["id"] for model in models if model["hf_id"] == hf_id)


@pytest.fixture(scope="module")
def tc_version(researcher: Api, project: dict[str, Any]) -> str:
    item = make_dataset(
        researcher,
        project["id"],
        name=f"qa-sweep-tc-{uuid.uuid4().hex[:5]}",
        modality="text",
        task_type="text-classification",
        dataset_format="text-classification",
        rows=read_jsonl(DEMO / "cyber_logs_classification.jsonl", 200),
    )
    wait_version_ready(researcher, item["version_id"])
    return item["version_id"]


def test_text_classification_sweep_is_planned_then_run(
    researcher: Api, project: dict[str, Any], tc_version: str, sweep_runs: list[str]
) -> None:
    """Plan shows the trials without writing a record; a sweep created with the same body runs."""
    guard_disk(researcher, footprint_mb=300)
    body = {
        "project_id": project["id"],
        "name": f"qa-tc-{uuid.uuid4().hex[:4]}",
        "template_key": "text-classification",
        "base_config": {
            "num_epochs": 1,
            "max_steps": 6,
            "per_device_batch_size": 8,
            "eval_every_n_steps": 3,
            "save_every_n_steps": 6,
        },
        "search_space": {"learning_rate": {"min": 2e-5, "max": 2e-4, "count": 2, "scale": "log"}},
        "strategy": "grid",
        "max_trials": 50,
        "dataset_version_id": tc_version,
        "base_model_id": _model_id(researcher, MINILM),
    }
    before = len(
        researcher.ok(researcher.get("/v1/training/sweeps", params={"project_id": project["id"]}))
    )
    plan = researcher.ok(researcher.post("/v1/training/sweeps/plan", json=body))
    assert (plan["requested"], plan["viable"]) == (2, 2), plan
    assert plan["common_issues"] == []
    assert plan["metric_key"] == "eval/f1_macro" and plan["lower_is_better"] is False
    assert [t["overrides"]["learning_rate"] for t in plan["trials"]] == [2e-5, 2e-4]
    assert all(t["vram_mb"] and t["vram_capacity_mb"] for t in plan["trials"])
    after = len(
        researcher.ok(researcher.get("/v1/training/sweeps", params={"project_id": project["id"]}))
    )
    assert after == before, "plan must not write a record"

    response = create_sweep(researcher, body)
    assert response.status_code == 201, response.text[:400]
    sweep = response.json()
    assert sweep["queued_trials"] == 2 and sweep["metric_key"] == "eval/f1_macro"
    detail = wait_sweep(researcher, sweep["id"])
    collect_runs(researcher, detail, sweep_runs)
    summary = detail["summary"]
    assert summary["statuses"] == {"completed": 2}, summary["statuses"]
    assert summary["scored_count"] == 2 and summary["metric_missing"] is False
    values = [t["metric_value"] for t in summary["trials"]]
    assert values == sorted(values, reverse=True), values
    assert detail["status"] == "completed"
    PERF["sweep_text_classification"] = {"budget": summary["budget"], "values": values}
    _dump_perf()


# ---------------------------------------------------------------------------
# LLM SFT: the tokenization preview approval covers all trials
# ---------------------------------------------------------------------------


def test_llm_sweep_runs_with_one_preview_approval(
    researcher: Api, project: dict[str, Any], sweep_runs: list[str]
) -> None:
    qwen = _model_id(researcher, QWEN_SMALL)
    sft = make_dataset(
        researcher,
        project["id"],
        name=f"qa-sweep-llm-{uuid.uuid4().hex[:5]}",
        modality="text",
        task_type="llm-sft",
        dataset_format="instruction",
        rows=read_jsonl(DEMO / "cyber_sft_instruction.jsonl", 40),
    )
    wait_version_ready(researcher, sft["version_id"])
    base = llm_config(max_steps=2, save_every_n_steps=2)
    body = {
        "project_id": project["id"],
        "name": f"qa-llm-{uuid.uuid4().hex[:4]}",
        "template_key": "llm-sft-lora",
        "base_config": base,
        "search_space": {"lora_r": [4, 8]},
        "strategy": "grid",
        "max_trials": 50,
        "dataset_version_id": sft["version_id"],
        "base_model_id": qwen,
    }
    # A field that determines the preview cannot be swept.
    bound = researcher.post(
        "/v1/training/sweeps/plan", json={**body, "search_space": {"packing": [True, False]}}
    )
    assert bound.status_code == 422 and bound.json()["code"] == "sweep_preview_bound_field"
    # A sweep cannot start without approval.
    refused = create_sweep(researcher, body)
    assert refused.status_code == 409, refused.text[:300]
    assert refused.json()["code"] == "tokenization_preview_required"

    preview = researcher.ok(
        researcher.post(
            "/v1/training/tokenization-preview",
            json={
                "template_key": "llm-sft-lora",
                "config": base,
                "dataset_version_id": sft["version_id"],
                "base_model_id": qwen,
                "sample_count": 1,
            },
        )
    )
    body["tokenization_preview_fingerprint"] = preview["fingerprint"]
    plan = researcher.ok(researcher.post("/v1/training/sweeps/plan", json=body))
    assert (plan["requested"], plan["viable"]) == (2, 2), plan
    assert plan["requires_tokenization_preview"] is True

    guard_disk(researcher, footprint_mb=150)
    response = create_sweep(researcher, body)
    assert response.status_code == 201, response.text[:400]
    detail = wait_sweep(researcher, response.json()["id"], timeout=2400)
    collect_runs(researcher, detail, sweep_runs)
    summary = detail["summary"]
    assert summary["statuses"] == {"completed": 2}, summary["statuses"]
    assert summary["metric_key"] == "eval/loss" and summary["lower_is_better"] is True
    values = [t["metric_value"] for t in summary["trials"]]
    assert all(isinstance(v, float) for v in values) and values == sorted(values), values
    PERF["sweep_llm"] = {"budget": summary["budget"], "values": values}
    _dump_perf()


# ---------------------------------------------------------------------------
# Cancel: pending trials stop in one step
# ---------------------------------------------------------------------------


def test_a_sweep_is_stopped_in_one_step(
    researcher: Api, project: dict[str, Any], tab_version: str, sweep_runs: list[str]
) -> None:
    guard_disk(researcher, footprint_mb=5)
    response = create_sweep(
        researcher,
        {
            "project_id": project["id"],
            "name": f"qa-cancel-{uuid.uuid4().hex[:4]}",
            "template_key": "tabular-classification",
            "base_config": TAB_BASE,
            "search_space": {"num_leaves": [4, 8, 16, 31]},
            "strategy": "grid",
            "max_trials": 50,
            "dataset_version_id": tab_version,
        },
    )
    assert response.status_code == 201, response.text[:300]
    sweep = response.json()
    cancelled = researcher.post(
        f"/v1/training/sweeps/{sweep['id']}/cancel", json={"reason": "qa iptal"}
    )
    assert cancelled.status_code == 200, cancelled.text[:300]
    detail = wait_sweep(researcher, sweep["id"], timeout=600)
    collect_runs(researcher, detail, sweep_runs)
    statuses = detail["summary"]["statuses"]
    assert set(statuses) <= {"cancelled", "completed"}, statuses
    assert statuses.get("cancelled", 0) >= 3, "queued trials must be cancelled before they run"
    assert detail["status"] in {"completed", "failed"}
    again = researcher.post(f"/v1/training/sweeps/{sweep['id']}/cancel", json={})
    assert again.status_code == 409 and again.json()["code"] == "sweep_not_active"

    # The stopped sweep is deleted: trials that never ran go, the one that ran stays as a training.
    ran = [t["job_id"] for t in detail["summary"]["trials"] if t["status"] == "completed"]
    deleted = researcher.ok(
        researcher.post(
            f"/v1/training/sweeps/{sweep['id']}/delete",
            json={"confirm_name": sweep["name"], "reason": "qa"},
        )
    )
    assert deleted["deleted_trials"] == statuses.get("cancelled", 0), deleted
    assert deleted["kept_trials"] == len(ran), deleted
    assert researcher.get(f"/v1/training/sweeps/{sweep['id']}").status_code == 404
    for job_id in ran:
        assert researcher.get(f"/v1/training/jobs/{job_id}").status_code == 200


def test_sweep_trial_cleanup(cleanup_checkpoints: list[str], sweep_runs: list[str]) -> None:
    cleanup_checkpoints.extend(sweep_runs)
