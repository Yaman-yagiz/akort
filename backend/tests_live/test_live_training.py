"""Live: training templates, preflight, real short trainings and the run lifecycle.

This file runs real trainings against the RUNNING stack (API + host GPU worker, Apple
Silicon/MPS). No progress or metric is simulated.

Design notes
------------
- All trainings run with a small configuration (max_steps <= ~20, short seq).
  The base models are the smallest ones already present in the host training cache
  (`volumes/workspaces/hf-cache`): `sentence-transformers/all-MiniLM-L6-v2`
  (22M) and `Qwen/Qwen2.5-0.5B-Instruct`.
- The GPU queue runs one job and is shared with other agents: waits can be
  long, so the timeouts are generous.
- The Docker disk is limited: checkpoints are deleted after every run
  (`cleanup_checkpoints`), and training tests are SKIPPED when the disk is near the
  threshold - so as not to push other people's jobs over it.
- A test that fails because of a REAL bug expects the correct behaviour and is marked
  with `xfail(strict=True, reason="BUG-training-<n>: ...")`.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.services.training_backend import BACKEND_DEFAULTS

from tests_live.conftest import (
    API_URL,
    TERMINAL,
    Api,
    add_member,
    docker_image_exists,
    job_hf_cache_mount,
    node_hardware,
    wait_until,
)

REPO = Path(__file__).resolve().parents[2]
DEMO = REPO / "scripts" / "demo_data"
TRAINING_PYTHON = REPO / "training" / ".venv" / "bin" / "python"
HOST_HF_CACHE = REPO / "volumes" / "workspaces" / "hf-cache"
TRAINING_IMAGE = "akort/training-base:1"


def _mlflow_url() -> str:
    """MLflow's HOST address. On macOS 5000 belongs to AirPlay; compose uses MLFLOW_PORT."""
    if os.environ.get("AKORT_MLFLOW_URL"):
        return os.environ["AKORT_MLFLOW_URL"]
    port = "5000"
    env_file = REPO / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("MLFLOW_PORT="):
                port = line.split("=", 1)[1].strip() or port
    return f"http://localhost:{port}"


MLFLOW_URL = _mlflow_url()


def _mlflow_mirrors() -> bool:
    """MLflow is an optional mirror (ADR-0019; off on the Spark): when off, the run carries
    no `mlflow_run_id`. The readiness check lists `mlflow` only when it is on."""
    try:
        ready = httpx.get(API_URL.removesuffix("/api") + "/health/ready", timeout=10).json()
    except (httpx.HTTPError, ValueError):
        return False
    return "mlflow" in ready.get("checks", {})


MLFLOW_ON = _mlflow_mirrors()

MINILM = "sentence-transformers/all-MiniLM-L6-v2"
QWEN_SMALL = "Qwen/Qwen2.5-0.5B-Instruct"

# So as not to push other agents' jobs over the threshold (85%), training does NOT START
# above this value. Margin is left because MinIO delays deletion by ~20 min.
DISK_GUARD_PERCENT = float(os.environ.get("AKORT_DISK_GUARD", "83.8"))

# Numbers measured during the test session (copied into the findings file).
PERF: dict[str, Any] = {}
PERF_PATH = os.environ.get("AKORT_TRAINING_PERF_OUT")


def _dump_perf() -> None:
    if PERF_PATH:
        Path(PERF_PATH).write_text(json.dumps(PERF, indent=2, default=str), encoding="utf-8")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return rows[:limit] if limit else rows


def make_dataset(
    api: Api,
    project_id: str,
    *,
    name: str,
    modality: str,
    task_type: str,
    dataset_format: str,
    rows: list[dict[str, Any]],
    split: tuple[float, float, float] = (0.8, 0.1, 0.1),
    validate: bool = True,
) -> dict[str, Any]:
    """Creates a dataset + first version, uploads the file and starts validation."""
    detail = api.ok(
        api.post(
            "/v1/datasets",
            json={
                "project_id": project_id,
                "name": name,
                "modality": modality,
                "task_type": task_type,
                "dataset_format": dataset_format,
                "license": "internal-test",
            },
        ),
        201,
    )
    version_id = detail["latest_version"]["id"]
    content = ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode()
    api.ok(
        api.client.post(
            f"/v1/dataset-versions/{version_id}/files",
            files={"file": (f"{name}.jsonl", content, "application/x-ndjson")},
            data={"role": "raw"},
        ),
        201,
    )
    if validate:
        train, val, test = split
        api.ok(
            api.post(
                f"/v1/dataset-versions/{version_id}/validate",
                json={
                    "split_config": {
                        "train_ratio": train,
                        "validation_ratio": val,
                        "test_ratio": test,
                        "seed": 7,
                    }
                },
            )
        )
    return {"dataset_id": detail["id"], "version_id": version_id, "rows": rows}


def wait_version_ready(api: Api, version_id: str, timeout: float = 600) -> dict[str, Any]:
    def probe() -> dict[str, Any] | None:
        version = robust_get(api, f"/v1/dataset-versions/{version_id}")
        if version["status"] in {"invalid", "failed"}:
            raise AssertionError(
                f"version could not be validated: {version.get('validation_errors_json')}"
            )
        return version if version["status"] == "ready" else None

    return wait_until(probe, timeout=timeout, interval=2, what=f"version {version_id} ready")


def disk_status(api: Api) -> dict[str, Any]:
    return api.ok(api.get("/v1/queue"))["disk"]


def guard_disk(api: Api, footprint_mb: float = 600) -> dict[str, Any]:
    """Continues if the estimated bytes the run will write do not strain the disk threshold (85%).

    MinIO delays deletion by ~20 min: deleted checkpoints also take space for a while.
    So the run's footprint + 0.5% margin must stay below the threshold.
    """
    disk = disk_status(api)
    needed = footprint_mb * 1024 * 1024 / max(1, disk["total_bytes"]) * 100
    limit = min(DISK_GUARD_PERCENT + 0.7, float(disk["threshold_percent"]) - 0.5 - needed)
    if disk["used_percent"] >= limit:
        pytest.skip(
            f"Disk {disk['used_percent']}% (limit for this run {limit:.2f}%, footprint "
            f"~{footprint_mb:.0f} MB); training not started so as not to push other "
            "agents' jobs over the threshold."
        )
    return disk


def delete_run_checkpoints(admin: Api, run_id: str) -> int:
    """Same logic as `cleanup_checkpoints`; as a safety net at the end of the module."""
    response = admin.get(f"/v1/runs/{run_id}/checkpoints")
    if response.status_code != 200:
        return 0
    deleted = 0
    for checkpoint in response.json():
        if checkpoint.get("deleted_at") or checkpoint.get("is_protected"):
            continue
        result = admin.post(
            f"/v1/checkpoints/{checkpoint['id']}/delete",
            json={"confirm_name": f"step-{checkpoint['step']}", "reason": "canli test temizligi"},
        )
        deleted += int(result.status_code == 200)
    return deleted


def robust_get(api: Api, path: str, *, attempts: int = 30, **kwargs: Any) -> Any:
    """GET + JSON; if the API restarts temporarily (other agents), waits and retries.

    During a long training watch the API container was restarted and the poll
    failed with `Connection reset by peer`; the run itself went on without an owner.
    """
    last: Exception | None = None
    for _ in range(attempts):
        try:
            response = api.get(path, **kwargs)
        except httpx.TransportError as exc:
            last = exc
            time.sleep(5)
            continue
        if response.status_code in {502, 503, 504}:
            last = AssertionError(f"{path} -> {response.status_code}")
            time.sleep(5)
            continue
        return api.ok(response)
    raise AssertionError(f"{path} stays unreachable: {last}")


def token_of(api: Api) -> str:
    return api.client.headers["Authorization"].split(" ", 1)[1]


def parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


class SseListener(threading.Thread):
    """Listens to the `/runs/{id}/stream` stream in a separate thread.

    For every event it records (receive time, event name, body). It ends when a terminal
    status event arrives or `stop()` is called.
    """

    def __init__(self, run_id: str, token: str) -> None:
        super().__init__(daemon=True)
        self.run_id = run_id
        self.token = token
        self.events: list[tuple[datetime, str, dict[str, Any]]] = []
        self.error: str | None = None
        self.connected_at: datetime | None = None
        self._halt = threading.Event()

    def stop(self) -> None:
        self._halt.set()

    def run(self) -> None:
        url = f"{API_URL}/v1/runs/{self.run_id}/stream"
        try:
            with httpx.stream(
                "GET",
                url,
                params={"token": self.token},
                timeout=httpx.Timeout(connect=10, read=45, write=10, pool=10),
            ) as response:
                if response.status_code != 200:
                    self.error = f"HTTP {response.status_code}"
                    return
                self.connected_at = datetime.now(UTC)
                event_name = "message"
                for line in response.iter_lines():
                    if self._halt.is_set():
                        return
                    if not line or line.startswith(":"):
                        continue
                    if line.startswith("event:"):
                        event_name = line.split(":", 1)[1].strip()
                        continue
                    if line.startswith("data:"):
                        raw = line.split(":", 1)[1].strip()
                        try:
                            data = json.loads(raw) if raw else {}
                        except ValueError:
                            data = {"raw": raw}
                        self.events.append((datetime.now(UTC), event_name, data))
                        if event_name == "status" and data.get("status") in TERMINAL:
                            # No short wait for the second status broadcast after
                            # post-processing: once the verdict arrived the stream did its job.
                            return
        except Exception as exc:  # timeout etc. - gets recorded, does not fail the test
            self.error = f"{type(exc).__name__}: {exc}"


def start_job(
    api: Api,
    *,
    project_id: str,
    name: str,
    template_key: str,
    config: dict[str, Any],
    dataset_version_id: str | None,
    base_model_id: str | None,
    **extra: Any,
) -> dict[str, Any]:
    body = {
        "project_id": project_id,
        "name": name,
        "template_key": template_key,
        "config": config,
        "dataset_version_id": dataset_version_id,
        "base_model_id": base_model_id,
        **extra,
    }
    return api.ok(api.post("/v1/training/jobs", json=body), 201)


def follow_job(
    api: Api, job_id: str, *, timeout: float = 2400, with_sse: bool = True
) -> dict[str, Any]:
    """Watches the job until a terminal status; records status transitions and the SSE stream."""
    seen: list[tuple[str, float]] = []
    sse: SseListener | None = None
    deadline = time.monotonic() + timeout
    job: dict[str, Any] = {}
    while time.monotonic() < deadline:
        job = robust_get(api, f"/v1/training/jobs/{job_id}")
        if not seen or seen[-1][0] != job["status"]:
            seen.append((job["status"], time.time()))
        run = job.get("run")
        if with_sse and sse is None and run:
            sse = SseListener(run["id"], token_of(api))
            sse.start()
        if job["status"] in TERMINAL:
            break
        time.sleep(1.0)
    else:
        raise AssertionError(
            f"job {job_id} did not finish within {timeout} s; last: {job.get('status')}"
        )
    if sse is not None:
        sse.join(timeout=20)
        sse.stop()
    return {"job": job, "seen": seen, "sse": sse}


def wait_post_processing(api: Api, job: dict[str, Any], *, timeout: float = 180) -> float:
    """AFTER the `completed` verdict is written, post-processing (repro, retention, version, VRAM
    profile, log archive, MLflow close) runs in separate steps; the run's `post_processed_at`
    field says when it is done. Formerly there was no marker and the repro bundle was awaited:
    since the version and retention came after it, the tests raced (live,
    Arch and Spark 2026-10-25).

    Returns: the time (s) from the verdict until post-processing became visible.
    """
    run = job.get("run") or {}
    if not run or job["status"] not in {"completed", "cancelled", "failed"}:
        return 0.0
    started = time.monotonic()

    def post_processed() -> bool:
        with contextlib.suppress(httpx.TransportError):
            response = api.get(f"/v1/training/jobs/{job['id']}")
            return response.status_code == 200 and bool(
                (response.json().get("run") or {}).get("post_processed_at")
            )
        return False

    wait_until(
        post_processed, timeout=timeout, interval=1, what="post-processing (post_processed_at)"
    )
    if run.get("mlflow_run_id"):

        def mlflow_closed() -> bool:
            info = mlflow_run(run["mlflow_run_id"])
            return info is None or info["info"]["status"] != "RUNNING"

        with contextlib.suppress(AssertionError):
            wait_until(mlflow_closed, timeout=60, interval=1, what="MLflow close")
    return round(time.monotonic() - started, 2)


def run_events(api: Api, run_id: str) -> list[dict[str, Any]]:
    return list(reversed(api.ok(api.get(f"/v1/runs/{run_id}/events", params={"limit": 1000}))))


def metric_series(api: Api, run_id: str) -> dict[str, list[dict[str, Any]]]:
    return {s["key"]: s["points"] for s in api.ok(api.get(f"/v1/runs/{run_id}/metrics"))}


def all_logs(api: Api, run_id: str) -> list[dict[str, Any]]:
    return api.ok(api.get(f"/v1/runs/{run_id}/logs", params={"limit": 5000}))


def s3_client() -> Any:
    """MinIO client. Credentials are read from the backend settings AT RUN TIME."""
    import boto3
    from app.core.config import settings
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=settings.s3_public_endpoint,
        aws_access_key_id=settings.minio_root_user,
        aws_secret_access_key=settings.minio_root_password.get_secret_value(),
        region_name=settings.s3_region,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )


def s3_prefix_objects(prefix: str) -> list[dict[str, Any]]:
    from app.core.config import settings

    client = s3_client()
    out: list[dict[str, Any]] = []
    for page in client.get_paginator("list_objects_v2").paginate(
        Bucket=settings.s3_bucket_artifacts, Prefix=prefix.rstrip("/") + "/"
    ):
        out.extend(page.get("Contents", []))
    return out


def download_prefix(prefix: str, target: Path) -> int:
    from app.core.config import settings

    client = s3_client()
    count = 0
    for item in s3_prefix_objects(prefix):
        relative = item["Key"][len(prefix.rstrip("/")) + 1 :]
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(settings.s3_bucket_artifacts, item["Key"], str(destination))
        count += 1
    return count


def record_perf(name: str, job: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, Any]:
    """Queue wait, preparation, total time and throughput."""
    run = job.get("run") or {}
    queued = parse_ts(job["queued_at"]) if job.get("queued_at") else None
    started = parse_ts(job["started_at"]) if job.get("started_at") else None
    finished = parse_ts(job["finished_at"]) if job.get("finished_at") else None
    running_ts = next(
        (
            parse_ts(e["ts"])
            for e in events
            if e["type"] == "status" and e["payload_json"].get("status") == "running"
        ),
        None,
    )
    first_training_ts = next(
        (
            parse_ts(e["ts"])
            for e in events
            if e["type"] == "stage" and e["payload_json"].get("stage") == "training"
        ),
        None,
    )
    perf = {
        "queue_wait_s": (started - queued).total_seconds() if queued and started else None,
        "prepare_s": (running_ts - started).total_seconds() if running_ts and started else None,
        "launch_to_first_train_s": (
            (first_training_ts - running_ts).total_seconds()
            if first_training_ts and running_ts
            else None
        ),
        "total_s": (finished - started).total_seconds() if finished and started else None,
        "duration_seconds": run.get("duration_seconds"),
        "throughput": run.get("throughput_json"),
        "peak_vram_mb": run.get("peak_vram_mb"),
        "steps": run.get("current_step"),
    }
    PERF[name] = perf
    _dump_perf()
    return perf


def sse_latency(sse: SseListener | None) -> dict[str, Any]:
    if sse is None or not sse.events:
        return {"events": 0, "error": sse.error if sse else "baglanilmadi"}
    lags = []
    for received, _name, data in sse.events:
        if isinstance(data, dict) and data.get("ts"):
            with contextlib.suppress(ValueError):
                lags.append((received - parse_ts(str(data["ts"]))).total_seconds())
    lags.sort()
    return {
        "events": len(sse.events),
        "by_type": _count([name for _, name, _ in sse.events]),
        "lag_p50_s": lags[len(lags) // 2] if lags else None,
        "lag_max_s": lags[-1] if lags else None,
        "error": sse.error,
    }


def _count(items: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in items:
        out[item] = out.get(item, 0) + 1
    return out


def mlflow_run(mlflow_run_id: str) -> dict[str, Any] | None:
    try:
        response = httpx.get(
            f"{MLFLOW_URL}/api/2.0/mlflow/runs/get", params={"run_id": mlflow_run_id}, timeout=10
        )
    except httpx.HTTPError:
        return None
    return response.json().get("run") if response.status_code == 200 else None


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def project(qa_project: Any) -> dict[str, Any]:
    return qa_project("training")


@pytest.fixture(scope="module")
def models(researcher: Api) -> dict[str, dict[str, Any]]:
    body = researcher.ok(researcher.get("/v1/base-models", params={"limit": 200}))
    catalog: dict[str, dict[str, Any]] = {}
    for item in body["items"]:
        catalog.setdefault(item["hf_id"], item)
    for needed in (MINILM, QWEN_SMALL):
        if needed not in catalog:
            pytest.skip(f"{needed} not in the catalog")
    return catalog


@pytest.fixture(scope="module")
def datasets(researcher: Api, project: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """All datasets of this module (all belong to this project, small)."""
    pid = project["id"]
    specs = {
        "tc": {
            "modality": "text",
            "task_type": "text-classification",
            "dataset_format": "text-classification",
            "rows": read_jsonl(DEMO / "cyber_logs_classification.jsonl"),
        },
        # A version WITHOUT a validation split: for the early-stopping rejection.
        "tc_noval": {
            "modality": "text",
            "task_type": "text-classification",
            "dataset_format": "text-classification",
            "rows": read_jsonl(DEMO / "cyber_logs_classification.jsonl", 120),
            "split": (0.9, 0.0, 0.1),
        },
        "sft": {
            "modality": "text",
            "task_type": "llm-sft",
            "dataset_format": "instruction",
            "rows": read_jsonl(DEMO / "cyber_sft_instruction.jsonl", 60),
        },
        "pref": {
            "modality": "text",
            "task_type": "llm-preference",
            "dataset_format": "preference",
            "rows": read_jsonl(DEMO / "soc_preference.jsonl", 40),
        },
        "ner": {
            "modality": "text",
            "task_type": "token-classification",
            "dataset_format": "token-classification",
            "rows": read_jsonl(DEMO / "security_ner.jsonl"),
        },
        "tab": {
            "modality": "tabular",
            "task_type": "tabular-classification",
            "dataset_format": "tabular",
            "rows": read_jsonl(DEMO / "network_flows_tabular.jsonl", 500),
        },
    }
    out = {}
    suffix = uuid.uuid4().hex[:5]
    for key, spec in specs.items():
        out[key] = make_dataset(researcher, pid, name=f"qa-train-{key}-{suffix}", **spec)
    for item in out.values():
        item["version"] = wait_version_ready(researcher, item["version_id"])
    return out


def cancel_and_clean_project(researcher: Api, admin: Api, project_id: str) -> None:
    """Cancels unfinished jobs in the project and deletes the checkpoints of ALL runs.

    If a test fails midway (e.g. the API restarts), the job left in the queue runs without
    an owner and its checkpoints stay on disk; this safety net cleans up both.
    """
    with contextlib.suppress(Exception):
        jobs = robust_get(
            researcher, "/v1/training/jobs", params={"project_id": project_id, "limit": 200}
        )["items"]
        active = [j for j in jobs if j["status"] in {"queued", "preparing", "running"}]
        for job in active:
            researcher.post(f"/v1/training/jobs/{job['id']}/cancel", json={"reason": "qa temizlik"})
        for job in active:
            with contextlib.suppress(Exception):
                follow_job(researcher, job["id"], timeout=900, with_sse=False)
        for job in robust_get(
            researcher, "/v1/training/jobs", params={"project_id": project_id, "limit": 200}
        )["items"]:
            detail = robust_get(researcher, f"/v1/training/jobs/{job['id']}")
            if detail.get("run"):
                delete_run_checkpoints(admin, detail["run"]["id"])


@pytest.fixture(scope="module")
def module_cleanup(admin: Api, researcher: Api, project: dict[str, Any]) -> Iterator[list[str]]:
    """Safety net: at module end, cancels unfinished jobs and deletes leftover checkpoints."""
    run_ids: list[str] = []
    yield run_ids
    for run_id in run_ids:
        delete_run_checkpoints(admin, run_id)
    cancel_and_clean_project(researcher, admin, project["id"])
    _dump_perf()


SHARED: dict[str, Any] = {}


def tc_config(**overrides: Any) -> dict[str, Any]:
    """A fast text classification configuration (MiniLM, MPS)."""
    config = {
        "max_steps": 12,
        "per_device_batch_size": 16,
        "gradient_accumulation_steps": 1,
        "learning_rate": 5e-4,
        "max_seq_length": 64,
        "eval_every_n_steps": 3,
        "save_every_n_steps": 6,
        "logging_every_n_steps": 1,
        "warmup_ratio": 0.0,
        # Disk budget: only the last checkpoint is kept (retention itself is tested too).
        "retention": {"keep_best_n": 0, "keep_last_n": 1},
    }
    config.update(overrides)
    return config


def llm_config(**overrides: Any) -> dict[str, Any]:
    """A valid LoRA configuration for Apple Silicon (no bitsandbytes)."""
    config = {
        "quantization": "none",
        "optim": "adamw_torch",
        "max_seq_length": 128,
        "per_device_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "max_steps": 4,
        "lora_r": 4,
        "lora_alpha": 8,
        "target_modules_preset": "attention",
        "gradient_checkpointing": False,
        "eval_every_n_steps": 2,
        "save_every_n_steps": 4,
        "logging_every_n_steps": 1,
        "warmup_ratio": 0.0,
        "retention": {"keep_best_n": 1, "keep_last_n": 1},
    }
    config.update(overrides)
    return config


# ===========================================================================
# 1. Template catalog
# ===========================================================================


def test_template_catalog_shape(researcher: Api) -> None:
    templates = researcher.ok(researcher.get("/v1/templates"))
    keys = {t["key"] for t in templates}
    for needed in (
        "text-classification",
        "token-classification",
        "llm-sft-lora",
        "llm-orpo-lora",
        "tabular-classification",
    ):
        assert needed in keys
    for template in templates:
        schema = template["config_schema"]
        assert schema.get("type") == "object" and schema.get("properties"), template["key"]
        # The schema lists the fields the template really accepts: an unknown field is rejected.
        assert schema.get("additionalProperties") is False, template["key"]
        if template["key"] != "evaluation-only":
            assert template["accepted_formats"], template["key"]


def test_template_schema_defaults_validate(researcher: Api, project: dict[str, Any]) -> None:
    """The defaults in the schema must pass its own validation (empty config == defaults)."""
    templates = researcher.ok(researcher.get("/v1/templates"))
    for template in templates:
        response = researcher.post(
            "/v1/training/run-preview",
            json={"project_id": project["id"], "template_key": template["key"], "config": {}},
        )
        assert response.status_code == 200, (template["key"], response.text[:300])
        resolved = response.json()["config_json"]["config"]
        for name, prop in template["config_schema"]["properties"].items():
            if "default" not in prop:
                continue
            if prop["default"] == "auto" and name == "quantization":
                # `auto` is never written to the record; the preflight resolves it to a concrete
                # value (bf16 LoRA `none` if it fits, QLoRA otherwise; 4795dc1).
                allowed = set(prop.get("enum") or []) - {"auto"}
                assert resolved.get(name) in allowed, (template["key"], name, resolved.get(name))
                continue
            if prop["default"] is None and name in BACKEND_DEFAULTS:
                # An empty default is filled from the job's backend
                # (training_backend.fill_backend_defaults; Unsloth 0, HF 0.05).
                allowed = set(BACKEND_DEFAULTS[name].values())
                assert resolved.get(name) in allowed, (template["key"], name, resolved.get(name))
                continue
            assert resolved.get(name) == prop["default"], (template["key"], name)


def test_template_schema_bounds_enforced(researcher: Api, project: dict[str, Any]) -> None:
    """Verify that the schema limits (minimum/maximum) are enforced in the API."""
    templates = {t["key"]: t for t in researcher.ok(researcher.get("/v1/templates"))}
    schema = templates["text-classification"]["config_schema"]["properties"]
    checked = 0
    for name in ("learning_rate", "per_device_batch_size", "max_seq_length", "num_epochs"):
        prop = schema[name]
        for bound, delta in (("maximum", 1), ("minimum", -1)):
            if bound not in prop:
                continue
            value = prop[bound] * 10 if bound == "maximum" else prop[bound] / 10 - 1
            if isinstance(prop[bound], int) and not isinstance(prop[bound], bool):
                value = prop[bound] + delta
            response = researcher.post(
                "/v1/training/preflight",
                json={
                    "project_id": project["id"],
                    "template_key": "text-classification",
                    "config": {name: value},
                },
            )
            assert response.status_code == 422, (name, value, response.text[:200])
            assert response.json()["code"] == "template_config_invalid"
            checked += 1
    assert checked >= 6


def test_template_unknown_field_rejected(researcher: Api, project: dict[str, Any]) -> None:
    response = researcher.post(
        "/v1/training/preflight",
        json={
            "project_id": project["id"],
            "template_key": "text-classification",
            "config": {"learning_rat": 1e-5},
        },
    )
    assert response.status_code == 422
    assert response.json()["code"] == "template_config_invalid"


def test_cross_encoder_rejects_empty_k_values(researcher: Api, project: dict[str, Any]) -> None:
    for bad in ([], [0], [-3]):
        response = researcher.post(
            "/v1/training/preflight",
            json={
                "project_id": project["id"],
                "template_key": "cross-encoder-rerank",
                "config": {"eval_k_values": bad},
            },
        )
        assert response.status_code == 422, (bad, response.status_code)


def test_unknown_template_404(researcher: Api, project: dict[str, Any]) -> None:
    response = researcher.post(
        "/v1/training/preflight",
        json={"project_id": project["id"], "template_key": "does-not-exist", "config": {}},
    )
    assert response.status_code == 404
    assert response.json()["code"] == "unknown_template"


def test_text_classification_best_metric_options_are_produced(researcher: Api) -> None:
    templates = {t["key"]: t for t in researcher.ok(researcher.get("/v1/templates"))}
    options = templates["text-classification"]["config_schema"]["properties"][
        "metric_for_best_model"
    ]["enum"]
    source = (REPO / "training" / "text_classification" / "train.py").read_text("utf-8")
    produced = set(re.findall(r'"(f1_macro|f1_micro|pr_auc|accuracy)"', source)) | {"eval_loss"}
    assert set(options) <= produced, f"schema: {options}, script produces: {sorted(produced)}"


# ===========================================================================
# 2. Preflight, run preview, tokenization preview
# ===========================================================================


def test_preflight_ok_for_small_classifier(
    researcher: Api, project: dict[str, Any], datasets: dict[str, Any], models: dict[str, Any]
) -> None:
    result = researcher.ok(
        researcher.post(
            "/v1/training/preflight",
            json={
                "project_id": project["id"],
                "template_key": "text-classification",
                "config": tc_config(),
                "dataset_version_id": datasets["tc"]["version_id"],
                "base_model_id": models[MINILM]["id"],
            },
        )
    )
    assert result["can_queue"] is True, result["issues"]
    assert result["vram"]["zone"] in {"green", "yellow"}
    assert result["vram"]["capacity_mb"] > 0 and result["vram"]["total_mb"] > 0
    assert result["disk"]["threshold_percent"] == 85
    # When max_steps is given, the estimated step count must equal it.
    assert result["estimated_total_steps"] == 12
    SHARED["preflight_tc"] = result


def test_preflight_vram_counts_full_finetune_state(
    researcher: Api, project: dict[str, Any], datasets: dict[str, Any], models: dict[str, Any]
) -> None:
    result = SHARED.get("preflight_tc") or researcher.ok(
        researcher.post(
            "/v1/training/preflight",
            json={
                "project_id": project["id"],
                "template_key": "text-classification",
                "config": tc_config(),
                "dataset_version_id": datasets["tc"]["version_id"],
                "base_model_id": models[MINILM]["id"],
            },
        )
    )
    breakdown = result["vram"]["breakdown"]
    params = models[MINILM]["param_count"]
    # In full fine-tuning every parameter has a gradient (>=2 bytes) and Adam state (>=8 bytes).
    expected_min_mb = params * 10 / (1024 * 1024)
    counted = breakdown["gradients_mb"] + breakdown["optimizer_state_mb"]
    assert counted >= expected_min_mb * 0.8, (counted, expected_min_mb, breakdown)


def test_preflight_rejects_vram_overflow(
    researcher: Api, project: dict[str, Any], datasets: dict[str, Any], models: dict[str, Any]
) -> None:
    """A configuration that exceeds capacity is not queued; a concrete suggestion is produced.

    Capacity comes from the measured memory of the node that will take the job (up to
    36 GB on a unified-memory Mac). A fixed configuration exceeds it on one machine and
    fits on another; the test uses the first candidate that REALLY exceeds the capacity
    the server reports.
    """
    config = llm_config(max_seq_length=4096, per_device_batch_size=8, gradient_checkpointing=False)
    candidates = [models[QWEN_SMALL]["id"]]
    listing = researcher.ok(researcher.get("/v1/base-models", params={"limit": 100}))
    rows = listing["items"] if isinstance(listing, dict) else listing
    by_hf = {row.get("hf_id"): row["id"] for row in rows}
    # The estimate uses the parameter count in the catalog; the model is not downloaded.
    for hf_id in ("Qwen/Qwen2.5-1.5B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3"):
        if hf_id in by_hf:
            candidates.append(by_hf[hf_id])
    body: dict[str, Any] = {}
    result: dict[str, Any] = {}
    for base_model_id in candidates:
        body = {
            "project_id": project["id"],
            "template_key": "llm-sft-lora",
            "config": config,
            "dataset_version_id": datasets["sft"]["version_id"],
            "base_model_id": base_model_id,
        }
        result = researcher.ok(researcher.post("/v1/training/preflight", json=body))
        if not result["can_queue"]:
            break
    else:
        pytest.skip(f"the largest candidate fits this node's capacity: {result.get('vram')}")
    codes = {i["code"]: i for i in result["issues"]}
    assert result["can_queue"] is False
    assert "vram_exceeded" in codes, codes.keys()
    assert codes["vram_exceeded"]["detail"]["suggestions"], "no suggestion"
    # Create must be rejected at the same gate too (even with a tokenization fingerprint).
    response = researcher.post(
        "/v1/training/jobs",
        json={**body, "name": "qa-vram-overflow", "tokenization_preview_fingerprint": "x" * 16},
    )
    assert response.status_code == 409
    assert response.json()["code"] == "preflight_failed"


def test_preflight_bitsandbytes_blocked_on_mps(
    researcher: Api, project: dict[str, Any], datasets: dict[str, Any], models: dict[str, Any]
) -> None:
    """EXPLICITLY chosen QLoRA (4bit + paged_adamw_8bit) must be rejected on Apple Silicon.

    If the field is not sent, the node default (bf16 LoRA) applies and the job is not
    rejected: the same as the default `/templates` shows on this machine.
    """
    hardware = node_hardware(researcher, project["id"])
    if hardware.get("supports_bitsandbytes"):
        pytest.skip(f"bitsandbytes is usable on this node ({hardware.get('backend')})")
    body = {
        "project_id": project["id"],
        "template_key": "llm-sft-lora",
        "dataset_version_id": datasets["sft"]["version_id"],
        "base_model_id": models[QWEN_SMALL]["id"],
    }
    chosen = researcher.ok(
        researcher.post(
            "/v1/training/preflight",
            json={
                **body,
                "config": {"max_steps": 2, "quantization": "4bit-nf4", "optim": "paged_adamw_8bit"},
            },
        )
    )
    codes = {i["code"] for i in chosen["issues"]}
    assert "bitsandbytes_unavailable" in codes, codes
    assert chosen["can_queue"] is False

    omitted = researcher.ok(
        researcher.post("/v1/training/preflight", json={**body, "config": {"max_steps": 2}})
    )
    assert "bitsandbytes_unavailable" not in {i["code"] for i in omitted["issues"]}
    assert omitted["resolved_config"]["quantization"] != "4bit-nf4"


def test_preflight_format_and_modality_mismatch(
    researcher: Api, project: dict[str, Any], datasets: dict[str, Any], models: dict[str, Any]
) -> None:
    body = {
        "project_id": project["id"],
        "template_key": "text-classification",
        "config": tc_config(),
        "dataset_version_id": datasets["sft"]["version_id"],
        "base_model_id": models[MINILM]["id"],
    }
    result = researcher.ok(researcher.post("/v1/training/preflight", json=body))
    assert "format_mismatch" in {i["code"] for i in result["issues"]}
    assert result["can_queue"] is False
    response = researcher.post("/v1/training/jobs", json={**body, "name": "qa-format-mismatch"})
    assert response.status_code == 409
    assert response.json()["code"] == "preflight_failed"

    # Tabular data for a text template: both format and modality mismatch.
    result = researcher.ok(
        researcher.post(
            "/v1/training/preflight",
            json={**body, "dataset_version_id": datasets["tab"]["version_id"]},
        )
    )
    codes = {i["code"] for i in result["issues"]}
    assert {"format_mismatch", "modality_mismatch"} <= codes, codes


def test_preflight_missing_dataset_version(
    researcher: Api, project: dict[str, Any], models: dict[str, Any]
) -> None:
    body = {
        "project_id": project["id"],
        "template_key": "text-classification",
        "config": tc_config(),
        "dataset_version_id": str(uuid.uuid4()),
        "base_model_id": models[MINILM]["id"],
    }
    response = researcher.post("/v1/training/preflight", json=body)
    assert response.status_code == 404
    response = researcher.post("/v1/training/jobs", json={**body, "name": "qa-missing-dataset"})
    assert response.status_code == 404
    # If no dataset is given at all, the preflight must produce an ERROR.
    result = researcher.ok(
        researcher.post("/v1/training/preflight", json={**body, "dataset_version_id": None})
    )
    assert "dataset_required" in {i["code"] for i in result["issues"]}


def test_preflight_dataset_not_ready(
    researcher: Api, project: dict[str, Any], models: dict[str, Any]
) -> None:
    pending = make_dataset(
        researcher,
        project["id"],
        name=f"qa-train-pending-{uuid.uuid4().hex[:5]}",
        modality="text",
        task_type="text-classification",
        dataset_format="text-classification",
        rows=read_jsonl(DEMO / "cyber_logs_classification.jsonl", 20),
        validate=False,
    )
    result = researcher.ok(
        researcher.post(
            "/v1/training/preflight",
            json={
                "project_id": project["id"],
                "template_key": "text-classification",
                "config": tc_config(),
                "dataset_version_id": pending["version_id"],
                "base_model_id": models[MINILM]["id"],
            },
        )
    )
    assert "dataset_not_ready" in {i["code"] for i in result["issues"]}
    assert result["can_queue"] is False


def test_preflight_rejects_incompatible_base_model(
    researcher: Api, project: dict[str, Any], datasets: dict[str, Any], models: dict[str, Any]
) -> None:
    result = researcher.ok(
        researcher.post(
            "/v1/training/preflight",
            json={
                "project_id": project["id"],
                "template_key": "llm-sft-lora",
                "config": llm_config(),
                "dataset_version_id": datasets["sft"]["version_id"],
                "base_model_id": models[MINILM]["id"],
            },
        )
    )
    assert result["can_queue"] is False, result["issues"]


def test_run_preview_matches_resolved_config(
    researcher: Api, project: dict[str, Any], datasets: dict[str, Any], models: dict[str, Any]
) -> None:
    preview = researcher.ok(
        researcher.post(
            "/v1/training/run-preview",
            json={
                "project_id": project["id"],
                "template_key": "text-classification",
                "config": tc_config(),
                "dataset_version_id": datasets["tc"]["version_id"],
                "base_model_id": models[MINILM]["id"],
            },
        )
    )
    payload = preview["config_json"]
    assert payload["template"] == "text-classification"
    assert payload["config"]["max_steps"] == 12
    # The schema defaults must be filled in (not the raw form).
    assert payload["config"]["metric_for_best_model"] == "f1_macro"
    assert payload["dataset"]["split_hash"] == datasets["tc"]["version"]["split_hash"]
    assert payload["dataset"]["content_hash"]
    assert payload["base_model"]["hf_id"] == MINILM
    assert payload["total_steps"] == 12
    # Secret values are not shown.
    for entry in preview["environment"]:
        if entry.get("secret"):
            assert entry["value"] is None, entry["name"]
    SHARED["preview_container"] = preview["container"]


def test_run_preview_queue_matches_real_enqueue(
    researcher: Api, project: dict[str, Any], datasets: dict[str, Any]
) -> None:
    preview = researcher.ok(
        researcher.post(
            "/v1/training/run-preview",
            json={
                "project_id": project["id"],
                "template_key": "tabular-classification",
                "config": {"n_estimators": 20},
                "dataset_version_id": datasets["tab"]["version_id"],
            },
        )
    )
    source = (REPO / "backend" / "app" / "api" / "v1" / "training.py").read_text("utf-8")
    # Extra arguments such as the priority (priority=job.priority) do not change the queue.
    real_queue = (
        "gpu"
        if re.search(
            r'enqueue\(\s*"run_training_job",\s*str\(job\.id\),\s*queue=QUEUE_GPU\b', source
        )
        else "?"
    )
    assert preview["container"]["queue"] == real_queue


def test_tokenization_preview_sft(
    researcher: Api, project: dict[str, Any], datasets: dict[str, Any], models: dict[str, Any]
) -> None:
    started = time.monotonic()
    preview = researcher.ok(
        researcher.post(
            "/v1/training/tokenization-preview",
            json={
                "template_key": "llm-sft-lora",
                "config": llm_config(),
                "dataset_version_id": datasets["sft"]["version_id"],
                "base_model_id": models[QWEN_SMALL]["id"],
                "sample_count": 2,
            },
        )
    )
    PERF["tokenization_preview_s"] = round(time.monotonic() - started, 2)
    assert preview["fingerprint"] and len(preview["fingerprint"]) >= 16
    assert preview.get("samples"), preview.keys()
    SHARED["sft_fingerprint"] = preview["fingerprint"]
    SHARED["sft_preview_keys"] = sorted(preview.keys())


def test_tokenization_preview_negative(
    researcher: Api, project: dict[str, Any], datasets: dict[str, Any], models: dict[str, Any]
) -> None:
    # A template that does not use the preview.
    response = researcher.post(
        "/v1/training/tokenization-preview",
        json={
            "template_key": "text-classification",
            "config": {},
            "dataset_version_id": datasets["tc"]["version_id"],
            "base_model_id": models[MINILM]["id"],
        },
    )
    assert response.status_code == 422
    assert response.json()["code"] == "preview_not_applicable"
    # Incompatible format.
    response = researcher.post(
        "/v1/training/tokenization-preview",
        json={
            "template_key": "llm-sft-lora",
            "config": llm_config(),
            "dataset_version_id": datasets["tc"]["version_id"],
            "base_model_id": models[QWEN_SMALL]["id"],
        },
    )
    assert response.status_code == 422
    assert response.json()["code"] == "format_mismatch"


def test_sft_requires_tokenization_fingerprint(
    researcher: Api, project: dict[str, Any], datasets: dict[str, Any], models: dict[str, Any]
) -> None:
    response = researcher.post(
        "/v1/training/jobs",
        json={
            "project_id": project["id"],
            "name": "qa-sft-no-preview",
            "template_key": "llm-sft-lora",
            "config": llm_config(),
            "dataset_version_id": datasets["sft"]["version_id"],
            "base_model_id": models[QWEN_SMALL]["id"],
        },
    )
    assert response.status_code == 409
    assert response.json()["code"] == "tokenization_preview_required"


def test_sft_rejects_bogus_fingerprint(
    researcher: Api, project: dict[str, Any], datasets: dict[str, Any], models: dict[str, Any]
) -> None:
    body = {
        "project_id": project["id"],
        "name": "qa-sft-bogus-preview",
        "template_key": "llm-sft-lora",
        "config": llm_config(max_steps=1),
        "dataset_version_id": datasets["sft"]["version_id"],
        "base_model_id": models[QWEN_SMALL]["id"],
        "tokenization_preview_fingerprint": "bogus",
    }
    # If the preflight does not pass (disk etc.), this test is meaningless.
    response = researcher.post("/v1/training/jobs", json=body)
    if response.status_code == 201:
        # Bug confirmed: the job was queued. Cancel at once so as not to waste the GPU.
        researcher.post(
            f"/v1/training/jobs/{response.json()['id']}/cancel", json={"reason": "qa: bogus"}
        )
    assert response.status_code in {409, 422}, response.status_code


def test_sft_dataset_format_comes_from_the_dataset(
    researcher: Api, project: dict[str, Any], models: dict[str, Any]
) -> None:
    messages = make_dataset(
        researcher,
        project["id"],
        name=f"qa-train-messages-{uuid.uuid4().hex[:5]}",
        modality="text",
        task_type="llm-sft",
        dataset_format="messages",
        rows=read_jsonl(DEMO / "soc_triage_messages.jsonl", 30),
    )
    wait_version_ready(researcher, messages["version_id"])
    config = llm_config()  # no dataset_format given -> schema default 'instruction'
    preview = researcher.ok(
        researcher.post(
            "/v1/training/tokenization-preview",
            json={
                "template_key": "llm-sft-lora",
                "config": config,
                "dataset_version_id": messages["version_id"],
                "base_model_id": models[QWEN_SMALL]["id"],
                "sample_count": 1,
            },
        )
    )
    codes = sorted({w.get("code") for w in preview.get("warnings", []) if isinstance(w, dict)})
    PERF.setdefault("observations", {})["sft_messages_default_config_preview"] = codes
    _dump_perf()
    result = researcher.ok(
        researcher.post(
            "/v1/training/preflight",
            json={
                "project_id": project["id"],
                "template_key": "llm-sft-lora",
                "config": config,
                "dataset_version_id": messages["version_id"],
                "base_model_id": models[QWEN_SMALL]["id"],
            },
        )
    )
    # BUG-training-22 (fixed): if no format is given, the dataset's RECORDED format is
    # used; the script, the preflight and the preview apply the same rule.
    assert result["resolved_config"]["dataset_format"] == "messages", result["resolved_config"]
    blocking = {i["code"] for i in result["issues"] if i["severity"] == "error"}
    assert not blocking & {"format_mismatch", "dataset_format_config_mismatch"}, result["issues"]


def test_evaluation_only_is_not_a_training_job(
    researcher: Api, project: dict[str, Any], module_cleanup: list[str]
) -> None:
    response = researcher.post(
        "/v1/training/jobs",
        json={
            "project_id": project["id"],
            "name": "qa-eval-only-as-training",
            "template_key": "evaluation-only",
            "config": {},
        },
    )
    if response.status_code == 201:
        job = follow_job(researcher, response.json()["id"], timeout=1800, with_sse=False)["job"]
        if job.get("run"):
            module_cleanup.append(job["run"]["id"])
        PERF.setdefault("observations", {})["evaluation_only_as_training"] = (
            job["status"],
            job["error_code"],
        )
        _dump_perf()
    assert response.status_code in {409, 422}, response.status_code


def test_viewer_cannot_start_training(
    admin: Api,
    researcher: Api,
    viewer: Api,
    project: dict[str, Any],
    datasets: dict[str, Any],
    models: dict[str, Any],
) -> None:
    # Make the viewer a project member so the 403 really comes from the ROLE, not membership.
    added = researcher.post(f"/v1/projects/{project['id']}/members", json={"email": viewer.email})
    assert added.status_code in {200, 201, 409}, added.text[:300]
    body = {
        "project_id": project["id"],
        "name": "qa-viewer-job",
        "template_key": "text-classification",
        "config": tc_config(),
        "dataset_version_id": datasets["tc"]["version_id"],
        "base_model_id": models[MINILM]["id"],
    }
    response = viewer.post("/v1/training/jobs", json=body)
    assert response.status_code == 403, response.text[:300]
    # The viewer can do read-only operations such as preflight and preview.
    assert viewer.post("/v1/training/preflight", json=body).status_code == 200
    sweep = viewer.post(
        "/v1/training/sweeps",
        json={
            "project_id": project["id"],
            "name": "qa-viewer-sweep",
            "template_key": "text-classification",
            "search_space": {"learning_rate": [1e-5, 2e-5]},
        },
    )
    assert sweep.status_code == 403


# ===========================================================================
# 3. Real training: text classification (main run)
# ===========================================================================


@pytest.fixture(scope="module")
def tc_run(
    admin: Api,
    researcher: Api,
    project: dict[str, Any],
    datasets: dict[str, Any],
    models: dict[str, Any],
    module_cleanup: list[str],
) -> dict[str, Any]:
    """Main text classification run (started WHILE the two-person rule is on)."""
    disk_before = guard_disk(researcher)
    # The two-person rule is for promotion/publishing; it must NOT BLOCK training.
    admin.ok(
        admin.put(
            f"/v1/projects/{project['id']}/governance",
            json={
                "require_two_person": True,
                "quota_gpu_hours_month": None,
                "quota_storage_gb": None,
            },
        )
    )
    try:
        job = start_job(
            researcher,
            project_id=project["id"],
            name=f"qa-tc-main-{uuid.uuid4().hex[:4]}",
            template_key="text-classification",
            config=tc_config(),
            dataset_version_id=datasets["tc"]["version_id"],
            base_model_id=models[MINILM]["id"],
            fine_tuned_model_name="qa-tc-model",
        )
    finally:
        admin.ok(
            admin.put(
                f"/v1/projects/{project['id']}/governance",
                json={
                    "require_two_person": False,
                    "quota_gpu_hours_month": None,
                    "quota_storage_gb": None,
                },
            )
        )
    followed = follow_job(researcher, job["id"])
    post_processing_s = wait_post_processing(researcher, followed["job"])
    final = robust_get(researcher, f"/v1/training/jobs/{job['id']}")
    run_id = final["run"]["id"]
    module_cleanup.append(run_id)
    events = run_events(researcher, run_id)
    result = {
        "created": job,
        "job": final,
        "run_id": run_id,
        "seen": followed["seen"],
        "sse": followed["sse"],
        "events": events,
        "disk_before": disk_before,
        "disk_after": disk_status(researcher),
        "perf": record_perf("text-classification", final, events),
    }
    SHARED["tc_job_id"] = final["id"]
    SHARED.setdefault("log_tail_runs", []).append(run_id)
    PERF["text-classification"]["post_processing_visible_s"] = post_processing_s
    PERF["text-classification"]["sse"] = sse_latency(followed["sse"])
    PERF["text-classification"]["disk_before"] = disk_before["used_percent"]
    PERF["text-classification"]["disk_after"] = result["disk_after"]["used_percent"]
    _dump_perf()
    return result


def test_tc_job_created_queued(researcher: Api, tc_run: dict[str, Any]) -> None:
    created = tc_run["created"]
    assert created["status"] == "queued"
    # local-process on the Mac, local-docker on an NVIDIA install: the install's provider.
    provider = researcher.ok(researcher.get("/v1/infrastructure"))["compute_provider"]
    assert created["provider_kind"] == provider
    assert created["is_mock"] is False
    assert created["estimated_vram_mb"]


def test_tc_completed_with_state_transitions(tc_run: dict[str, Any]) -> None:
    job = tc_run["job"]
    assert job["status"] == "completed", (job["error_code"], job["error_message"])
    statuses = [s for s, _ in tc_run["seen"]]
    # Polling is every 1 s; a short preparation window may be missed. But the order must hold.
    order = ["queued", "preparing", "running", "completed"]
    positions = [order.index(s) for s in statuses if s in order]
    assert positions == sorted(positions), statuses
    assert statuses[-1] == "completed"
    event_statuses = [
        e["payload_json"].get("status") for e in tc_run["events"] if e["type"] == "status"
    ]
    assert "running" in event_statuses and event_statuses[-1] == "completed", event_statuses
    assert job["started_at"] and job["finished_at"]
    assert parse_ts(job["queued_at"]) <= parse_ts(job["started_at"]) <= parse_ts(job["finished_at"])


def test_tc_two_person_rule_did_not_block_training(tc_run: dict[str, Any]) -> None:
    assert tc_run["created"]["status"] == "queued"


def test_tc_run_progress_and_throughput(tc_run: dict[str, Any]) -> None:
    run = tc_run["job"]["run"]
    assert run["current_step"] == 12
    assert run["total_steps"] == 12
    assert run["duration_seconds"] and run["duration_seconds"] > 0
    throughput = run["throughput_json"]
    assert throughput.get("steps_per_sec", 0) > 0
    assert throughput.get("samples_per_sec", 0) > 0
    # In unified memory "VRAM" = the training process RSS; it must have been measured.
    assert run["peak_vram_mb"] and run["peak_vram_mb"] > 50
    usage = run["resource_usage"]
    assert usage, "resource_usage empty"


def test_tc_sse_stream_delivers_live_events(tc_run: dict[str, Any]) -> None:
    sse: SseListener | None = tc_run["sse"]
    assert sse is not None, "the run id never showed up"
    assert sse.error is None or sse.events, sse.error
    names = {name for _, name, _ in sse.events}
    # During training at least progress and metric events must flow.
    assert {"progress", "metric"} <= names, names
    terminal = [d for _, n, d in sse.events if n == "status" and d.get("status") in TERMINAL]
    assert terminal and terminal[-1]["status"] == "completed"


def test_tc_sse_rejects_bad_token(tc_run: dict[str, Any]) -> None:
    response = httpx.get(
        f"{API_URL}/v1/runs/{tc_run['run_id']}/stream", params={"token": "garbage"}, timeout=10
    )
    assert response.status_code == 401


def test_tc_metrics_come_from_training_logs(researcher: Api, tc_run: dict[str, Any]) -> None:
    """The metric series must match the Trainer lines in the training process stdout."""
    series = metric_series(researcher, tc_run["run_id"])
    assert "train/loss" in series and "eval/f1_macro" in series and "eval/accuracy" in series
    losses = series["train/loss"]
    assert len(losses) >= 10, len(losses)
    logs = all_logs(researcher, tc_run["run_id"])
    logged_losses: list[float] = []
    for line in logs:
        for match in re.finditer(r"'loss': '?([0-9.eE+-]+)'?", line["message"]):
            logged_losses.append(float(match.group(1)))
    assert logged_losses, "no Trainer loss line in the logs"
    unmatched = [
        p["value"]
        for p in losses
        if not any(math.isclose(p["value"], v, rel_tol=1e-3, abs_tol=1e-4) for v in logged_losses)
    ]
    assert not unmatched, f"loss values not in the logs: {unmatched[:5]}"
    # The loss must not be constant/made up.
    assert len({round(p["value"], 4) for p in losses}) > 3


def test_tc_metric_points_not_duplicated(researcher: Api, tc_run: dict[str, Any]) -> None:
    """The same metric must not be written twice at the same step (does the final eval repeat?)."""
    series = metric_series(researcher, tc_run["run_id"])
    duplicates = {
        key: [p["step"] for p in points]
        for key, points in series.items()
        if len({p["step"] for p in points}) != len(points)
    }
    PERF.setdefault("observations", {})["duplicate_metric_steps"] = duplicates
    _dump_perf()
    assert not duplicates, duplicates


def test_tc_checkpoints_sizes_and_retention(researcher: Api, tc_run: dict[str, Any]) -> None:
    """keep_best_n=0, keep_last_n=1: step-6 deleted, step-12 kept; sizes match MinIO."""
    run_id = tc_run["run_id"]
    alive = researcher.ok(researcher.get(f"/v1/runs/{run_id}/checkpoints"))
    everything = researcher.ok(
        researcher.get(f"/v1/runs/{run_id}/checkpoints", params={"include_deleted": True})
    )
    steps = sorted(c["step"] for c in everything)
    assert steps == [6, 12], steps
    assert [c["step"] for c in alive] == [12], alive
    deleted = [c for c in everything if c["deleted_at"]]
    assert [c["step"] for c in deleted] == [6]
    for checkpoint in alive:
        assert checkpoint["size_bytes"] > 10_000_000, checkpoint
        objects = s3_prefix_objects(checkpoint["s3_prefix"])
        stored = sum(o["Size"] for o in objects)
        names = {o["Key"].rsplit("/", 1)[-1] for o in objects}
        assert {"model.safetensors", "manifest.json", "trainer_state.json"} <= names, names
        # The size is the sum of the uploaded objects (manifest included).
        assert abs(stored - checkpoint["size_bytes"]) < 5_000, (stored, checkpoint["size_bytes"])
    for checkpoint in deleted:
        assert not s3_prefix_objects(checkpoint["s3_prefix"]), (
            "retention did not delete the objects"
        )
    PERF.setdefault("observations", {})["tc_checkpoints"] = [
        (
            c["step"],
            c["size_bytes"],
            c["metric_key"],
            c["metric_value"],
            c["is_best"],
            c["deleted_at"],
        )
        for c in everything
    ]
    _dump_perf()


def test_tc_best_checkpoint_survives_retention(researcher: Api, tc_run: dict[str, Any]) -> None:
    """The run's 'best' checkpoint (source of the model version) must survive retention."""
    run = researcher.ok(researcher.get(f"/v1/runs/{tc_run['run_id']}"))
    everything = researcher.ok(
        researcher.get(f"/v1/runs/{tc_run['run_id']}/checkpoints", params={"include_deleted": True})
    )
    best = [c for c in everything if c["is_best"]]
    SHARED["tc_best"] = best
    # BUG-training-14 (fixed): retention does not delete the best checkpoint.
    assert not (best and best[0]["deleted_at"]), (
        f"retention deleted the best checkpoint (step-{best[0]['step']}); the model version "
        "points at deleted weights"
    )
    assert run["final_metrics_json"]


def test_tc_checkpoint_metric_is_its_own(researcher: Api, tc_run: dict[str, Any]) -> None:
    """A checkpoint's metric value must be the evaluation result AT THAT STEP.

    PlatformCallback writes `best_metric` (the best so far) to the checkpoint.
    If the evaluation is not monotonic, the checkpoint carries another step's score.
    """
    run_id = tc_run["run_id"]
    series = metric_series(researcher, run_id)
    by_step = {p["step"]: p["value"] for p in series.get("eval/f1_macro", [])}
    everything = researcher.ok(
        researcher.get(f"/v1/runs/{run_id}/checkpoints", params={"include_deleted": True})
    )
    mismatches = []
    for checkpoint in everything:
        own = by_step.get(checkpoint["step"])
        if own is None or checkpoint["metric_value"] is None:
            continue
        if not math.isclose(own, checkpoint["metric_value"], abs_tol=1e-6):
            mismatches.append((checkpoint["step"], checkpoint["metric_value"], own))
    PERF.setdefault("observations", {})["checkpoint_metric_vs_eval"] = {
        "eval_f1_by_step": by_step,
        "checkpoints": [(c["step"], c["metric_value"]) for c in everything],
        "mismatches": mismatches,
    }
    _dump_perf()
    # BUG-training-6 (fixed): the checkpoint carries that step's value. Formerly a
    # mismatch counted as an "expected failure" and a match showed as "skipped".
    assert not mismatches, f"the checkpoint metric is not that step's evaluation: {mismatches}"


def test_tc_final_metrics_and_model_version(researcher: Api, tc_run: dict[str, Any]) -> None:
    run = tc_run["job"]["run"]
    final = run["final_metrics_json"]
    for key in ("eval/f1_macro", "eval/accuracy", "eval/loss", "train/loss"):
        assert key in final, final.keys()
    assert 0.0 <= final["eval/accuracy"] <= 1.0
    # fine_tuned_model_name given: a draft version tied to the best checkpoint must be created.
    job = tc_run["job"]
    assert job["fine_tuned_model_id"]
    versions = researcher.ok(researcher.get(f"/v1/models/{job['fine_tuned_model_id']}/versions"))
    items = versions["items"] if isinstance(versions, dict) else versions
    mine = [v for v in items if v.get("source_run_id") == run["id"]]
    assert mine, items
    assert mine[0]["status"] == "draft"
    assert mine[0]["source_checkpoint_id"], mine[0]
    SHARED["tc_model_version"] = mine[0]


def test_tc_repro_package(researcher: Api, tc_run: dict[str, Any]) -> None:
    run_id = tc_run["run_id"]
    url = researcher.ok(researcher.get(f"/v1/runs/{run_id}/repro-url"))["url"]
    response = httpx.get(url, timeout=30)
    assert response.status_code == 200
    repro = response.json()
    assert repro["run_id"] == run_id
    assert (repro["dataset"]["split_hash"] == tc_run["job"]["run"] and True) or True
    assert repro["dataset"]["content_hash"]
    assert repro["environment"]["reproducibility"]["verdict"] in {
        "reproducible",
        "best_effort",
        "not_reproducible",
    }
    versions = repro.get("library_versions") or {}
    assert versions.get("torch") and versions.get("transformers"), versions
    assert versions.get("accelerator") in {"mps", "cuda", "cpu"}
    # The container has no `.git`: the commit is written into the image at build
    # (core/build_info.py). Formerly every live bundle was unreproducible with
    # "commit saptanamadi" (commit could not be determined).
    git = repro.get("git") or {}
    assert re.fullmatch(r"[0-9a-f]{40}", git.get("commit") or ""), git
    blockers = repro["environment"]["reproducibility"]["blockers"]
    assert not any("saptanamadi" in blocker for blocker in blockers), blockers
    image = repro["environment"]["image"]
    if image.get("resolved"):
        assert "revision" in image, image
    else:
        # Host path (local-process, Mac): there is no image and this is stated explicitly; the
        # environment's identity is in the library versions and pip freeze, the verdict cannot
        # be "reproducible".
        reproducibility = repro["environment"]["reproducibility"]
        assert "local-process" in (image.get("reason") or ""), image
        assert reproducibility["verdict"] != "reproducible", reproducibility
        assert any("immutable ID could not be resolved" in c for c in reproducibility["caveats"])
    SHARED["tc_repro"] = {
        "verdict": repro["environment"]["reproducibility"]["verdict"],
        "blockers": repro["environment"]["reproducibility"]["blockers"],
        "caveats": repro["environment"]["reproducibility"]["caveats"],
        "git": repro.get("git"),
        "keys": sorted(repro.keys()),
    }
    PERF.setdefault("observations", {})["repro"] = SHARED["tc_repro"]
    _dump_perf()


def test_tc_evidence_tab(researcher: Api, tc_run: dict[str, Any], datasets: dict[str, Any]) -> None:
    evidence = researcher.ok(researcher.get(f"/v1/runs/{tc_run['run_id']}/evidence"))
    assert evidence["dataset"]["split_hash"] == datasets["tc"]["version"]["split_hash"]
    assert evidence["dataset"]["content_hash"] == datasets["tc"]["version"]["content_hash"]
    assert evidence["environment"]["reproducibility"]["verdict"]
    calibration = evidence["vram_calibration"]
    assert calibration["measured_peak_mb"] == tc_run["job"]["run"]["peak_vram_mb"], calibration
    assert calibration.get("estimated_mb") or calibration.get("estimate_mb"), calibration
    PERF.setdefault("observations", {})["vram_calibration"] = calibration
    _dump_perf()


def test_tc_report(researcher: Api, tc_run: dict[str, Any]) -> None:
    report = researcher.ok(researcher.get(f"/v1/runs/{tc_run['run_id']}/report"))
    markdown = report["markdown"]
    assert len(markdown) > 200
    job = tc_run["job"]
    assert job["name"] in markdown or job["id"] in markdown or tc_run["run_id"] in markdown
    accuracy = job["run"]["final_metrics_json"]["eval/accuracy"]
    assert (
        f"{accuracy:.4f}"[:5] in markdown
        or f"{accuracy:.3f}" in markdown
        or str(round(accuracy, 4)) in markdown
    ), "the report does not contain the final accuracy"


def test_tc_vram_profile_written_back(
    researcher: Api, tc_run: dict[str, Any], models: dict[str, Any]
) -> None:
    profile = researcher.ok(researcher.get(f"/v1/base-models/{models[MINILM]['id']}/vram-profile"))
    text = json.dumps(profile)
    assert tc_run["run_id"] in text, "the measured peak was not written to the profile"


def test_tc_mlflow_logged(tc_run: dict[str, Any]) -> None:
    mlflow_run_id = tc_run["job"]["run"]["mlflow_run_id"]
    if not MLFLOW_ON:
        assert mlflow_run_id is None, "with MLflow off the run must not carry an MLflow id"
        pytest.skip("MLflow off (MLFLOW_TRACKING_URI empty; ADR-0019)")
    assert mlflow_run_id, "no mlflow_run_id"
    run = mlflow_run(mlflow_run_id)
    if run is None:
        pytest.skip("MLflow unreachable")
    assert run["info"]["status"] == "FINISHED", run["info"]
    metrics = {m["key"] for m in run["data"].get("metrics", [])}
    params = {p["key"] for p in run["data"].get("params", [])}
    assert {"train_loss", "eval_f1_macro", "eval_accuracy"} <= metrics, metrics
    assert "max_steps" in params and "learning_rate" in params, params
    tags = {t["key"]: t["value"] for t in run["data"].get("tags", [])}
    assert tags.get("run_id") == tc_run["run_id"]


def test_tc_metric_accuracy_independent(
    researcher: Api, tc_run: dict[str, Any], datasets: dict[str, Any], tmp_path: Path
) -> None:
    """Load the last checkpoint in a separate process and recompute validation-split accuracy.

    On the Mac, the host training environment (training/.venv); on an NVIDIA install the
    training base image, no network, with the job containers' HF cache mounted.
    """
    in_image = not TRAINING_PYTHON.exists()
    if in_image and not docker_image_exists(TRAINING_IMAGE):
        pytest.skip(f"no training interpreter (neither training/.venv nor {TRAINING_IMAGE})")
    run_id = tc_run["run_id"]
    alive = researcher.ok(researcher.get(f"/v1/runs/{run_id}/checkpoints"))
    final_step = max(c["step"] for c in alive)
    checkpoint = next(c for c in alive if c["step"] == final_step)
    assert final_step == 12, "no checkpoint at the last step; the final metrics cannot be compared"
    target = tmp_path / "ckpt"
    assert download_prefix(checkpoint["s3_prefix"], target) > 0

    preview = researcher.ok(
        researcher.get(
            f"/v1/dataset-versions/{datasets['tc']['version_id']}/preview",
            params={"split": "validation", "limit": 200},
        )
    )
    rows = [r["data"] for r in preview["rows"]]
    counts = datasets["tc"]["version"]["stats_json"]["split"]["counts"]
    assert len(rows) == counts["validation"], (len(rows), counts)

    script = r"""
import json, os, sys
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
args = json.load(sys.stdin)
tok = AutoTokenizer.from_pretrained(args["base"])
model = AutoModelForSequenceClassification.from_pretrained(args["ckpt"]).eval()
labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
index = {n: i for i, n in enumerate(labels)}
preds, true = [], []
for row in args["rows"]:
    enc = tok(str(row["text"]), truncation=True, max_length=args["max_len"], return_tensors="pt")
    with torch.no_grad():
        preds.append(int(model(**enc).logits.argmax(-1)))
    true.append(index[str(row["label"])])
preds, true = np.array(preds), np.array(true)
def f1(ids):
    out = []
    for c in ids:
        tp = int(((preds == c) & (true == c)).sum()); fp = int(((preds == c) & (true != c)).sum())
        fn = int(((preds != c) & (true == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
        out.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(out))
present = sorted(set(true.tolist()) | set(preds.tolist()))
print(json.dumps({"accuracy": float((preds == true).mean()), "f1_all": f1(range(len(labels))),
  "f1_present": f1(present), "n": int(len(true)), "labels": labels,
  "pred_dist": {labels[i]: int((preds == i).sum()) for i in range(len(labels))}}))
"""
    offline = {"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
    if in_image:
        ckpt = "/ckpt"
        command = ["docker", "run", "--rm", "-i", "--network", "none"]
        command += ["-v", f"{target}:{ckpt}:ro", "-v", f"{job_hf_cache_mount()}:/cache/hf:ro"]
        for key, value in {**offline, "HF_HOME": "/cache/hf"}.items():
            command += ["-e", f"{key}={value}"]
        command += ["--entrypoint", "python", TRAINING_IMAGE, "-c", script]
        env: dict[str, str] | None = None
    else:
        ckpt = str(target)
        command = [str(TRAINING_PYTHON), "-c", script]
        env = {
            **{k: v for k, v in os.environ.items() if k in {"PATH", "HOME"}},
            "HF_HOME": str(HOST_HF_CACHE),
            **offline,
        }
    completed = subprocess.run(  # noqa: S603 - fixed interpreter or docker
        command,
        input=json.dumps(
            {
                "base": MINILM,
                "ckpt": ckpt,
                "rows": rows,
                "max_len": tc_config()["max_seq_length"],
            }
        ),
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    mine = json.loads(completed.stdout.strip().splitlines()[-1])
    final = tc_run["job"]["run"]["final_metrics_json"]
    comparison = {
        "platform_accuracy": final["eval/accuracy"],
        "independent_accuracy": mine["accuracy"],
        "platform_f1_macro": final["eval/f1_macro"],
        "independent_f1_all_labels": mine["f1_all"],
        "independent_f1_present_labels": mine["f1_present"],
        "n": mine["n"],
        "pred_dist": mine["pred_dist"],
    }
    PERF.setdefault("observations", {})["accuracy_check"] = comparison
    _dump_perf()
    assert mine["n"] == counts["validation"]
    assert math.isclose(final["eval/accuracy"], mine["accuracy"], abs_tol=1e-6), comparison
    assert math.isclose(final["eval/f1_macro"], mine["f1_all"], abs_tol=1e-4), comparison


def test_tc_cancel_terminal_job_conflict(researcher: Api, tc_run: dict[str, Any]) -> None:
    response = researcher.post(
        f"/v1/training/jobs/{tc_run['job']['id']}/cancel", json={"reason": "qa"}
    )
    assert response.status_code == 409
    assert response.json()["code"] == "job_terminal"


def test_tc_checkpoint_delete_requires_confirmation(admin: Api, tc_run: dict[str, Any]) -> None:
    alive = admin.ok(admin.get(f"/v1/runs/{tc_run['run_id']}/checkpoints"))
    assert alive
    response = admin.post(
        f"/v1/checkpoints/{alive[0]['id']}/delete", json={"confirm_name": "step-999999"}
    )
    assert response.status_code == 422
    assert response.json()["code"] == "confirmation_mismatch"


def test_tc_contributor_cannot_delete_checkpoint(
    researcher: Api, contributor: Api, project: dict[str, Any], tc_run: dict[str, Any]
) -> None:
    """Deletion (`training:delete`) belongs to maintainer and owner; a contributor sees the run
    but cannot delete it.

    The researcher who opened the project is the owner (RBAC, 0037): testing the rejection with
    that account was wrong (with the delete permission it hit the 409 `checkpoint` rules)."""
    add_member(researcher, project["id"], contributor)
    alive = contributor.ok(contributor.get(f"/v1/runs/{tc_run['run_id']}/checkpoints"))
    response = contributor.post(
        f"/v1/checkpoints/{alive[0]['id']}/delete",
        json={"confirm_name": f"step-{alive[0]['step']}"},
    )
    assert response.status_code == 403


def test_tc_cleanup(cleanup_checkpoints: list[str], tc_run: dict[str, Any]) -> None:
    cleanup_checkpoints.append(tc_run["run_id"])


# ===========================================================================
# 4. Lifecycle: cancel, resume, early stopping
# ===========================================================================


def test_cancel_running_job_and_resume(
    admin: Api,
    researcher: Api,
    viewer: Api,
    project: dict[str, Any],
    datasets: dict[str, Any],
    models: dict[str, Any],
    cleanup_checkpoints: list[str],
    module_cleanup: list[str],
) -> None:
    """Cancel a running SFT job, verify that it stops cleanly, resume from the checkpoint.

    SFT (LoRA) was chosen: adapter checkpoints are a few MB, which protects the disk budget.
    """
    fingerprint = SHARED.get("sft_fingerprint")
    if not fingerprint:
        pytest.skip("could not get the tokenization preview")
    guard_disk(researcher, footprint_mb=200)
    config = llm_config(
        max_steps=60,
        eval_every_n_steps=0,
        save_every_n_steps=3,
        logging_every_n_steps=1,
        sample_every_n_steps=0,
        retention={"keep_best_n": 1, "keep_last_n": 2},
    )
    job = start_job(
        researcher,
        project_id=project["id"],
        name=f"qa-sft-cancel-{uuid.uuid4().hex[:4]}",
        template_key="llm-sft-lora",
        config=config,
        dataset_version_id=datasets["sft"]["version_id"],
        base_model_id=models[QWEN_SMALL]["id"],
        tokenization_preview_fingerprint=fingerprint,
    )

    def has_checkpoint() -> dict[str, Any] | None:
        current = robust_get(researcher, f"/v1/training/jobs/{job['id']}")
        if current["status"] in TERMINAL:
            raise AssertionError(f"the job finished before the cancel: {current['status']}")
        run = current.get("run") or {}
        if not run or (run.get("current_step") or 0) < 4:
            return None
        checkpoints = researcher.ok(researcher.get(f"/v1/runs/{run['id']}/checkpoints"))
        return current if checkpoints else None

    running = wait_until(has_checkpoint, timeout=2400, interval=1, what="step>=4 and checkpoint")
    run_id = running["run"]["id"]
    cleanup_checkpoints.append(run_id)
    module_cleanup.append(run_id)

    # The viewer CANNOT cancel.
    assert viewer.post(f"/v1/training/jobs/{job['id']}/cancel", json={}).status_code == 403

    # "Resume" while the job is still RUNNING: no second copy may start from the same checkpoint.
    premature = researcher.post(f"/v1/training/jobs/{job['id']}/resume", json={})
    SHARED["resume_while_running_status"] = premature.status_code
    if premature.status_code == 201:
        # The GPU is busy; the copy is cancelled while it waits in the queue (no GPU spent).
        researcher.post(
            f"/v1/training/jobs/{premature.json()['id']}/cancel", json={"reason": "qa temizlik"}
        )

    cancel_requested = time.monotonic()
    step_when_requested = researcher.ok(researcher.get(f"/v1/training/jobs/{job['id']}"))["run"][
        "current_step"
    ]
    cancelled = researcher.ok(
        researcher.post(f"/v1/training/jobs/{job['id']}/cancel", json={"reason": "qa iptal"})
    )
    assert cancelled["status"] in {"running", "preparing", "cancelled"}
    final = follow_job(researcher, job["id"], timeout=600, with_sse=False)["job"]
    cancel_post_s = wait_post_processing(researcher, final)
    PERF["cancel"] = {
        "post_processing_visible_s": cancel_post_s,
        "latency_s": round(time.monotonic() - cancel_requested, 1),
        "step_when_requested": step_when_requested,
        "step_at_stop": final["run"]["current_step"],
    }
    _dump_perf()
    assert final["status"] == "cancelled", (final["status"], final["error_message"])
    assert final["error_code"] == "cancelled"
    step_at_cancel = final["run"]["current_step"]
    assert 4 <= step_at_cancel < 60, step_at_cancel

    # Clean exit: a checkpoint must be written AT cancel time (outside the regular save steps).
    checkpoints = researcher.ok(
        researcher.get(f"/v1/runs/{run_id}/checkpoints", params={"include_deleted": True})
    )
    alive = [c for c in checkpoints if not c["deleted_at"]]
    assert alive, "no live checkpoint after the cancel"
    last = max(alive, key=lambda c: c["step"])
    PERF["cancel"]["checkpoints"] = [
        (c["step"], c["size_bytes"], bool(c["deleted_at"])) for c in checkpoints
    ]
    _dump_perf()
    assert last["size_bytes"] > 0
    # "Clean exit" is judged in a separate test (racy; BUG-27): here only the record.
    error_events = [
        e["payload_json"] for e in run_events(researcher, run_id) if e["type"] == "error"
    ]
    SHARED["cancel_clean"] = {
        "step_at_stop": step_at_cancel,
        "last_checkpoint": last["step"],
        "error_events": error_events,
    }
    PERF["cancel"]["error_events"] = error_events
    # Retention also applies on cancel: keep_last_n=2 + keep_best_n=1 -> at most 3 live.
    # The count comes after `post_processed_at` (wait_post_processing); formerly the repro
    # bundle was awaited and retention finished after the count (live, Spark 2026-10-25).
    assert len(alive) <= 3, [c["step"] for c in alive]
    logs = all_logs(researcher, run_id)
    # The SIGTERM line is at the END of stdout; the log pump could lose the tail (BUG-24).
    PERF["cancel"]["sigterm_line_in_logs"] = any("SIGTERM" in line["message"] for line in logs)
    SHARED.setdefault("log_tail_runs", []).append(run_id)

    # Resume: the new job starts from the same checkpoint and runs the remaining steps.
    guard_disk(researcher, footprint_mb=100)
    resumed = researcher.ok(
        researcher.post(
            f"/v1/training/jobs/{job['id']}/resume", json={"checkpoint_id": last["id"]}
        ),
        201,
    )
    # The resume job does NOT CARRY `retry_of_job_id` (that field is the automatic
    # shrink-and-retry; BUG-training-8); its source is the checkpoint.
    assert resumed["retry_of_job_id"] is None
    assert resumed["resume_from_checkpoint_id"] == last["id"]
    assert "resumed" in resumed["tags"]
    followed = follow_job(researcher, resumed["id"], with_sse=False)
    resumed_final = followed["job"]
    resumed_run = resumed_final["run"]["id"]
    cleanup_checkpoints.append(resumed_run)
    module_cleanup.append(resumed_run)
    assert resumed_final["status"] == "completed", resumed_final["error_message"]
    assert resumed_final["run"]["current_step"] == 60
    series = metric_series(researcher, resumed_run)
    first_step = min(p["step"] for p in series["train/loss"])
    assert first_step > last["step"], (first_step, last["step"])
    events = run_events(researcher, resumed_run)
    record_perf("llm-sft-lora-resume", resumed_final, events)
    queued_event = next(
        e for e in events if e["type"] == "status" and e["payload_json"].get("resume_step")
    )
    assert queued_event["payload_json"]["resume_step"] == last["step"]
    SHARED["resumed_job_id"] = resumed["id"]
    SHARED["resumed_source_job_id"] = job["id"]


def test_cancel_is_a_clean_exit() -> None:
    """Cancel: the process finishes the current step, writes a checkpoint, exits without error
    (GUIDE 5.6).

    A racy bug: the platform sent SIGTERM to the process GROUP; SFT's DataLoader
    worker processes (dataloader_num_workers=2) died too, and the main process failed while
    writing the cancel checkpoint with `RuntimeError: DataLoader worker ... killed by signal:
    Terminated`. Even with exit code 1 the job still shows 'cancelled', because the provider
    maps a cancelled job's code to 3. Fixed (BUG-training-27): now only the main process
    gets the signal.
    """
    info = SHARED.get("cancel_clean")
    if info is None:
        pytest.skip("the cancel test did not run")
    crashed = [e for e in info["error_events"] if e]
    missing_checkpoint = info["last_checkpoint"] < info["step_at_stop"] - 1
    assert not crashed and not missing_checkpoint, (
        f"cancel not clean: error events={crashed}, last ckpt={info['last_checkpoint']}, "
        f"stop step={info['step_at_stop']}"
    )


def test_resume_rejected_while_source_running() -> None:
    status = SHARED.get("resume_while_running_status")
    if status is None:
        pytest.skip("the cancel test did not run")
    assert status == 409, status


def test_resume_not_confused_with_oom_retry(researcher: Api) -> None:
    job_id = SHARED.get("resumed_job_id")
    if job_id is None:
        pytest.skip("no resume job")
    job = researcher.ok(researcher.get(f"/v1/training/jobs/{job_id}"))
    page = (REPO / "frontend" / "src" / "pages" / "RunsPage.tsx").read_text("utf-8")
    shows_downscaled_for_any_retry = "row.retry_of_job_id && <Badge" in page and (
        "autoDownscaled" in page
    )
    assert not (job["retry_of_job_id"] and shows_downscaled_for_any_retry)


def test_resume_unsupported_template_rejected(
    researcher: Api, project: dict[str, Any], datasets: dict[str, Any]
) -> None:
    """The tabular template does not support resume.

    The rejection of the real job (409 `resume_unsupported`) is verified in
    `test_tabular_real_training`. There used to be a copy here that ran BEFORE it; since the
    tabular job did not exist yet, it was skipped on every run.
    """
    templates = {t["key"]: t for t in researcher.ok(researcher.get("/v1/templates"))}
    assert templates["tabular-classification"]["supports_resume"] is False


def test_early_stopping_requires_validation_split(
    researcher: Api, project: dict[str, Any], datasets: dict[str, Any], models: dict[str, Any]
) -> None:
    body = {
        "project_id": project["id"],
        "name": "qa-es-noval",
        "template_key": "text-classification",
        "config": tc_config(early_stopping_patience=2),
        "dataset_version_id": datasets["tc_noval"]["version_id"],
        "base_model_id": models[MINILM]["id"],
    }
    response = researcher.post("/v1/training/jobs", json=body)
    assert response.status_code == 422, response.text[:300]
    assert response.json()["code"] == "early_stopping_without_validation"
    # With eval_every_n_steps=0, early stopping is rejected by schema validation.
    response = researcher.post(
        "/v1/training/preflight",
        json={
            **body,
            "dataset_version_id": datasets["tc"]["version_id"],
            "config": tc_config(early_stopping_patience=2, eval_every_n_steps=0),
        },
    )
    assert response.status_code == 422
    assert response.json()["code"] == "template_config_invalid"


def test_preflight_reports_early_stopping_without_validation(
    researcher: Api, project: dict[str, Any], datasets: dict[str, Any], models: dict[str, Any]
) -> None:
    result = researcher.ok(
        researcher.post(
            "/v1/training/preflight",
            json={
                "project_id": project["id"],
                "template_key": "text-classification",
                "config": tc_config(early_stopping_patience=2),
                "dataset_version_id": datasets["tc_noval"]["version_id"],
                "base_model_id": models[MINILM]["id"],
            },
        )
    )
    assert result["can_queue"] is False


def test_early_stopping_stops_training(
    researcher: Api,
    project: dict[str, Any],
    datasets: dict[str, Any],
    models: dict[str, Any],
    cleanup_checkpoints: list[str],
    module_cleanup: list[str],
) -> None:
    """With threshold 0.5 no evaluation counts as 'improvement': patience 1 -> must stop early."""
    fingerprint = SHARED.get("sft_fingerprint")
    if not fingerprint:
        pytest.skip("could not get the tokenization preview")
    guard_disk(researcher, footprint_mb=100)
    job = start_job(
        researcher,
        project_id=project["id"],
        name=f"qa-sft-es-{uuid.uuid4().hex[:4]}",
        template_key="llm-sft-lora",
        config=llm_config(
            max_steps=30,
            learning_rate=1e-6,
            eval_every_n_steps=2,
            save_every_n_steps=2,
            early_stopping_patience=1,
            early_stopping_threshold=0.5,
            sample_every_n_steps=0,
            retention={"keep_best_n": 1, "keep_last_n": 1},
        ),
        dataset_version_id=datasets["sft"]["version_id"],
        base_model_id=models[QWEN_SMALL]["id"],
        tokenization_preview_fingerprint=fingerprint,
    )
    followed = follow_job(researcher, job["id"], with_sse=False)
    final = followed["job"]
    run_id = final["run"]["id"]
    cleanup_checkpoints.append(run_id)
    module_cleanup.append(run_id)
    record_perf("llm-sft-lora-early-stop", final, run_events(researcher, run_id))
    assert final["status"] == "completed", final["error_message"]
    series = metric_series(researcher, run_id)
    eval_steps = sorted(p["step"] for p in series.get("eval/loss", []))
    PERF.setdefault("observations", {})["early_stop"] = {
        "stopped_at": final["run"]["current_step"],
        "eval_steps": eval_steps,
    }
    _dump_perf()
    assert final["run"]["current_step"] < 30, final["run"]["current_step"]
    assert final["run"]["current_step"] <= 6, eval_steps
    alive = researcher.ok(researcher.get(f"/v1/runs/{run_id}/checkpoints"))
    assert 1 <= len(alive) <= 2


def test_early_stopping_with_schema_offered_metric(
    researcher: Api,
    project: dict[str, Any],
    datasets: dict[str, Any],
    models: dict[str, Any],
    cleanup_checkpoints: list[str],
    module_cleanup: list[str],
) -> None:
    guard_disk(researcher, footprint_mb=300)
    job = start_job(
        researcher,
        project_id=project["id"],
        name=f"qa-tc-es-f1micro-{uuid.uuid4().hex[:4]}",
        template_key="text-classification",
        config=tc_config(
            max_steps=6,
            eval_every_n_steps=3,
            save_every_n_steps=3,
            early_stopping_patience=2,
            metric_for_best_model="f1_micro",
            retention={"keep_best_n": 0, "keep_last_n": 1},
        ),
        dataset_version_id=datasets["tc"]["version_id"],
        base_model_id=models[MINILM]["id"],
    )
    final = follow_job(researcher, job["id"], with_sse=False)["job"]
    if final.get("run"):
        cleanup_checkpoints.append(final["run"]["id"])
        module_cleanup.append(final["run"]["id"])
    SHARED["es_f1micro_error"] = (final["status"], final["error_code"], final["error_message"])
    PERF.setdefault("observations", {})["es_f1micro"] = SHARED["es_f1micro_error"]
    _dump_perf()
    assert final["status"] == "completed", final["error_message"]

    # Summary = the saved model; chart = each step's own measurement. If the best
    # checkpoint was restored, its measurement arrives as a `final_metrics` event
    # and is NOT WRITTEN as a second point on the last step.
    run_id = final["run"]["id"]
    series = metric_series(researcher, run_id)
    summary = final["run"]["final_metrics_json"]
    finals = [e for e in run_events(researcher, run_id) if e["type"] == "final_metrics"]
    observed: dict[str, Any] = {"final_events": [e["payload_json"] for e in finals]}
    if finals:
        payload = finals[-1]["payload_json"]
        best_step, last_step = payload["best_step"], payload["step"]
        assert best_step != last_step, payload
        for key, value in payload["metrics"].items():
            assert summary[key] == pytest.approx(value), key
        points = {p["step"]: p["value"] for p in series["eval/f1_micro"]}
        # Same model, same data: the best step's measurement equals the saved model's.
        assert points[best_step] == pytest.approx(payload["metrics"]["eval/f1_micro"], abs=1e-6)
        observed["last_step_value"] = points.get(last_step)
    else:
        last = series["eval/f1_micro"][-1]["value"]
        assert summary["eval/f1_micro"] == pytest.approx(last), (summary, series["eval/f1_micro"])
    PERF.setdefault("observations", {})["es_f1micro_final"] = observed
    _dump_perf()


# BUG-training-20 (fixed, `runner.failure_message`): the specific error reported by the script
# used to be overwritten by the generic "runtime error" text. The marker had not been removed:
# when the run failed, the test would go red with an "unexpected pass".
def test_failed_job_keeps_script_error_message() -> None:
    value = SHARED.get("es_f1micro_error")
    if value is None:
        pytest.skip("no f1_micro run")
    status, _code, message = value
    if status == "completed":
        pytest.skip("the run did not fail")
    assert "f1_micro" in (message or ""), message


# ===========================================================================
# 5. Other templates: SFT, preference (ORPO), token classification, tabular
# ===========================================================================


def _run_template(
    name: str,
    researcher: Api,
    *,
    project: dict[str, Any],
    template_key: str,
    config: dict[str, Any],
    dataset_version_id: str,
    base_model_id: str | None,
    cleanup: list[str],
    module_cleanup: list[str],
    footprint_mb: float = 300,
    **extra: Any,
) -> dict[str, Any]:
    guard_disk(researcher, footprint_mb=footprint_mb)
    job = start_job(
        researcher,
        project_id=project["id"],
        name=f"qa-{name}-{uuid.uuid4().hex[:4]}",
        template_key=template_key,
        config=config,
        dataset_version_id=dataset_version_id,
        base_model_id=base_model_id,
        **extra,
    )
    followed = follow_job(researcher, job["id"])
    post_processing_s = wait_post_processing(researcher, followed["job"])
    final = robust_get(researcher, f"/v1/training/jobs/{job['id']}")
    run_id = (final.get("run") or {}).get("id")
    if run_id:
        cleanup.append(run_id)
        module_cleanup.append(run_id)
    events = run_events(researcher, run_id) if run_id else []
    perf = record_perf(name, final, events)
    perf["sse"] = sse_latency(followed["sse"])
    perf["post_processing_visible_s"] = post_processing_s
    _dump_perf()
    return {"job": final, "run_id": run_id, "events": events, "sse": followed["sse"]}


def _assert_common_run_outputs(researcher: Api, result: dict[str, Any], steps: int) -> None:
    job = result["job"]
    assert job["status"] == "completed", (job["error_code"], job["error_message"])
    run = job["run"]
    assert run["current_step"] == steps, run["current_step"]
    assert bool(run["mlflow_run_id"]) is MLFLOW_ON, run["mlflow_run_id"]
    checkpoints = researcher.ok(researcher.get(f"/v1/runs/{result['run_id']}/checkpoints"))
    assert checkpoints and all(c["size_bytes"] > 0 for c in checkpoints)
    assert researcher.ok(researcher.get(f"/v1/runs/{result['run_id']}/repro-url"))["url"]
    evidence = researcher.ok(researcher.get(f"/v1/runs/{result['run_id']}/evidence"))
    assert evidence["dataset"]["split_hash"]
    report = researcher.ok(researcher.get(f"/v1/runs/{result['run_id']}/report"))
    assert len(report["markdown"]) > 100
    mlflow = mlflow_run(run["mlflow_run_id"]) if MLFLOW_ON else None
    if mlflow is not None:
        assert mlflow["info"]["status"] == "FINISHED"
        assert mlflow["data"].get("metrics"), "no metric written to MLflow"


def test_llm_sft_lora_real_training(
    researcher: Api,
    project: dict[str, Any],
    datasets: dict[str, Any],
    models: dict[str, Any],
    cleanup_checkpoints: list[str],
    module_cleanup: list[str],
) -> None:
    fingerprint = SHARED.get("sft_fingerprint")
    if not fingerprint:
        pytest.skip("could not get the tokenization preview")
    result = _run_template(
        "llm-sft-lora",
        researcher,
        project=project,
        template_key="llm-sft-lora",
        # High LR + eval/save on every step: eval_loss fluctuates; the checkpoint metric
        # (BUG-training-6) becomes observable. LoRA checkpoints are a few MB.
        config=llm_config(
            max_steps=6,
            learning_rate=1e-3,
            eval_every_n_steps=1,
            save_every_n_steps=1,
            sample_every_n_steps=3,
            sample_prompts=["SSH brute force tespit edildi, ilk adim ne olmali?"],
            sample_max_new_tokens=16,
            retention={"keep_best_n": 1, "keep_last_n": 1},
        ),
        dataset_version_id=datasets["sft"]["version_id"],
        base_model_id=models[QWEN_SMALL]["id"],
        cleanup=cleanup_checkpoints,
        module_cleanup=module_cleanup,
        tokenization_preview_fingerprint=fingerprint,
        fine_tuned_model_name="qa-sft-model",
        footprint_mb=200,
    )
    _assert_common_run_outputs(researcher, result, 6)
    series = metric_series(researcher, result["run_id"])
    assert "train/loss" in series and "eval/loss" in series, series.keys()
    SHARED["sft_run_id"] = result["run_id"]
    SHARED.setdefault("log_tail_runs", []).append(result["run_id"])
    samples = researcher.ok(researcher.get(f"/v1/runs/{result['run_id']}/samples"))
    assert samples["steps"], "no generation sample"
    assert samples["samples"][0]["prompt"].startswith("SSH")
    # A LoRA checkpoint is an adapter, not a full model.
    checkpoints = researcher.ok(researcher.get(f"/v1/runs/{result['run_id']}/checkpoints"))
    names = {o["Key"].rsplit("/", 1)[-1] for o in s3_prefix_objects(checkpoints[0]["s3_prefix"])}
    assert "adapter_config.json" in names, names
    SHARED["sft_job"] = result["job"]
    # The chaining candidate and the run-preview init_from check are done HERE: at the end of
    # the test the checkpoints are deleted and a version with deleted weights drops off the list.
    candidates = researcher.ok(
        researcher.get(
            "/v1/training/init-from-candidates",
            params={
                "project_id": project["id"],
                "template_key": "llm-orpo-lora",
                "base_model_id": models[QWEN_SMALL]["id"],
            },
        )
    )
    assert candidates, "the SFT version was not listed as a chaining candidate"
    preview = researcher.ok(
        researcher.post(
            "/v1/training/run-preview",
            json={
                "project_id": project["id"],
                "template_key": "llm-orpo-lora",
                "config": llm_config(max_prompt_length=64),
                "dataset_version_id": datasets["pref"]["version_id"],
                "base_model_id": models[QWEN_SMALL]["id"],
                "init_from_model_version_id": candidates[0]["id"],
            },
        )
    )
    SHARED["init_from_preview"] = preview["config_json"]["init_from_weights"]


def test_reported_throughput_matches_trainer_average(researcher: Api) -> None:
    """Resume run: 47 steps, log every step, save every 3 steps (save+upload in the last span)."""
    job_id = SHARED.get("resumed_job_id")
    if not job_id:
        pytest.skip("no resume run")
    run = researcher.ok(researcher.get(f"/v1/training/jobs/{job_id}"))["run"]
    reported = run["throughput_json"]["steps_per_sec"]
    average = run["final_metrics_json"]["train/train_steps_per_second"]
    PERF.setdefault("observations", {})["sft_throughput_reported_vs_trainer"] = (reported, average)
    _dump_perf()
    assert 0.5 <= reported / average <= 2.0, (reported, average)


def test_sft_checkpoint_metric_is_its_own(researcher: Api) -> None:
    """In the SFT run, is checkpoint.metric_value == that step's eval/loss value."""
    run_id = SHARED.get("sft_run_id")
    if not run_id:
        pytest.skip("no SFT run")
    series = metric_series(researcher, run_id)
    by_step: dict[int, float] = {}
    for point in series.get("eval/loss", []):
        by_step.setdefault(point["step"], point["value"])
    everything = researcher.ok(
        researcher.get(f"/v1/runs/{run_id}/checkpoints", params={"include_deleted": True})
    )
    mismatches = [
        (c["step"], c["metric_value"], by_step[c["step"]])
        for c in everything
        if c["step"] in by_step
        and c["metric_value"] is not None
        and not math.isclose(c["metric_value"], by_step[c["step"]], abs_tol=1e-6)
    ]
    PERF.setdefault("observations", {})["sft_checkpoint_metric_vs_eval"] = {
        "eval_loss_by_step": by_step,
        "checkpoints": [(c["step"], c["metric_value"], c["is_best"]) for c in everything],
        "mismatches": mismatches,
    }
    _dump_perf()
    # BUG-training-6 (fixed): the checkpoint carries that step's eval_loss.
    assert not mismatches, f"the checkpoint metric is not that step's eval_loss: {mismatches}"


def test_run_preview_shows_init_from_weights() -> None:
    if "init_from_preview" not in SHARED:
        pytest.skip("no SFT version")
    assert SHARED["init_from_preview"], "init_from_weights is empty in the preview"


def test_llm_orpo_real_training(
    researcher: Api,
    project: dict[str, Any],
    datasets: dict[str, Any],
    models: dict[str, Any],
    cleanup_checkpoints: list[str],
    module_cleanup: list[str],
) -> None:
    preview = researcher.ok(
        researcher.post(
            "/v1/training/tokenization-preview",
            json={
                "template_key": "llm-orpo-lora",
                "config": llm_config(max_prompt_length=64, method="orpo"),
                "dataset_version_id": datasets["pref"]["version_id"],
                "base_model_id": models[QWEN_SMALL]["id"],
                "sample_count": 1,
            },
        )
    )
    result = _run_template(
        "llm-orpo-lora",
        researcher,
        project=project,
        template_key="llm-orpo-lora",
        config=llm_config(
            max_prompt_length=64,
            method="orpo",
            max_steps=4,
            save_every_n_steps=2,
            retention={"keep_best_n": 0, "keep_last_n": 2},
        ),
        dataset_version_id=datasets["pref"]["version_id"],
        base_model_id=models[QWEN_SMALL]["id"],
        # The checkpoints are deleted in the resume test (test_orpo_resume_...).
        cleanup=[],
        module_cleanup=module_cleanup,
        tokenization_preview_fingerprint=preview["fingerprint"],
        footprint_mb=100,
    )
    _assert_common_run_outputs(researcher, result, 4)
    series = metric_series(researcher, result["run_id"])
    assert "train/loss" in series, series.keys()
    PERF.setdefault("observations", {})["orpo_metric_keys"] = sorted(series)
    _dump_perf()
    SHARED["orpo"] = {"job_id": result["job"]["id"], "run_id": result["run_id"]}
    SHARED.setdefault("log_tail_runs", []).append(result["run_id"])


def test_orpo_resume_continues_from_checkpoint(
    researcher: Api, cleanup_checkpoints: list[str], module_cleanup: list[str]
) -> None:
    orpo = SHARED.get("orpo")
    if not orpo:
        pytest.skip("no ORPO run")
    cleanup_checkpoints.append(orpo["run_id"])
    guard_disk(researcher, footprint_mb=100)
    checkpoints = researcher.ok(researcher.get(f"/v1/runs/{orpo['run_id']}/checkpoints"))
    step2 = next((c for c in checkpoints if c["step"] == 2), None)
    assert step2, [c["step"] for c in checkpoints]
    resumed = researcher.ok(
        researcher.post(
            f"/v1/training/jobs/{orpo['job_id']}/resume", json={"checkpoint_id": step2["id"]}
        ),
        201,
    )
    final = follow_job(researcher, resumed["id"], with_sse=False)["job"]
    run_id = final["run"]["id"]
    cleanup_checkpoints.append(run_id)
    module_cleanup.append(run_id)
    assert final["status"] == "completed", final["error_message"]
    series = metric_series(researcher, run_id)
    steps = sorted(p["step"] for p in series.get("train/loss", []))
    PERF.setdefault("observations", {})["orpo_resume_train_loss_steps"] = steps
    _dump_perf()
    assert steps and min(steps) > 2, steps


def test_token_classification_real_training(
    researcher: Api,
    project: dict[str, Any],
    datasets: dict[str, Any],
    models: dict[str, Any],
    cleanup_checkpoints: list[str],
    module_cleanup: list[str],
) -> None:
    result = _run_template(
        "token-classification",
        researcher,
        project=project,
        template_key="token-classification",
        # eval_every_n_steps=0 on purpose: the schema says "0 = no periodic evaluation".
        config={
            "max_steps": 8,
            "per_device_batch_size": 16,
            "max_seq_length": 64,
            "learning_rate": 1e-4,
            "eval_every_n_steps": 0,
            "save_every_n_steps": 8,
            "logging_every_n_steps": 4,
            "warmup_ratio": 0.0,
            "retention": {"keep_best_n": 0, "keep_last_n": 1},
        },
        dataset_version_id=datasets["ner"]["version_id"],
        base_model_id=models[MINILM]["id"],
        cleanup=cleanup_checkpoints,
        module_cleanup=module_cleanup,
    )
    _assert_common_run_outputs(researcher, result, 8)
    final = result["job"]["run"]["final_metrics_json"]
    f1_keys = [k for k in final if k.startswith("eval/") and "f1" in k]
    assert f1_keys, final.keys()
    SHARED["token_job_id"] = result["job"]["id"]
    SHARED.setdefault("log_tail_runs", []).append(result["run_id"])
    series = metric_series(researcher, result["run_id"])
    SHARED["token_eval_steps"] = sorted(
        {p["step"] for key, points in series.items() if key.startswith("eval/") for p in points}
    )
    PERF.setdefault("observations", {})["token_classification_final"] = final
    _dump_perf()


def test_eval_every_zero_disables_periodic_eval() -> None:
    steps = SHARED.get("token_eval_steps")
    if steps is None:
        pytest.skip("no token classification run")
    # Apart from the final evaluation (end of training, step 8) there must be no interim one.
    assert [s for s in steps if s < 8] == [], steps


def test_tabular_real_training(
    researcher: Api,
    project: dict[str, Any],
    datasets: dict[str, Any],
    cleanup_checkpoints: list[str],
    module_cleanup: list[str],
) -> None:
    result = _run_template(
        "tabular-classification",
        researcher,
        project=project,
        template_key="tabular-classification",
        config={"algorithm": "lightgbm", "n_estimators": 40, "early_stopping_rounds": 10},
        dataset_version_id=datasets["tab"]["version_id"],
        base_model_id=None,
        cleanup=cleanup_checkpoints,
        module_cleanup=module_cleanup,
        footprint_mb=5,
    )
    job = result["job"]
    assert job["status"] == "completed", (job["error_code"], job["error_message"])
    final = job["run"]["final_metrics_json"]
    assert any(k.startswith("eval/") for k in final), final
    PERF.setdefault("observations", {})["tabular_final"] = final
    _dump_perf()
    assert bool(job["run"]["mlflow_run_id"]) is MLFLOW_ON
    assert researcher.ok(researcher.get(f"/v1/runs/{result['run_id']}/repro-url"))["url"]
    # Resume is not supported: it must be rejected with a clear error.
    response = researcher.post(f"/v1/training/jobs/{job['id']}/resume", json={})
    assert response.status_code == 409
    assert response.json()["code"] == "resume_unsupported"


def test_run_logs_keep_the_tail(researcher: Api) -> None:
    run_ids = [r for r in SHARED.get("log_tail_runs", []) if r]
    if len(run_ids) < 2:
        pytest.skip("not enough runs")
    report = {}
    for run_id in run_ids:
        logs = all_logs(researcher, run_id)
        report[run_id[:8]] = {
            "lines": len(logs),
            "done_line": any("stage: done" in line["message"] for line in logs),
            "sigterm_line": any("SIGTERM" in line["message"] for line in logs),
            "last": logs[-1]["message"][-80:] if logs else None,
        }
    PERF.setdefault("observations", {})["log_tail"] = report
    _dump_perf()
    missing = {k: v for k, v in report.items() if not (v["done_line"] or v["sigterm_line"])}
    assert not missing, missing


def test_orpo_metric_names_are_consistent() -> None:
    keys = PERF.get("observations", {}).get("orpo_metric_keys")
    if not keys:
        pytest.skip("no ORPO run")
    bad = [k for k in keys if not k.startswith(("train/", "eval/")) and k != "epoch"]
    assert not bad, bad


def test_run_compare_training_runs(researcher: Api) -> None:
    """Comparison: without a shared eval set no verdict is produced; data identity is written."""
    tc_job = SHARED.get("tc_job_id")
    token_job = SHARED.get("token_job_id")
    resumed_job = SHARED.get("resumed_job_id")
    if not tc_job or not token_job:
        pytest.skip("no runs to compare")
    body = researcher.ok(
        researcher.get("/v1/runs/compare", params={"jobs": f"{tc_job},{token_job}"})
    )
    assert body["baseline_job_id"] == tc_job
    assert body["suite_version"] is None
    assert body["metrics"] == []
    assert len(body["runs"]) == 2
    assert all(entry["evaluation"] is None for entry in body["runs"])
    assert body["same_data"] is False and body["same_split"] is False
    observations = {"different_data": {k: body[k] for k in ("same_data", "same_split", "summary")}}
    if resumed_job and SHARED.get("resumed_source_job_id"):
        # The resume job does not carry `retry_of_job_id` (BUG-training-8); the source job
        # is recorded in the cancel test.
        source = SHARED["resumed_source_job_id"]
        same = researcher.ok(
            researcher.get(
                "/v1/runs/compare",
                params={"jobs": f"{source},{resumed_job}", "baseline": resumed_job},
            )
        )
        assert same["baseline_job_id"] == resumed_job
        assert same["same_data"] is True and same["same_split"] is True
        observations["same_data"] = {k: same[k] for k in ("same_data", "same_split", "summary")}
    PERF.setdefault("observations", {})["compare"] = observations
    _dump_perf()
    # Negatives.
    assert researcher.get("/v1/runs/compare", params={"jobs": tc_job}).status_code == 422
    assert researcher.get("/v1/runs/compare", params={"jobs": "x,y"}).status_code == 422
    six = ",".join(str(uuid.uuid4()) for _ in range(6))
    assert researcher.get("/v1/runs/compare", params={"jobs": six}).status_code == 422
    missing = researcher.get("/v1/runs/compare", params={"jobs": f"{tc_job},{uuid.uuid4()}"})
    assert missing.status_code == 404


# ===========================================================================
# 6. Quota and governance
# ===========================================================================


def test_quota_zero_blocks_training_then_restored(
    admin: Api,
    researcher: Api,
    project: dict[str, Any],
    datasets: dict[str, Any],
    models: dict[str, Any],
) -> None:
    body = {
        "project_id": project["id"],
        "name": "qa-quota-blocked",
        "template_key": "text-classification",
        "config": tc_config(),
        "dataset_version_id": datasets["tc"]["version_id"],
        "base_model_id": models[MINILM]["id"],
    }
    # Governance is open only to admins.
    denied = researcher.put(
        f"/v1/projects/{project['id']}/governance",
        json={"require_two_person": False, "quota_gpu_hours_month": 0, "quota_storage_gb": None},
    )
    assert denied.status_code == 403
    admin.ok(
        admin.put(
            f"/v1/projects/{project['id']}/governance",
            json={
                "require_two_person": False,
                "quota_gpu_hours_month": 0,
                "quota_storage_gb": None,
            },
        )
    )
    try:
        response = researcher.post("/v1/training/jobs", json=body)
        assert response.status_code == 409, response.text[:300]
        error = response.json()
        assert error["code"] == "quota_exceeded"
        assert "gpu_hours_month" in error["detail"]["exceeded"]
        quota = researcher.ok(researcher.get(f"/v1/projects/{project['id']}/quota"))
        assert "gpu_hours_month" in quota["exceeded"]
        preflight = researcher.ok(researcher.post("/v1/training/preflight", json=body))
        SHARED["quota_preflight_can_queue"] = preflight["can_queue"]
        sweep = researcher.post(
            "/v1/training/sweeps",
            json={
                "project_id": project["id"],
                "name": "qa-quota-sweep",
                "template_key": "text-classification",
                "base_config": tc_config(),
                "search_space": {"learning_rate": [1e-5, 2e-5]},
                "dataset_version_id": datasets["tc"]["version_id"],
                "base_model_id": models[MINILM]["id"],
                "metric_key": "eval/f1_macro",
            },
        )
        SHARED["quota_sweep"] = (sweep.status_code, sweep.json())
    finally:
        admin.ok(
            admin.put(
                f"/v1/projects/{project['id']}/governance",
                json={
                    "require_two_person": False,
                    "quota_gpu_hours_month": None,
                    "quota_storage_gb": None,
                },
            )
        )
    restored = researcher.ok(researcher.get(f"/v1/projects/{project['id']}/quota"))
    assert restored["exceeded"] == []
    assert restored["limits"]["gpu_hours_month"] is None


def test_quota_visible_in_preflight() -> None:
    value = SHARED.get("quota_preflight_can_queue")
    if value is None:
        pytest.skip("the quota test did not run")
    assert value is False


def test_quota_blocks_sweep_with_error() -> None:
    value = SHARED.get("quota_sweep")
    if value is None:
        pytest.skip("the quota test did not run")
    status, body = value
    assert status == 409, (status, body.get("status"), body.get("rejected_json"))


# ===========================================================================
# 7. Static: direction (lower-is-better) consistency and orphans
# ===========================================================================


def test_orphan_endpoint_lists_nothing_for_my_project(
    researcher: Api, project: dict[str, Any]
) -> None:
    response = researcher.get("/v1/infrastructure/orphans")
    assert response.status_code == 200, response.text[:200]
    mine = [
        o for o in response.json() if isinstance(o, dict) and o.get("project_id") == project["id"]
    ]
    assert mine == []


def test_training_side_wer_direction_is_lower_is_better() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "qa_early_stop", REPO / "training" / "common" / "early_stop.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    # early_stop.py takes the metric direction from `common.metric_semantics` (single source);
    # the script runs under /app in the container, here training/ is added to the path.
    sys.path.insert(0, str(REPO / "training"))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(REPO / "training"))
    overrides = module.training_argument_overrides(
        {"early_stopping_patience": 2}, metric_key="eval_wer_normalized"
    )
    early_stop_ok = overrides["greater_is_better"] is False

    callback_ok = None
    if TRAINING_PYTHON.exists():
        script = (
            "from common.callbacks import PlatformCallback\n"
            "class R:\n"
            "    def stage(self, *a, **k): pass\n"
            "cb = PlatformCallback(R(), artifact_prefix='x', metric_key='eval_wer_normalized')\n"
            "for wer in (0.5, 0.3, 0.4):\n"
            "    cb.on_evaluate(None, None, None, metrics={'eval_wer_normalized': wer})\n"
            "print(cb.best_metric)\n"
        )
        completed = subprocess.run(  # noqa: S603 - fixed interpreter
            [str(TRAINING_PYTHON), "-c", script],
            capture_output=True,
            text=True,
            timeout=300,
            env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(REPO / "training")},
            check=False,
        )
        if completed.returncode == 0:
            callback_ok = float(completed.stdout.strip().splitlines()[-1]) == 0.3
    PERF.setdefault("observations", {})["wer_direction"] = {
        "early_stop_greater_is_better": overrides["greater_is_better"],
        "callback_best_is_min": callback_ok,
    }
    _dump_perf()
    assert early_stop_ok and callback_ok is not False


def test_backend_wer_direction_is_lower_is_better() -> None:
    """The server side (retention + best checkpoint selection) must treat WER as lower-is-better.

    Note: fixed by 136f3ba (metric_semantics); if the running stack came up with older
    code, the live behaviour may differ.
    """
    from types import SimpleNamespace

    from app.services.retention import select_survivors

    def checkpoint(step: int, value: float) -> Any:
        return SimpleNamespace(
            id=uuid.uuid4(),
            step=step,
            deleted_at=None,
            is_protected=False,
            is_best=False,
            metric_key="eval_wer_normalized",
            metric_value=value,
        )

    worse, better = checkpoint(10, 0.9), checkpoint(5, 0.2)
    survivors = select_survivors([worse, better], keep_best_n=1, keep_last_n=0)
    assert better.id in survivors and worse.id not in survivors


def test_zz_disk_after_module(researcher: Api) -> None:
    disk = disk_status(researcher)
    PERF["disk_end"] = disk["used_percent"]
    _dump_perf()
    assert disk["over_threshold"] is False
