"""Training pipeline fixes - with real Postgres/Redis/MinIO (testcontainers).

Each test closes one live QA finding (BUG-training-N); the finding itself is
written in the test name and description.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import timedelta
from typing import Any

import pytest

from .conftest import requires_docker
from .test_api_training import _create_job, _ready_dataset, preview_fingerprint

pytestmark = [pytest.mark.integration, requires_docker]


async def _model_id(key: str) -> str:
    from app.db.session import session_scope
    from app.models.model import BaseModelCatalog
    from sqlalchemy import select

    async with session_scope() as db_session:
        row = (
            await db_session.execute(select(BaseModelCatalog).where(BaseModelCatalog.key == key))
        ).scalar_one()
        return str(row.id)


async def _dataset(
    client: Any,
    headers: dict[str, str],
    project_id: str,
    *,
    task_type: str,
    dataset_format: str,
    rows: list[dict[str, Any]],
) -> str:
    from app.services.dataset_pipeline import process_version

    created = await client.post(
        "/api/v1/datasets",
        json={
            "project_id": project_id,
            "name": f"fix-{uuid.uuid4().hex[:6]}",
            "modality": "text",
            "task_type": task_type,
            "dataset_format": dataset_format,
            "classification": "internal",
        },
        headers=headers,
    )
    assert created.status_code == 201, created.text
    version_id = created.json()["latest_version"]["id"]
    content = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
    upload = await client.post(
        f"/api/v1/dataset-versions/{version_id}/files",
        files={"file": ("d.jsonl", content.encode(), "application/x-ndjson")},
        data={"role": "raw"},
        headers=headers,
    )
    assert upload.status_code in {200, 201}, upload.text
    await client.post(
        f"/api/v1/dataset-versions/{version_id}/validate",
        json={"leakage_threshold": 0.95},
        headers=headers,
    )
    result = await process_version(uuid.UUID(version_id))
    assert result["status"] == "ready", result
    return str(version_id)


async def _governance(
    client: Any, admin_headers: dict[str, str], project_id: str, **fields: Any
) -> None:
    response = await client.put(
        f"/api/v1/projects/{project_id}/governance",
        json={"require_two_person": False, **fields},
        headers=admin_headers,
    )
    assert response.status_code == 200, response.text


async def _running_job_with_run(job_id: str, *, status: str = "running") -> tuple[Any, Any, Any]:
    """Brings the job to `status`, attaches a run and a node; returns (job_id, run_id, node_id)."""
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.infra import ComputeNode
    from app.models.training import TrainingJob, TrainingRun
    from sqlalchemy import select

    async with session_scope() as db_session:
        job = (
            await db_session.execute(select(TrainingJob).where(TrainingJob.id == uuid.UUID(job_id)))
        ).scalar_one()
        node = (await db_session.execute(select(ComputeNode).limit(1))).scalar_one()
        job.status = status
        job.started_at = utcnow() - timedelta(minutes=5)
        job.node_id = node.id
        run = TrainingRun(
            job_id=job.id,
            project_id=job.project_id,
            seed=42,
            is_mock=True,
            last_heartbeat_at=utcnow(),
        )
        db_session.add(run)
        await db_session.flush()
        return job.id, run.id, node.id


# --- BUG-5: the tokenization preview is verified on the server ----------------


async def test_a_made_up_preview_fingerprint_is_refused(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    base_model_id = str(seeded["base_model_id"])
    config = {"max_seq_length": 512, "num_epochs": 1}
    body = {
        "project_id": project_id,
        "name": f"bogus-{uuid.uuid4().hex[:6]}",
        "template_key": "llm-sft-lora",
        "config": config,
        "dataset_version_id": version_id,
        "base_model_id": base_model_id,
        "tokenization_preview_fingerprint": "bogus",
    }
    refused = await client.post("/api/v1/training/jobs", json=body, headers=researcher_headers)
    assert refused.status_code == 409, refused.text
    assert refused.json()["code"] == "tokenization_preview_invalid"

    # An approval taken with other settings (a different system prompt) does not pass either.
    stale = preview_fingerprint({**config, "system_prompt": "baska"}, version_id, base_model_id)
    refused = await client.post(
        "/api/v1/training/jobs",
        json={**body, "tokenization_preview_fingerprint": stale},
        headers=researcher_headers,
    )
    assert refused.status_code == 409
    assert refused.json()["code"] == "tokenization_preview_invalid"

    accepted = await client.post(
        "/api/v1/training/jobs",
        json={
            **body,
            "tokenization_preview_fingerprint": preview_fingerprint(
                config, version_id, base_model_id
            ),
        },
        headers=researcher_headers,
    )
    assert accepted.status_code == 201, accepted.text
    await client.post(
        f"/api/v1/training/jobs/{accepted.json()['id']}/cancel",
        json={"reason": "test"},
        headers=researcher_headers,
    )


# --- BUG-7: resuming a running job does not create a second copy ----------------


async def test_a_running_job_cannot_be_resumed_into_a_second_copy(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.outputs import Checkpoint

    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    job = await _create_job(
        client, researcher_headers, project_id, version_id, str(seeded["base_model_id"])
    )
    _, run_id, _ = await _running_job_with_run(job["id"])
    async with session_scope() as db_session:
        db_session.add(
            Checkpoint(
                run_id=run_id,
                step=3,
                s3_prefix=f"runs/{run_id}/checkpoints/step-3",
                size_bytes=1,
                manifest_json={},
            )
        )

    response = await client.post(
        f"/api/v1/training/jobs/{job['id']}/resume", json={}, headers=researcher_headers
    )
    assert response.status_code == 409, response.text
    assert response.json()["code"] == "job_still_active"


# --- BUG-11 / BUG-12: quota is visible in preflight, the sweep is not created ---


async def test_quota_is_visible_in_preflight_and_blocks_a_sweep_outright(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    from app.db.session import session_scope
    from app.models.sweep import HyperparameterSweep
    from sqlalchemy import func, select

    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    base_model_id = str(seeded["base_model_id"])
    config = {"max_seq_length": 512, "num_epochs": 1}
    name = f"kota-sweep-{uuid.uuid4().hex[:6]}"
    await _governance(client, admin_headers, project_id, quota_gpu_hours_month=0)
    try:
        preflight = (
            await client.post(
                "/api/v1/training/preflight",
                json={
                    "project_id": project_id,
                    "template_key": "llm-sft-lora",
                    "config": config,
                    "dataset_version_id": version_id,
                    "base_model_id": base_model_id,
                },
                headers=researcher_headers,
            )
        ).json()
        assert preflight["can_queue"] is False
        assert "quota_exceeded" in {issue["code"] for issue in preflight["issues"]}

        sweep = await client.post(
            "/api/v1/training/sweeps",
            json={
                "project_id": project_id,
                "name": name,
                "template_key": "llm-sft-lora",
                "base_config": config,
                "search_space": {"lora_r": [8, 16]},
                "dataset_version_id": version_id,
                "base_model_id": base_model_id,
                "metric_key": "eval/loss",
                "tokenization_preview_fingerprint": preview_fingerprint(
                    config, version_id, base_model_id
                ),
            },
            headers=researcher_headers,
        )
        assert sweep.status_code == 409, sweep.text
        assert sweep.json()["code"] == "quota_exceeded"
        async with session_scope() as db_session:
            count = (
                await db_session.execute(
                    select(func.count(HyperparameterSweep.id)).where(
                        HyperparameterSweep.name == name
                    )
                )
            ).scalar_one()
        assert count == 0, "a sweep that will never run must not be saved"
    finally:
        await _governance(client, admin_headers, project_id)


# --- BUG-19 / BUG-18: a trial exceeding VRAM is rejected, the other runs --------


class _EightGbCudaNode:
    """The node taking the job: 8 GB CUDA (with bitsandbytes). Capacity comes from the node."""

    def __init__(self) -> None:
        self.id = uuid.uuid4()
        self.backend = "cuda"
        self.gpu_model = "NVIDIA Test 8GB"
        self.vram_total_mb = 8188
        self.unified_memory = False


async def test_one_oversized_trial_does_not_sink_the_whole_sweep(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Capacity comes from the memory of the node taking the job (else the active profile).
    # If the node is not pinned, the test depends on the host agent of the machine it runs
    # on (e.g. 36 GB unified memory) or on a node left behind by earlier tests.
    from app.services import nodes, training_jobs

    async def fake_current_node(_session: Any) -> _EightGbCudaNode:
        return _EightGbCudaNode()

    monkeypatch.setattr(training_jobs, "_current_node", fake_current_node)
    monkeypatch.setattr(nodes, "current_node", fake_current_node)
    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    mistral = await _model_id("mistral-7b-instruct-v0.3")
    # Checkpointing on (platform default): 256 tokens fit in ~6.3 GB,
    # 4096 tokens do not fit in ~10 GB. It used to be written as off, and 256
    # tokens fit only because the fictional "measurement" in the catalogue
    # pulled the estimate down.
    base_config = {
        "quantization": "4bit-nf4",
        "per_device_batch_size": 1,
        "gradient_checkpointing": True,
        "num_epochs": 1,
    }
    fingerprint = preview_fingerprint(base_config, version_id, mistral)
    body = {
        "project_id": project_id,
        "name": f"vram-sweep-{uuid.uuid4().hex[:6]}",
        "template_key": "llm-sft-lora",
        "base_config": base_config,
        "search_space": {"max_seq_length": [256, 4096]},
        "dataset_version_id": version_id,
        "base_model_id": mistral,
        "metric_key": "eval/loss",
        "tokenization_preview_fingerprint": fingerprint,
    }
    response = await client.post("/api/v1/training/sweeps", json=body, headers=researcher_headers)
    assert response.status_code == 201, response.text
    sweep = response.json()
    assert sweep["requested_trials"] == 2
    assert sweep["queued_trials"] == 1
    detail = (
        await client.get(f"/api/v1/training/sweeps/{sweep['id']}", headers=researcher_headers)
    ).json()
    rejected = detail["summary"]["reproduction"]["rejected"]
    assert len(rejected) == 1
    assert rejected[0]["overrides"] == {"max_seq_length": 4096}
    assert rejected[0]["code"] == "preflight_failed"
    assert "vram_exceeded" in {issue["code"] for issue in rejected[0]["issues"]}
    assert detail["status"] == "running"

    # The only trial is cancelled while queued: the sweep reaches a verdict (BUG-18).
    trial = detail["summary"]["trials"][0]
    cancelled = await client.post(
        f"/api/v1/training/jobs/{trial['job_id']}/cancel",
        json={"reason": "test"},
        headers=researcher_headers,
    )
    assert cancelled.status_code == 200, cancelled.text
    after = (
        await client.get(f"/api/v1/training/sweeps/{sweep['id']}", headers=researcher_headers)
    ).json()
    assert after["status"] == "failed"
    from app.db.session import session_scope
    from app.models.sweep import HyperparameterSweep
    from sqlalchemy import select

    async with session_scope() as db_session:
        finished = (
            await db_session.execute(
                select(HyperparameterSweep.finished_at).where(
                    HyperparameterSweep.id == uuid.UUID(sweep["id"])
                )
            )
        ).scalar_one()
    assert finished is not None

    # A sweep none of whose trials can run is not created.
    none_fit = await client.post(
        "/api/v1/training/sweeps",
        json={**body, "name": f"{body['name']}-yok", "search_space": {"max_seq_length": [4096]}},
        headers=researcher_headers,
    )
    assert none_fit.status_code == 409, none_fit.text
    assert none_fit.json()["code"] == "sweep_no_viable_trials"
    assert none_fit.json()["detail"]["rejected"][0]["code"] == "preflight_failed"


def test_a_sweep_is_decided_only_when_every_trial_is() -> None:
    from app.services.sweeps import final_sweep_status

    assert final_sweep_status(["completed", "running"]) is None
    assert final_sweep_status(["completed", "orphaned"]) is None
    assert final_sweep_status(["completed", "failed"]) == "completed"
    assert final_sweep_status(["failed", "cancelled"]) == "failed"
    assert final_sweep_status([]) is None


# --- BUG-3 / BUG-23 / BUG-2 / BUG-9 / BUG-22: preflight -----------------------


async def test_preflight_refuses_what_cannot_train(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)

    eval_only = (
        await client.post(
            "/api/v1/training/preflight",
            json={"project_id": project_id, "template_key": "evaluation-only", "config": {}},
            headers=researcher_headers,
        )
    ).json()
    assert eval_only["can_queue"] is False
    assert "template_not_trainable" in {i["code"] for i in eval_only["issues"]}
    created = await client.post(
        "/api/v1/training/jobs",
        json={
            "project_id": project_id,
            "name": "eval-only",
            "template_key": "evaluation-only",
            "config": {},
        },
        headers=researcher_headers,
    )
    assert created.status_code == 422
    assert created.json()["code"] == "template_not_trainable"

    encoder = await _model_id("bert-base-turkish-cased")
    mismatch = (
        await client.post(
            "/api/v1/training/preflight",
            json={
                "project_id": project_id,
                "template_key": "llm-sft-lora",
                "config": {"quantization": "none", "optim": "adamw_torch"},
                "dataset_version_id": version_id,
                "base_model_id": encoder,
            },
            headers=researcher_headers,
        )
    ).json()
    assert mismatch["can_queue"] is False
    assert "model_template_mismatch" in {i["code"] for i in mismatch["issues"]}


async def test_full_finetune_vram_counts_every_parameter(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.model import BaseModelCatalog
    from sqlalchemy import select

    project_id = str(seeded["project_id"])
    rows = [
        {"text": f"ornek metin {i} {'saldiri' if i % 2 else 'normal'}", "label": ["a", "b"][i % 2]}
        for i in range(40)
    ]
    version_id = await _dataset(
        client,
        researcher_headers,
        project_id,
        task_type="text-classification",
        dataset_format="text-classification",
        rows=rows,
    )
    encoder = await _model_id("bert-base-turkish-cased")
    async with session_scope() as db_session:
        params, hidden, layers, vocab = (
            await db_session.execute(
                select(
                    BaseModelCatalog.param_count,
                    BaseModelCatalog.hidden_size,
                    BaseModelCatalog.num_layers,
                    BaseModelCatalog.vocab_size,
                ).where(BaseModelCatalog.id == uuid.UUID(encoder))
            )
        ).one()
    result = (
        await client.post(
            "/api/v1/training/preflight",
            json={
                "project_id": project_id,
                "template_key": "text-classification",
                "config": {"max_seq_length": 64, "per_device_batch_size": 16},
                "dataset_version_id": version_id,
                "base_model_id": encoder,
            },
            headers=researcher_headers,
        )
    ).json()
    breakdown = result["vram"]["breakdown"]
    expected_min_mb = params * (4 + 8) / (1024 * 1024)
    assert breakdown["gradients_mb"] + breakdown["optimizer_state_mb"] >= expected_min_mb * 0.99
    assert result["vram"]["full_finetune"] is True
    # Encoders have no vocabulary-sized logits: the activation does not exceed the
    # formula without logits and without checkpointing (with logits this model would
    # need 1024 tokens x vocab x 12 bytes ~390 MB more). A fixed "< 200 MB" used to be
    # expected; that limit was based on an old coefficient, not a measurement.
    from app.services.vram import ModelShape, _activation_mb

    shape = ModelShape(param_count=params, hidden_size=hidden, num_layers=layers, vocab_size=vocab)
    without_logits = _activation_mb(
        shape, batch_size=16, seq_len=64, gradient_checkpointing=False, vocab_logits=False
    )
    assert breakdown["activations_mb"] <= without_logits + 1


async def test_sft_format_comes_from_the_registered_dataset(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    project_id = str(seeded["project_id"])
    rows = [
        {
            "messages": [
                {"role": "user", "content": f"soru {i}"},
                {"role": "assistant", "content": f"cevap {i} icin aciklama"},
            ]
        }
        for i in range(30)
    ]
    version_id = await _dataset(
        client,
        researcher_headers,
        project_id,
        task_type="llm-sft",
        dataset_format="messages",
        rows=rows,
    )
    base = {
        "project_id": project_id,
        "template_key": "llm-sft-lora",
        "dataset_version_id": version_id,
        "base_model_id": str(seeded["base_model_id"]),
    }
    resolved = (
        await client.post(
            "/api/v1/training/preflight",
            json={**base, "config": {"max_seq_length": 512}},
            headers=researcher_headers,
        )
    ).json()
    assert resolved["resolved_config"]["dataset_format"] == "messages"
    assert "dataset_format_config_mismatch" not in {i["code"] for i in resolved["issues"]}

    preview = (
        await client.post(
            "/api/v1/training/run-preview",
            json={**base, "config": {"max_seq_length": 512}},
            headers=researcher_headers,
        )
    ).json()
    assert preview["config_json"]["config"]["dataset_format"] == "messages"
    assert preview["container"]["queue"] == "gpu"

    conflict = (
        await client.post(
            "/api/v1/training/preflight",
            json={**base, "config": {"max_seq_length": 512, "dataset_format": "instruction"}},
            headers=researcher_headers,
        )
    ).json()
    assert conflict["can_queue"] is False
    assert "dataset_format_config_mismatch" in {i["code"] for i in conflict["issues"]}


async def test_early_stopping_without_validation_is_refused_in_preflight(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.dataset import DatasetVersion
    from sqlalchemy import select

    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    async with session_scope() as db_session:
        version = (
            await db_session.execute(
                select(DatasetVersion).where(DatasetVersion.id == uuid.UUID(version_id))
            )
        ).scalar_one()
        stats = dict(version.stats_json or {})
        split = dict(stats.get("split") or {})
        split["counts"] = {**(split.get("counts") or {}), "validation": 0}
        stats["split"] = split
        version.stats_json = stats

    result = (
        await client.post(
            "/api/v1/training/preflight",
            json={
                "project_id": project_id,
                "template_key": "llm-sft-lora",
                "config": {"max_seq_length": 512, "early_stopping_patience": 2},
                "dataset_version_id": version_id,
                "base_model_id": str(seeded["base_model_id"]),
            },
            headers=researcher_headers,
        )
    ).json()
    assert result["can_queue"] is False
    issue = next(i for i in result["issues"] if i["code"] == "early_stopping_without_validation")
    assert issue["fix"] == {"early_stopping_patience": 0}


# --- BUG-20 / S15: the runner's verdict -----------------------------------------


async def test_the_scripts_own_error_message_reaches_the_job(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.compute.base import EXIT_CODE_TO_ERROR, RunOutcome
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.training import JobEvent, TrainingJob
    from app.workers.runner import _record_outcome
    from sqlalchemy import select

    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    job = await _create_job(
        client, researcher_headers, project_id, version_id, str(seeded["base_model_id"])
    )
    job_id, run_id, node_id = await _running_job_with_run(job["id"])
    message = "KeyError: \"The metric_for_best_model ... 'eval_f1_micro' ... not found\""
    async with session_scope() as db_session:
        db_session.add(
            JobEvent(
                job_id=job_id,
                run_id=run_id,
                ts=utcnow(),
                type="error",
                payload_json={"type": "error", "code": "runtime", "detail": {"message": message}},
            )
        )
    code, generic = EXIT_CODE_TO_ERROR[1]
    status, _ = await _record_outcome(
        job_id, run_id, node_id, RunOutcome(exit_code=1, error_code=code, error_message=generic)
    )
    assert status == "failed"
    async with session_scope() as db_session:
        row = (
            await db_session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
        ).scalar_one()
    assert row.error_code == "runtime"
    assert "eval_f1_micro" in (row.error_message or "")
    assert generic not in (row.error_message or "")


async def test_a_job_wrongly_marked_orphaned_can_still_complete(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """S15: the verdict could not be written because `ORPHANED -> COMPLETED` was forbidden."""
    from app.compute.base import RunOutcome
    from app.db.session import session_scope
    from app.models.training import JobEvent, TrainingJob
    from app.workers.runner import _record_outcome
    from sqlalchemy import select

    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    job = await _create_job(
        client, researcher_headers, project_id, version_id, str(seeded["base_model_id"])
    )
    job_id, run_id, node_id = await _running_job_with_run(job["id"], status="orphaned")
    async with session_scope() as db_session:
        row = (
            await db_session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
        ).scalar_one()
        row.error_code = "orphaned"
        row.error_message = "Worker heartbeat'i kesildi."

    status, _ = await _record_outcome(job_id, run_id, node_id, RunOutcome(exit_code=0))
    assert status == "completed"
    async with session_scope() as db_session:
        row = (
            await db_session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
        ).scalar_one()
        events = list(
            (await db_session.execute(select(JobEvent).where(JobEvent.job_id == job_id))).scalars()
        )
    assert row.error_code is None and row.error_message is None
    assert row.finished_at is not None
    assert any(
        (event.payload_json or {}).get("reason") == "reclaimed_from_orphaned" for event in events
    )


async def test_a_heartbeat_reclaims_a_job_the_sweeper_gave_up_on(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.enums import JobStatus
    from app.models.training import TrainingJob
    from app.workers.runner import _touch_heartbeat
    from sqlalchemy import select

    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    job = await _create_job(
        client, researcher_headers, project_id, version_id, str(seeded["base_model_id"])
    )
    job_id, run_id, node_id = await _running_job_with_run(job["id"], status="orphaned")
    await _touch_heartbeat(run_id, node_id, reclaim_as=JobStatus.RUNNING)
    async with session_scope() as db_session:
        row = (
            await db_session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
        ).scalar_one()
    assert row.status == "running"
    assert row.finished_at is None


# --- S15: `queued` jobs dropped by arq ------------------------------------------


async def test_a_queued_job_lost_by_the_broker_is_requeued_once_then_failed(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.training import JobEvent, TrainingJob
    from app.services.orphan import (
        QUEUED_LOST_GRACE_SECONDS,
        REQUEUE_REASON,
        _training_jobs_in_broker,
        sweep_lost_queued_jobs,
    )
    from app.services.queue import QUEUE_GPU, get_arq
    from sqlalchemy import select

    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    job = await _create_job(
        client, researcher_headers, project_id, version_id, str(seeded["base_model_id"])
    )
    job_id = uuid.UUID(job["id"])

    async def forget_in_broker() -> None:
        from app.services.queue import job_deserializer
        from arq.constants import job_key_prefix
        from arq.jobs import deserialize_job

        pool = await get_arq(QUEUE_GPU)
        for member in await pool.zrange(QUEUE_GPU, 0, -1):
            key = member.decode() if isinstance(member, bytes) else str(member)
            raw = await pool.get(job_key_prefix + key)
            if raw and str(deserialize_job(raw, deserializer=job_deserializer).args[0]) == str(
                job_id
            ):
                await pool.zrem(QUEUE_GPU, key)
                await pool.delete(job_key_prefix + key)

    async def age() -> None:
        async with session_scope() as db_session:
            row = (
                await db_session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
            ).scalar_one()
            row.queued_at = utcnow() - timedelta(seconds=QUEUED_LOST_GRACE_SECONDS + 60)

    # It HAS A RECORD in the queue: not touched.
    await age()
    assert str(job_id) in (await _training_jobs_in_broker() or set())
    await sweep_lost_queued_jobs()
    async with session_scope() as db_session:
        events = list(
            (await db_session.execute(select(JobEvent).where(JobEvent.job_id == job_id))).scalars()
        )
    assert not any((e.payload_json or {}).get("reason") == REQUEUE_REASON for e in events)

    # The record is lost: requeued once.
    await forget_in_broker()
    await sweep_lost_queued_jobs()
    assert str(job_id) in (await _training_jobs_in_broker() or set())

    # Lost again: the job becomes `failed` (infrastructure), the reason is written.
    await forget_in_broker()
    await age()
    await sweep_lost_queued_jobs()
    async with session_scope() as db_session:
        row = (
            await db_session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
        ).scalar_one()
    assert row.status == "failed"
    assert row.error_code == "infrastructure"


# --- BUG-24: the log tail is not lost -----------------------------------------


class _SlowLogProvider:
    """Fake provider that yields lines in pieces and then finishes (log stream only)."""

    def __init__(self, lines: list[str], *, pause_after: int | None = None) -> None:
        self.lines = lines
        self.pause_after = pause_after
        self.release = asyncio.Event()

    async def stream_logs(self, container_id: str) -> Any:
        for index, line in enumerate(self.lines):
            if self.pause_after is not None and index == self.pause_after:
                await self.release.wait()
            await asyncio.sleep(0)
            yield line


async def _log_count(run_id: Any) -> int:
    from app.db.session import session_scope
    from app.models.training import TrainingLog
    from sqlalchemy import func, select

    async with session_scope() as db_session:
        return int(
            (
                await db_session.execute(
                    select(func.count(TrainingLog.id)).where(TrainingLog.run_id == run_id)
                )
            ).scalar_one()
        )


async def test_every_log_line_is_kept_including_the_tail(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.workers.runner import LOG_FLUSH_SECONDS, _drain_logs, _pump_logs

    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    job = await _create_job(
        client, researcher_headers, project_id, version_id, str(seeded["base_model_id"])
    )
    job_id, run_id, _ = await _running_job_with_run(job["id"])

    lines = [f"satir {i}" for i in range(43)] + ["[INFO] stage: done"]
    provider = _SlowLogProvider(lines, pause_after=3)
    task = asyncio.create_task(_pump_logs(provider, "c", run_id, job_id))  # type: ignore[arg-type]
    # 3 lines, the stream waits: written within LOG_FLUSH_SECONDS without waiting for a full batch.
    await asyncio.sleep(LOG_FLUSH_SECONDS + 1.0)
    assert await _log_count(run_id) == 3
    provider.release.set()
    await _drain_logs(task)
    assert await _log_count(run_id) == len(lines), "the last (<20) lines were lost"


def test_a_repeated_line_is_kept_a_few_times_then_summarised() -> None:
    from app.workers.runner import LOG_REPEAT_LIMIT, RepeatedLines

    repeats = RepeatedLines()
    spam = "MatMul8bitLt: inputs will be cast from torch.float32 to float16 during quantization"
    kept = [line for line in [spam] * 1000 + ["{'loss': 0.5}", spam + "  "] if repeats.admit(line)]
    assert kept == [spam] * LOG_REPEAT_LIMIT + ["{'loss': 0.5}"], (
        "a whitespace difference counts as the same line"
    )
    (summary,) = repeats.summary()
    assert f"{1000 - LOG_REPEAT_LIMIT + 1} more times" in summary and spam in summary
    assert repeats.summary() == [], "the summary is written once"


async def test_a_flood_of_identical_lines_is_written_once_summarised(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Live: 8-bit QLoRA printed 235 thousand identical warning lines, the job became `orphaned`."""
    from app.workers.runner import LOG_REPEAT_LIMIT, _drain_logs, _pump_logs

    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    job = await _create_job(
        client, researcher_headers, project_id, version_id, str(seeded["base_model_id"])
    )
    job_id, run_id, _ = await _running_job_with_run(job["id"])
    spam = "MatMul8bitLt: inputs will be cast from torch.float32 to float16 during quantization"
    lines = ["[INFO] stage: training"] + [spam] * 5000 + ["[INFO] stage: done"]
    task = asyncio.create_task(_pump_logs(_SlowLogProvider(lines), "c", run_id, job_id))  # type: ignore[arg-type]
    await _drain_logs(task)
    # Two stage lines + warnings up to the limit + a single summary line.
    assert await _log_count(run_id) == 2 + LOG_REPEAT_LIMIT + 1


# --- BUG-14: the retention policy does not delete a checkpoint in use ----------


async def test_retention_never_deletes_the_checkpoint_the_run_uses(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.outputs import Checkpoint
    from app.models.training import TrainingJob, TrainingRun
    from app.services import retention
    from sqlalchemy import select

    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    job = await _create_job(
        client, researcher_headers, project_id, version_id, str(seeded["base_model_id"])
    )
    job_id, run_id, _ = await _running_job_with_run(job["id"])
    async with session_scope() as db_session:
        row = (
            await db_session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
        ).scalar_one()
        row.config_json = {**row.config_json, "retention": {"keep_best_n": 0, "keep_last_n": 1}}
        best = None
        for step, value in ((2, 0.4), (4, 0.9), (6, 0.8)):
            checkpoint = Checkpoint(
                run_id=run_id,
                step=step,
                s3_prefix=f"runs/{run_id}/checkpoints/step-{step}",
                size_bytes=1,
                metric_key="eval_f1_macro",
                metric_value=value,
                manifest_json={},
            )
            db_session.add(checkpoint)
            await db_session.flush()
            if step == 4:
                best = checkpoint.id
        run = (
            await db_session.execute(select(TrainingRun).where(TrainingRun.id == run_id))
        ).scalar_one()
        run.best_checkpoint_id = best
        await retention.apply_retention(db_session, run, row)
        alive = {
            c.step
            for c in (
                await db_session.execute(select(Checkpoint).where(Checkpoint.run_id == run_id))
            ).scalars()
            if c.deleted_at is None
        }
    # The last (6) stays by policy, the best (4) because it is the source of the model version.
    assert alive == {4, 6}


# --- BUG-10: preflight reads `init_from_model_version_id` ------------------------


async def test_preflight_reads_the_init_from_version(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    result = (
        await client.post(
            "/api/v1/training/preflight",
            json={
                "project_id": project_id,
                "template_key": "llm-sft-lora",
                "config": {"max_seq_length": 512},
                "dataset_version_id": version_id,
                "base_model_id": str(seeded["base_model_id"]),
                "init_from_model_version_id": str(uuid.uuid4()),
            },
            headers=researcher_headers,
        )
    ).json()
    issue = next(i for i in result["issues"] if i["field"] == "init_from_model_version_id")
    assert issue["code"] == "model_version_not_found"
    assert result["can_queue"] is False


async def test_multi_label_data_is_refused_for_single_label_training(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """A single-label training turns the list into a dict key and crashes with KeyError."""
    project_id = str(seeded["project_id"])
    rows = [
        {
            "text": f"ornek olay raporu {i} {'saldiri' if i % 2 else 'normal'}",
            "label": ["kimlik_avi", "acil"] if i % 3 == 0 else ["a", "b"][i % 2],
        }
        for i in range(40)
    ]
    version_id = await _dataset(
        client,
        researcher_headers,
        project_id,
        task_type="text-classification",
        dataset_format="text-classification",
        rows=rows,
    )
    encoder = await _model_id("bert-base-turkish-cased")

    async def preflight(problem_type: str) -> dict[str, Any]:
        response = await client.post(
            "/api/v1/training/preflight",
            json={
                "project_id": project_id,
                "template_key": "text-classification",
                "config": {"max_seq_length": 64, "problem_type": problem_type},
                "dataset_version_id": version_id,
                "base_model_id": encoder,
            },
            headers=researcher_headers,
        )
        assert response.status_code == 200, response.text
        return response.json()

    single = await preflight("single_label")
    issue = next(i for i in single["issues"] if i["code"] == "multi_label_data")
    assert single["can_queue"] is False
    assert issue["severity"] == "error"
    assert issue["field"] == "problem_type"
    assert issue["fix"] == {"problem_type": "multi_label"}
    assert issue["detail"] == {"multi_label_rows": 14}

    multi = await preflight("multi_label")
    assert "multi_label_data" not in {i["code"] for i in multi["issues"]}
