"""Training core integration tests (Phase 3 acceptance criteria)."""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

ROWS = [
    {
        "instruction": f"Ornek talimat {i}",
        "input": None,
        "output": f"Ornek cevap {i} icin aciklama metni.",
    }
    for i in range(40)
]


async def _ready_dataset(client: Any, headers: dict[str, str], project_id: str) -> str:
    from app.services.dataset_pipeline import process_version

    created = await client.post(
        "/api/v1/datasets",
        json={
            "project_id": project_id,
            "name": f"training-{uuid.uuid4().hex[:6]}",
            "modality": "text",
            "task_type": "llm-sft",
            "dataset_format": "instruction",
            "classification": "internal",
        },
        headers=headers,
    )
    version_id = created.json()["latest_version"]["id"]
    content = "\n".join(json.dumps(row, ensure_ascii=False) for row in ROWS) + "\n"
    await client.post(
        f"/api/v1/dataset-versions/{version_id}/files",
        files={"file": ("d.jsonl", content.encode(), "application/x-ndjson")},
        data={"role": "raw"},
        headers=headers,
    )
    await client.post(
        f"/api/v1/dataset-versions/{version_id}/validate",
        json={"leakage_threshold": 0.8},
        headers=headers,
    )
    result = await process_version(uuid.UUID(version_id))
    assert result["status"] == "ready", result
    return version_id


def preview_fingerprint(
    config: dict[str, Any], version_id: str, base_model_id: str, dataset_format: str = "instruction"
) -> str:
    """The fingerprint the preview endpoint produces for this request (verified on the server)."""
    from app.services.training_jobs import preview_fingerprint_for_request

    return preview_fingerprint_for_request(
        template_key="llm-sft-lora",
        raw_config=config,
        dataset_version_id=uuid.UUID(version_id),
        base_model_id=uuid.UUID(base_model_id),
        dataset_format=dataset_format,
    )


async def _create_job(
    client: Any, headers: dict[str, str], project_id: str, version_id: str, base_model_id: str
) -> dict[str, Any]:
    config = {"max_seq_length": 512, "num_epochs": 1}
    response = await client.post(
        "/api/v1/training/jobs",
        json={
            "project_id": project_id,
            "name": f"job-{uuid.uuid4().hex[:6]}",
            "template_key": "llm-sft-lora",
            "config": config,
            "dataset_version_id": version_id,
            "base_model_id": base_model_id,
            "tokenization_preview_fingerprint": preview_fingerprint(
                config, version_id, base_model_id
            ),
        },
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return response.json()


async def test_templates_endpoint_exposes_schema(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    response = await client.get("/api/v1/templates", headers=researcher_headers)
    assert response.status_code == 200
    templates = {item["key"]: item for item in response.json()}
    assert "llm-sft-lora" in templates
    assert templates["llm-sft-lora"]["requires_tokenization_preview"] is True
    schema = templates["llm-sft-lora"]["config_schema"]["properties"]
    assert schema["max_seq_length"]["maximum"] == 1_048_576


async def test_oversized_config_is_not_queued(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Phase 3 acceptance 4: a configuration that exceeds capacity is NOT queued."""
    from app.db.session import session_scope
    from app.models.model import BaseModelCatalog
    from sqlalchemy import select

    async with session_scope() as db_session:
        big_model = (
            await db_session.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.key == "mistral-7b-instruct-v0.3")
            )
        ).scalar_one()
        big_model_id = str(big_model.id)

    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)

    preflight = await client.post(
        "/api/v1/training/preflight",
        json={
            "project_id": project_id,
            "template_key": "llm-sft-lora",
            "config": {
                "quantization": "none",
                "max_seq_length": 4096,
                "per_device_batch_size": 4,
                "gradient_accumulation_steps": 2,
                "gradient_checkpointing": False,
            },
            "dataset_version_id": version_id,
            "base_model_id": big_model_id,
        },
        headers=researcher_headers,
    )
    body = preflight.json()
    assert body["can_queue"] is False
    assert body["vram"]["zone"] == "red"
    # A concrete suggestion is offered (Section 8.1).
    suggestions = {s["code"]: s for s in body["vram"]["suggestions"]}
    assert {"use_4bit", "reduce_batch"} <= set(suggestions)
    # "Apply" in the gauge writes this patch: the effective batch (4 x 2) is kept.
    assert suggestions["reduce_batch"]["fix"] == {
        "per_device_batch_size": 1,
        "gradient_accumulation_steps": 8,
    }
    assert suggestions["use_4bit"]["fix"] == {"quantization": "4bit-nf4"}

    blocked = await client.post(
        "/api/v1/training/jobs",
        json={
            "project_id": project_id,
            "name": "asiri-konfig",
            "template_key": "llm-sft-lora",
            "config": {
                "quantization": "none",
                "max_seq_length": 4096,
                "per_device_batch_size": 4,
                "gradient_checkpointing": False,
            },
            "dataset_version_id": version_id,
            "base_model_id": big_model_id,
            "tokenization_preview_fingerprint": "onaylandi",
        },
        headers=researcher_headers,
    )
    assert blocked.status_code == 409
    assert blocked.json()["code"] == "preflight_failed"


async def test_cancel_and_resume_flow(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    live_server: str,
) -> None:
    """Phase 3 acceptance 2-3: cancel -> checkpoint -> resume from the checkpoint."""
    from app.workers.runner import run_training_job

    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    job = await _create_job(
        client, researcher_headers, project_id, version_id, str(seeded["base_model_id"])
    )

    async def cancel_soon() -> None:
        await asyncio.sleep(1.2)
        response = await client.post(
            f"/api/v1/training/jobs/{job['id']}/cancel",
            json={"reason": "test iptali"},
            headers=researcher_headers,
        )
        assert response.status_code == 200

    canceller = asyncio.create_task(cancel_soon())
    outcome = await run_training_job({}, job["id"])
    await canceller

    assert outcome["status"] == "cancelled", outcome

    detail = (
        await client.get(f"/api/v1/training/jobs/{job['id']}", headers=researcher_headers)
    ).json()
    assert detail["status"] == "cancelled"
    run_id = detail["run"]["id"]

    checkpoints = (
        await client.get(f"/api/v1/runs/{run_id}/checkpoints", headers=researcher_headers)
    ).json()
    assert len(checkpoints) >= 1, "A checkpoint must be written after cancel"

    resumed = await client.post(
        f"/api/v1/training/jobs/{job['id']}/resume",
        json={},
        headers=researcher_headers,
    )
    assert resumed.status_code == 201, resumed.text
    resumed_job = resumed.json()
    assert resumed_job["status"] == "queued"
    # A resume job is NOT a "reduced retry after OOM" (BUG-8): when that field was
    # set the list showed an "auto-reduced" badge.
    assert resumed_job["retry_of_job_id"] is None
    assert "resumed" in resumed_job["tags"]

    # A second resume job from the same checkpoint is not opened (BUG-7): a double
    # click must not run the same training twice.
    duplicate = await client.post(
        f"/api/v1/training/jobs/{job['id']}/resume",
        json={},
        headers=researcher_headers,
    )
    assert duplicate.status_code == 409, duplicate.text
    assert duplicate.json()["code"] == "resume_already_active"

    resumed_outcome = await run_training_job({}, resumed_job["id"])
    assert resumed_outcome["status"] == "completed", resumed_outcome


async def test_orphan_detection_and_resume_offer(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Phase 3 acceptance 5: stale heartbeat -> orphaned and a resume suggestion."""
    from datetime import timedelta

    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.enums import JobStatus
    from app.models.training import TrainingJob, TrainingRun
    from app.services.orphan import sweep_orphaned_jobs
    from sqlalchemy import select

    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    job = await _create_job(
        client, researcher_headers, project_id, version_id, str(seeded["base_model_id"])
    )

    # Set up the scenario where the worker died while running: running + stale heartbeat.
    async with session_scope() as db_session:
        row = (
            await db_session.execute(
                select(TrainingJob).where(TrainingJob.id == uuid.UUID(job["id"]))
            )
        ).scalar_one()
        row.status = str(JobStatus.RUNNING)
        row.started_at = utcnow() - timedelta(minutes=30)
        run = TrainingRun(
            job_id=row.id,
            project_id=row.project_id,
            seed=42,
            is_mock=True,
            last_heartbeat_at=utcnow() - timedelta(minutes=10),
        )
        db_session.add(run)

    swept = await sweep_orphaned_jobs()
    assert swept >= 1

    detail = (
        await client.get(f"/api/v1/training/jobs/{job['id']}", headers=researcher_headers)
    ).json()
    assert detail["status"] == "orphaned"
    assert detail["error_code"] == "orphaned"
    assert "checkpoint" in (detail["error_message"] or "")

    orphans = (
        await client.get("/api/v1/infrastructure/orphans", headers=researcher_headers)
    ).json()
    assert any(item["job_id"] == job["id"] for item in orphans)

    # An orphaned job can be cancelled and drops off the list; then it can be deleted. Cancel
    # used to not change the status and delete said "cancel it first" (Spark, 2026-10-15).
    cancelled = await client.post(
        f"/api/v1/training/jobs/{job['id']}/cancel",
        json={"reason": "artik gerekmiyor"},
        headers=researcher_headers,
    )
    assert cancelled.status_code == 200 and cancelled.json()["status"] == "cancelled"
    orphans = (
        await client.get("/api/v1/infrastructure/orphans", headers=researcher_headers)
    ).json()
    assert not any(item["job_id"] == job["id"] for item in orphans)


async def test_oom_triggers_single_downscaled_retry(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Section 8.3: a retry reduced automatically ONCE after OOM."""
    from app.db.session import session_scope
    from app.models.training import TrainingJob
    from app.services.training_jobs import create_downscaled_retry
    from sqlalchemy import select

    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    job = await _create_job(
        client, researcher_headers, project_id, version_id, str(seeded["base_model_id"])
    )

    async with session_scope() as db_session:
        row = (
            await db_session.execute(
                select(TrainingJob).where(TrainingJob.id == uuid.UUID(job["id"]))
            )
        ).scalar_one()
        row.config_json = {
            **row.config_json,
            "per_device_batch_size": 4,
            "gradient_accumulation_steps": 4,
        }
        retry = await create_downscaled_retry(db_session, row)
        assert retry is not None
        assert retry.config_json["per_device_batch_size"] == 2
        assert retry.config_json["gradient_accumulation_steps"] == 8
        assert "auto-downscaled" in retry.tags
        # The memory ledger must know how much the retry asks for (the source's estimate).
        assert retry.estimated_vram_mb == row.estimated_vram_mb
        retry_id = retry.id

    # Not tried a second time: no retry of a retry is created.
    async with session_scope() as db_session:
        retry_row = (
            await db_session.execute(select(TrainingJob).where(TrainingJob.id == retry_id))
        ).scalar_one()
        assert await create_downscaled_retry(db_session, retry_row) is None


async def test_queue_endpoint_reports_disk_and_concurrency(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    response = await client.get("/api/v1/queue", headers=researcher_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["gpu_concurrency"] == 1
    assert "used_percent" in body["disk"]
