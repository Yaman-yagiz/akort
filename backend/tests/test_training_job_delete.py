"""Deleting a finished training: with its runs, metrics, files and empty model record.

Previously a training could not be deleted: a cancelled broken training (with
NaN losses, "hukuk veri seti egitim") also left its dataset undeletable
(dataset deletion preserves lineage while a training uses the version).
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


async def _job(
    project_id: Any, *, status: str = "cancelled", with_model: bool = True
) -> dict[str, Any]:
    from app.core.config import settings
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.model import FineTunedModel
    from app.models.outputs import Checkpoint
    from app.models.training import TrainingJob, TrainingMetric, TrainingRun
    from app.services import storage

    async with session_scope() as session:
        model = None
        if with_model:
            model = FineTunedModel(
                project_id=project_id,
                name=f"silinecek-{uuid.uuid4().hex[:6]}",
                task_type="llm-sft",
            )
            session.add(model)
            await session.flush()
        job = TrainingJob(
            project_id=project_id,
            name=f"silinecek-egitim-{uuid.uuid4().hex[:6]}",
            template_key="llm-sft-lora",
            config_json={"seed": 42},
            status=status,
            stage="done",
            provider_kind="local-process",
            fine_tuned_model_id=model.id if model else None,
        )
        session.add(job)
        await session.flush()
        run = TrainingRun(job_id=job.id, project_id=project_id, seed=42)
        session.add(run)
        await session.flush()
        checkpoint = Checkpoint(
            run_id=run.id, step=50, s3_prefix=f"runs/{run.id}/checkpoints/checkpoint-50"
        )
        session.add(checkpoint)
        session.add(TrainingMetric(run_id=run.id, step=5, key="train/loss", value=1.2, ts=utcnow()))
        await session.flush()
        ids = {
            "job_id": job.id,
            "name": job.name,
            "run_id": run.id,
            "checkpoint_id": checkpoint.id,
            "model_id": model.id if model else None,
        }
    bucket = settings.s3_bucket_artifacts
    await storage.put_bytes(bucket, f"runs/{ids['run_id']}/logs/run.jsonl", b"{}\n")
    await storage.put_bytes(
        bucket, f"runs/{ids['run_id']}/checkpoints/checkpoint-50/adapter.safetensors", b"x"
    )
    return ids


async def test_a_finished_job_goes_with_its_runs_files_and_empty_model(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.model import FineTunedModel
    from app.models.outputs import Checkpoint
    from app.models.training import TrainingJob, TrainingRun
    from app.services import storage

    ids = await _job(seeded["project_id"])
    path = f"/api/v1/training/jobs/{ids['job_id']}/delete"
    forbidden = await client.post(
        path, json={"confirm_name": ids["name"]}, headers=researcher_headers
    )
    assert forbidden.status_code == 403
    mismatch = await client.post(path, json={"confirm_name": "baska"}, headers=admin_headers)
    assert mismatch.status_code == 422 and mismatch.json()["code"] == "confirmation_mismatch"

    deleted = await client.post(
        path, json={"confirm_name": ids["name"], "reason": "NaN kayip"}, headers=admin_headers
    )
    assert deleted.status_code == 200, deleted.text
    assert deleted.json()["runs_deleted"] == 1
    assert deleted.json()["objects_deleted"] == 2
    assert deleted.json()["model_deleted"] == 1

    async with session_scope() as session:
        assert await session.get(TrainingJob, ids["job_id"]) is None
        assert await session.get(TrainingRun, ids["run_id"]) is None
        assert await session.get(Checkpoint, ids["checkpoint_id"]) is None
        assert await session.get(FineTunedModel, ids["model_id"]) is None
    assert not await storage.list_objects(settings.s3_bucket_artifacts, f"runs/{ids['run_id']}/")

    audit = await client.get(
        "/api/v1/audit-logs", params={"action": "training_job.delete"}, headers=admin_headers
    )
    entry = next(r for r in audit.json()["items"] if r["object_id"] == str(ids["job_id"]))
    assert entry["detail"]["name"] == ids["name"] and entry["detail"]["reason"] == "NaN kayip"


async def test_an_active_job_is_kept(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    ids = await _job(seeded["project_id"], status="running")
    refused = await client.post(
        f"/api/v1/training/jobs/{ids['job_id']}/delete",
        json={"confirm_name": ids["name"]},
        headers=admin_headers,
    )
    assert refused.status_code == 409 and refused.json()["code"] == "job_active"


async def test_lineage_keeps_a_job_with_versions_or_evaluated_checkpoints(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.model import ModelVersion

    with_version = await _job(seeded["project_id"])
    async with session_scope() as session:
        session.add(
            ModelVersion(
                fine_tuned_model_id=with_version["model_id"],
                version_no=1,
                source_run_id=with_version["run_id"],
                status="draft",
            )
        )
    refused = await client.post(
        f"/api/v1/training/jobs/{with_version['job_id']}/delete",
        json={"confirm_name": with_version["name"]},
        headers=admin_headers,
    )
    assert refused.status_code == 409
    assert refused.json()["code"] == "job_has_model_versions"


async def test_the_dataset_can_be_deleted_once_its_training_is_gone(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """The real goal: once the broken training is gone, the dataset can be deleted too."""
    from app.db.session import session_scope
    from app.models.training import TrainingJob

    from .test_evaluation_split import _dataset_version

    version_id = await _dataset_version(seeded["project_id"], None)
    ids = await _job(seeded["project_id"], with_model=False)
    async with session_scope() as session:
        job = await session.get(TrainingJob, ids["job_id"])
        assert job is not None
        job.dataset_version_id = version_id
    async with session_scope() as session:
        from app.models.dataset import DatasetVersion

        version = await session.get(DatasetVersion, version_id)
        assert version is not None
        dataset_id = version.dataset_id
    dataset = await client.get(f"/api/v1/datasets/{dataset_id}", headers=admin_headers)
    name = dataset.json()["name"]

    blocked = await client.post(
        f"/api/v1/datasets/{dataset_id}/delete", json={"confirm_name": name}, headers=admin_headers
    )
    assert blocked.status_code == 409

    await client.post(
        f"/api/v1/training/jobs/{ids['job_id']}/delete",
        json={"confirm_name": ids["name"]},
        headers=admin_headers,
    )
    freed = await client.post(
        f"/api/v1/datasets/{dataset_id}/delete", json={"confirm_name": name}, headers=admin_headers
    )
    assert freed.status_code == 200, freed.text
