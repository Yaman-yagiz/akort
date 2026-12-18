"""When a worker dies, an export job must not stay `queued` forever.

This happened live (while verifying these fixes): a worker picked up an export
job, raised `ValueError` with the old code and died without moving it to a
terminal state. The transaction was rolled back, the job stayed `queued` and arq
never dispatched it again.

Worse: the "an export for this version is already running on the same target"
guard kicked in and also blocked the user's RETRY. The target was stuck for good.

Training jobs had this protection (`sweep_orphaned_jobs`); export jobs were out of
scope - the same bug class, in a sibling code path.
"""

from __future__ import annotations

import uuid
from datetime import timedelta
from typing import Any

import pytest
from app.db.base import utcnow

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


async def _make_export(project_id: uuid.UUID, version_id: uuid.UUID, *, age_hours: float):
    from app.db.session import session_scope
    from app.models.enums import ExportStatus
    from app.models.outputs import ExportJob

    async with session_scope() as session:
        job = ExportJob(
            project_id=project_id,
            model_version_id=version_id,
            target="bundle-zip",
            status=str(ExportStatus.QUEUED),
            queued_at=utcnow() - timedelta(hours=age_hours),
        )
        session.add(job)
        await session.flush()
        return job.id


async def _status(export_id: uuid.UUID) -> tuple[str, str | None]:
    from app.db.session import session_scope
    from app.models.outputs import ExportJob
    from sqlalchemy import select

    async with session_scope() as session:
        job = (
            await session.execute(select(ExportJob).where(ExportJob.id == export_id))
        ).scalar_one()
        return job.status, job.error_message


@pytest.fixture
async def version_id(seeded: dict[str, Any]) -> uuid.UUID:
    from app.db.session import session_scope
    from app.models.model import FineTunedModel, ModelVersion

    async with session_scope() as session:
        model = FineTunedModel(
            project_id=seeded["project_id"],
            name=f"orphan-test-{uuid.uuid4().hex[:6]}",
            task_type="text-classification",
            modality="text",
        )
        session.add(model)
        await session.flush()
        version = ModelVersion(fine_tuned_model_id=model.id, version_no=1, status="draft")
        session.add(version)
        await session.flush()
        return version.id


async def test_a_long_stuck_export_is_failed_not_left_queued(
    seeded: dict[str, Any], version_id: uuid.UUID
) -> None:
    from app.services.orphan import sweep_orphaned_exports

    export_id = await _make_export(seeded["project_id"], version_id, age_hours=12)
    swept = await sweep_orphaned_exports()
    assert swept >= 1

    status, message = await _status(export_id)
    assert status == "failed"
    # The user must know WHAT TO DO: the job is stuck and can be restarted.
    assert "yeniden" in (message or "").lower()


async def test_a_recent_export_is_left_alone(seeded: dict[str, Any], version_id: uuid.UUID) -> None:
    """Killing a running job is worse than leaving a stuck one.

    GGUF quantization of a large model can take hours; the threshold is well
    above that.
    """
    from app.services.orphan import sweep_orphaned_exports

    export_id = await _make_export(seeded["project_id"], version_id, age_hours=1)
    await sweep_orphaned_exports()
    status, _ = await _status(export_id)
    assert status == "queued"


async def test_the_threshold_is_longer_than_a_real_export(seeded: dict[str, Any]) -> None:
    from app.services.orphan import EXPORT_STALE_SECONDS

    assert EXPORT_STALE_SECONDS >= 4 * 60 * 60


async def test_both_sweeps_run_in_the_same_task() -> None:
    """Keeping them in separate places meant guarding one and forgetting the other."""
    import inspect

    from app.workers import tasks

    source = inspect.getsource(tasks.sweep_orphans)
    assert "sweep_orphaned_jobs()" in source
    assert "sweep_orphaned_exports()" in source


async def test_an_export_waiting_for_memory_is_not_orphaned(
    seeded: dict[str, Any], version_id: uuid.UUID
) -> None:
    """A job queued in the memory ledger is not dead (it can take hours on a full Spark)."""
    from app.db.session import session_scope
    from app.models.infra import MemoryReservation
    from app.services import admission
    from app.services.orphan import sweep_orphaned_exports

    export_id = await _make_export(seeded["project_id"], version_id, age_hours=12)
    async with session_scope() as session:
        reservation = MemoryReservation(
            kind=admission.EXPORT,
            ref_id=export_id,
            label="disa aktarim gguf",
            memory_mb=4096,
            status=admission.WAITING,
            requested_at=utcnow() - timedelta(hours=7),
        )
        session.add(reservation)
        await session.flush()
        reservation_id = reservation.id
    try:
        await sweep_orphaned_exports()
        status, _ = await _status(export_id)
        assert status == "queued"
    finally:
        # No open reservation is left in the shared database (so ledger tests are not affected).
        await admission.release(reservation_id)
