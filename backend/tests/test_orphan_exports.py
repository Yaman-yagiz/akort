"""Worker olunce export isi sonsuza dek `queued` kalmamali.

Canli yasandi (bu duzeltmeleri dogrularken): worker bir export isini
aldi, eski kodla `ValueError` atti ve terminal duruma gecirmeden oldu.
Transaction geri alindi, is `queued` olarak kaldi ve arq onu bir daha
hic dagitmadi.

Daha kotusu: "bu versiyon icin ayni hedefte calisan bir export zaten
var" koruyucusu devreye girdi ve kullanicinin YENIDEN DENEMESINI de
engelledi. Hedef kalici olarak tikandi.

Egitim isleri icin bu koruma vardi (`sweep_orphaned_jobs`); export
isleri kapsam disindaydi - ayni hata sinifi, kardes kod yolunda.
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
    # Kullanici NE YAPACAGINI bilmeli: is tikandi, yeniden baslatilabilir.
    assert "yeniden" in (message or "").lower()


async def test_a_recent_export_is_left_alone(seeded: dict[str, Any], version_id: uuid.UUID) -> None:
    """Calisan bir isi oldurmek, tikanmis is birakmaktan kotudur.

    Buyuk bir modelin GGUF quantization'i saatler surebilir; esik bunun
    belirgin olarak uzerinde.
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
    """Ayri yerlerde tutmak, birine koruma yazip digerini unutmakti."""
    import inspect

    from app.workers import tasks

    source = inspect.getsource(tasks.sweep_orphans)
    assert "sweep_orphaned_jobs()" in source
    assert "sweep_orphaned_exports()" in source


async def test_an_export_waiting_for_memory_is_not_orphaned(
    seeded: dict[str, Any], version_id: uuid.UUID
) -> None:
    """Bellek defterinde sira bekleyen is olu degildir (dolu Spark'ta saatler surebilir)."""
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
        # Ortak veritabaninda acik ayirma birakilmaz (defter testlerini etkilemesin).
        await admission.release(reservation_id)
