"""Silme sonrasi gecikmeli alan iadesinin kullaniciya soylenmesi.

Nesne deposu silinen nesnelerin alanini birkac dakika gecikmeyle iade eder.
Kullanici checkpoint silip hemen yeni is denediginde yine 507 aliyor ve
nedenini bilemiyordu. Silinen baytlar kisa bir pencere icin tutulur; disk
durumu ve 507 mesaji bunu soyler. Kayit basarisiz olsa da silme etkilenmez.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


async def test_deleting_objects_records_pending_release(seeded: dict[str, Any]) -> None:
    from app.core.config import settings
    from app.services import disk_release, storage

    prefix = f"runs/{uuid.uuid4()}/checkpoints/step-1"
    await storage.put_bytes(settings.s3_bucket_artifacts, f"{prefix}/a.bin", b"x" * 3000)
    await storage.put_bytes(settings.s3_bucket_artifacts, f"{prefix}/b.bin", b"y" * 2000)
    single = f"runs/{uuid.uuid4()}/tek.bin"
    await storage.put_bytes(settings.s3_bucket_artifacts, single, b"z" * 700)

    before = await disk_release.pending_bytes()
    assert await storage.delete_prefix(settings.s3_bucket_artifacts, f"{prefix}/") == 2
    await storage.delete_object(settings.s3_bucket_artifacts, single)
    after = await disk_release.pending_bytes()
    assert after - before >= 5700


async def test_disk_status_and_message_carry_the_pending_release(
    session: Any, seeded: dict[str, Any]
) -> None:
    from app.services import disk_release
    from app.services.disk import disk_status

    await disk_release.record(3 * 1024**3)
    status = await disk_status(session, max_age=0)
    body = status.to_dict()
    assert body["recently_deleted_bytes"] >= 3 * 1024**3
    assert body["release_window_minutes"] == disk_release.RELEASE_WINDOW_SECONDS // 60
    hint = status.release_hint()
    assert "GiB silindi" in hint and "tekrar deneyin" in hint


def test_no_hint_without_recent_deletions() -> None:
    from app.services.disk import DiskStatus

    status = DiskStatus(
        total_bytes=100,
        used_bytes=90,
        free_bytes=10,
        used_percent=90.0,
        threshold_percent=85,
        checkpoint_bytes=0,
        artifact_bytes=0,
    )
    assert status.release_hint() == ""
    assert status.to_dict()["recently_deleted_bytes"] == 0


async def test_recording_never_breaks_a_delete(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services import disk_release, queue

    async def broken() -> Any:
        raise ConnectionError("redis yok")

    monkeypatch.setattr(queue, "get_redis", broken)
    await disk_release.record(1024)  # istisna firlatmaz
    assert await disk_release.pending_bytes() == 0
