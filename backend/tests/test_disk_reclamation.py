"""Silinen baytlarin diske YANSIMASI (B21).

Uctan uca testte olculdu: 11 checkpoint silindi, `runs/` gercekten
19 GB'dan 11 GB'a dustu - ama dosya sisteminde bos alan 5,2 GB'dan
4,8 GB'a GERILEDI. Baytlar MinIO'nun `.minio.sys/tmp/.trash` dizinine
tasinmisti; yaklasik 20 dakika sonra gercekten silindi ve bos alan
4,8 GB'dan 13 GB'a cikti.

Silme dogruydu. Yanlis olan, platformun defter degerini disk gercegi
gibi sunmasiydi: diski doldugu icin egitim baslatamayan bir kullanici
"8 GB bosaldi" okur, yine baslatamaz ve nedenini ogrenemez.
"""

from __future__ import annotations

from typing import Any

import pytest
from app.services.retention import measure_release

from .conftest import requires_docker


def test_a_real_release_is_reported_as_such() -> None:
    result = measure_release(
        used_before=50_000_000_000,
        used_after=42_000_000_000,
        objects_removed=120,
        bookkeeping_bytes=8_000_000_000,
    )
    assert result["disk_freed_bytes"] == 8_000_000_000
    assert result["deferred"] is False
    assert result["note"] is None


def test_a_deferred_release_is_named() -> None:
    """Olculen olay: nesneler gitti, disk DAHA DOLU."""
    result = measure_release(
        used_before=55_000_000_000,
        used_after=55_400_000_000,
        objects_removed=11,
        bookkeeping_bytes=8_000_000_000,
    )
    assert result["deferred"] is True
    assert result["disk_freed_bytes"] < 0
    assert "gecikmeli" in result["note"]


def test_the_ledger_number_is_kept_but_not_confused_with_the_disk() -> None:
    """Iki sayi da dogru; birbirinin yerine gecemezler."""
    result = measure_release(
        used_before=100,
        used_after=100,
        objects_removed=5,
        bookkeeping_bytes=999,
    )
    assert result["bookkeeping_bytes"] == 999
    assert result["disk_freed_bytes"] == 0
    assert result["deferred"] is True


def test_nothing_deleted_is_never_called_deferred() -> None:
    """Disk baska bir sey yazdigi icin doluyorsa bu silme sorunu degildir."""
    result = measure_release(
        used_before=10,
        used_after=20,
        objects_removed=0,
        bookkeeping_bytes=0,
    )
    assert result["deferred"] is False
    assert result["note"] is None


def test_the_retention_summary_warns_about_its_own_number() -> None:
    """`freed_bytes` defter degeridir; kaynakta boyle yaziyor olmali."""
    import inspect

    from app.services import retention

    source = inspect.getsource(retention.apply_retention)
    assert "KAYITLI boyutlarinin" in source


def test_the_gc_task_measures_the_disk_on_both_sides() -> None:
    """Tek bir olcum farki gosteremez; once ve sonra olculmeli."""
    import inspect

    from app.workers import tasks

    source = inspect.getsource(tasks.gc_checkpoints)
    assert "before = await disk_status(session, max_age=0)" in source
    assert "after = await disk_status(session, max_age=0)" in source
    assert "measure_release" in source


@pytest.mark.integration
@requires_docker
async def test_the_gc_task_actually_runs(seeded: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kaynak metnini okuyan test gorevin CALISTIGINI soylemez: gorev her
    calismada log cagrisinda TypeError ile dusuyordu."""
    from app.services import webhooks
    from app.workers import tasks

    calls: list[Any] = []

    async def notify(disk: dict[str, Any]) -> bool:
        calls.append(disk)
        return False

    monkeypatch.setattr(webhooks, "notify_disk_state", notify)
    result = await tasks.gc_checkpoints({})
    assert "release" in result
    assert "disk" in result
    # Disk olcumu webhook durumuna da iletilir.
    assert calls and "over_threshold" in calls[0]
