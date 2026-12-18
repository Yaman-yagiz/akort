"""Deleted bytes being REFLECTED on the disk (B21).

Measured in the end-to-end test: 11 checkpoints were deleted, `runs/` really
dropped from 19 GB to 11 GB - but free space on the file system FELL from
5.2 GB to 4.8 GB. The bytes had been moved to MinIO's `.minio.sys/tmp/.trash`
directory; about 20 minutes later they were really deleted and free space rose
from 4.8 GB to 13 GB.

The deletion was correct. What was wrong was the platform presenting the
ledger value as the disk reality: a user who cannot start training because the
disk is full reads "8 GB freed", still cannot start and never learns why.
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
    """The measured incident: the objects are gone, the disk is FULLER."""
    result = measure_release(
        used_before=55_000_000_000,
        used_after=55_400_000_000,
        objects_removed=11,
        bookkeeping_bytes=8_000_000_000,
    )
    assert result["deferred"] is True
    assert result["disk_freed_bytes"] < 0
    assert "with a delay" in result["note"]


def test_the_ledger_number_is_kept_but_not_confused_with_the_disk() -> None:
    """Both numbers are correct; neither can stand in for the other."""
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
    """If the disk fills because something else writes to it, that is not a deletion problem."""
    result = measure_release(
        used_before=10,
        used_after=20,
        objects_removed=0,
        bookkeeping_bytes=0,
    )
    assert result["deferred"] is False
    assert result["note"] is None


def test_the_retention_summary_warns_about_its_own_number() -> None:
    """`freed_bytes` is a ledger value; the source must say so."""
    import inspect

    from app.services import retention

    source = inspect.getsource(retention.apply_retention)
    assert "RECORDED sizes" in source


def test_the_gc_task_measures_the_disk_on_both_sides() -> None:
    """A single measurement cannot show a difference; measure before and after."""
    import inspect

    from app.workers import tasks

    source = inspect.getsource(tasks.gc_checkpoints)
    assert "before = await disk_status(session, max_age=0)" in source
    assert "after = await disk_status(session, max_age=0)" in source
    assert "measure_release" in source


@pytest.mark.integration
@requires_docker
async def test_the_gc_task_actually_runs(seeded: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A test that reads the source text does not say the task WORKS: the task
    failed on every run with a TypeError in the log call."""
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
    # The disk measurement is also passed on to the webhook state.
    assert calls and "over_threshold" in calls[0]
