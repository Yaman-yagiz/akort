"""The disk guard must watch the RIGHT disk.

The real bug found: the host agent measured the macOS file system
(`/Users/...`, 995 GB, 51%) and the measurement was marked "reliable". But
PostgreSQL, MinIO and the checkpoints live on the Docker VM's 63 GB virtual
disk. That disk filled up during testing:

  postgres  FATAL: could not write lock file "postmaster.pid":
            No space left on device
  redis     MISCONF ... unable to persist to disk
  worker    died, the API started returning 500

All that time the platform reported the disk as 51% full and BELOW the
threshold. A reliable measurement is useless when it measures the WRONG DISK.
"""

from __future__ import annotations

import inspect

from app.services.disk import DiskStatus


def _status(**kw) -> DiskStatus:
    base = {
        "total_bytes": 100,
        "used_bytes": 50,
        "free_bytes": 50,
        "used_percent": 50.0,
        "threshold_percent": 85,
        "checkpoint_bytes": 0,
        "artifact_bytes": 0,
    }
    base.update(kw)
    return DiskStatus(**base)


def test_the_guard_reports_every_disk_it_looked_at() -> None:
    """Showing a single number was misleading; all of them are in the response."""
    status = _status(
        measurements=[
            {"role": "veri", "source": "container", "path": "/data", "used_percent": 98.0},
            {"role": "host", "source": "host-agent", "path": "/Users/x", "used_percent": 51.0},
        ]
    )
    payload = status.to_dict()
    assert len(payload["measurements"]) == 2
    assert {m["role"] for m in payload["measurements"]} == {"veri", "host"}


def test_the_decision_uses_the_tightest_disk_not_the_friendliest() -> None:
    """The guard's job is to stop before ANY relevant disk fills up."""
    source = inspect.getsource(__import__("app.services.disk", fromlist=["disk"]).disk_status)
    assert "max(measurements" in source
    assert "used_percent" in source


def test_a_full_data_disk_trips_the_threshold_even_when_the_host_is_empty() -> None:
    status = _status(used_percent=98.0, source="container", path="/data")
    assert status.over_threshold is True


def test_an_empty_disk_does_not_trip_it() -> None:
    assert _status(used_percent=50.0).over_threshold is False


def test_the_data_disk_is_always_measured() -> None:
    """Where the data is written must be measured EVEN with a host agent.

    The old code NEVER looked at the container measurement when a host agent
    existed (`if primary is not None: ... else: shutil.disk_usage(...)`).
    """
    from app.services import disk

    source = inspect.getsource(disk._collect_measurements)
    data_index = source.index("shutil.disk_usage")
    host_index = source.index("collect_host_metrics(")
    assert data_index < host_index, (
        "the data disk must be measured BEFORE the host agent and unconditionally"
    )
    assert "else" not in source[data_index - 200 : data_index]


def test_trustworthy_still_describes_the_measurement_source() -> None:
    assert _status(source="host-agent").to_dict()["trustworthy"] is True
    assert _status(source="container").to_dict()["trustworthy"] is False
