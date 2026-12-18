"""Disk usage and checkpoint space (Section 2.4).

If the global disk threshold is exceeded, new jobs are NOT QUEUED. The
Infrastructure screen shows total disk and the space used by checkpoints SEPARATELY.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.metrics import checkpoint_bytes, disk_usage_percent
from app.models.outputs import Artifact, Checkpoint
from app.services import disk_release
from app.services.disk_release import RELEASE_WINDOW_SECONDS
from app.services.host_metrics import HOST_METRICS_TTL_SECONDS, HostMetrics


@dataclass(slots=True)
class DiskStatus:
    total_bytes: int
    used_bytes: int
    free_bytes: int
    used_percent: float
    threshold_percent: int
    checkpoint_bytes: int
    artifact_bytes: int
    source: str = "container"
    """Source of the measurement that MAKES the decision: host-agent | host-mount | container."""

    path: str | None = None

    measurements: list[dict[str, Any]] = field(default_factory=list)
    """ALL disks checked. The decision follows the FULLEST of them."""

    recently_deleted_bytes: int = 0
    """Space deleted in the last window that the object store may not have returned yet."""

    @property
    def over_threshold(self) -> bool:
        return self.used_percent >= self.threshold_percent

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_bytes": self.total_bytes,
            "used_bytes": self.used_bytes,
            "free_bytes": self.free_bytes,
            "reserved_bytes": max(0, self.total_bytes - self.used_bytes - self.free_bytes),
            "used_percent": round(self.used_percent, 2),
            "percent_definition": "used / (used + free) (same as df; root reserve excluded)",
            "threshold_percent": self.threshold_percent,
            "over_threshold": self.over_threshold,
            "checkpoint_bytes": self.checkpoint_bytes,
            "artifact_bytes": self.artifact_bytes,
            "source": self.source,
            "path": self.path,
            "trustworthy": self.source in {"host-agent", "host-mount"},
            # Showing only the deciding measurement was misleading: the host disk
            # looked 51% full while the disk holding the data was at 98%.
            # Every disk checked is carried alongside.
            "measurements": self.measurements,
            # After a delete the space is returned with a few minutes' delay (disk_release).
            "recently_deleted_bytes": self.recently_deleted_bytes,
            "release_window_minutes": RELEASE_WINDOW_SECONDS // 60,
        }

    def release_hint(self) -> str:
        """Note to add to the message when the threshold is exceeded; empty if no recent delete."""
        if self.recently_deleted_bytes <= 0:
            return ""
        gib = self.recently_deleted_bytes / 1024**3
        return (
            f" {gib:.2f} GiB was deleted in the last {RELEASE_WINDOW_SECONDS // 60} minutes; "
            "the object store returns this space within a few minutes, try again shortly."
        )


def used_percent(used_bytes: int, free_bytes: int, total_bytes: int) -> float:
    """Usage percentage, the SAME definition as `df` and psutil `percent`.

    `used / (used + free)`: ext4 reserves 5% of the disk for root by default
    and this reserve is neither "used" nor "free". `used / total` used to be
    used; at the same time the API said 80.9% while `df` in the container said
    86%. Postgres and MinIO are NOT root and cannot use the reserve: for them
    the disk is full at the moment `df` says so. So the 85% threshold actually
    kicked in at ~89.5%. Without a reserve (APFS, total = used + free) the two
    definitions are the same.
    """
    usable = used_bytes + free_bytes
    if usable <= 0:
        return 0.0 if total_bytes <= 0 else 100.0
    return used_bytes / usable * 100


def _measurement(
    *, source: str, path: Any, total: int, used: int, free: int, role: str
) -> dict[str, Any]:
    return {
        "source": source,
        "path": path,
        "total_bytes": total,
        "used_bytes": used,
        "free_bytes": free,
        # Space reserved for the root user that applications cannot use.
        "reserved_bytes": max(0, total - used - free),
        "used_percent": round(used_percent(used, free, total), 2),
        "percent_definition": "used / (used + free) (same as df; root reserve excluded)",
        "role": role,
    }


async def _collect_measurements(
    *, host: HostMetrics | None = None, max_age: float = HOST_METRICS_TTL_SECONDS
) -> list[dict[str, Any]]:
    """ALL disks that must be checked.

    Why more than one: the host agent measures the macOS file system
    (`/Users/...`, 995 GB) but PostgreSQL, MinIO and checkpoints live on the
    Docker VM's virtual disk (63 GB). In testing that disk filled up; postgres
    went into a restart loop with `No space left on device`, Redis could no
    longer write, the worker died - and all that time the platform reported
    the disk as 51% full and BELOW the threshold.

    A reliable measurement is useless when it measures the WRONG DISK.

    `host`: the host measurement already taken in the same request (the agent
    is not called twice). `max_age`: accepted age of the host measurement (s).
    """
    from app.services.host_metrics import collect_host_metrics

    found: list[dict[str, Any]] = []

    # 1) Where the data is really written (as seen from inside the container).
    for candidate in (settings.checkpoint_root_path, "/"):
        try:
            usage = shutil.disk_usage(candidate)
        except OSError:
            continue
        found.append(
            _measurement(
                source="container",
                path=candidate,
                total=int(usage.total),
                used=int(usage.used),
                free=int(usage.free),
                role="veri" if candidate == settings.checkpoint_root_path else "kok",
            )
        )
        break

    # 2) The disk the host agent sees (if any). It is informational but does
    #    NOT DRIVE the decision on its own.
    metrics = host if host is not None else await collect_host_metrics(max_age=max_age)
    primary = metrics.primary_disk()
    if primary is not None and int(primary.get("total_bytes") or 0) > 0:
        found.append(
            _measurement(
                source=str(metrics.source),
                path=primary.get("path"),
                total=int(primary["total_bytes"]),
                used=int(primary["used_bytes"]),
                free=int(primary["free_bytes"]),
                role="host",
            )
        )

    if not found:
        found.append(
            _measurement(source="container", path="/", total=0, used=0, free=0, role="bilinmiyor")
        )
    return found


async def disk_status(
    session: AsyncSession,
    *,
    host: HostMetrics | None = None,
    max_age: float = HOST_METRICS_TTL_SECONDS,
) -> DiskStatus:
    """Disk status; the measurement is taken from the MOST RELIABLE source (Section 15.2).

    The value read from inside the container belongs to the Docker VM on
    macOS/Windows; if the host agent or a host mount exists, real machine values
    are used.

    The host measurement is cached for a few seconds (polling screens); a
    caller doing a before/after comparison must pass `max_age=0`.
    """
    measurements = await _collect_measurements(host=host, max_age=max_age)
    # The guard's job is to stop before ANY relevant disk fills up; so the
    # NARROWEST measurement is used, not the most OPTIMISTIC one.
    decisive = max(measurements, key=lambda m: m["used_percent"])
    total = int(decisive["total_bytes"])
    used = int(decisive["used_bytes"])
    free = int(decisive["free_bytes"])
    source = str(decisive["source"])
    path = decisive.get("path")

    ckpt_total = int(
        (
            await session.execute(
                select(func.coalesce(func.sum(Checkpoint.size_bytes), 0)).where(
                    Checkpoint.deleted_at.is_(None)
                )
            )
        ).scalar_one()
    )
    artifact_total = int(
        (
            await session.execute(select(func.coalesce(func.sum(Artifact.size_bytes), 0)))
        ).scalar_one()
    )

    percent = float(decisive["used_percent"])
    disk_usage_percent.set(percent)
    checkpoint_bytes.set(ckpt_total)

    return DiskStatus(
        total_bytes=total,
        used_bytes=used,
        free_bytes=free,
        used_percent=percent,
        threshold_percent=settings.disk_usage_threshold_percent,
        checkpoint_bytes=ckpt_total,
        artifact_bytes=artifact_total,
        source=source,
        path=path,
        measurements=measurements,
        recently_deleted_bytes=await disk_release.pending_bytes(),
    )
