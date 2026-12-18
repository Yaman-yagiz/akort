"""Refreshes Prometheus gauges from the database (Section 15.2).

GPU telemetry is collected by the worker and written to the backend; when the
`/metrics` endpoint is read, the latest values are reflected into the gauges.
So no separate exporter container is needed.

Scrape cost: every scrape ran the host agent (disk, ~200 ms), one telemetry
query per node and the percentile computation. Refresh now happens at most
once every `GAUGE_REFRESH_SECONDS` (single flight); scrapes in between read
the last values.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from datetime import timedelta

from sqlalchemy import Row, func, select

from app.core.logging import get_logger
from app.core.metrics import (
    active_runs,
    gpu_temperature_celsius,
    gpu_utilization_percent,
    gpu_vram_total_mb,
    gpu_vram_used_mb,
    job_duration_p90_seconds,
    jobs_by_outcome,
    queue_length_gauge,
)
from app.db.base import utcnow
from app.db.session import session_scope
from app.models.enums import JobStatus
from app.models.infra import ComputeNode
from app.models.training import TrainingJob, TrainingRun
from app.services.disk import disk_status
from app.services.nodes import latest_telemetry_by_node
from app.services.queue import QUEUE_CPU, QUEUE_GPU, QUEUE_MAINTENANCE, queue_length

log = get_logger(__name__)

STALE_AFTER = timedelta(minutes=10)
# Prometheus default scrape interval is 15 s; gauges are not refreshed more often.
GAUGE_REFRESH_SECONDS = 10.0

_last_refresh = 0.0
_refresh_lock: asyncio.Lock | None = None
_refresh_lock_loop: asyncio.AbstractEventLoop | None = None


def _lock() -> asyncio.Lock:
    global _refresh_lock, _refresh_lock_loop
    loop = asyncio.get_running_loop()
    if _refresh_lock is None or _refresh_lock_loop is not loop:
        _refresh_lock = asyncio.Lock()
        _refresh_lock_loop = loop
    return _refresh_lock


async def refresh_gauges(*, max_age: float = GAUGE_REFRESH_SECONDS) -> None:
    """Called on `/metrics`; passes silently on error.

    If the last refresh is newer than `max_age` seconds nothing is done;
    concurrent scrapes wait for a single refresh.
    """
    global _last_refresh
    if max_age > 0 and time.monotonic() - _last_refresh < max_age:
        return
    async with _lock():
        if max_age > 0 and time.monotonic() - _last_refresh < max_age:
            return
        await _refresh()
        _last_refresh = time.monotonic()


async def _refresh() -> None:
    try:
        for queue in (QUEUE_GPU, QUEUE_CPU, QUEUE_MAINTENANCE):
            queue_length_gauge.labels(queue=queue).set(await queue_length(queue))
    except Exception as exc:
        log.warning("metrics.queue_refresh_failed", error=str(exc))

    try:
        async with session_scope() as session:
            nodes = list((await session.execute(select(ComputeNode))).scalars())
            cutoff = utcnow() - STALE_AFTER
            latest_by_node = await latest_telemetry_by_node(
                session, [node.id for node in nodes], since=cutoff
            )
            for node in nodes:
                latest = latest_by_node.get(node.id)
                label = node.hostname
                gpu_vram_total_mb.labels(node=label).set(node.vram_total_mb or 0)
                if latest is None:
                    continue
                gpu_vram_used_mb.labels(node=label).set(latest.vram_used_mb)
                # A percentage that cannot be measured (unified-memory macOS) is
                # not written to the gauge; writing zero would read as "GPU idle".
                if latest.utilization_percent is not None:
                    gpu_utilization_percent.labels(node=label).set(latest.utilization_percent)
                if latest.temperature_c is not None:
                    gpu_temperature_celsius.labels(node=label).set(latest.temperature_c)

            running = (
                await session.execute(
                    select(func.count(TrainingJob.id)).where(
                        TrainingJob.status.in_([JobStatus.PREPARING, JobStatus.RUNNING])
                    )
                )
            ).scalar_one()
            active_runs.set(int(running or 0))

            # Finished jobs by template + status.
            outcome_rows = (
                await session.execute(
                    select(TrainingJob.template_key, TrainingJob.status, func.count())
                    .where(TrainingJob.finished_at.is_not(None))
                    .group_by(TrainingJob.template_key, TrainingJob.status)
                )
            ).all()
            for template_key, status, count in outcome_rows:
                jobs_by_outcome.labels(template_key=template_key, status=status).set(int(count))

            # Duration distribution: the histogram is collected in the worker and
            # does not reach here; p90 is computed directly in SQL.
            duration_rows: Sequence[Row[str, float | None]] = (
                await session.execute(
                    select(
                        TrainingJob.template_key,
                        func.percentile_cont(0.9).within_group(TrainingRun.duration_seconds.asc()),
                    )
                    .join(TrainingRun, TrainingRun.job_id == TrainingJob.id)
                    .where(TrainingRun.duration_seconds.is_not(None))
                    .group_by(TrainingJob.template_key)
                )
            ).all()
            for template_key, value in duration_rows:
                if value is not None:
                    job_duration_p90_seconds.labels(template_key=template_key).set(float(value))

            await disk_status(session)
    except Exception as exc:
        log.warning("metrics.db_refresh_failed", error=str(exc))
