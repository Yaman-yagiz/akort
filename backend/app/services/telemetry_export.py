"""Prometheus gostergelerini veritabanindan tazeler (Bolum 15.2).

GPU telemetrisi worker tarafindan toplanip backend'e yazilir; `/metrics`
uctan okunurken en son degerler gauge'lara yansitilir. Boylece ayri bir
exporter container'ina gerek kalmaz.

Kazima maliyeti: her kazima host ajanini (disk, ~200 ms), dugum basina bir
telemetri sorgusunu ve yuzdelik hesabini calistiriyordu. Tazeleme artik en
fazla `GAUGE_REFRESH_SECONDS`'te bir yapilir (tek ucus); aradaki kazimalar
son degerleri okur.
"""

from __future__ import annotations

import asyncio
import time
from datetime import timedelta

from sqlalchemy import func, select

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
# Prometheus varsayilan kazima araligi 15 sn; gauge'lar bundan sik tazelenmez.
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
    """`/metrics` cagrisinda cagrilir; hata durumunda sessizce gecer.

    Son tazeleme `max_age` saniyeden yeniyse hicbir sey yapilmaz; esanli
    kazimalar tek tazelemeyi bekler.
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
                # Olculemeyen yuzde (birlesik bellekli macOS) gauge'a
                # yazilmaz; sifir yazmak "GPU bosta" diye okunurdu.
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

            # Sonuclanan job'lar sablon + duruma gore.
            outcome_rows = (
                await session.execute(
                    select(TrainingJob.template_key, TrainingJob.status, func.count())
                    .where(TrainingJob.finished_at.is_not(None))
                    .group_by(TrainingJob.template_key, TrainingJob.status)
                )
            ).all()
            for template_key, status, count in outcome_rows:
                jobs_by_outcome.labels(template_key=template_key, status=status).set(int(count))

            # Sure dagilimi: histogram worker'da toplaniyor ve buraya
            # ulasmiyor; p90 dogrudan SQL'de hesaplanir.
            duration_rows = (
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
