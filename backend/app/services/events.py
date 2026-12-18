"""Processing of training container events (Section 6.2).

Containers send events via `POST /internal/runs/{run_id}/events`.
Events are written to the database and broadcast to SSE via Redis pub/sub.
"""

from __future__ import annotations

import uuid
from collections import OrderedDict
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger, redact
from app.db.base import utcnow
from app.models.enums import JobEventType, TrainingStage
from app.models.outputs import Artifact, Checkpoint
from app.models.training import (
    GpuTelemetry,
    JobEvent,
    TrainingJob,
    TrainingLog,
    TrainingMetric,
    TrainingRun,
)
from app.services.metric_sampling import downsample_minmax, split_budget
from app.services.metric_semantics import lower_is_better as metric_lower_is_better
from app.services.queue import publish, run_channel

log = get_logger(__name__)

# Last N rows kept in the DB for fast UI queries.
MAX_LOG_ROWS_PER_RUN = 2000
# Metric row limit per run. The full series is in MLflow; the copy in the
# database is for the screen. When the limit is exceeded it is thinned to half
# the limit while keeping the series shape (min/max buckets, first/last point).
# It used to be defined but never enforced: a 20k-step run piled up 200k rows.
MAX_METRIC_ROWS_PER_RUN = 20_000
# Minimum number of points kept per key when thinning.
MIN_METRIC_ROWS_PER_KEY = 200
# The row count is checked once every N metric events (counting on every event
# would add an extra query to each metric event).
METRIC_COMPACT_CHECK_EVERY = 500

# Types that are NOT WRITTEN to the event timeline (job_events). `metric` is here
# too: every metric is already written to `training_metrics`; the second copy made
# up 69% of the timeline and buried the status/stage events
# (the only reader is `/runs/{id}/events`).
TIMELINE_SKIPPED_TYPES = frozenset({"log", "telemetry", "heartbeat", "metric"})

# In-process counter: metric events per run (for how often the limit is checked).
_metric_events_seen: OrderedDict[uuid.UUID, int] = OrderedDict()
_METRIC_COUNTER_RUNS = 512


async def ingest_event(
    session: AsyncSession,
    *,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
) -> dict[str, Any]:
    """Processes and broadcasts a single event."""
    event_type = str(event.get("type", ""))
    now = utcnow()
    run.last_heartbeat_at = now

    handler = _HANDLERS.get(event_type)
    if handler is None:
        log.warning("events.unknown_type", type=event_type, run_id=str(run.id))
        return {"accepted": False, "reason": "unknown_type"}

    await handler(session, run, job, event, now)

    # The raw event is written to the timeline (audit).
    if event_type not in TIMELINE_SKIPPED_TYPES:
        session.add(
            JobEvent(
                job_id=job.id,
                run_id=run.id,
                ts=now,
                type=event_type,
                payload_json=_safe_payload(event),
            )
        )

    await session.flush()
    await publish(run_channel(str(run.id)), {**_safe_payload(event), "ts": now.isoformat()})
    return {"accepted": True}


def _safe_payload(event: dict[str, Any]) -> dict[str, Any]:
    """Event body with secret redaction applied."""
    safe: dict[str, Any] = {}
    for key, value in event.items():
        safe[key] = redact(value) if isinstance(value, str) else value
    return safe


async def _on_progress(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    run.current_step = int(event.get("step", run.current_step))
    run.current_epoch = float(event.get("epoch", run.current_epoch))
    if event.get("total_steps"):
        run.total_steps = int(event["total_steps"])
    if event.get("eta_seconds") is not None:
        run.eta_seconds = int(event["eta_seconds"])
    if isinstance(event.get("throughput"), dict):
        run.throughput_json = event["throughput"]
    peak = process_peak_mb(event.get("memory"))
    if peak is not None and (run.peak_vram_mb is None or peak > run.peak_vram_mb):
        run.peak_vram_mb = peak
        run.peak_vram_method = "process"


def process_peak_mb(memory: Any) -> int | None:
    """Memory peak reported by the process (MB); used only with multiple slots.

    With multiple slots the device delta also includes other jobs' memory; the peak
    is taken from the process's own measurement: the torch allocator's peak, plus
    the process's RSS peak on unified memory (same pool). With a single slot the old
    measurement (device delta) applies; it stays comparable with past peaks.
    """
    from app.services import admission

    if not admission.enabled() or not isinstance(memory, dict):
        return None
    cuda = memory.get("cuda_reserved_peak_mb")
    if not isinstance(cuda, int | float) or cuda <= 0:
        return None
    rss = memory.get("rss_peak_mb") if memory.get("unified_memory") else 0
    return int(cuda) + int(rss if isinstance(rss, int | float) else 0)


async def _on_metric(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    session.add(
        TrainingMetric(
            run_id=run.id,
            step=int(event.get("step", run.current_step)),
            epoch=event.get("epoch"),
            key=str(event.get("key", "unknown"))[:80],
            value=float(event.get("value", 0.0)),
            ts=now,
        )
    )
    metrics = dict(run.final_metrics_json or {})
    metrics[str(event.get("key"))] = float(event.get("value", 0.0))
    run.final_metrics_json = metrics

    seen = _metric_events_seen.pop(run.id, 0) + 1
    _metric_events_seen[run.id] = seen
    while len(_metric_events_seen) > _METRIC_COUNTER_RUNS:
        _metric_events_seen.popitem(last=False)
    if seen % METRIC_COMPACT_CHECK_EVERY == 0:
        await session.flush()
        await compact_run_metrics(session, run.id)


def own_checkpoint_prefix(run_id: Any, reported: Any, step: int) -> str | None:
    """Checkpoint path reported by the container; None if not under ITS OWN run's prefix.

    The path comes from the container's event and the server later uses it with
    ROOT identity: the retention policy deletes it, resume and version creation
    read from it. Without validation a compromised training container could get
    another project's checkpoint prefix registered as "its own" checkpoint and
    have it deleted (confused deputy). Only paths under `runs/<run_id>/` without
    `..` or empty segments are accepted.
    """
    if reported is None:
        return f"runs/{run_id}/checkpoints/step-{step}"
    path = str(reported).strip().rstrip("/")
    parts = path.split("/")
    if (
        not path.startswith(f"runs/{run_id}/")
        or any(part in {"", ".", ".."} for part in parts)
        or "\\" in path
    ):
        return None
    return path


async def _on_final_metrics(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    """Metrics of the saved model (best checkpoint restored).

    Updates the summary (`final_metrics_json`, primary metric); does NOT ADD a point
    to the time series. Previously this measurement was written as a second point
    on the last step and the chart showed it instead of that step's real value.
    Which checkpoint it came from (`best_step`) stays in the timeline.
    """
    metrics = dict(run.final_metrics_json or {})
    raw = event.get("metrics")
    for key, value in (raw if isinstance(raw, dict) else {}).items():
        if isinstance(value, int | float) and not isinstance(value, bool):
            metrics[str(key)[:80]] = float(value)
    run.final_metrics_json = metrics


async def _on_checkpoint(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    step = int(event.get("step", run.current_step))
    prefix = own_checkpoint_prefix(run.id, event.get("path"), step)
    if prefix is None:
        log.warning(
            "event.checkpoint_path_rejected",
            run_id=str(run.id),
            step=step,
            reported=str(event.get("path"))[:200],
        )
        return
    existing = (
        await session.execute(
            select(Checkpoint).where(Checkpoint.run_id == run.id, Checkpoint.step == step)
        )
    ).scalar_one_or_none()
    if existing is not None:
        existing.s3_prefix = prefix
        existing.size_bytes = int(event.get("size_bytes", existing.size_bytes))
        existing.metric_value = event.get("metric_value", existing.metric_value)
        return

    checkpoint = Checkpoint(
        run_id=run.id,
        step=step,
        epoch=event.get("epoch"),
        s3_prefix=prefix,
        size_bytes=int(event.get("size_bytes", 0)),
        metric_key=event.get("metric_key"),
        metric_value=event.get("metric_value"),
        manifest_json=event.get("manifest") or {},
    )
    session.add(checkpoint)
    await session.flush()
    await _refresh_best_checkpoint(session, run)


async def _refresh_best_checkpoint(session: AsyncSession, run: TrainingRun) -> None:
    """Marks the best checkpoint and binds ONE checkpoint to the run.

    There are two separate decisions and they must not be mixed up:

    ``is_best`` relies on a MEASUREMENT. Without a metric no checkpoint is "the
    best" and no badge is attached - nothing unknown is claimed.

    ``run.best_checkpoint_id`` answers "which weights from this run are used"
    and CANNOT BE LEFT EMPTY. It used to stay empty when there was no metric;
    the result was a chain of failures: the ModelVersion was created without a
    checkpoint, evaluation found nothing to download and SILENTLY measured the
    base model. What was measured was not what was meant to be measured.

    Without a metric the LAST checkpoint is chosen: we do not know which one is
    better, but we do know which one is the final model.
    """
    rows = list(
        (
            await session.execute(
                select(Checkpoint).where(
                    Checkpoint.run_id == run.id,
                    Checkpoint.deleted_at.is_(None),
                )
            )
        ).scalars()
    )
    if not rows:
        return

    scored = [c for c in rows if c.metric_value is not None]
    if scored:
        key = scored[0].metric_key or ""
        lower_is_better = metric_lower_is_better(key)
        best = (min if lower_is_better else max)(scored, key=lambda c: float(c.metric_value or 0))
        for row in rows:
            row.is_best = row.id == best.id
        run.best_checkpoint_id = best.id
        return

    # No measurement: NO badge is attached, but the run is still bound to a checkpoint.
    for row in rows:
        row.is_best = False
    run.best_checkpoint_id = max(rows, key=lambda c: c.step).id


def samples_artifact_name(step: Any) -> str:
    """Name of a run's generation-samples artifact for one step.

    The demo seed uses it too, so both write the same wording. Readers find samples
    by `type == "samples"` and the step in `metadata_json`, never by this name. Rows
    written before the English translation keep "step-N uretim ornekleri".
    """
    return f"step-{step} generation samples"


async def _on_sample_generation(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    key = str(event.get("artifact_key", ""))
    if not key:
        return
    session.add(
        Artifact(
            run_id=run.id,
            type="samples",
            name=samples_artifact_name(event.get("step", run.current_step)),
            s3_key=key,
            bucket="artifacts",
            size_bytes=int(event.get("size_bytes", 0)),
            metadata_json={"step": event.get("step"), "count": event.get("count")},
        )
    )


async def _on_stage(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    stage = str(event.get("stage", ""))
    valid = {str(s) for s in TrainingStage}
    if stage in valid:
        job.stage = stage


async def _on_warning(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    log.warning(
        "training.warning",
        run_id=str(run.id),
        code=event.get("code"),
        detail=str(event.get("detail"))[:200],
    )


async def _on_error(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    job.error_code = str(event.get("code", "runtime"))[:40]
    job.error_message = redact(str(event.get("detail", ""))[:2000])
    log.error("training.error", run_id=str(run.id), code=job.error_code)


async def _on_log(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    seq = int(
        (
            await session.execute(
                select(func.coalesce(func.max(TrainingLog.seq), 0)).where(
                    TrainingLog.run_id == run.id
                )
            )
        ).scalar_one()
    )
    session.add(
        TrainingLog(
            run_id=run.id,
            ts=now,
            level=str(event.get("level", "INFO"))[:10],
            message=redact(str(event.get("message", ""))[:8000]),
            seq=seq + 1,
        )
    )
    # The broadcast event carries the row's sequence: when the user returns to the
    # page the UI merges the history it fetches (`GET /runs/{id}/logs`) with the
    # live stream in this order. Previously the history was never fetched for a
    # running training; leaving the page and coming back lost earlier logs (GitHub #2).
    event["seq"] = seq + 1
    if (seq + 1) % 200 == 0:
        await trim_logs(session, run.id)


def _device_index(value: Any) -> int | None:
    """The instance's card; None if the event does not report it (old runner, container)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


async def _on_telemetry(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    if job.node_id is None:
        return
    used = int(event.get("vram_used_mb", 0))
    session.add(
        GpuTelemetry(
            node_id=job.node_id,
            run_id=run.id,
            device_index=_device_index(event.get("device_index")),
            ts=now,
            vram_used_mb=used,
            vram_total_mb=int(event.get("vram_total_mb", 0)),
            # None = the host cannot measure. Writing 0.0 would look like a real
            # "GPU idle" measurement in the chart.
            utilization_percent=(
                None if event.get("utilization") is None else float(event["utilization"])
            ),
            temperature_c=event.get("temperature_c"),
            power_watts=event.get("power_watts"),
            throttling=bool(event.get("throttling", False)),
            host_ram_used_mb=event.get("host_ram_used_mb"),
            host_ram_total_mb=event.get("host_ram_total_mb"),
        )
    )
    # The run's share: device usage with the pre-job usage subtracted (else the total).
    # With multiple slots this delta also includes other jobs; the peak comes from the
    # process's own report (`process_peak_mb`).
    from app.services import admission

    if admission.enabled():
        return
    job_used = event.get("job_vram_mb")
    peak = int(job_used) if job_used is not None else used
    if run.peak_vram_mb is None or peak > run.peak_vram_mb:
        run.peak_vram_mb = peak
        # On a Mac (local-process) "usage" is the RSS of the process tree.
        run.peak_vram_method = (
            "process_rss"
            if event.get("memory_source") == "process_rss"
            else "device_delta"
            if job_used is not None
            else "device_total"
        )


async def _on_heartbeat(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    run.last_heartbeat_at = now


_HANDLERS = {
    str(JobEventType.PROGRESS): _on_progress,
    str(JobEventType.METRIC): _on_metric,
    str(JobEventType.FINAL_METRICS): _on_final_metrics,
    str(JobEventType.CHECKPOINT): _on_checkpoint,
    str(JobEventType.SAMPLE_GENERATION): _on_sample_generation,
    str(JobEventType.STAGE): _on_stage,
    str(JobEventType.WARNING): _on_warning,
    str(JobEventType.ERROR): _on_error,
    str(JobEventType.LOG): _on_log,
    str(JobEventType.TELEMETRY): _on_telemetry,
    str(JobEventType.HEARTBEAT): _on_heartbeat,
}


async def trim_logs(session: AsyncSession, run_id: uuid.UUID) -> None:
    """Keep only the last N log rows in the DB; all of them are archived in MinIO."""
    total = int(
        (
            await session.execute(
                select(func.count(TrainingLog.id)).where(TrainingLog.run_id == run_id)
            )
        ).scalar_one()
    )
    if total <= MAX_LOG_ROWS_PER_RUN:
        return
    cutoff = int(
        (
            await session.execute(
                select(TrainingLog.seq)
                .where(TrainingLog.run_id == run_id)
                .order_by(TrainingLog.seq.desc())
                .limit(1)
                .offset(MAX_LOG_ROWS_PER_RUN - 1)
            )
        ).scalar_one()
    )
    await session.execute(
        delete(TrainingLog).where(TrainingLog.run_id == run_id, TrainingLog.seq < cutoff)
    )


async def compact_run_metrics(
    session: AsyncSession,
    run_id: uuid.UUID,
    *,
    limit: int | None = None,
) -> int:
    """Thins the series while keeping its shape if the run's metric rows exceed `limit`.

    The target is half of `limit`: headroom is left so it does not thin again on
    every event. Keys with few points (evaluation metrics) stay as they are;
    thinning is done on the keys with the most points. The first/last point and
    each bucket's min/max value are kept. Returns the number of deleted rows.
    """
    limit = MAX_METRIC_ROWS_PER_RUN if limit is None else limit
    counts = {
        key: int(count)
        for key, count in (
            await session.execute(
                select(TrainingMetric.key, func.count(TrainingMetric.id))
                .where(TrainingMetric.run_id == run_id)
                .group_by(TrainingMetric.key)
            )
        ).all()
    }
    if sum(counts.values()) <= limit:
        return 0
    budget = split_budget(counts, limit // 2, MIN_METRIC_ROWS_PER_KEY)
    removed = 0
    for key, keep in budget.items():
        if counts[key] <= keep:
            continue
        rows = (
            await session.execute(
                select(TrainingMetric.id, TrainingMetric.value)
                .where(TrainingMetric.run_id == run_id, TrainingMetric.key == key)
                .order_by(TrainingMetric.step, TrainingMetric.ts)
            )
        ).all()
        kept = {row.id for row in downsample_minmax(rows, keep, value=lambda row: row.value)}
        doomed = [row.id for row in rows if row.id not in kept]
        for start in range(0, len(doomed), 5000):
            await session.execute(
                delete(TrainingMetric).where(TrainingMetric.id.in_(doomed[start : start + 5000]))
            )
        removed += len(doomed)
    if removed:
        log.info("events.metrics_compacted", run_id=str(run_id), removed=removed)
    return removed
