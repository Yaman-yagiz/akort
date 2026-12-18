"""arq CPU worker (queue=cpu): data validation, export, GC, maintenance."""

from __future__ import annotations

import asyncio
from typing import Any

from arq.connections import RedisSettings

from app.core.config import settings
from app.core.logging import configure_logging, get_logger
from app.core.telemetry import traced
from app.services.queue import QUEUE_CPU, job_deserializer, job_serializer, redis_settings
from app.workers import periodic
from app.workers.export_runner import run_export_job
from app.workers.guards import warn_if_docker_unreachable, warn_if_provider_requires_host
from app.workers.import_runner import import_remote_dataset
from app.workers.inference_benchmark import run_inference_benchmark
from app.workers.inference_runner import keep_inference_sessions, stop_inference_session
from app.workers.instruction_probe import run_instruction_probe
from app.workers.rag_runner import build_rag_index, run_rag_evaluation
from app.workers.tasks import (
    analyze_audio_dataset,
    cleanup_stale_uploads,
    deliver_webhook,
    gc_checkpoints,
    gc_workspaces,
    purge_audit_logs,
    reap_workloads,
    sweep_orphans,
    validate_dataset_version,
)

log = get_logger("worker.cpu")

# Frequent maintenance (workers/periodic.py): does not wait for a job slot. On Spark
# this worker has a single slot (CPU_WORKER_MAX_JOBS=1); a long job could hold up the
# session lease renewal and bring down a running session.
PERIODIC = [
    # Orphan scan: once a minute across all copies.
    periodic.PeriodicTask(sweep_orphans, every_seconds=60, exclusive=True),
    periodic.PeriodicTask(reap_workloads, every_seconds=60),
    # Lease, expiry and health of ready inference sessions.
    periodic.PeriodicTask(keep_inference_sessions, every_seconds=30, exclusive=True),
    # Job directories their runner could not delete (worker died, machine restarted).
    periodic.PeriodicTask(gc_workspaces, every_seconds=600, exclusive=True, timeout_seconds=600),
]


async def startup(ctx: dict[str, Any]) -> None:
    configure_logging()
    from app.core import telemetry

    telemetry.setup(service_name="akort-worker-cpu")
    warn_if_provider_requires_host(QUEUE_CPU)
    await asyncio.to_thread(warn_if_docker_unreachable, QUEUE_CPU)
    from app.services.storage import ensure_buckets

    await ensure_buckets()
    ctx["job_timeout_seconds"] = WorkerSettings.job_timeout
    # The RAG runner reads its lane from here (in the GPU lane it gets a GPU).
    ctx["lane"] = QUEUE_CPU
    log.info("worker.cpu.started", queue=QUEUE_CPU)
    ctx["periodic"] = periodic.start(ctx, PERIODIC)


async def shutdown(ctx: dict[str, Any]) -> None:
    await periodic.stop(ctx.get("periodic"))
    from app.db.session import dispose_engine
    from app.services.queue import close_connections

    await close_connections()
    await dispose_engine()
    from app.core import telemetry

    telemetry.shutdown()
    log.info("worker.cpu.stopped")


class WorkerSettings:
    # Every task is wrapped in a root span (no effect when tracing is off).
    functions = [
        traced(f)
        for f in (
            validate_dataset_version,
            analyze_audio_dataset,
            run_export_job,
            gc_checkpoints,
            cleanup_stale_uploads,
            sweep_orphans,
            build_rag_index,
            run_rag_evaluation,
            import_remote_dataset,
            purge_audit_logs,
            deliver_webhook,
            stop_inference_session,
            run_inference_benchmark,
            run_instruction_probe,
        )
    ]
    cron_jobs: list[Any] = []
    on_startup = startup
    on_shutdown = shutdown
    queue_name = QUEUE_CPU
    # On unified memory (DGX Spark) 1 is recommended: GGUF conversion and RAG
    # embeddings use the same memory pool as training (CPU_WORKER_MAX_JOBS).
    max_jobs = settings.cpu_worker_max_jobs
    job_timeout = 60 * 60 * settings.cpu_job_timeout_hours
    keep_result = 60 * 60 * 24
    max_tries = 2
    # Queue entries are JSON (not pickle): services/queue.py.
    job_serializer = job_serializer
    job_deserializer = job_deserializer
    redis_settings: RedisSettings = redis_settings(QUEUE_CPU)
    health_check_interval = 30


def _register_cron() -> None:
    from arq import cron

    # Infrequent tasks only: at worst they are delayed until a job ends,
    # they do not pile up. Frequent maintenance is in `PERIODIC`.
    WorkerSettings.cron_jobs = [
        # GC hourly, half-finished uploads daily.
        cron(gc_checkpoints, minute={7}),
        cron(cleanup_stale_uploads, hour={3}, minute={17}),
        # Retention period (off by default): daily, at the hour with the least traffic.
        cron(purge_audit_logs, hour={4}, minute={23}),
    ]


_register_cron()
