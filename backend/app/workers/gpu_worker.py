"""arq GPU worker (queue=gpu).

The number of slots is `GPU_WORKER_MAX_JOBS` (default 1: jobs run in sequence,
Section 2.3). If greater than 1, jobs run concurrently and request memory from the
ledger (services/admission): a job that does not fit the budget waits.
"""

from __future__ import annotations

import asyncio
from typing import Any

from arq.connections import RedisSettings

from app.core.config import settings
from app.core.logging import configure_logging, get_logger
from app.core.telemetry import traced
from app.services.queue import QUEUE_GPU, job_deserializer, job_serializer, redis_settings
from app.workers import periodic
from app.workers.evaluation_runner import run_evaluation
from app.workers.export_runner import run_export_job
from app.workers.guards import warn_if_docker_unreachable, warn_if_provider_requires_host
from app.workers.inference_runner import start_inference_session
from app.workers.rag_runner import build_rag_index, run_rag_evaluation
from app.workers.runner import run_training_job
from app.workers.tasks import node_heartbeat, publish_system_state, reap_workloads

log = get_logger("worker.gpu")

# Maintenance tasks that hold no job slot (workers/periodic.py). They used to be arq crons
# and piled up behind every long training run on this single-slot worker.
PERIODIC = [
    periodic.PeriodicTask(node_heartbeat, every_seconds=15),
    periodic.PeriodicTask(publish_system_state, every_seconds=10, exclusive=True),
    # Job containers without a runner (the previous worker crashed): at startup and every minute.
    periodic.PeriodicTask(reap_workloads, every_seconds=60),
]


async def startup(ctx: dict[str, Any]) -> None:
    configure_logging()
    from app.core import telemetry

    telemetry.setup(service_name="akort-worker-gpu")
    warn_if_provider_requires_host(QUEUE_GPU)
    await asyncio.to_thread(warn_if_docker_unreachable, QUEUE_GPU)
    # Runners read this to tell a timeout apart from a worker shutdown.
    ctx["job_timeout_seconds"] = WorkerSettings.job_timeout
    ctx["lane"] = QUEUE_GPU
    log.info(
        "worker.gpu.started",
        queue=QUEUE_GPU,
        max_jobs=settings.gpu_worker_max_jobs,
        memory_admission=settings.gpu_worker_max_jobs > 1,
        job_timeout_hours=settings.training_job_timeout_hours,
    )
    ctx["periodic"] = periodic.start(ctx, PERIODIC)


async def shutdown(ctx: dict[str, Any]) -> None:
    await periodic.stop(ctx.get("periodic"))
    from app.db.session import dispose_engine
    from app.services.queue import close_connections

    await close_connections()
    await dispose_engine()
    from app.core import telemetry

    telemetry.shutdown()
    log.info("worker.gpu.stopped")


class WorkerSettings:
    # Every task is wrapped in a root span (no effect when tracing is off).
    # RAG jobs come to this queue only in single-lane mode (UNIFIED_MEMORY_SINGLE_LANE);
    # they are registered so that in that mode they do not get stuck in the queue.
    functions = [
        traced(f)
        for f in (
            run_training_job,
            run_export_job,
            run_evaluation,
            build_rag_index,
            run_rag_evaluation,
            # Starts the inference session; returns when ready (does not hold the GPU lane).
            start_inference_session,
        )
    ]
    # Periodic maintenance is in `PERIODIC`: it must not wait for this worker's single slot.
    cron_jobs: list[Any] = []
    on_startup = startup
    on_shutdown = shutdown
    queue_name = QUEUE_GPU
    # With more than one slot the memory ledger is active (services/admission).
    max_jobs = settings.gpu_worker_max_jobs
    # Past it, the container is stopped and the job becomes `failed` (workers/supervision.py).
    job_timeout = settings.training_job_timeout_hours * 60 * 60
    keep_result = 60 * 60 * 24
    max_tries = 1
    # Queue entries are JSON (not pickle): services/queue.py.
    job_serializer = job_serializer
    job_deserializer = job_deserializer
    redis_settings: RedisSettings = redis_settings(QUEUE_GPU)
    health_check_interval = 30
