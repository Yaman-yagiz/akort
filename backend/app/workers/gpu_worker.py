"""arq GPU worker (queue=gpu).

Yuva sayisi `GPU_WORKER_MAX_JOBS` (varsayilan 1: isler sirayla, Bolum 2.3).
1'den buyukse isler ayni anda kosar ve bellegi defterden ister
(services/admission): butceye sigmayan is bekler.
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

# Is yuvasi tutmayan bakim gorevleri (workers/periodic.py). Eskiden arq cron'uydular
# ve tek yuvali bu worker'da her uzun egitimin ardinda yigiliyorlardi.
PERIODIC = [
    periodic.PeriodicTask(node_heartbeat, every_seconds=15),
    periodic.PeriodicTask(publish_system_state, every_seconds=10, exclusive=True),
    # Kosucusu olmayan is konteynerleri (onceki worker coktu): acilista ve dakikada bir.
    periodic.PeriodicTask(reap_workloads, every_seconds=60),
]


async def startup(ctx: dict[str, Any]) -> None:
    configure_logging()
    from app.core import telemetry

    telemetry.setup(service_name="akort-worker-gpu")
    warn_if_provider_requires_host(QUEUE_GPU)
    await asyncio.to_thread(warn_if_docker_unreachable, QUEUE_GPU)
    # Kosucular zaman asimini worker kapanisindan ayirmak icin okur.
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
    # Her gorev kok span ile sarilir (izleme kapaliysa etkisiz).
    # RAG isleri yalnizca tek serit kipinde (UNIFIED_MEMORY_SINGLE_LANE)
    # bu kuyruga gelir; kayitli olmalari o kipte kuyrukta kalmamalari icindir.
    functions = [
        traced(f)
        for f in (
            run_training_job,
            run_export_job,
            run_evaluation,
            build_rag_index,
            run_rag_evaluation,
            # Cikarim oturumunu baslatir; hazir olunca doner (GPU seridini tutmaz).
            start_inference_session,
        )
    ]
    # Periyodik bakim `PERIODIC`te: bu worker'in tek yuvasini beklememeli.
    cron_jobs: list[Any] = []
    on_startup = startup
    on_shutdown = shutdown
    queue_name = QUEUE_GPU
    # Birden fazla yuvada bellek defteri devrededir (services/admission).
    max_jobs = settings.gpu_worker_max_jobs
    # Asilinca konteyner durdurulur ve is `failed` olur (workers/supervision.py).
    job_timeout = settings.training_job_timeout_hours * 60 * 60
    keep_result = 60 * 60 * 24
    max_tries = 1
    # Kuyruk kayitlari JSON'dur (pickle degil): services/queue.py.
    job_serializer = job_serializer
    job_deserializer = job_deserializer
    redis_settings: RedisSettings = redis_settings(QUEUE_GPU)
    health_check_interval = 30
