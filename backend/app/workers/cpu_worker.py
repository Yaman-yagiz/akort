"""arq CPU worker (queue=cpu): veri dogrulama, export, GC, bakim."""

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

# Sik calisan bakim (workers/periodic.py): is yuvasini beklemez. Spark'ta bu
# worker tek yuvalidir (CPU_WORKER_MAX_JOBS=1); uzun bir is oturum kirasinin
# yenilenmesini bekletip calisan bir oturumu dusurebilirdi.
PERIODIC = [
    # Orphan taramasi: butun kopyalarda dakikada bir kez.
    periodic.PeriodicTask(sweep_orphans, every_seconds=60, exclusive=True),
    periodic.PeriodicTask(reap_workloads, every_seconds=60),
    # Hazir cikarim oturumlarinin kirasi, suresi ve sagligi.
    periodic.PeriodicTask(keep_inference_sessions, every_seconds=30, exclusive=True),
    # Kosucusunun silemedigi is dizinleri (worker oldu, makine yeniden basladi).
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
    # RAG kosucusu hangi seritte oldugunu buradan okur (GPU seridinde GPU alir).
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
    # Her gorev kok span ile sarilir (izleme kapaliysa etkisiz).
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
    # Birlesik bellekte (DGX Spark) 1 onerilir: GGUF donusumu ve RAG
    # gommeleri egitimle ayni bellek havuzunu kullanir (CPU_WORKER_MAX_JOBS).
    max_jobs = settings.cpu_worker_max_jobs
    job_timeout = 60 * 60 * settings.cpu_job_timeout_hours
    keep_result = 60 * 60 * 24
    max_tries = 2
    # Kuyruk kayitlari JSON'dur (pickle degil): services/queue.py.
    job_serializer = job_serializer
    job_deserializer = job_deserializer
    redis_settings: RedisSettings = redis_settings(QUEUE_CPU)
    health_check_interval = 30


def _register_cron() -> None:
    from arq import cron

    # Yalnizca seyrek gorevler: en kotu durumda bir is bitene kadar gecikirler,
    # yigilmazlar. Sik bakim `PERIODIC`te.
    WorkerSettings.cron_jobs = [
        # GC saatlik, yarim yuklemeler gunluk.
        cron(gc_checkpoints, minute={7}),
        cron(cleanup_stale_uploads, hour={3}, minute={17}),
        # Saklama suresi (varsayilan kapali): gunluk, trafigin en az oldugu saatte.
        cron(purge_audit_logs, hour={4}, minute={23}),
    ]


_register_cron()
