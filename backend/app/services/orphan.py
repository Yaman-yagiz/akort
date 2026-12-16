"""Orphan (bayat heartbeat) job tespiti (Bolum 15.1).

Backend acilista ve `maintenance` kuyrugunda periyodik olarak calistirir.
"""

from __future__ import annotations

import uuid
from datetime import timedelta
from typing import Any

from sqlalchemy import select

from app.core.config import settings
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.session import session_scope
from app.models.enums import ExportStatus, JobErrorCode, JobStatus
from app.models.outputs import ExportJob
from app.models.training import JobEvent, TrainingJob, TrainingRun

log = get_logger(__name__)

# Export isleri heartbeat YAYMAZ: kisa omurludurler ve konteyner
# ciktisini worker toplar. Bu yuzden bayatlik olcusu, isin ne zamandan
# beri terminal olmayan bir durumda durdugudur. Deger, en uzun mesru
# export'tan (buyuk bir modelin GGUF quantization'i) belirgin olarak
# uzun secilir; erken sonlandirmak calisan bir isi oldurmek olurdu.
EXPORT_STALE_SECONDS = 6 * 60 * 60


async def sweep_orphaned_jobs() -> int:
    """Bayat heartbeat'i olan calisan job'lari `orphaned` isaretler.

    Kullaniciya son checkpoint'ten devam onerisi UI'da gosterilir.
    """

    cutoff = utcnow() - timedelta(seconds=settings.heartbeat_stale_seconds)
    swept = 0
    orphaned: list[tuple[uuid.UUID, dict[str, Any]]] = []
    async with session_scope() as session:
        stmt = select(TrainingJob).where(
            TrainingJob.status.in_([JobStatus.RUNNING, JobStatus.PREPARING])
        )
        jobs = list((await session.execute(stmt)).scalars())
        for job in jobs:
            run = (
                await session.execute(
                    select(TrainingRun)
                    .where(TrainingRun.job_id == job.id)
                    .order_by(TrainingRun.created_at.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            heartbeat = run.last_heartbeat_at if run else None
            reference = heartbeat or job.started_at or job.queued_at
            if reference is None or reference > cutoff:
                continue

            job.status = JobStatus.ORPHANED
            job.error_code = JobErrorCode.ORPHANED
            job.error_message = (
                "Worker heartbeat'i kesildi. Son checkpoint'ten devam edebilirsiniz."
            )
            job.finished_at = utcnow()
            session.add(
                JobEvent(
                    job_id=job.id,
                    run_id=run.id if run else None,
                    ts=utcnow(),
                    type="status",
                    payload_json={
                        "status": JobStatus.ORPHANED.value,
                        "reason": "stale_heartbeat",
                        "last_heartbeat_at": heartbeat.isoformat() if heartbeat else None,
                    },
                )
            )
            swept += 1
            orphaned.append((job.project_id, {"job_id": str(job.id), "name": job.name}))
            log.warning("job.orphaned", job_id=str(job.id))
    # Worker'in kopmasi da bir basarisizliktir; yalnizca konteyner hukmunu
    # bildirmek, en sessiz basarisizligi bildirimsiz birakirdi.
    from app.services import webhooks

    for project_id, data in orphaned:
        await webhooks.emit(
            "run.failed",
            project_id=project_id,
            data={**data, "status": JobStatus.ORPHANED.value, "error_code": "orphaned"},
        )
    return swept


# Kuyrukta (`queued`) bekleyen bir isin arq'ta karsiligi yoksa ne kadar
# sonra "kayip" sayilir. API isi once DB'ye yazar, SONRA kuyruga koyar;
# arada gecen kisa pencerede is arq'ta henuz yoktur.
QUEUED_LOST_GRACE_SECONDS = 180
REQUEUE_REASON = "requeued_lost_from_broker"


async def _training_jobs_in_broker() -> set[str] | None:
    """arq GPU kuyrugundaki (bekleyen + kosan) egitim islerinin DB kimlikleri.

    arq kosan isi de bitene kadar kuyruk kumesinde tutar. Redis'e
    ulasilamazsa None doner: bilinmeyen bir durumda tahminle is YAPILMAZ.
    """
    from arq.constants import job_key_prefix
    from arq.jobs import deserialize_job

    from app.services.queue import QUEUE_GPU, get_arq, job_deserializer

    try:
        pool = await get_arq(QUEUE_GPU)
        members = await pool.zrange(QUEUE_GPU, 0, -1)
        found: set[str] = set()
        for member in members:
            key = member.decode() if isinstance(member, bytes) else str(member)
            if key.startswith("cron:"):
                continue
            raw = await pool.get(job_key_prefix + key)
            if raw is None:
                continue
            try:
                definition = deserialize_job(raw, deserializer=job_deserializer)
            except Exception as exc:  # bozuk kayit: bu isi tanimayiz, baskasini etkilemez
                log.warning("orphan.broker_job_unreadable", key=key, error=str(exc)[:200])
                continue
            if definition.function == "run_training_job" and definition.args:
                found.add(str(definition.args[0]))
        return found
    except Exception as exc:
        log.warning("orphan.broker_unreachable", error=str(exc))
        return None


async def sweep_lost_queued_jobs() -> dict[str, int]:
    """arq'tan dusmus `queued` isleri bulur: bir kez yeniden kuyruga alir.

    Heartbeat supurucusu yalnizca PREPARING/RUNNING islere bakar. Kuyruk
    kaydi kaybolan (Redis yeniden basladi, worker isi aldiktan hemen sonra
    oldu ve arq denemeyi tuketti...) bir is DB'de sonsuza dek `queued`
    kaliyordu: hicbir worker onu almayacak, arayuz "sirada" gostermeye
    devam edecekti.

    Kural: ilk kayipta is AYNEN yeniden kuyruga alinir (kullanici onu
    kosturmak istemisti) ve bu olay olarak yazilir. Ikinci kez kaybolursa
    kosul tekrarliyor demektir; is `failed` (altyapi) olur ve neden yazilir.
    """
    from app.services.queue import QUEUE_GPU, enqueue

    cutoff = utcnow() - timedelta(seconds=QUEUED_LOST_GRACE_SECONDS)
    async with session_scope() as session:
        candidates = [
            job.id
            for job in (
                await session.execute(
                    select(TrainingJob).where(
                        TrainingJob.status == JobStatus.QUEUED,
                        TrainingJob.queued_at.is_not(None),
                        TrainingJob.queued_at < cutoff,
                    )
                )
            ).scalars()
        ]
    if not candidates:
        return {"requeued": 0, "failed": 0}
    in_broker = await _training_jobs_in_broker()
    if in_broker is None:
        return {"requeued": 0, "failed": 0}

    requeue: list[tuple[uuid.UUID, int]] = []
    failed = 0
    async with session_scope() as session:
        for job_id in candidates:
            if str(job_id) in in_broker:
                continue
            job = (
                await session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
            ).scalar_one_or_none()
            if job is None or job.status != JobStatus.QUEUED:
                continue
            previous = (
                await session.execute(
                    select(JobEvent.id).where(
                        JobEvent.job_id == job.id,
                        JobEvent.payload_json["reason"].as_string() == REQUEUE_REASON,
                    )
                )
            ).first()
            if previous is not None:
                job.status = JobStatus.FAILED
                job.error_code = JobErrorCode.INFRASTRUCTURE
                job.error_message = (
                    "Is kuyruk kaydini ikinci kez kaybetti ve hicbir worker tarafindan "
                    "alinmadi. Redis ve GPU worker'inin durumunu kontrol edip isi "
                    "yeniden baslatin."
                )
                job.finished_at = utcnow()
                session.add(
                    JobEvent(
                        job_id=job.id,
                        ts=utcnow(),
                        type="status",
                        payload_json={"status": JobStatus.FAILED.value, "reason": "lost_twice"},
                    )
                )
                failed += 1
                log.warning("job.lost_from_broker_twice", job_id=str(job.id))
                continue
            session.add(
                JobEvent(
                    job_id=job.id,
                    ts=utcnow(),
                    type="status",
                    payload_json={
                        "status": JobStatus.QUEUED.value,
                        "reason": REQUEUE_REASON,
                        "detail": (
                            "Is DB'de kuyrukta gorunuyordu ama kuyruk sisteminde "
                            "(arq) kaydi yoktu; yeniden kuyruga alindi."
                        ),
                    },
                )
            )
            requeue.append((job.id, int(job.priority)))
    for job_id, priority in requeue:
        await enqueue("run_training_job", str(job_id), queue=QUEUE_GPU, priority=priority)
        log.warning("job.requeued_lost_from_broker", job_id=str(job_id))
    return {"requeued": len(requeue), "failed": failed}


async def sweep_orphaned_exports() -> int:
    """Worker'i olen export islerini `failed` isaretler.

    Canli yasandi: worker bir export isini alip terminal duruma
    gecirmeden oldu. Is `queued` olarak kaldi ve arq onu bir daha hic
    dagitmadi. Daha kotusu, "bu versiyon icin ayni hedefte calisan bir
    export zaten var" koruyucusu devreye girdi ve kullanicinin YENIDEN
    DENEMESINI de engelledi: kalici olarak tikanmis bir hedef.

    Egitim isleri icin bu koruma vardi (`sweep_orphaned_jobs`); export
    isleri kapsam disindaydi. Ayni hata sinifi, kardes kod yolunda.
    """
    from app.models.infra import MemoryReservation
    from app.services import admission

    cutoff = utcnow() - timedelta(seconds=EXPORT_STALE_SECONDS)
    swept = 0
    async with session_scope() as session:
        # Bellek defterinde sira bekleyen is olu degildir: kosucusu her birkac
        # saniyede yer olup olmadigina bakar. Dolu bir Spark'ta bekleme 6 saati
        # gecebilir; sure, bellek ayrildigi andan sayilir. Kosucusu bekleme
        # sirasinda olen isin ayirmasini `admission.sweep_stale` birakir.
        reservations = {
            row.ref_id: row
            for row in (
                await session.execute(
                    select(MemoryReservation).where(
                        MemoryReservation.kind == admission.EXPORT,
                        MemoryReservation.status.in_(admission.OPEN),
                    )
                )
            ).scalars()
        }
        stmt = select(ExportJob).where(
            ExportJob.status.in_(
                [
                    str(ExportStatus.QUEUED),
                    str(ExportStatus.PREPARING),
                    str(ExportStatus.RUNNING),
                ]
            )
        )
        for job in (await session.execute(stmt)).scalars():
            reservation = reservations.get(job.id)
            if reservation is not None and reservation.status == admission.WAITING:
                continue
            reference = job.started_at or job.queued_at or job.created_at
            if reservation is not None and reservation.admitted_at is not None:
                reference = reservation.admitted_at
            if reference is None or reference > cutoff:
                continue
            job.status = str(ExportStatus.FAILED)
            job.error_code = "orphaned"
            job.error_message = (
                "Export isini yuruten worker yanit vermedi ve is hicbir zaman "
                "tamamlanmadi. Yeniden baslatabilirsiniz."
            )
            job.finished_at = utcnow()
            swept += 1
            log.warning("export.orphaned", export_id=str(job.id), target=job.target)
    return swept
