"""Bakim ve CPU gorevleri."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import select

from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.session import session_scope
from app.models.dataset import DatasetUpload
from app.models.enums import JobStatus
from app.models.training import TrainingJob, TrainingRun
from app.services import retention, storage
from app.services.dataset_pipeline import process_version
from app.services.disk import disk_status
from app.services.orphan import (
    sweep_lost_queued_jobs,
    sweep_orphaned_exports,
    sweep_orphaned_jobs,
)
from app.services.queue import publish, system_channel

log = get_logger(__name__)

STALE_UPLOAD_HOURS = 24


async def validate_dataset_version(ctx: dict[str, Any], version_id: str) -> dict[str, Any]:
    """Veri seti dogrulama hatti (Bolum 6.3).

    HER istisna versiyonu okunur bir hatayla `invalid` yapar. Eskiden
    beklenmeyen bir hata (ornegin derin ic ice JSON'da RecursionError)
    gorevi dusuruyor ve versiyon sonsuza dek `validating`de kaliyordu.
    """
    from app.services.dataset_pipeline import mark_failed
    from app.services.queue import QUEUE_CPU, enqueue

    version_uuid = uuid.UUID(version_id)
    try:
        result = await process_version(version_uuid)
    except Exception as exc:
        log.exception("dataset.validation_crashed", version_id=version_id)
        await mark_failed(version_uuid, exc)
        return {"status": "invalid", "error": type(exc).__name__}
    if result.get("audio_analysis_needed"):
        # Ses dosyalarinin gercek analizi dogrulama zincirinin parcasidir;
        # eskiden gorev kayitliydi ama HICBIR yerde kuyruga alinmiyordu.
        await enqueue("analyze_audio_dataset", version_id, queue=QUEUE_CPU)
    return result


async def analyze_audio_dataset(ctx: dict[str, Any], version_id: str) -> dict[str, Any]:
    """Ses dosyalarinin gercek analizi (Bolum 11.2)."""
    from app.services.audio_analysis import analyze_version, record_failure

    try:
        return await analyze_version(uuid.UUID(version_id))
    except Exception as exc:
        log.exception("audio_analysis.crashed", version_id=version_id)
        await record_failure(uuid.UUID(version_id), exc)
        return {"status": "failed", "error": type(exc).__name__}


async def gc_checkpoints(ctx: dict[str, Any]) -> dict[str, Any]:
    """Politika disi ve silinmis checkpoint kalintilarini temizler.

    Disk ONCE ve SONRA olculur. Silinen nesne sayisi, diskin gercekten
    ne kadar bosaldigini SOYLEMEZ: nesne deposu alani gecikmeli iade
    eder ve arada disk daha da dolu gorunebilir. Iki sayi ayri ayri
    raporlanir; birini digerinin yerine koymak kullaniciyi yaniltir.
    """
    async with session_scope() as session:
        before = await disk_status(session, max_age=0)
        result = await retention.collect_orphan_artifacts(session)
        # Kaydi olmayan checkpoint nesneleri burada SILINMEZ, yalnizca
        # raporlanir: silme yoneticinin onayladigi ayri bir adimdir
        # (/infrastructure/storage/unregistered-checkpoints).
        unregistered = await retention.scan_unregistered_checkpoints(session)
        after = await disk_status(session, max_age=0)
    release = retention.measure_release(
        used_before=before.used_bytes,
        used_after=after.used_bytes,
        objects_removed=int(result.get("objects_removed") or 0),
        bookkeeping_bytes=0,
    )
    # `result` ve `release` ayni anahtari (`objects_removed`) tasir; ikisini
    # ayri `**` ile vermek TypeError'du ve saatlik GC her calismada
    # dusuyordu. Kaynak metnine bakan test bunu yakalayamiyordu.
    log.info("gc.completed", **{**result, **release}, disk_used_percent=after.used_percent)
    payload = {
        **result,
        "release": release,
        "disk": after.to_dict(),
        "unregistered_checkpoints": {
            "count": len(unregistered),
            "total_bytes": sum(item.size_bytes for item in unregistered),
        },
    }
    from app.services import webhooks

    await webhooks.notify_disk_state(after.to_dict())
    await publish(
        system_channel(),
        {"type": "gc", "result": payload, "disk": after.to_dict(), "ts": utcnow().isoformat()},
    )
    return payload


async def cleanup_stale_uploads(ctx: dict[str, Any]) -> dict[str, Any]:
    """Yarim kalan yuklemeleri iptal eder ve MinIO'daki parcalarini siler."""
    from datetime import timedelta

    cutoff = utcnow() - timedelta(hours=STALE_UPLOAD_HOURS)
    cleaned = 0
    async with session_scope() as session:
        rows = list(
            (
                await session.execute(
                    select(DatasetUpload).where(
                        DatasetUpload.completed_at.is_(None),
                        DatasetUpload.aborted_at.is_(None),
                        DatasetUpload.created_at < cutoff,
                    )
                )
            ).scalars()
        )
        for upload in rows:
            if upload.upload_id:
                await storage.abort_multipart("datasets", upload.s3_key, upload.upload_id)
            upload.aborted_at = utcnow()
            cleaned += 1
    log.info("uploads.cleanup", cleaned=cleaned)
    return {"cleaned": cleaned}


async def sweep_orphans(ctx: dict[str, Any]) -> dict[str, Any]:
    """Bayat heartbeat'li job'lari orphaned isaretler (Bolum 15.1).

    Egitim isleri ve export isleri AYNI supurmede ele alinir. Ikisini
    ayri yerlerde tutmak, birine koruma yazilip digerinin unutulmasi
    demekti - nitekim oyle olmustu.
    """
    count = await sweep_orphaned_jobs()
    exports = await sweep_orphaned_exports()
    # Kuyruk kaydi kaybolmus `queued` isler (heartbeat supurucusunun
    # goremedigi sinif): bir kez yeniden kuyruga alinir.
    lost = await sweep_lost_queued_jobs()
    # Bellek defteri: kosucusu cokup birakilmamis ayirmalar (services/admission).
    from app.services import admission

    async with session_scope() as session:
        reservations = await admission.sweep_stale(session)
    if count or exports or lost["requeued"] or lost["failed"]:
        await publish(
            system_channel(),
            {
                "type": "orphans_detected",
                "count": count,
                "exports": exports,
                "requeued": lost["requeued"],
                "lost_failed": lost["failed"],
                "ts": utcnow().isoformat(),
            },
        )
    return {
        "orphaned": count,
        "orphaned_exports": exports,
        "requeued_lost": lost["requeued"],
        "failed_lost": lost["failed"],
        "released_reservations": reservations,
    }


async def publish_system_state(ctx: dict[str, Any]) -> dict[str, Any]:
    """Kuyruk ve disk durumunu SSE'ye yayinlar."""
    from app.services.queue import QUEUE_CPU, QUEUE_GPU, queue_length

    async with session_scope() as session:
        disk = await disk_status(session)
        active = list(
            (
                await session.execute(
                    select(TrainingJob).where(
                        TrainingJob.status.in_(
                            [JobStatus.QUEUED, JobStatus.PREPARING, JobStatus.RUNNING]
                        )
                    )
                )
            ).scalars()
        )
        runs = {
            r.job_id: r
            for r in (
                await session.execute(
                    select(TrainingRun).where(
                        TrainingRun.job_id.in_([j.id for j in active] or [uuid.uuid4()])
                    )
                )
            ).scalars()
        }
    payload = {
        "type": "system_state",
        "ts": utcnow().isoformat(),
        "queues": {
            "gpu": await queue_length(QUEUE_GPU),
            "cpu": await queue_length(QUEUE_CPU),
        },
        "disk": disk.to_dict(),
        "active": [
            {
                "job_id": str(j.id),
                "name": j.name,
                "status": j.status,
                "stage": j.stage,
                "current_step": runs[j.id].current_step if j.id in runs else 0,
                "total_steps": runs[j.id].total_steps if j.id in runs else None,
            }
            for j in active
        ],
    }
    await publish(system_channel(), payload)
    return {"published": True}


async def reap_workloads(ctx: dict[str, Any]) -> dict[str, int]:
    """Kosucusu olmayan is konteynerlerini/sureclerini durdurur (P9).

    Her iki worker da dakikada bir calistirir: biri kapaliyken digeri
    supurur. Ayni konteyneri iki kez durdurmak zararsizdir.
    """
    from app.workers.supervision import reap_unsupervised

    result = await reap_unsupervised()
    if result["stopped"]:
        await publish(
            system_channel(),
            {"type": "workloads_reaped", **result, "ts": utcnow().isoformat()},
        )
    return result


async def gc_workspaces(ctx: dict[str, Any]) -> dict[str, int]:
    """Sahibi kalmamis is dizinlerini siler (workers/workspace_gc.py)."""
    from app.workers.workspace_gc import sweep_stale_workspaces

    return await sweep_stale_workspaces()


async def node_heartbeat(ctx: dict[str, Any]) -> dict[str, Any]:
    """Worker node heartbeat'i ve GPU telemetrisi (bos zamanlarda da)."""
    from app.compute import get_provider
    from app.models.infra import ComputeNode, ComputeProviderRecord
    from app.services.nodes import apply_node_info

    provider = get_provider()
    info = await provider.describe_node()
    async with session_scope() as session:
        node = (
            await session.execute(select(ComputeNode).where(ComputeNode.hostname == info.hostname))
        ).scalar_one_or_none()
        if node is None:
            record = (
                await session.execute(
                    select(ComputeProviderRecord).where(ComputeProviderRecord.kind == provider.kind)
                )
            ).scalar_one_or_none()
            if record is None:
                record = ComputeProviderRecord(kind=provider.kind, name=provider.kind)
                session.add(record)
                await session.flush()
            node = ComputeNode(provider_id=record.id, hostname=info.hostname)
            session.add(node)
        apply_node_info(node, info)
        node.last_heartbeat_at = utcnow()
        if node.status != "busy":
            node.status = "online"
    return {"hostname": info.hostname}


async def purge_audit_logs(ctx: dict[str, Any]) -> dict[str, Any]:
    """Saklama suresini asan denetim kayitlarini siler (varsayilan: kapali).

    Silme de bir denetim kaydidir: kac kaydin hangi tarihten once
    silindigi yazilir. Aksi halde kayitlarin eksik olmasi ile silinmis
    olmasi ayirt edilemezdi.
    """
    from app.services import audit

    return await audit.purge_expired()


async def deliver_webhook(ctx: dict[str, Any], delivery_id: str) -> dict[str, Any]:
    """Tek bir webhook gonderim denemesi; yeniden deneme kendi kendini zamanlar."""
    from app.services import webhooks

    return await webhooks.deliver(uuid.UUID(delivery_id))
