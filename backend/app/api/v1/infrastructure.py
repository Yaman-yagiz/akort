"""Infrastructure ekrani verileri (Bolum 14.4)."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Any

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import desc, func, select

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    client_ip,
    get_project_for_user,
    scope_to_projects,
    visible_project_ids,
)
from app.core.config import settings
from app.core.errors import NotFoundError
from app.db.base import utcnow
from app.models.enums import ExportStatus, JobStatus
from app.models.infra import ComputeNode, ComputeProviderRecord
from app.models.outputs import ExportJob
from app.models.training import GpuTelemetry, TrainingJob, TrainingRun
from app.services import gpu_devices, retention
from app.services.audit import AuditAction, record_audit
from app.services.disk import disk_status
from app.services.host_metrics import collect_host_metrics
from app.services.nodes import latest_telemetry_by_node
from app.services.queue import QUEUE_CPU, QUEUE_GPU, QUEUE_MAINTENANCE, queue_length

router = APIRouter(prefix="/infrastructure", tags=["infrastructure"])


def _job_label(
    visible: list[uuid.UUID] | None, project_id: uuid.UUID, **fields: Any
) -> dict[str, Any]:
    """Kuyruk paylasimlidir: isin varligi ve sirasi herkese gorunur (neden
    bekledigimi bilmeliyim); ADI ve kimligi ise projesinin bilgisidir.
    Baska projenin isinde bunlar gizlenir ve `restricted: true` doner."""
    if visible is None or project_id in visible:
        return fields
    hidden = {key: None for key in ("id", "name") if key in fields}
    return {**fields, **hidden, "restricted": True}


async def _memory_ledger(
    session: Any, visible: list[uuid.UUID] | None, active_jobs: list[TrainingJob]
) -> dict[str, Any] | None:
    from app.services import admission

    if not admission.enabled():
        return None
    ledger = await admission.ledger(session)
    project_of = {str(j.id): j.project_id for j in active_jobs}
    for entry in [*ledger["held"], *ledger["waiting"]]:
        # Egitim ayirmasinin etiketi isin adidir: baska projenin isinde gizlenir.
        if entry["kind"] != admission.TRAINING or visible is None:
            continue
        project = project_of.get(entry["ref_id"])
        if project is None or project not in visible:
            entry.update(label=None, ref_id=None, restricted=True)
    return ledger


async def _run_devices(session: Any, job_ids: list[uuid.UUID]) -> dict[uuid.UUID, int | None]:
    """Islerin son kosusunun karti."""
    if not job_ids:
        return {}
    rows = (
        await session.execute(
            select(TrainingRun.job_id, TrainingRun.device_index)
            .where(TrainingRun.job_id.in_(job_ids))
            .order_by(TrainingRun.created_at)
        )
    ).all()
    # Sirali okuma: ayni isin sonraki kosusu oncekinin uzerine yazar.
    return {row[0]: row[1] for row in rows}


@router.get(
    "/devices", summary="GPU kartlari (kart secici)", dependencies=[Allow("infrastructure:read")]
)
async def devices(session: DbSession, _user: CurrentUser) -> dict[str, Any]:
    """Isi alacak makinenin kartlari. Egitim ve oturum formundaki kart secici
    yalnizca birden fazla kart varsa gorunur (`multi_gpu`)."""
    from app.services import nodes

    node = await nodes.current_node(session)
    found = gpu_devices.node_devices(node)
    return {
        "node": node.hostname if node is not None else None,
        "multi_gpu": len(found) > 1,
        "devices": [d.to_dict() for d in found],
    }


@router.get("", summary="Altyapi ozeti", dependencies=[Allow("infrastructure:read")])
async def overview(session: DbSession, user: CurrentUser) -> dict[str, Any]:
    visible = await visible_project_ids(session, user)
    nodes = list((await session.execute(select(ComputeNode))).scalars())
    providers = {p.id: p for p in (await session.execute(select(ComputeProviderRecord))).scalars()}
    stale_cutoff = utcnow() - timedelta(seconds=settings.heartbeat_stale_seconds)

    latest_by_node = await latest_telemetry_by_node(session, [node.id for node in nodes])

    node_payload = []
    for node in nodes:
        latest = latest_by_node.get(node.id)
        provider = providers.get(node.provider_id)
        if (
            provider is not None
            and provider.kind != settings.compute_provider
            and (node.last_heartbeat_at is None or provider.kind == "mock")
        ):
            # Tohum her saglayici icin bir dugum kaydi acar; etkin olmayan
            # saglayicinin hic calismamis kaydi gercek bir makine degildir
            # (Spark: "Mock GPU (8 GB)" cevrimdisi gorunuyordu). Demo (mock)
            # dugumu hic gercek makine olmadi: kurulum demo kipinden cikinca
            # gecmisi olsa da listelenmez (Arch: 8 gunluk "Mock GPU - DEMO").
            # Baska bir gercek saglayicinin gecmisi olan dugumu gorunur kalir.
            continue
        node_payload.append(
            {
                "id": str(node.id),
                "hostname": node.hostname,
                "provider_kind": provider.kind if provider else None,
                "gpu_model": node.gpu_model,
                "gpu_count": node.gpu_count,
                "vram_total_mb": node.vram_total_mb,
                # Birlesik bellekte (DGX Spark) "VRAM" sistemin bellegidir; arayuz
                # etiketi buna gore kurar.
                "unified_memory": bool(node.unified_memory),
                "backend": node.backend,
                # Kartlarin envanteri ve son nabzin olcumu (services/gpu_devices).
                "devices": [d.to_dict() for d in gpu_devices.node_devices(node)],
                "cpu_cores": node.cpu_cores,
                "ram_total_mb": node.ram_total_mb,
                "driver_version": node.driver_version,
                "cuda_version": node.cuda_version,
                "status": node.status,
                "last_heartbeat_at": node.last_heartbeat_at,
                "heartbeat_stale": (
                    node.last_heartbeat_at is None or node.last_heartbeat_at < stale_cutoff
                ),
                "telemetry": (
                    {
                        "ts": latest.ts,
                        "device_index": latest.device_index,
                        "vram_used_mb": latest.vram_used_mb,
                        "vram_total_mb": latest.vram_total_mb,
                        "utilization_percent": latest.utilization_percent,
                        "temperature_c": latest.temperature_c,
                        "power_watts": latest.power_watts,
                        "throttling": latest.throttling,
                        "host_ram_used_mb": latest.host_ram_used_mb,
                        "host_ram_total_mb": latest.host_ram_total_mb,
                    }
                    if latest is not None
                    else None
                ),
            }
        )

    # Tek olcum: disk durumu da ayni host olcumunu kullanir. Eskiden ayni
    # istekte ajan IKI kez cagriliyordu (her biri ~200 ms).
    host = await collect_host_metrics()

    active_jobs = list(
        (
            await session.execute(
                select(TrainingJob)
                .where(
                    TrainingJob.status.in_(
                        [JobStatus.PREPARING, JobStatus.RUNNING, JobStatus.QUEUED]
                    )
                )
                .order_by(TrainingJob.queued_at)
            )
        ).scalars()
    )
    # Export'lar da kuyruga girer ama bu listede HIC GORUNMUYORDU: kullanici
    # "kuyruga alindi" mesajini aliyor, sonra isi hicbir gostergede
    # bulamiyordu. Sayac (Redis) onlari zaten sayiyordu; ayrismis olan
    # listeydi.
    active_exports = list(
        (
            await session.execute(
                select(ExportJob)
                .where(
                    ExportJob.status.in_(
                        [ExportStatus.QUEUED, ExportStatus.PREPARING, ExportStatus.RUNNING]
                    )
                )
                .order_by(ExportJob.created_at)
            )
        ).scalars()
    )
    disk = await disk_status(session, host=host)

    queued_entries: list[dict[str, Any]] = [
        _job_label(
            visible,
            j.project_id,
            id=str(j.id),
            kind="training",
            name=j.name,
            queued_at=j.queued_at,
            estimated_vram_mb=j.estimated_vram_mb,
        )
        for j in active_jobs
        if j.status == str(JobStatus.QUEUED)
    ]
    queued_entries += [
        _job_label(
            visible,
            e.project_id,
            id=str(e.id),
            kind="export",
            name=e.target,
            queued_at=e.created_at,
            estimated_vram_mb=None,
        )
        for e in active_exports
        if e.status == str(ExportStatus.QUEUED)
    ]
    queued_entries.sort(key=lambda item: item["queued_at"] or utcnow())
    for index, entry in enumerate(queued_entries):
        entry["position"] = index + 1

    running = [
        j for j in active_jobs if j.status in {str(JobStatus.RUNNING), str(JobStatus.PREPARING)}
    ]
    device_of = await _run_devices(session, [j.id for j in running])
    running_jobs = [
        _job_label(
            visible,
            j.project_id,
            id=str(j.id),
            name=j.name,
            stage=j.stage,
            status=j.status,
            estimated_vram_mb=j.estimated_vram_mb,
            # Kosunun karti (birden fazla kartta); kart henuz secilmediyse None.
            device_index=device_of.get(j.id),
        )
        for j in running
    ]

    return {
        "nodes": node_payload,
        "compute_provider": settings.compute_provider,
        "gpu_concurrency": settings.gpu_worker_max_jobs,
        # Coklu yuvada bellek defteri: kosan islerin ayirmalari, bekleyenler
        # ve nedenleri (services/admission). Tek yuvada None.
        "memory_ledger": await _memory_ledger(session, visible, active_jobs),
        "queues": {
            QUEUE_GPU: await queue_length(QUEUE_GPU),
            QUEUE_CPU: await queue_length(QUEUE_CPU),
            QUEUE_MAINTENANCE: await queue_length(QUEUE_MAINTENANCE),
        },
        # Eski alan (ilk kosan is); coklu yuvada hepsi `active_jobs`ta.
        "active_job": (
            {key: value for key, value in running_jobs[0].items() if key != "estimated_vram_mb"}
            if running_jobs
            else None
        ),
        "active_jobs": running_jobs,
        "queue": queued_entries,
        "running_exports": [
            _job_label(visible, e.project_id, id=str(e.id), target=e.target, status=e.status)
            for e in active_exports
            if e.status != str(ExportStatus.QUEUED)
        ],
        "disk": disk.to_dict(),
        # Gercek donanim olcumu ve KAYNAGI (Bolum 15.2).
        "host": host.to_dict(),
    }


TELEMETRY_COLUMNS = (
    GpuTelemetry.ts,
    GpuTelemetry.device_index,
    GpuTelemetry.vram_used_mb,
    GpuTelemetry.vram_total_mb,
    GpuTelemetry.utilization_percent,
    GpuTelemetry.temperature_c,
    GpuTelemetry.power_watts,
    GpuTelemetry.throttling,
    GpuTelemetry.host_ram_used_mb,
    GpuTelemetry.host_ram_total_mb,
)


@router.get(
    "/telemetry", summary="GPU telemetri zaman serisi", dependencies=[Allow("infrastructure:read")]
)
async def telemetry(
    session: DbSession,
    user: CurrentUser,
    # UUID tipi: gecersiz deger 422 (eskiden yakalanmayan ValueError -> 500).
    run_id: uuid.UUID | None = Query(default=None),
    node_id: uuid.UUID | None = Query(default=None),
    minutes: int = Query(default=30, ge=1, le=1440),
    after_ts: datetime | None = Query(
        default=None,
        description="Yalnizca bu andan SONRAKI ornekler (artimli yoklama; pencere yine gecerli)",
    ),
    limit: int = Query(default=500, ge=1, le=5000),
    device_index: int | None = Query(default=None, ge=0, le=63),
) -> list[dict[str, Any]]:
    """Pencerenin EN YENI `limit` ornegi, zamana gore artan sirada.

    Eskiden artan sirada LIMIT uygulaniyordu: pencere `limit`'ten fazla
    ornek icerdiginde (5 sn aralikla 60 dk = 720 ornek, varsayilan 500)
    en YENI ornekler dusuyor ve grafik son ~18 dakikayi gostermiyordu.

    `after_ts` ile istemci yalnizca son gordugu ornekten sonrakileri
    ceker; her yoklamada tum pencere yeniden gonderilmez.
    """
    stmt = select(*TELEMETRY_COLUMNS).where(
        GpuTelemetry.ts >= utcnow() - timedelta(minutes=minutes)
    )
    if after_ts is not None:
        stmt = stmt.where(GpuTelemetry.ts > after_ts)
    if run_id is not None:
        # Kosuya ozel telemetri o kosunun projesine aittir.
        run = (
            await session.execute(select(TrainingRun).where(TrainingRun.id == run_id))
        ).scalar_one_or_none()
        if run is None:
            raise NotFoundError("Run bulunamadi.")
        await get_project_for_user(session, run.project_id, user)
        stmt = stmt.where(GpuTelemetry.run_id == run_id)
    if node_id is not None:
        stmt = stmt.where(GpuTelemetry.node_id == node_id)
    if device_index is not None:
        # Eski ornekte kart bilgisi yoktur: 0. kart sayilir.
        stmt = stmt.where(func.coalesce(GpuTelemetry.device_index, 0) == device_index)
    rows = (await session.execute(stmt.order_by(desc(GpuTelemetry.ts)).limit(limit))).all()
    return [
        {
            "ts": r.ts,
            "device_index": r.device_index,
            "vram_used_mb": r.vram_used_mb,
            "vram_total_mb": r.vram_total_mb,
            "utilization_percent": r.utilization_percent,
            "temperature_c": r.temperature_c,
            "power_watts": r.power_watts,
            "throttling": r.throttling,
            "host_ram_used_mb": r.host_ram_used_mb,
            "host_ram_total_mb": r.host_ram_total_mb,
        }
        for r in reversed(rows)
    ]


@router.get(
    "/orphans",
    summary="Orphan job'lar ve devam onerisi",
    dependencies=[Allow("infrastructure:read")],
)
async def orphans(
    session: DbSession,
    user: CurrentUser,
    limit: int = Query(default=100, ge=1, le=500),
) -> list[dict[str, Any]]:
    """En yeni `limit` orphan is; her birinin son kosusu TEK sorguda.

    Eskiden liste sinirsizdi ve her is icin ayri bir kosu sorgusu
    atiliyordu (N+1); ekran bunu 30 sn'de bir yokluyor. Yalnizca
    gorulebilir projelerin isleri (ad, hata mesaji, proje kimligi).
    """
    scope = await visible_project_ids(session, user)
    jobs = list(
        (
            await session.execute(
                scope_to_projects(
                    select(TrainingJob)
                    .where(TrainingJob.status == JobStatus.ORPHANED)
                    .order_by(desc(TrainingJob.updated_at), desc(TrainingJob.id))
                    .limit(limit),
                    TrainingJob.project_id,
                    scope,
                )
            )
        ).scalars()
    )
    latest_runs: dict[uuid.UUID, TrainingRun] = {}
    if jobs:
        latest_runs = {
            run.job_id: run
            for run in (
                await session.execute(
                    select(TrainingRun)
                    .where(TrainingRun.job_id.in_([job.id for job in jobs]))
                    .distinct(TrainingRun.job_id)
                    .order_by(TrainingRun.job_id, desc(TrainingRun.created_at))
                )
            ).scalars()
        }
    out: list[dict[str, Any]] = []
    for job in jobs:
        run = latest_runs.get(job.id)
        out.append(
            {
                "job_id": str(job.id),
                "name": job.name,
                "project_id": str(job.project_id),
                "last_heartbeat_at": run.last_heartbeat_at if run else None,
                "last_step": run.current_step if run else None,
                "can_resume": bool(run and run.best_checkpoint_id),
                "message": job.error_message,
            }
        )
    return out


# --- Kayit disi checkpoint nesneleri ------------------------------------------


@router.get(
    "/storage/unregistered-checkpoints",
    summary="Kaydi olmayan checkpoint nesneleri (deneme; hicbir sey silinmez)",
    dependencies=[Allow("infrastructure:operate")],
)
async def unregistered_checkpoints(session: DbSession, _user: CurrentUser) -> dict[str, Any]:
    """Nesne deposunda olup veritabaninda karsiligi olmayan checkpoint onekleri.

    Silme ayri ve onayli bir adimdir (`.../purge`): once ne silinecegi ve ne
    kadar yer acilacagi gorulur.
    """
    items = await retention.scan_unregistered_checkpoints(session)
    return {
        "items": [item.to_dict() for item in items],
        "count": len(items),
        "total_bytes": sum(item.size_bytes for item in items),
        "grace_seconds": int(retention.UNREGISTERED_GRACE.total_seconds()),
    }


class PurgeUnregisteredRequest(BaseModel):
    prefixes: list[str] = Field(min_length=1, max_length=500)
    reason: str | None = Field(default=None, max_length=500)


@router.post(
    "/storage/unregistered-checkpoints/purge",
    summary="Onaylanan kayit disi checkpoint oneklerini sil",
    dependencies=[Allow("infrastructure:operate")],
)
async def purge_unregistered_checkpoints(
    payload: PurgeUnregisteredRequest,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> dict[str, Any]:
    """Yalnizca denemede listelenen VE hala kaydi olmayan onekler silinir."""
    result = await retention.purge_unregistered_checkpoints(session, payload.prefixes)
    await record_audit(
        session,
        action=AuditAction.STORAGE_PURGE_UNREGISTERED,
        user_id=user.id,
        actor_email=user.email,
        object_type="storage",
        object_id=None,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "removed": [item["prefix"] for item in result["removed"]],
            "skipped": result["skipped"],
            "bytes_removed": result["bytes_removed"],
            "reason": payload.reason,
        },
    )
    after = await disk_status(session, max_age=0)
    return {**result, "disk": after.to_dict()}
