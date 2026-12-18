"""Infrastructure screen data (Section 14.4)."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Any

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import desc, func, select
from sqlalchemy.dialects.postgresql import distinct_on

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
    """The queue is shared: a job's existence and position are visible to everyone
    (I should know why I am waiting); its NAME and id, however, belong to its
    project. For another project's job these are hidden and `restricted: true`
    is returned."""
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
        # The label of a training reservation is the job's name: hidden for another
        # project's job.
        if entry["kind"] != admission.TRAINING or visible is None:
            continue
        project = project_of.get(entry["ref_id"])
        if project is None or project not in visible:
            entry.update(label=None, ref_id=None, restricted=True)
    return ledger


async def _run_devices(session: Any, job_ids: list[uuid.UUID]) -> dict[uuid.UUID, int | None]:
    """The card of each job's last run."""
    if not job_ids:
        return {}
    rows = (
        await session.execute(
            select(TrainingRun.job_id, TrainingRun.device_index)
            .where(TrainingRun.job_id.in_(job_ids))
            .order_by(TrainingRun.created_at)
        )
    ).all()
    # Ordered read: a later run of the same job overwrites the earlier one.
    return {row[0]: row[1] for row in rows}


@router.get(
    "/devices", summary="GPU cards (card picker)", dependencies=[Allow("infrastructure:read")]
)
async def devices(session: DbSession, _user: CurrentUser) -> dict[str, Any]:
    """Cards of the machine that will take the job. The card picker in the training
    and session forms is shown only if there is more than one card (`multi_gpu`)."""
    from app.services import nodes

    node = await nodes.current_node(session)
    found = gpu_devices.node_devices(node)
    return {
        "node": node.hostname if node is not None else None,
        "multi_gpu": len(found) > 1,
        "devices": [d.to_dict() for d in found],
    }


@router.get("", summary="Infrastructure summary", dependencies=[Allow("infrastructure:read")])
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
            # The seed opens a node record for every provider; a never-run record of
            # an inactive provider is not a real machine
            # (Spark: "Mock GPU (8 GB)" showed as offline). The demo (mock)
            # node was never a real machine: once the install leaves demo mode
            # it is not listed even with history (Arch: 8-day-old "Mock GPU - DEMO").
            # A node with history from another real provider stays visible.
            continue
        node_payload.append(
            {
                "id": str(node.id),
                "hostname": node.hostname,
                "provider_kind": provider.kind if provider else None,
                "gpu_model": node.gpu_model,
                "gpu_count": node.gpu_count,
                "vram_total_mb": node.vram_total_mb,
                # With unified memory (DGX Spark) "VRAM" is the system's memory; the UI
                # builds the label accordingly.
                "unified_memory": bool(node.unified_memory),
                "backend": node.backend,
                # Inventory of the cards and the last heartbeat's measurement
                # (services/gpu_devices).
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

    # A single measurement: the disk status uses the same host measurement too. The
    # agent used to be called TWICE in the same request (~200 ms each).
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
    # Exports also enter the queue, but they NEVER SHOWED UP in this list: the user
    # got the "queued" message, then could not find the job in any indicator.
    # The counter (Redis) already counted them; it was the list that had
    # diverged.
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
            # The run's card (with more than one card); None if no card was chosen yet.
            device_index=device_of.get(j.id),
        )
        for j in running
    ]

    return {
        "nodes": node_payload,
        "compute_provider": settings.compute_provider,
        "gpu_concurrency": settings.gpu_worker_max_jobs,
        # Memory ledger with multiple slots: reservations of running jobs, waiting
        # jobs and their reasons (services/admission). None with a single slot.
        "memory_ledger": await _memory_ledger(session, visible, active_jobs),
        "queues": {
            QUEUE_GPU: await queue_length(QUEUE_GPU),
            QUEUE_CPU: await queue_length(QUEUE_CPU),
            QUEUE_MAINTENANCE: await queue_length(QUEUE_MAINTENANCE),
        },
        # Old field (the first running job); with multiple slots all are in `active_jobs`.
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
        # Real hardware measurement and its SOURCE (Section 15.2).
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
    "/telemetry", summary="GPU telemetry time series", dependencies=[Allow("infrastructure:read")]
)
async def telemetry(
    session: DbSession,
    user: CurrentUser,
    # UUID type: an invalid value gets 422 (it used to be an uncaught ValueError -> 500).
    run_id: uuid.UUID | None = Query(default=None),
    node_id: uuid.UUID | None = Query(default=None),
    minutes: int = Query(default=30, ge=1, le=1440),
    after_ts: datetime | None = Query(
        default=None,
        description=(
            "Only samples AFTER this moment (incremental polling; the window still applies)"
        ),
    ),
    limit: int = Query(default=500, ge=1, le=5000),
    device_index: int | None = Query(default=None, ge=0, le=63),
) -> list[dict[str, Any]]:
    """The NEWEST `limit` samples of the window, in ascending time order.

    LIMIT used to be applied in ascending order: when the window held more than
    `limit` samples (60 min at 5 s intervals = 720 samples, default 500), the
    NEWEST samples were dropped and the chart did not show the last ~18 minutes.

    With `after_ts` the client fetches only the samples after the last one it saw;
    the whole window is not resent on every poll.
    """
    stmt = select(*TELEMETRY_COLUMNS).where(
        GpuTelemetry.ts >= utcnow() - timedelta(minutes=minutes)
    )
    if after_ts is not None:
        stmt = stmt.where(GpuTelemetry.ts > after_ts)
    if run_id is not None:
        # Run-specific telemetry belongs to that run's project.
        run = (
            await session.execute(select(TrainingRun).where(TrainingRun.id == run_id))
        ).scalar_one_or_none()
        if run is None:
            raise NotFoundError("Run not found.")
        await get_project_for_user(session, run.project_id, user)
        stmt = stmt.where(GpuTelemetry.run_id == run_id)
    if node_id is not None:
        stmt = stmt.where(GpuTelemetry.node_id == node_id)
    if device_index is not None:
        # An old sample has no card info: it counts as card 0.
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
    summary="Orphan jobs and resume suggestion",
    dependencies=[Allow("infrastructure:read")],
)
async def orphans(
    session: DbSession,
    user: CurrentUser,
    limit: int = Query(default=100, ge=1, le=500),
) -> list[dict[str, Any]]:
    """The newest `limit` orphaned jobs; the last run of each in ONE query.

    The list used to be unbounded and a separate run query was sent for each job
    (N+1); the screen polls it every 30 s. Only jobs of visible projects (name,
    error message, project id).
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
                    .ext(distinct_on(TrainingRun.job_id))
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


# --- Unregistered checkpoint objects ------------------------------------------


@router.get(
    "/storage/unregistered-checkpoints",
    summary="Checkpoint objects without a record (dry run; nothing is deleted)",
    dependencies=[Allow("infrastructure:operate")],
)
async def unregistered_checkpoints(session: DbSession, _user: CurrentUser) -> dict[str, Any]:
    """Checkpoint prefixes that are in the object store but have no database record.

    Deletion is a separate, confirmed step (`.../purge`): first you see what will be
    deleted and how much space will be freed.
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
    summary="Delete the approved unrecorded checkpoint prefixes",
    dependencies=[Allow("infrastructure:operate")],
)
async def purge_unregistered_checkpoints(
    payload: PurgeUnregisteredRequest,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> dict[str, Any]:
    """Only prefixes that were listed in the dry run AND still have no record are deleted."""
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
