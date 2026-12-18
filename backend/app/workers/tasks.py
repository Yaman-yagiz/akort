"""Maintenance and CPU tasks."""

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
    """Dataset validation pipeline (Section 6.3).

    EVERY exception makes the version `invalid` with a readable error. An unexpected
    error (e.g. a RecursionError on deeply nested JSON) used to bring down the task,
    and the version stayed `validating` forever.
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
        # Real analysis of audio files is part of the validation chain; the task
        # used to be registered but was NEVER queued anywhere.
        await enqueue("analyze_audio_dataset", version_id, queue=QUEUE_CPU)
    return result


async def analyze_audio_dataset(ctx: dict[str, Any], version_id: str) -> dict[str, Any]:
    """Real analysis of audio files (Section 11.2)."""
    from app.services.audio_analysis import analyze_version, record_failure

    try:
        return await analyze_version(uuid.UUID(version_id))
    except Exception as exc:
        log.exception("audio_analysis.crashed", version_id=version_id)
        await record_failure(uuid.UUID(version_id), exc)
        return {"status": "failed", "error": type(exc).__name__}


async def gc_checkpoints(ctx: dict[str, Any]) -> dict[str, Any]:
    """Cleans up leftovers of out-of-policy and deleted checkpoints.

    The disk is measured BEFORE and AFTER. The number of deleted objects does NOT
    SAY how much the disk really freed up: the object store returns space with a
    delay, and in between the disk may look even fuller. The two numbers are
    reported separately; putting one in place of the other misleads the user.
    """
    async with session_scope() as session:
        before = await disk_status(session, max_age=0)
        result = await retention.collect_orphan_artifacts(session)
        # Checkpoint objects without a record are NOT DELETED here, only
        # reported: deleting is a separate step the admin approves
        # (/infrastructure/storage/unregistered-checkpoints).
        unregistered = await retention.scan_unregistered_checkpoints(session)
        after = await disk_status(session, max_age=0)
    release = retention.measure_release(
        used_before=before.used_bytes,
        used_after=after.used_bytes,
        objects_removed=int(result.get("objects_removed") or 0),
        bookkeeping_bytes=0,
    )
    # `result` and `release` carry the same key (`objects_removed`); passing both
    # as separate `**` was a TypeError and the hourly GC failed on every
    # run. The test that looked at the source text could not catch this.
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
    """Aborts half-finished uploads and deletes their parts in MinIO."""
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
    """Marks jobs with a stale heartbeat as orphaned (Section 15.1).

    Training jobs and export jobs are handled in the SAME sweep. Keeping the two
    in separate places meant a guard would be written for one and forgotten for
    the other - and that is exactly what had happened.
    """
    count = await sweep_orphaned_jobs()
    exports = await sweep_orphaned_exports()
    # `queued` jobs whose queue entry was lost (a class the heartbeat sweeper
    # cannot see): they are re-queued once.
    lost = await sweep_lost_queued_jobs()
    # Memory ledger: reservations whose runner crashed before releasing (services/admission).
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
    """Publishes queue and disk status to SSE."""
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
    """Stops job containers/processes that have no runner (P9).

    Both workers run it every minute: while one is down the other
    sweeps. Stopping the same container twice is harmless.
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
    """Deletes job directories that have no owner left (workers/workspace_gc.py)."""
    from app.workers.workspace_gc import sweep_stale_workspaces

    return await sweep_stale_workspaces()


async def node_heartbeat(ctx: dict[str, Any]) -> dict[str, Any]:
    """Worker node heartbeat and GPU telemetry (also when idle)."""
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
    """Deletes audit records past the retention period (default: off).

    The deletion is an audit record too: how many records before which date were
    deleted is written. Otherwise records being missing could not be told apart
    from records being deleted.
    """
    from app.services import audit

    return await audit.purge_expired()


async def deliver_webhook(ctx: dict[str, Any], delivery_id: str) -> dict[str, Any]:
    """A single webhook delivery attempt; the retry schedules itself."""
    from app.services import webhooks

    return await webhooks.deliver(uuid.UUID(delivery_id))
