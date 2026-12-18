"""Checkpoint retention policy and GC (Section 2.4).

Per run `keep_best_n` (default 1) and `keep_last_n` (default 2).
Checkpoints outside the policy are deleted automatically when the run ends.
"""

from __future__ import annotations

import contextlib
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.logging import get_logger
from app.db.base import utcnow
from app.models.enums import JobStatus
from app.models.outputs import Artifact, Checkpoint, ExportJob
from app.models.training import TrainingJob, TrainingRun
from app.services import storage
from app.services.metric_semantics import lower_is_better as metric_lower_is_better

log = get_logger(__name__)


def checkpoint_object_prefix(checkpoint: Checkpoint) -> str:
    """Object prefix of a checkpoint; the trailing `/` is required.

    The stored `s3_prefix` has the form `runs/<id>/checkpoints/step-10` (no
    trailing `/`) and the object store matches prefixes as strings: the prefix
    `step-10` also covers `step-100/...` and `step-1000/...` objects. Deleting
    step-10 (by hand, by the retention policy or in garbage collection) used
    to delete the weights of the same run's step-100 checkpoint as well; that
    checkpoint is often the best one and the source of the model version.
    """
    return checkpoint.s3_prefix.rstrip("/") + "/"


def _policy(job: TrainingJob) -> tuple[int, int]:
    retention = (job.config_json or {}).get("retention") or {}
    keep_best = int(retention.get("keep_best_n", settings.default_keep_best_n))
    keep_last = int(retention.get("keep_last_n", settings.default_keep_last_n))
    return keep_best, keep_last


def select_survivors(
    checkpoints: list[Checkpoint], *, keep_best_n: int, keep_last_n: int
) -> set[uuid.UUID]:
    """Returns the checkpoint ids to keep according to the policy."""
    alive = [c for c in checkpoints if c.deleted_at is None]
    survivors: set[uuid.UUID] = {c.id for c in alive if c.is_protected}

    by_step = sorted(alive, key=lambda c: c.step, reverse=True)
    survivors.update(c.id for c in by_step[:keep_last_n])

    scored = [c for c in alive if c.metric_value is not None]
    if scored and keep_best_n > 0:
        key = scored[0].metric_key or ""
        lower_is_better = metric_lower_is_better(key)
        ordered = sorted(
            scored, key=lambda c: float(c.metric_value or 0), reverse=not lower_is_better
        )
        survivors.update(c.id for c in ordered[:keep_best_n])
    elif keep_best_n > 0:
        # Without a metric, keep the one marked as best.
        survivors.update(c.id for c in alive if c.is_best)
    return survivors


async def apply_retention(
    session: AsyncSession, run: TrainingRun, job: TrainingJob
) -> dict[str, Any]:
    """Deletes the checkpoints outside the policy when the run ends."""
    keep_best_n, keep_last_n = _policy(job)
    checkpoints = list(
        (await session.execute(select(Checkpoint).where(Checkpoint.run_id == run.id))).scalars()
    )
    survivors = select_survivors(checkpoints, keep_best_n=keep_best_n, keep_last_n=keep_last_n)
    # The run's USED checkpoint (the source of the model version) is not deleted
    # even if it falls outside the policy. With `keep_best_n=0`, the best checkpoint
    # was deleted when it was not the last one, and the model version created
    # afterwards pointed to deleted weights; evaluation and export failed with "no
    # weights" (BUG-training-14).
    if run.best_checkpoint_id is not None:
        survivors.add(run.best_checkpoint_id)

    deleted = 0
    freed_bytes = 0
    for checkpoint in checkpoints:
        if checkpoint.deleted_at is not None or checkpoint.id in survivors:
            continue
        removed = await storage.delete_prefix(
            settings.s3_bucket_artifacts, checkpoint_object_prefix(checkpoint)
        )
        checkpoint.deleted_at = utcnow()
        checkpoint.deleted_reason = "retention_policy"
        deleted += 1
        freed_bytes += int(checkpoint.size_bytes or 0)
        log.info(
            "retention.checkpoint_deleted",
            run_id=str(run.id),
            step=checkpoint.step,
            objects=removed,
        )

    await session.flush()
    return {
        "kept": len(survivors),
        "deleted": deleted,
        # CAUTION: this is the sum of the RECORDED sizes of the deleted
        # checkpoints - NOT how much disk was actually freed. The object
        # store returns space with a delay (see measure_release).
        "freed_bytes": freed_bytes,
        "keep_best_n": keep_best_n,
        "keep_last_n": keep_last_n,
    }


async def delete_checkpoint(session: AsyncSession, checkpoint: Checkpoint, *, reason: str) -> int:
    if checkpoint.deleted_at is not None:
        return 0
    removed = await storage.delete_prefix(
        settings.s3_bucket_artifacts, checkpoint_object_prefix(checkpoint)
    )
    checkpoint.deleted_at = utcnow()
    checkpoint.deleted_reason = reason
    await session.flush()
    return removed


def measure_release(
    *, used_before: int, used_after: int, objects_removed: int, bookkeeping_bytes: int
) -> dict[str, Any]:
    """Measures the effect of deletion as REFLECTED on disk.

    This distinction was measured in an end-to-end test: 11 checkpoints were
    deleted, the platform said "8 GB freed", `runs/` really dropped from 19 GB
    to 11 GB - but free space on the file system FELL from 5.2 GB to 4.8 GB.
    The bytes had been moved to MinIO's `.minio.sys/tmp/.trash` directory and
    were really deleted from there about 20 minutes later.

    This is not a deletion bug; it is how the object store behaves. The bug
    is the platform presenting the book value as if it were the disk reality.
    A user who cannot start training because the disk is full reads "8 GB
    freed", still cannot start, and CANNOT FIND OUT why.

    `deferred`: the objects were deleted but the disk has not been freed yet.
    """
    actual = used_before - used_after
    return {
        "objects_removed": objects_removed,
        "bookkeeping_bytes": bookkeeping_bytes,
        "disk_freed_bytes": actual,
        "deferred": objects_removed > 0 and actual <= 0,
        "note": (
            "The objects were deleted but the disk space is not free yet: the object "
            "store returns space with a delay. It comes back on its own shortly."
            if objects_removed > 0 and actual <= 0
            else None
        ),
    }


async def collect_orphan_artifacts(session: AsyncSession) -> dict[str, Any]:
    """Cleans up the leftovers of deleted checkpoints in MinIO."""
    stale = list(
        (
            await session.execute(
                select(Checkpoint).where(
                    Checkpoint.deleted_at.is_not(None),
                    Checkpoint.deleted_reason != "gc_verified",
                )
            )
        ).scalars()
    )
    cleaned = 0
    for checkpoint in stale:
        removed = await storage.delete_prefix(
            settings.s3_bucket_artifacts, checkpoint_object_prefix(checkpoint)
        )
        if removed:
            cleaned += removed
        checkpoint.deleted_reason = "gc_verified"
    await session.flush()
    return {"checked": len(stale), "objects_removed": cleaned}


# --- Unrecorded checkpoint objects ------------------------------------------

# `runs/<run_id>/checkpoints/step-<n>/...`: where the training process uploads checkpoints.
_CHECKPOINT_KEY = re.compile(r"^(runs/([0-9a-f-]{36})/checkpoints/step-\d+)/")
# The record event may be on its way: objects newer than this are not touched.
UNREGISTERED_GRACE = timedelta(hours=1)
_ACTIVE_JOB_STATUSES = (JobStatus.QUEUED, JobStatus.PREPARING, JobStatus.RUNNING)


@dataclass(slots=True)
class UnregisteredCheckpoint:
    prefix: str
    run_id: uuid.UUID
    objects: int
    size_bytes: int
    last_modified: datetime
    job_name: str | None
    project_id: uuid.UUID | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "prefix": self.prefix,
            "run_id": str(self.run_id),
            "objects": self.objects,
            "size_bytes": self.size_bytes,
            "last_modified": self.last_modified,
            "job_name": self.job_name,
            "project_id": str(self.project_id) if self.project_id else None,
        }


async def scan_unregistered_checkpoints(
    session: AsyncSession, *, grace: timedelta | None = None
) -> list[UnregisteredCheckpoint]:
    """Finds checkpoint objects with NO record in the database; does NOT delete them.

    The training process first uploads a checkpoint to the object store, then
    registers it with an event. If the event does not arrive (while the API
    restarts, when the job is orphaned) the objects are left without rows.
    `collect_orphan_artifacts` only looked at deleted checkpoints that had a
    row; these were never deleted (on the live stack a single orphaned run left
    2.5 GB and the disk threshold was exceeded).

    Not counted as candidates: prefixes that have a row (even if deleted),
    jobs whose run is still queued/running, and objects written within the
    last `grace`.
    """
    from app.models.training import TrainingJob, TrainingRun

    grouped: dict[str, dict[str, Any]] = {}
    for item in await storage.list_objects(settings.s3_bucket_artifacts, "runs/"):
        match = _CHECKPOINT_KEY.match(item["key"])
        if match is None:
            continue
        entry = grouped.setdefault(
            match.group(1),
            {
                "run_id": uuid.UUID(match.group(2)),
                "objects": 0,
                "size_bytes": 0,
                "last_modified": item["last_modified"],
            },
        )
        entry["objects"] += 1
        entry["size_bytes"] += int(item["size"])
        entry["last_modified"] = max(entry["last_modified"], item["last_modified"])
    if not grouped:
        return []

    known = set(
        (
            await session.execute(
                select(Checkpoint.s3_prefix).where(Checkpoint.s3_prefix.in_(list(grouped)))
            )
        ).scalars()
    )
    run_ids = {entry["run_id"] for entry in grouped.values()}
    jobs = {
        run_id: (name, project_id, status)
        for run_id, name, project_id, status in (
            await session.execute(
                select(TrainingRun.id, TrainingJob.name, TrainingJob.project_id, TrainingJob.status)
                .join(TrainingJob, TrainingJob.id == TrainingRun.job_id)
                .where(TrainingRun.id.in_(run_ids))
            )
        ).all()
    }
    active = {str(status) for status in _ACTIVE_JOB_STATUSES}
    cutoff = utcnow() - (grace if grace is not None else UNREGISTERED_GRACE)
    found: list[UnregisteredCheckpoint] = []
    for prefix, entry in sorted(grouped.items()):
        job = jobs.get(entry["run_id"])
        if prefix in known or entry["last_modified"] > cutoff:
            continue
        if job is not None and job[2] in active:
            continue
        found.append(
            UnregisteredCheckpoint(
                prefix=prefix,
                run_id=entry["run_id"],
                objects=entry["objects"],
                size_bytes=entry["size_bytes"],
                last_modified=entry["last_modified"],
                job_name=job[0] if job else None,
                project_id=job[1] if job else None,
            )
        )
    return found


async def purge_unregistered_checkpoints(
    session: AsyncSession, prefixes: list[str], *, grace: timedelta | None = None
) -> dict[str, Any]:
    """Deletes the approved prefixes; each one is checked AGAIN right before deletion.

    The state may have changed between the scan and the approval: the record
    event arrived, the job restarted. Only prefixes that are STILL candidates
    are deleted; the others are returned as `skipped`.
    """
    requested = list(dict.fromkeys(prefix.rstrip("/") for prefix in prefixes))
    current = {
        item.prefix: item for item in await scan_unregistered_checkpoints(session, grace=grace)
    }
    removed: list[dict[str, Any]] = []
    skipped: list[str] = []
    for prefix in requested:
        candidate = current.get(prefix)
        if candidate is None:
            skipped.append(prefix)
            continue
        count = await storage.delete_prefix(settings.s3_bucket_artifacts, f"{prefix}/")
        removed.append({**candidate.to_dict(), "objects_removed": count})
        log.info(
            "gc.unregistered_checkpoint_removed",
            prefix=prefix,
            objects=count,
            size_bytes=candidate.size_bytes,
        )
    return {
        "removed": removed,
        "skipped": skipped,
        "objects_removed": sum(int(item["objects_removed"]) for item in removed),
        "bytes_removed": sum(int(item["size_bytes"]) for item in removed),
    }


# --- Export retention -------------------------------------------------------

# Record of an external publish (Hugging Face Hub): it has no counterpart in the object store.
EXTERNAL_BUCKET = "external"


def export_output_prefix(job: ExportJob) -> str:
    """Object store prefix of export outputs (the trailing `/` is required).

    Export scripts write all output under `exports/<version>/<target>/<job>/`
    (see `exports.build_export_spec`, `training/export/common.py`).
    Export from a base model (untrained): `exports/base-models/<model>/<target>/<job>/`.
    """
    if job.base_model_id is not None:
        return f"exports/base-models/{job.base_model_id}/{job.target}/{job.id}/"
    return f"exports/{job.model_version_id}/{job.target}/{job.id}/"


async def purge_export_outputs(session: AsyncSession, job: ExportJob) -> dict[str, Any]:
    """Deletes an export's outputs in MinIO and its artifact records.

    Merged 1 GB, GGUF 0.4 GB: every attempt piled up in MinIO and the only way
    to delete them was to remove the objects by hand (while the records kept
    looking "downloadable"). An external publish record (Hub) deletes no objects.
    """
    artifacts = list(
        (await session.execute(select(Artifact).where(Artifact.export_job_id == job.id))).scalars()
    )
    prefix = export_output_prefix(job)
    # (Old) outputs written outside the prefix are deleted one by one.
    stray = [
        (a.bucket, a.s3_key)
        for a in artifacts
        if a.bucket != EXTERNAL_BUCKET and not a.s3_key.startswith(prefix)
    ]
    freed = sum(int(a.size_bytes or 0) for a in artifacts if a.bucket != EXTERNAL_BUCKET)
    # Records first: no record should be left that looks "downloadable" but has
    # no file. If object deletion fails, at worst ownerless objects are left
    # (the next deletion / GC collects them).
    await session.execute(delete(Artifact).where(Artifact.export_job_id == job.id))
    await session.flush()
    removed = 0
    with contextlib.suppress(Exception):
        removed = await storage.delete_prefix(settings.s3_bucket_exports, prefix)
    for bucket, key in stray:
        with contextlib.suppress(Exception):
            await storage.delete_object(bucket, key)
            removed += 1
    log.info("retention.export_purged", export_id=str(job.id), objects=removed)
    return {"objects_removed": removed, "freed_bytes": freed, "artifacts_removed": len(artifacts)}
