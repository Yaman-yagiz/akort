"""Cleanup of job directories that have no owner left.

Every runner deletes its own job directory (under `host_workspace_root`) when the job
ends. Sometimes it cannot: the worker dies with SIGKILL, the machine restarts, or the
runner fails before it reaches the delete step. On 2026-10-09 the directory of an
orphaned reranker training held 20.2 GB and pushed the disk to the pre-check threshold
(85%); it was deleted by hand.

This task finds the record from the directory name and deletes only if all three hold:

1. The name follows a known pattern (`<run>`, `eval-<id>`, `export-<id>`,
   `rag-<id>-<mode>`, `inference-<id>`). Anything else (`hf-cache` on the Mac, the
   `.workloads` registry directory) is never read.
2. The record has finished (or does not exist) and the end is at least `GRACE` old:
   the directory is not deleted while the runner's post-processing (log archive,
   repro bundle) reads it.
3. The provider's list has no container/process belonging to this record.
"""

from __future__ import annotations

import asyncio
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.session import session_scope

log = get_logger(__name__)

# A finished record's directory is deleted no earlier than this long afterwards.
GRACE = timedelta(hours=1)

_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("training", re.compile(rf"^({_UUID})$")),
    ("evaluation", re.compile(rf"^eval-({_UUID})$")),
    ("export", re.compile(rf"^export-({_UUID})$")),
    ("rag", re.compile(rf"^rag-({_UUID})-[a-z]+$")),
    ("inference", re.compile(rf"^inference-({_UUID})$")),
)


@dataclass(frozen=True)
class Candidate:
    path: Path
    kind: str
    record_id: uuid.UUID


def classify(name: str) -> tuple[str, uuid.UUID] | None:
    """Kind and record id from the directory name; None for an unknown name."""
    for kind, pattern in _PATTERNS:
        match = pattern.match(name)
        if match:
            return kind, uuid.UUID(match.group(1))
    return None


def candidates(root: Path) -> list[Candidate]:
    if not root.is_dir():
        return []
    found: list[Candidate] = []
    for child in root.iterdir():
        if not child.is_dir() or child.is_symlink():
            continue
        parsed = classify(child.name)
        if parsed is not None:
            found.append(Candidate(child, parsed[0], parsed[1]))
    return found


async def _record_state(kind: str, record_id: uuid.UUID) -> tuple[bool, datetime | None] | None:
    """(finished?, end time); None if there is no record."""
    from app.models.enums import (
        TERMINAL_JOB_STATUSES,
        EvaluationStatus,
        ExportStatus,
        JobStatus,
    )
    from app.models.evaluation import EvaluationRun
    from app.models.inference import InferenceSession
    from app.models.outputs import ExportJob
    from app.models.rag import RagEvaluation, RagIndex
    from app.models.training import TrainingJob, TrainingRun
    from app.services import inference

    async with session_scope() as session:
        if kind == "training":
            run = await session.get(TrainingRun, record_id)
            if run is None:
                return None
            job = await session.get(TrainingJob, run.job_id)
            if job is None:
                return None
            # `orphaned` is a recoverable state, but without its container the job
            # directory belongs to no one: resuming is done from the checkpoint in S3.
            done = job.status in TERMINAL_JOB_STATUSES or job.status == JobStatus.ORPHANED
            return done, job.finished_at
        if kind == "evaluation":
            evaluation = await session.get(EvaluationRun, record_id)
            if evaluation is None:
                return None
            evaluating = {str(EvaluationStatus.QUEUED), str(EvaluationStatus.RUNNING)}
            return evaluation.status not in evaluating, evaluation.finished_at
        if kind == "export":
            export = await session.get(ExportJob, record_id)
            if export is None:
                return None
            exporting = {
                str(ExportStatus.QUEUED),
                str(ExportStatus.PREPARING),
                str(ExportStatus.RUNNING),
            }
            return export.status not in exporting, export.finished_at
        if kind == "rag":
            record: RagIndex | RagEvaluation | None = await session.get(RagIndex, record_id)
            if record is None:
                record = await session.get(RagEvaluation, record_id)
            if record is None:
                return None
            return record.status not in {"pending", "queued", "running"}, record.finished_at
        if kind == "inference":
            live = await session.get(InferenceSession, record_id)
            if live is None:
                return None
            return live.status not in inference.ACTIVE, live.stopped_at
    return None


def _modified(path: Path) -> datetime:
    from datetime import UTC

    return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)


def _size_bytes(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def _remove(path: Path) -> int:
    size = _size_bytes(path)
    shutil.rmtree(path, ignore_errors=True)
    return size


async def sweep_stale_workspaces(
    provider: Any | None = None, *, root: Path | None = None, now: datetime | None = None
) -> dict[str, int]:
    """Deletes job directories that have no owner left; returns the count and bytes deleted."""
    from app.compute import get_provider

    root = root or Path(settings.host_workspace_root)
    found = await asyncio.to_thread(candidates, root)
    if not found:
        return {"removed": 0, "bytes": 0}
    provider = provider or get_provider()
    try:
        workloads = await provider.list_workloads()
    except Exception as exc:
        # Do not delete without knowing which containers are alive.
        log.warning("workspace_gc.list_failed", error=str(exc))
        return {"removed": 0, "bytes": 0}
    live_ids = {
        str(value)
        for workload in workloads
        for value in (workload.job_id, workload.run_id)
        if value
    }
    now = now or utcnow()
    removed = freed = 0
    started = time.monotonic()
    for candidate in found:
        if str(candidate.record_id) in live_ids:
            continue
        try:
            state = await _record_state(candidate.kind, candidate.record_id)
            finished_at: datetime | None = None
            if state is not None:
                done, finished_at = state
                if not done:
                    continue
            # The record was deleted (project archive), never written, or its end time is
            # empty: the directory's own age is used.
            reference = (
                finished_at
                if finished_at is not None
                else await asyncio.to_thread(_modified, candidate.path)
            )
            if now - reference < GRACE:
                continue
            size = await asyncio.to_thread(_remove, candidate.path)
        except Exception as exc:
            log.warning("workspace_gc.failed", workspace=candidate.path.name, error=str(exc)[:300])
            continue
        removed += 1
        freed += size
        log.warning(
            "workspace_gc.removed",
            workspace=candidate.path.name,
            kind=candidate.kind,
            mb=round(size / 2**20),
        )
    if removed:
        log.info(
            "workspace_gc.done",
            removed=removed,
            mb=round(freed / 2**20),
            seconds=round(time.monotonic() - started, 1),
        )
    return {"removed": removed, "bytes": freed}
