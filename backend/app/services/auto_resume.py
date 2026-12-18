"""Automatic resume of a training job that hit its time limit, from its last checkpoint.

Live (2026-10-21, Spark, XiYanSQL 3B): a ~34-hour training run stopped at step
14,312 when the 24-hour job limit (`TRAINING_JOB_TIMEOUT_HOURS`) ran out; the rest
was completed only by a manual "Resume". The limit is a safety net that catches a
stuck job; it is not a reason to leave a progressing training run unfinished.

`supervision._close_training` calls `after_timeout` after the limit runs out and
the job is closed as `failed`. The resume job is opened through the SAME path as a
manual resume (`training_jobs.create_resume_job`). Three rules prevent an endless loop:

  1. At most `TRAINING_AUTO_RESUME_MAX` automatic resumes in a row; a manually
     opened resume resets the counter (the user has made a decision).
  2. The job must have progressed: the last checkpoint step is greater than the
     step the job resumed from. A job that did not progress (stuck) is not rerun.
  3. The checkpoint must carry the training state (`trainer_state.json`);
     otherwise the resume cannot restore the optimizer and the step counter.

If it is not resumed, the reason is written to the source job's timeline.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import ScalarResult, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import ConflictError
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.session import session_scope
from app.models.outputs import Checkpoint
from app.models.training import JobEvent, TrainingJob, TrainingRun

log = get_logger(__name__)

AUTO_RESUMED = "auto_resumed"
AUTO_RESUME_SKIPPED = "auto_resume_skipped"
TRAINER_STATE = "trainer_state.json"


async def _parent(session: AsyncSession, job: TrainingJob) -> TrainingJob | None:
    """The job that wrote the checkpoint this job resumed from (previous in the chain)."""
    if job.resume_from_checkpoint_id is None:
        return None
    checkpoint = await session.get(Checkpoint, job.resume_from_checkpoint_id)
    run = await session.get(TrainingRun, checkpoint.run_id) if checkpoint else None
    return await session.get(TrainingJob, run.job_id) if run else None


async def _opened_automatically(session: AsyncSession, job: TrainingJob) -> bool:
    events: ScalarResult[dict[str, Any]] = (
        await session.execute(
            select(JobEvent.payload_json).where(
                JobEvent.job_id == job.id, JobEvent.type == "status"
            )
        )
    ).scalars()
    return any(
        payload.get("resumed_from_job_id") and payload.get("auto") is True for payload in events
    )


async def consecutive_auto_resumes(session: AsyncSession, job: TrainingJob) -> int:
    """How many automatic resumes in a row up to `job` (a manual resume resets it)."""
    count, seen = 0, {job.id}
    current: TrainingJob | None = job
    while current is not None and await _opened_automatically(session, current):
        count += 1
        current = await _parent(session, current)
        if current is None or current.id in seen:
            break
        seen.add(current.id)
    return count


def _carries_trainer_state(checkpoint: Checkpoint) -> bool:
    files = (checkpoint.manifest_json or {}).get("files")
    if not files:
        # Old checkpoint, or one without a file list: the container still checks
        # and stops the resume if there is no state (training/common/resume.py).
        return True
    return TRAINER_STATE in {str(name).rsplit("/", 1)[-1] for name in files}


async def _resumed_from_step(session: AsyncSession, job: TrainingJob) -> int:
    if job.resume_from_checkpoint_id is None:
        return 0
    checkpoint = await session.get(Checkpoint, job.resume_from_checkpoint_id)
    return checkpoint.step if checkpoint else 0


def _event(job: TrainingJob, run_id: uuid.UUID | None, payload: dict[str, Any]) -> JobEvent:
    return JobEvent(job_id=job.id, run_id=run_id, ts=utcnow(), type="warning", payload_json=payload)


async def after_timeout(job_id: uuid.UUID) -> dict[str, Any]:
    """Resumes a job that hit its time limit; returns what was done.

    Never raises: it is called on the close path and must not break the job's
    `failed` record. If the resume cannot be opened, the reason is written as an event.
    """
    try:
        return await _after_timeout(job_id)
    except Exception as exc:
        log.warning("auto_resume.failed", job_id=str(job_id), error=str(exc)[:300])
        return {"resumed": False, "reason": "error"}


async def _after_timeout(job_id: uuid.UUID) -> dict[str, Any]:
    from app.services import training_jobs
    from app.services.audit import AuditAction, record_audit
    from app.templates import get_template

    limit = settings.training_auto_resume_max
    queued: TrainingJob | None = None
    async with session_scope() as session:
        job = await session.get(TrainingJob, job_id)
        if job is None:
            return {"resumed": False, "reason": "missing"}
        run = await training_jobs.latest_run(session, job.id)
        run_id = run.id if run else None

        def skip(reason: str, **extra: Any) -> dict[str, Any]:
            payload = {"code": AUTO_RESUME_SKIPPED, "reason": reason, "variant": reason, **extra}
            session.add(_event(job, run_id, payload))
            log.info("auto_resume.skipped", job_id=str(job.id), reason=reason, **extra)
            return {"resumed": False, "reason": reason, **extra}

        if limit <= 0:
            return skip("disabled")
        if not get_template(job.template_key).supports_resume:
            return skip("unsupported")
        attempts = await consecutive_auto_resumes(session, job)
        if attempts >= limit:
            return skip("limit_reached", attempts=attempts, max_attempts=limit)
        latest = (
            await session.execute(
                select(Checkpoint)
                .where(Checkpoint.run_id == run_id, Checkpoint.deleted_at.is_(None))
                .order_by(Checkpoint.step.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        resumed_from = await _resumed_from_step(session, job)
        if latest is None or latest.step <= resumed_from:
            return skip("no_progress", resumed_from_step=resumed_from)
        if not _carries_trainer_state(latest):
            return skip("not_resumable", checkpoint_step=latest.step)
        try:
            queued = await training_jobs.create_resume_job(
                session,
                job,
                checkpoint_id=latest.id,
                user_id=job.created_by_id,
                auto=True,
            )
        except ConflictError as exc:
            return skip(str(exc.code or "conflict"))
        attempt = attempts + 1
        await record_audit(
            session,
            action=AuditAction.JOB_RESUME,
            user_id=job.created_by_id,
            object_type="training_job",
            object_id=queued.id,
            project_id=job.project_id,
            detail={
                "resumed_from": str(job.id),
                "source": "auto_after_timeout",
                "attempt": attempt,
                "max_attempts": limit,
            },
        )
        outcome = {
            "resumed": True,
            "resume_job_id": str(queued.id),
            "resume_step": latest.step,
            "attempt": attempt,
            "max_attempts": limit,
        }
        session.add(_event(job, run_id, {"code": AUTO_RESUMED, **outcome}))
        project_id, name, priority = job.project_id, queued.name, queued.priority

    from app.services import webhooks
    from app.services.queue import QUEUE_GPU, enqueue

    await enqueue("run_training_job", str(queued.id), queue=QUEUE_GPU, priority=priority)
    log.info("auto_resume.queued", job_id=str(job_id), **outcome)
    await webhooks.emit(
        "run.auto_resumed",
        project_id=project_id,
        data={"job_id": str(job_id), "name": name, **outcome},
    )
    return outcome
