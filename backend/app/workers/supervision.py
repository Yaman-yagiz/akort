"""Supervision of job containers: every container has a live runner.

Problem (docs/security.md P9): a container lives independently of the runner that
started it. arq cancels the runner on a job timeout or when the worker shuts down
(update, restart); the container, however, kept running. Nobody waited for it,
recorded its result or removed it. In Spark's shared memory it can lock up the
machine together with the next job. Orphan detection only changed the database
state.

Two layers:

1. `supervise`: while the runner waits for the container it holds a lease in Redis.
   If arq cancels the runner, the container is stopped (SIGTERM: training writes its
   cancel checkpoint; SIGKILL on timeout) and the job record is closed with the reason.
2. `reap_unsupervised`: stops jobs that have no lease. If the worker died with SIGKILL
   or the machine restarted, the first layer cannot run; the lease is
   short-lived and expires on its own. Both workers sweep every minute.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import socket
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextvars import ContextVar
from typing import Any

from app.compute.base import ComputeProvider, RunSpec, Workload
from app.core.config import settings
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.session import session_scope

log = get_logger(__name__)

LEASE_PREFIX = "akort:workload-lease:"
LEASE_TTL_SECONDS = 90
LEASE_REFRESH_SECONDS = 30
# The lease is written as soon as the container starts; the sweeper must not take it
# for unowned in the moment in between.
LAUNCH_GRACE_SECONDS = 120
# Between SIGTERM and SIGKILL: training writes its cancel checkpoint. The workers'
# compose `stop_grace_period` is longer than this.
STOP_GRACE_SECONDS = 30

REASON_TIMEOUT = "timeout"
REASON_WORKER_STOPPED = "worker_stopped"
REASON_UNSUPERVISED = "unsupervised"
# The runner got an unexpected exception (Docker API, database) while waiting for the
# container. The container used to run until its lease expired, the record closed as
# "unowned" and the job directory stayed on disk (2026-10-09: 20.2 GB).
REASON_RUNNER_ERROR = "runner_error"

# Owner of the lease: which worker process (in logs and for debugging).
_OWNER = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"


def lease_key(handle: str) -> str:
    return f"{LEASE_PREFIX}{handle}"


async def _redis() -> Any:
    from app.services.queue import get_redis

    return await get_redis()


async def _hold_lease(handle: str) -> None:
    """Renews the lease. If Redis is unreachable the job is NOT KILLED; it is only logged.

    If the lease were to expire, the sweeper would take the job for unowned; that cannot
    run anyway while Redis itself is gone (the sweeper reads Redis too).
    """
    while True:
        try:
            redis = await _redis()
            await redis.set(lease_key(handle), _OWNER, ex=LEASE_TTL_SECONDS)
        except Exception as exc:
            log.warning("supervision.lease_refresh_failed", handle=handle[:12], error=str(exc))
        await asyncio.sleep(LEASE_REFRESH_SECONDS)


async def set_lease(handle: str) -> None:
    """Writes the lease once (long-lived sessions: the cron does the renewal)."""
    redis = await _redis()
    await redis.set(lease_key(handle), _OWNER, ex=LEASE_TTL_SECONDS)


async def _release(handle: str) -> None:
    with contextlib.suppress(Exception):
        redis = await _redis()
        await redis.delete(lease_key(handle))


async def release_lease(handle: str) -> None:
    """Releases the lease of a long-lived job (the session was stopped on purpose)."""
    await _release(handle)


def interrupt_reason(started: float | None, timeout_seconds: int | None) -> str:
    """Reason for the arq cancel: did the time limit run out, or is the worker stopping?

    arq cancels the job the same way (CancelledError) in both cases; the distinction
    is made from the elapsed time.
    """
    if (
        started is not None
        and timeout_seconds
        and time.monotonic() - started >= timeout_seconds - 5
    ):
        return REASON_TIMEOUT
    return REASON_WORKER_STOPPED


# (reason, arq limit in s) -> closes the record.
InterruptHandler = Callable[[str, int | None], Awaitable[None]]


def job_timeout_seconds(ctx: dict[str, Any]) -> int | None:
    """arq limit of the worker running the job (the worker writes it to ctx at startup)."""
    value = ctx.get("job_timeout_seconds")
    return int(value) if value else None


# Start and limit of the arq job; `supervise` reads them from here for runners that
# start the container deep down (RAG: several containers in one job).
_clock: ContextVar[tuple[float, int | None] | None] = ContextVar("akort_job_clock", default=None)


def start_clock(ctx: dict[str, Any]) -> None:
    """Called at the start of the arq task: tells a timeout apart from an interruption."""
    _clock.set((time.monotonic(), job_timeout_seconds(ctx)))


def record_closer(spec: RunSpec, handle: str) -> InterruptHandler:
    """Callback that closes the record of an interrupted job (`supervise(on_interrupt=)`)."""
    workload = Workload(
        handle=handle,
        job_id=str(spec.job_id),
        run_id=str(spec.run_id),
        template_key=spec.template_key,
        running=True,
        started_at=None,
    )

    async def _close(reason: str, timeout_seconds: int | None) -> None:
        await mark_interrupted(workload, reason, timeout_seconds=timeout_seconds)
        # As on a normal finish, the job directory is deleted: nobody will read it
        # again (the checkpoints are in S3), and on Spark it fills the disk.
        await asyncio.to_thread(shutil.rmtree, spec.workspace_path, True)

    return _close


@contextlib.asynccontextmanager
async def supervise(
    provider: ComputeProvider,
    handle: str,
    *,
    on_interrupt: InterruptHandler | None = None,
    started: float | None = None,
    timeout_seconds: int | None = None,
    handover: bool = False,
    expected: tuple[type[BaseException], ...] = (),
) -> AsyncIterator[None]:
    """Ties the container to its runner: wraps it from start until removal.

    `started`: the runner's `time.monotonic()` start; `timeout_seconds`:
    arq's job limit. Together they tell a timeout apart from a worker shutdown.

    `handover`: if the body finishes without error the lease is NOT DELETED; the job
    (inference session) outlives the runner and someone else (the cron) renews the lease.

    An unexpected exception out of the body is also handled like an interruption: the
    container is stopped, the record is closed with the reason, the job directory is
    deleted. `expected`: exceptions for which the runner closes the record and the
    container itself (left alone).
    """
    clock = _clock.get()
    if started is None and clock is not None:
        started, timeout_seconds = clock[0], timeout_seconds or clock[1]
    lease = asyncio.create_task(_hold_lease(handle))
    completed = False
    try:
        yield
        completed = True
    except asyncio.CancelledError:
        reason = interrupt_reason(started, timeout_seconds)
        log.warning("supervision.interrupted", handle=handle[:12], reason=reason)
        # A second cancel (the worker's shutdown period) must not leave the stop
        # half done.
        await asyncio.shield(
            _stop_interrupted(provider, handle, on_interrupt, reason, timeout_seconds)
        )
        raise
    except Exception as exc:
        if isinstance(exc, expected):
            raise
        log.exception("supervision.runner_failed", handle=handle[:12], error=str(exc)[:300])
        await asyncio.shield(
            _stop_interrupted(provider, handle, on_interrupt, REASON_RUNNER_ERROR, timeout_seconds)
        )
        raise
    finally:
        lease.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await lease
        if completed and handover:
            await asyncio.shield(set_lease(handle))
        else:
            await asyncio.shield(_release(handle))


async def _stop_interrupted(
    provider: ComputeProvider,
    handle: str,
    on_interrupt: InterruptHandler | None,
    reason: str,
    timeout_seconds: int | None,
) -> None:
    try:
        await provider.terminate(handle, grace_seconds=STOP_GRACE_SECONDS)
    except Exception as exc:
        # If it could not be stopped, the lease expires and the sweeper tries again.
        log.error("supervision.terminate_failed", handle=handle[:12], error=str(exc))
    if on_interrupt is not None:
        try:
            await on_interrupt(reason, timeout_seconds)
        except Exception as exc:
            log.error("supervision.record_failed", handle=handle[:12], error=str(exc))


# --- Sweeper -----------------------------------------------------------------------


async def reap_unsupervised(provider: ComputeProvider | None = None) -> dict[str, int]:
    """Stops jobs that have no lease and removes stopped containers left behind.

    A running job: if there is no lease and `LAUNCH_GRACE_SECONDS` have passed since it
    started, it has no runner; it is stopped and its record closed with the reason. A
    stopped job: its runner died before reaching the remove step; it is only removed.
    """
    from app.compute import get_provider

    provider = provider or get_provider()
    try:
        workloads = await provider.list_workloads()
    except Exception as exc:
        log.warning("supervision.list_failed", error=str(exc))
        return {"stopped": 0, "removed": 0}
    if not workloads:
        return {"stopped": 0, "removed": 0}
    redis = await _redis()
    now = utcnow()
    stopped = removed = 0
    for workload in workloads:
        if await redis.exists(lease_key(workload.handle)):
            continue
        if workload.started_at is not None:
            age = (now - workload.started_at).total_seconds()
            if age < LAUNCH_GRACE_SECONDS:
                continue
        try:
            if workload.running:
                log.warning(
                    "supervision.unsupervised_stopped",
                    handle=workload.handle[:12],
                    job_id=workload.job_id,
                    template=workload.template_key,
                )
                await provider.terminate(workload.handle, grace_seconds=STOP_GRACE_SECONDS)
                await mark_interrupted(workload, REASON_UNSUPERVISED)
                stopped += 1
            else:
                await provider.terminate(workload.handle, grace_seconds=0)
                removed += 1
        except Exception as exc:
            log.error("supervision.reap_failed", handle=workload.handle[:12], error=str(exc))
    return {"stopped": stopped, "removed": removed}


# --- Job record --------------------------------------------------------------------


# The stored summary sentences are FIXED: the UI recognises them with
# `services/failure_text` and shows them in two languages
# (tests/test_server_text_contract.py).
TRAINING_WORKER_STOPPED = (
    "The worker was stopped (restart or update); training was interrupted. "
    "You can resume from the last checkpoint."
)
TRAINING_UNSUPERVISED = (
    "No worker was running this training; the orphaned training was stopped. "
    "You can resume from the last checkpoint."
)
TRAINING_TIMEOUT = (
    "Training exceeded its {hours}-hour limit and was stopped "
    "(TRAINING_JOB_TIMEOUT_HOURS). You can resume from the last checkpoint."
)
JOB_WORKER_STOPPED = (
    "The worker was stopped (restart or update); the job was interrupted. Start it again."
)
JOB_UNSUPERVISED = "No worker was running this job; the orphaned job was stopped. Start it again."
JOB_TIMEOUT = "The job exceeded its {hours}-hour limit and was stopped. Start it again."
TRAINING_RUNNER_ERROR = (
    "The worker running this training hit an unexpected error; training was stopped. "
    "You can resume from the last checkpoint."
)
JOB_RUNNER_ERROR = (
    "The worker running this job hit an unexpected error; the job was stopped. Start it again."
)


def interrupted_message(reason: str, *, training: bool, timeout_seconds: int | None = None) -> str:
    """Summary sentence written to the record of an interrupted job."""
    if reason == REASON_TIMEOUT:
        hours = (
            max(1, round(timeout_seconds / 3600))
            if timeout_seconds
            else settings.training_job_timeout_hours
        )
        return (TRAINING_TIMEOUT if training else JOB_TIMEOUT).format(hours=hours)
    if reason == REASON_WORKER_STOPPED:
        return TRAINING_WORKER_STOPPED if training else JOB_WORKER_STOPPED
    if reason == REASON_RUNNER_ERROR:
        return TRAINING_RUNNER_ERROR if training else JOB_RUNNER_ERROR
    return TRAINING_UNSUPERVISED if training else JOB_UNSUPERVISED


async def mark_interrupted(
    workload: Workload, reason: str, *, timeout_seconds: int | None = None
) -> None:
    """Closes the record of an interrupted job with the reason. Leaves a finished one alone."""
    template = workload.template_key or ""
    training = not (
        template.startswith(("export-", "rag-", "inference-")) or template == "evaluation-only"
    )
    message = interrupted_message(reason, training=training, timeout_seconds=timeout_seconds)
    if template.startswith("inference-"):
        await _close_inference(workload.job_id, message)
    elif template.startswith("export-"):
        await _close_export(workload.run_id, message)
    elif template == "evaluation-only":
        await _close_evaluation(workload.run_id, message)
    elif template.startswith("rag-"):
        await _close_rag(workload.job_id, message)
    else:
        await _close_training(workload.job_id, workload.run_id, reason, message)


def _uuid(value: str | None) -> uuid.UUID | None:
    try:
        return uuid.UUID(str(value))
    except ValueError:
        return None


async def _close_training(
    job_id: str | None, run_id: str | None, reason: str, message: str
) -> None:
    from app.models.enums import JobErrorCode, JobStatus
    from app.models.training import JobEvent, TrainingJob

    job_uuid = _uuid(job_id)
    if job_uuid is None:
        return
    emitted: tuple[uuid.UUID, dict[str, Any]] | None = None
    async with session_scope() as session:
        job = await session.get(TrainingJob, job_uuid)
        if job is None or job.status not in {JobStatus.PREPARING, JobStatus.RUNNING}:
            return
        # A timeout is the result of the job's own limit (`failed`); the runner's
        # error is a known infrastructure error too. The worker shutting down or
        # dying, however, is not the job's fault: `orphaned`, and the UI offers to
        # resume from the last checkpoint.
        if reason in {REASON_TIMEOUT, REASON_RUNNER_ERROR}:
            job.status = JobStatus.FAILED
            job.error_code = JobErrorCode.INFRASTRUCTURE
        else:
            job.status = JobStatus.ORPHANED
            job.error_code = JobErrorCode.ORPHANED
        job.error_message = message
        job.finished_at = utcnow()
        session.add(
            JobEvent(
                job_id=job.id,
                run_id=_uuid(run_id),
                ts=utcnow(),
                type="status",
                payload_json={"status": str(job.status), "reason": reason},
            )
        )
        emitted = (
            job.project_id,
            {
                "job_id": str(job.id),
                "name": job.name,
                "status": str(job.status),
                "error_code": str(job.error_code),
            },
        )
    if emitted is not None:
        from app.services import webhooks

        await webhooks.emit("run.failed", project_id=emitted[0], data=emitted[1])
        if reason == REASON_TIMEOUT:
            # The limit is a safety net: training that is progressing continues on its own
            # from its last checkpoint (bounded and conditional on progress; auto_resume).
            from app.services import auto_resume

            await auto_resume.after_timeout(job_uuid)


async def _close_export(export_id: str | None, message: str) -> None:
    from app.models.enums import ExportStatus
    from app.models.outputs import ExportJob

    export_uuid = _uuid(export_id)
    if export_uuid is None:
        return
    async with session_scope() as session:
        job = await session.get(ExportJob, export_uuid)
        if job is None or job.status not in {
            ExportStatus.QUEUED,
            ExportStatus.PREPARING,
            ExportStatus.RUNNING,
        }:
            return
        job.status = str(ExportStatus.FAILED)
        job.error_code = "interrupted"
        job.error_message = message
        job.finished_at = utcnow()


async def _close_evaluation(eval_id: str | None, message: str) -> None:
    from app.models.enums import EvaluationStatus
    from app.models.evaluation import EvaluationRun

    eval_uuid = _uuid(eval_id)
    if eval_uuid is None:
        return
    async with session_scope() as session:
        run = await session.get(EvaluationRun, eval_uuid)
        if run is None or run.status not in {EvaluationStatus.QUEUED, EvaluationStatus.RUNNING}:
            return
        if run.cancel_requested_at is not None:
            # The user had cancelled; the interruption does not turn that into a failure.
            from app.services.evaluation import mark_cancelled

            mark_cancelled(run)
            return
        run.status = str(EvaluationStatus.FAILED)
        run.error_message = message
        run.finished_at = utcnow()


async def _close_rag(record_id: str | None, message: str) -> None:
    """A RAG container can be either an index or an evaluation (same image)."""
    from app.models.rag import RagEvaluation, RagIndex

    record_uuid = _uuid(record_id)
    if record_uuid is None:
        return
    async with session_scope() as session:
        record: RagIndex | RagEvaluation | None = await session.get(RagIndex, record_uuid)
        if record is None:
            record = await session.get(RagEvaluation, record_uuid)
        if record is not None and record.status == "running":
            record.status = "failed"
            record.error_message = message
            record.finished_at = utcnow()


async def _close_inference(session_id: str | None, message: str) -> None:
    """An inference session whose runner was interrupted or left unowned becomes `failed`."""
    from app.models.inference import InferenceSession
    from app.services import inference

    record_uuid = _uuid(session_id)
    if record_uuid is None:
        return
    async with session_scope() as session:
        record = await session.get(InferenceSession, record_uuid)
        if record is None or record.status not in inference.ACTIVE:
            return
        record.status = inference.FAILED
        record.error_code = "interrupted"
        record.error_message = message
        record.stopped_at = utcnow()
