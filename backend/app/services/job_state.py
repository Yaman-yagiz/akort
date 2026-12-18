"""Job state machine (Section 4.2).

Valid transitions are defined explicitly; an invalid transition raises an error.

    queued -> preparing -> running -> completed
                        \\-> failed / cancelled
    queued -> failed (validation)
    cancelled / orphaned -> (new job)       (resume from checkpoint; this is what pausing is)
    running -> failed(oom) -> queued        (automatic downscale retry, once)
    * -> orphaned                           (stale heartbeat)
    orphaned -> preparing / running         (the runner takes the job back)
"""

from __future__ import annotations

from app.core.errors import InvalidStateTransition
from app.models.enums import JobStatus

ALLOWED_TRANSITIONS: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.QUEUED: frozenset(
        {JobStatus.PREPARING, JobStatus.CANCELLED, JobStatus.FAILED, JobStatus.ORPHANED}
    ),
    JobStatus.PREPARING: frozenset(
        {JobStatus.RUNNING, JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.ORPHANED}
    ),
    JobStatus.RUNNING: frozenset(
        {
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
            JobStatus.ORPHANED,
        }
    ),
    # failed -> queued is allowed for the automatic downscale retry after OOM.
    JobStatus.FAILED: frozenset({JobStatus.QUEUED}),
    # An orphaned job can be resumed from its checkpoint with user approval.
    #
    # PREPARING/RUNNING are allowed too: the sweeper's verdict is a GUESS
    # (stale heartbeat), while the runner's presence is DIRECT EVIDENCE
    # (the job is running right now on this worker, in this container).
    # Evidence beats the guess.
    #
    # Without this permission the runner died with `InvalidStateTransition` and
    # the container kept running ORPHANED: nothing stopped it, nothing
    # released its GPU reservation.
    JobStatus.ORPHANED: frozenset(
        {
            JobStatus.QUEUED,
            JobStatus.CANCELLED,
            JobStatus.FAILED,
            JobStatus.PREPARING,
            JobStatus.RUNNING,
        }
    ),
    JobStatus.COMPLETED: frozenset(),
    JobStatus.CANCELLED: frozenset({JobStatus.QUEUED}),
}

TERMINAL = frozenset({JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED})
ACTIVE = frozenset({JobStatus.QUEUED, JobStatus.PREPARING, JobStatus.RUNNING})


def can_transition(current: str | JobStatus, target: str | JobStatus) -> bool:
    try:
        source = JobStatus(str(current))
        destination = JobStatus(str(target))
    except ValueError:
        return False
    return destination in ALLOWED_TRANSITIONS.get(source, frozenset())


def assert_transition(current: str | JobStatus, target: str | JobStatus) -> JobStatus:
    if not can_transition(current, target):
        raise InvalidStateTransition(
            f"Invalid status transition: {current} -> {target}",
            detail={
                "from": str(current),
                "to": str(target),
                "allowed": sorted(
                    str(s) for s in ALLOWED_TRANSITIONS.get(JobStatus(str(current)), frozenset())
                ),
            },
        )
    return JobStatus(str(target))


def is_terminal(status: str | JobStatus) -> bool:
    try:
        return JobStatus(str(status)) in TERMINAL
    except ValueError:
        return False


def is_active(status: str | JobStatus) -> bool:
    try:
        return JobStatus(str(status)) in ACTIVE
    except ValueError:
        return False
