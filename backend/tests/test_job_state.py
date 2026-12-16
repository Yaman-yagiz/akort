"""Job durum makinesi testleri (Bolum 4.2)."""

from __future__ import annotations

import pytest
from app.core.errors import InvalidStateTransition
from app.models.enums import JobStatus
from app.services.job_state import (
    assert_transition,
    can_transition,
    is_active,
    is_terminal,
)


@pytest.mark.parametrize(
    ("source", "target"),
    [
        (JobStatus.QUEUED, JobStatus.PREPARING),
        (JobStatus.PREPARING, JobStatus.RUNNING),
        (JobStatus.RUNNING, JobStatus.COMPLETED),
        (JobStatus.RUNNING, JobStatus.FAILED),
        (JobStatus.RUNNING, JobStatus.CANCELLED),
        (JobStatus.FAILED, JobStatus.QUEUED),
        (JobStatus.RUNNING, JobStatus.ORPHANED),
        (JobStatus.ORPHANED, JobStatus.QUEUED),
    ],
)
def test_valid_transitions(source: JobStatus, target: JobStatus) -> None:
    assert can_transition(source, target)
    assert assert_transition(source, target) == target


@pytest.mark.parametrize(
    ("source", "target"),
    [
        (JobStatus.QUEUED, JobStatus.RUNNING),
        (JobStatus.COMPLETED, JobStatus.RUNNING),
        (JobStatus.COMPLETED, JobStatus.QUEUED),
        (JobStatus.CANCELLED, JobStatus.RUNNING),
        (JobStatus.PREPARING, JobStatus.COMPLETED),
    ],
)
def test_invalid_transitions_raise(source: JobStatus, target: JobStatus) -> None:
    assert not can_transition(source, target)
    with pytest.raises(InvalidStateTransition):
        assert_transition(source, target)


def test_terminal_and_active_sets() -> None:
    assert is_terminal(JobStatus.COMPLETED)
    assert is_terminal(JobStatus.FAILED)
    assert is_terminal(JobStatus.CANCELLED)
    assert not is_terminal(JobStatus.ORPHANED)
    assert is_active(JobStatus.RUNNING)
    assert is_active(JobStatus.QUEUED)
    assert not is_active(JobStatus.COMPLETED)


def test_unknown_status_is_not_transitionable() -> None:
    assert not can_transition("bilinmeyen", JobStatus.RUNNING)
    assert not is_terminal("bilinmeyen")
