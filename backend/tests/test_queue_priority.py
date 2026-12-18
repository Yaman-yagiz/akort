"""Job priority sets the queue order (docs/security.md: the field was stored but had no effect).

arq takes jobs in score (time) order. The score is `now - (1000 - priority) hours`:
equal priority keeps arrival order, a more urgent job goes first, no job is
deferred into the future. The queue order in the UI is computed with the same rule.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from app.services.queue import PRIORITY_DEFAULT, PRIORITY_STEP, priority_time

from .conftest import requires_docker


def test_a_more_urgent_job_scores_earlier_and_no_job_is_deferred() -> None:
    now = datetime(2026, 10, 6, 12, tzinfo=UTC)
    assert priority_time(50, now) < priority_time(PRIORITY_DEFAULT, now)
    assert priority_time(1000, now) == now, (
        "even the lowest priority is not deferred into the future"
    )
    # Arrival order is kept at equal priority.
    assert priority_time(100, now) < priority_time(100, now + timedelta(seconds=1))
    # It passes a job that arrived up to the priority difference in hours earlier, not an older one.
    assert priority_time(50, now) < priority_time(100, now - 49 * PRIORITY_STEP)
    assert priority_time(50, now) > priority_time(100, now - 51 * PRIORITY_STEP)
    # Out-of-range values are clamped.
    assert priority_time(-5, now) == priority_time(1, now)
    assert priority_time(5000, now) == now


def test_jobs_enqueued_in_the_same_millisecond_keep_their_order() -> None:
    """The arq score is in milliseconds; Redis orders equal-score jobs randomly (by ID)."""
    from app.services.queue import fifo_time

    instant = datetime(2026, 10, 13, 18, tzinfo=UTC)
    same = [fifo_time(777, instant) for _ in range(3)]
    assert same[0] < same[1] < same[2]
    # Another priority keeps its own order; the hour offset is not broken.
    urgent = fifo_time(5, instant - timedelta(hours=10))
    assert urgent < same[0]


@pytest.mark.integration
@requires_docker
async def test_the_broker_hands_out_jobs_in_priority_order() -> None:
    from app.services.queue import enqueue, get_redis
    from arq.constants import job_key_prefix

    queue = f"test-priority-{uuid.uuid4().hex[:6]}"
    redis = await get_redis()
    ids: dict[str, str] = {}
    try:
        for label, priority in (("ilk", 100), ("acil", 10), ("ikinci", 100), ("sonra", 900)):
            arq_id = await enqueue("run_training_job", label, queue=queue, priority=priority)
            assert arq_id is not None
            ids[arq_id] = label
        order = [
            ids[m.decode() if isinstance(m, bytes) else m] for m in await redis.zrange(queue, 0, -1)
        ]
        assert order == ["acil", "ilk", "ikinci", "sonra"]
        # The record's lifetime stays 24 hours (a past score does not make the lifetime negative).
        ttl = await redis.pttl(job_key_prefix + next(iter(ids)))
        assert 23 * 3600 * 1000 < ttl <= 24 * 3600 * 1000
        # A job that sets its own deferral (webhook retry) is written to the future untouched.
        deferred = await enqueue("deliver_webhook", "x", queue=queue, _defer_by=60)
        assert deferred is not None
        ids[deferred] = "ertelenmis"
        score = await redis.zscore(queue, deferred)
        assert score is not None and score > datetime.now(UTC).timestamp() * 1000
    finally:
        for arq_id in ids:
            await redis.delete(job_key_prefix + arq_id)
        await redis.delete(queue)


@pytest.mark.integration
@requires_docker
async def test_the_queue_position_follows_the_same_rule(seeded: dict[str, Any]) -> None:
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.training import TrainingJob
    from app.services.training_jobs import queue_position

    async with session_scope() as db:
        now = utcnow()
        jobs = {}
        for label, priority, minutes_ago in (
            ("eski", 100, 30),
            ("yeni-acil", 20, 1),
            ("yeni", 100, 1),
        ):
            job = TrainingJob(
                project_id=seeded["project_id"],
                name=f"oncelik-{label}",
                template_key="text-classification",
                template_version="1",
                config_json={},
                status="queued",
                stage="queued",
                priority=priority,
                queued_at=now - timedelta(minutes=minutes_ago),
                provider_kind="mock",
                is_mock=True,
            )
            db.add(job)
            jobs[label] = job
        await db.flush()
        positions = {label: await queue_position(db, job) for label, job in jobs.items()}
        # Other tests may have jobs in the queue; the relative order is checked.
        assert positions["yeni-acil"] < positions["eski"] < positions["yeni"]
        for job in jobs.values():
            job.status = "cancelled"


@pytest.mark.integration
@requires_docker
async def test_a_burst_of_equal_priority_jobs_leaves_in_arrival_order() -> None:
    """Sweep trials enter the queue in a row; those in the same millisecond also leave in order."""
    from app.services.queue import enqueue, get_redis

    queue = f"test-burst-{uuid.uuid4().hex[:6]}"
    redis = await get_redis()
    ids: list[str] = []
    try:
        for index in range(20):
            arq_id = await enqueue("run_training_job", str(index), queue=queue, priority=100)
            assert arq_id is not None
            ids.append(arq_id)
        members = await redis.zrange(queue, 0, -1)
        assert [m.decode() if isinstance(m, bytes) else m for m in members] == ids
    finally:
        from arq.constants import job_key_prefix

        for arq_id in ids:
            await redis.delete(job_key_prefix + arq_id)
        await redis.delete(queue)
