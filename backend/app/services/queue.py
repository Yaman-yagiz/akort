"""Redis connection, arq queue access and pub/sub.

Queues: `gpu` (concurrency 1), `cpu` (export, validation, GC),
`maintenance` (periodic maintenance).
"""

from __future__ import annotations

import json
import threading
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

from arq import create_pool
from arq.connections import ArqRedis, RedisSettings
from redis.asyncio import Redis

from app.core.config import settings
from app.core.logging import get_logger

log = get_logger(__name__)

QUEUE_GPU = "gpu"
QUEUE_CPU = "cpu"
QUEUE_MAINTENANCE = "maintenance"


def container_queue(queue: str) -> str:
    """Queue of a job that starts a container.

    On unified memory (`UNIFIED_MEMORY_SINGLE_LANE`, DGX Spark) all
    container jobs go to the GPU queue (one concurrent job): one heavy
    job at a time. Otherwise the job's own queue.
    """
    return QUEUE_GPU if settings.unified_memory_single_lane else queue


def _loop_key() -> int:
    import asyncio

    try:
        return id(asyncio.get_running_loop())
    except RuntimeError:
        return 0


# Connections are kept per running event loop (see app/db/session.py).
_arq_pools: dict[tuple[int, str], ArqRedis] = {}
_redis_clients: dict[int, Redis] = {}


def _redis_password() -> str | None:
    return settings.redis_password.get_secret_value() or None


def redis_settings(queue_name: str) -> RedisSettings:
    return RedisSettings(
        host=settings.redis_host,
        port=settings.redis_port,
        database=settings.redis_db,
        password=_redis_password(),
    )


# --- Job serialization ------------------------------------------------------
#
# arq's default is pickle: a worker that reads a record in the queue EXECUTES
# the object inside it. Anyone who can write to Redis (a container on the same
# network) could run code in the worker, and therefore on the host via the
# Docker socket. Job arguments are only id strings anyway: JSON is
# enough. Producers (API, worker) and the consumer (worker) are set up with the SAME pair.


def job_serializer(value: Any) -> bytes:
    return json.dumps(value, default=str, separators=(",", ":")).encode()


def job_deserializer(data: bytes) -> Any:
    return json.loads(data)


async def get_arq(queue_name: str = QUEUE_GPU) -> ArqRedis:
    key = (_loop_key(), queue_name)
    pool = _arq_pools.get(key)
    if pool is None:
        pool = await create_pool(
            redis_settings(queue_name),
            default_queue_name=queue_name,
            job_serializer=job_serializer,
            job_deserializer=job_deserializer,
        )
        _arq_pools[key] = pool
    return pool


async def get_redis() -> Redis:
    key = _loop_key()
    client = _redis_clients.get(key)
    if client is None:
        client = Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            password=_redis_password(),
            decode_responses=True,
        )
        _redis_clients[key] = client
    return client


async def close_connections() -> None:
    """Closes only the connections that belong to the current loop."""
    key = _loop_key()
    for pool_key in [k for k in _arq_pools if k[0] == key]:
        pool = _arq_pools.pop(pool_key)
        await pool.aclose()
    client = _redis_clients.pop(key, None)
    if client is not None:
        await client.aclose()


# Priority (TrainingJob.priority, 1-1000; lower goes first). arq takes jobs in
# score (time) order; the score is written as `now - (1000 - priority) x 1 hour`.
# Within the same priority the order is arrival order; a more urgent job jumps
# ahead of those in front if they arrived at most (priority difference) hours earlier.
# No job is DELAYED into the future: if the queue is empty every job starts at once.
# Previously the field was stored but had no effect on the order (docs/security.md).
PRIORITY_DEFAULT = 100
PRIORITY_MIN, PRIORITY_MAX = 1, 1000
PRIORITY_STEP = timedelta(hours=1)


def priority_time(priority: int, now: datetime | None = None) -> datetime:
    clamped = max(PRIORITY_MIN, min(PRIORITY_MAX, int(priority)))
    return (now or datetime.now(UTC)) - (PRIORITY_MAX - clamped) * PRIORITY_STEP


# Last score (ms) given by this process per priority.
_last_score_ms: dict[int, int] = {}
_score_lock = threading.Lock()


def fifo_time(priority: int, when: datetime) -> datetime:
    """Moves the score strictly after the previous one in this process for the same priority.

    arq rounds the score to milliseconds (`to_unix_ms`). Two jobs enqueued in the
    same millisecond get equal scores and Redis orders them by job id (random):
    arrival order within the same priority breaks (sweep trials open one after
    another; a test failed now and then). Kept per priority; the hour gap
    between different priorities is untouched.
    """
    clamped = max(PRIORITY_MIN, min(PRIORITY_MAX, int(priority)))
    ms = round(when.timestamp() * 1000)
    with _score_lock:
        last = _last_score_ms.get(clamped, 0)
        if ms <= last:
            ms = last + 1
        _last_score_ms[clamped] = ms
    return datetime.fromtimestamp(ms / 1000, UTC)


async def enqueue(
    function: str,
    *args: Any,
    queue: str = QUEUE_GPU,
    priority: int = PRIORITY_DEFAULT,
    **kwargs: Any,
) -> str | None:
    pool = await get_arq(queue)
    if "_defer_by" not in kwargs and "_defer_until" not in kwargs:
        kwargs["_defer_until"] = fifo_time(priority, priority_time(priority))
        # arq computes the record's lifetime as `score - now + 24 h`; with a past
        # score it would be negative. The lifetime stays 24 hours as before.
        kwargs.setdefault("_expires", timedelta(milliseconds=pool.expires_extra_ms))
    job = await pool.enqueue_job(function, *args, _queue_name=queue, **kwargs)
    if job is None:
        log.warning("queue.enqueue_skipped", function=function, queue=queue)
        return None
    log.info("queue.enqueued", function=function, queue=queue, arq_job_id=job.job_id)
    return job.job_id


# The queue is small on this platform (one machine, one training at a time); reading
# the member list is cheap. An upper bound is set anyway.
QUEUE_SCAN_LIMIT = 500


def _is_cron(member: bytes | str) -> bool:
    """arq writes periodic tasks to the queue with the `cron:` prefix."""
    text = member.decode() if isinstance(member, bytes) else str(member)
    return text.startswith("cron:")


async def queue_length(queue: str) -> int:
    """Number of jobs waiting in the queue.

    arq USES the queue name AS the Redis key (the `default_queue_name`
    default is already `arq:queue`). This code used to look for `arq:queue:gpu`;
    since such a key never exists the value was ALWAYS 0 - including the
    heartbeat in the sidebar, the queue counter on the dashboard and the Prometheus gauge.
    """
    redis = await get_redis()
    try:
        # `zcard` misleads for two reasons:
        #
        # 1. Cron entries are written to the same sorted set. Heartbeat and system
        #    status tasks pile up and are consumed in batches; measured, on an empty
        #    queue the number swung between 8 and 12.
        # 2. arq keeps a RUNNING job in the queue too and deletes it when done. The
        #    "queue" label means waiting jobs; a running job is shown separately
        #    as `active_runs`.
        members = [m for m in await redis.zrange(queue, 0, QUEUE_SCAN_LIMIT - 1) if not _is_cron(m)]
        if not members:
            return 0
        # Running jobs have an `arq:in-progress:<id>` lock.
        pipeline = redis.pipeline()
        for member in members:
            key = member.decode() if isinstance(member, bytes) else str(member)
            pipeline.exists(f"arq:in-progress:{key}")
        running = await pipeline.execute()
        return sum(1 for flag in running if not flag)
    except Exception:
        return 0


def _text(value: bytes | str) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


async def queue_standing(queue: str, job_id: str) -> dict[str, Any] | None:
    """A job's place in the queue: its position and what is running AHEAD of it.

    None if the record is not in the queue (ran, finished or lost). `running` are
    jobs with arq's `arq:in-progress:` lock; for each, the function name and
    arguments (from the `arq:job:` record) are returned. So it can be said WHAT
    an inference session is waiting for while it waits "in the queue".
    """
    redis = await get_redis()
    members = [_text(m) for m in await redis.zrange(queue, 0, QUEUE_SCAN_LIMIT - 1)]
    members = [m for m in members if not _is_cron(m)]
    if job_id not in members:
        return None
    pipeline = redis.pipeline()
    for member in members:
        pipeline.exists(f"arq:in-progress:{member}")
    flags = await pipeline.execute()
    running_ids = [m for m, flag in zip(members, flags, strict=True) if flag]
    waiting = [m for m, flag in zip(members, flags, strict=True) if not flag]
    running: list[dict[str, Any]] = []
    for member in running_ids:
        raw = await redis.get(f"arq:job:{member}")
        try:
            data = job_deserializer(raw) if raw else {}
        except ValueError:
            data = {}
        running.append({"function": data.get("f"), "args": list(data.get("a") or [])})
    if job_id in running_ids:
        return {"position": 0, "ahead": 0, "running": running}
    ahead = waiting.index(job_id)
    return {"position": ahead + 1, "ahead": ahead, "running": running}


# --- Pub/Sub: live event broadcast (SSE source) -----------------------------


def run_channel(run_id: str) -> str:
    return f"run:{run_id}:events"


def system_channel() -> str:
    return "system:events"


async def publish(channel: str, payload: dict[str, Any]) -> None:
    redis = await get_redis()
    await redis.publish(channel, json.dumps(payload, default=str))


async def subscribe(channel: str) -> AsyncIterator[dict[str, Any]]:
    redis = await get_redis()
    pubsub = redis.pubsub()
    await pubsub.subscribe(channel)
    try:
        async for message in pubsub.listen():
            if message.get("type") != "message":
                continue
            try:
                yield json.loads(message["data"])
            except (ValueError, TypeError):
                log.warning("pubsub.invalid_payload", channel=channel)
    finally:
        await pubsub.unsubscribe(channel)
        await pubsub.aclose()


async def redis_healthy() -> bool:
    try:
        redis = await get_redis()
        await redis.ping()
    except Exception:
        return False
    return True
