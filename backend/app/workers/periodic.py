"""Periodic maintenance tasks that do NOT CONSUME a job slot.

arq crons are queued like normal jobs and wait for the worker's job slot. The GPU
worker has a single slot (`max_jobs=1`). Live (2026-10-03, legal SFT): during a
training run of 3 h 51 min, the 15 s node heartbeat, the 10 s system status and the
per-minute sweep never got to run; 1,146 entries piled up in the queue. The inference
session opened right after training waited "queued" behind this pile for more than
20 minutes. The node heartbeat and system status were also frozen for 4 hours during
training. On Spark the CPU worker has a single slot too: a long CPU job could hold up
the task that renews the session lease and bring the session down.

Frequent maintenance tasks now run in the worker process's OWN asyncio loop: they
hold no job slot, do not pile up and run during a long job too. Infrequent
(hourly/daily) tasks stay arq crons; at worst they are delayed until a job ends,
but they do not pile up.

`exclusive`: the task runs ONCE per interval across all worker copies (a Redis
`SET NX PX` lock). The arq cron ensured this by using the same job id for every
trigger. Node-specific tasks (heartbeat, orphaned process sweep) run in every
process: each worker reports on ITS OWN node.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import socket
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from app.core.logging import get_logger

log = get_logger(__name__)

LOCK_PREFIX = "akort:periodic:"
# The lock is kept a bit shorter than the interval, so the next trigger can take it again.
LOCK_TTL_RATIO = 0.9


@dataclass(frozen=True)
class PeriodicTask:
    func: Callable[[dict[str, Any]], Awaitable[Any]]
    every_seconds: float
    run_at_startup: bool = True
    exclusive: bool = False
    # Upper limit of a single run: a hung task (e.g. an unresponsive
    # `nvidia-smi`) must not stop the loop permanently.
    timeout_seconds: float = 120.0

    @property
    def name(self) -> str:
        return str(getattr(self.func, "__name__", repr(self.func)))


def _owner() -> str:
    return f"{socket.gethostname()}:{os.getpid()}"


async def _claim(ctx: dict[str, Any], task: PeriodicTask) -> bool:
    if not task.exclusive:
        return True
    redis = ctx.get("redis")
    if redis is None:
        return True  # single process (tests, scripts): no copy to lock out
    ttl_ms = max(1, int(task.every_seconds * 1000 * LOCK_TTL_RATIO))
    return bool(await redis.set(f"{LOCK_PREFIX}{task.name}", _owner(), nx=True, px=ttl_ms))


async def run_once(ctx: dict[str, Any], task: PeriodicTask) -> bool:
    """Runs the task once; True if it ran. An error does not stop the loop."""
    try:
        if not await _claim(ctx, task):
            return False
        # Not `asyncio.wait_for`: on Python 3.11 it swallows a cancel that arrives just
        # as the wrapped work finishes (CPython gh-86296); the loop goes on and `stop()`
        # waits forever. `asyncio.timeout` tells its own timeout apart from an external
        # cancel and always propagates the cancel.
        async with asyncio.timeout(task.timeout_seconds):
            await task.func(ctx)
        return True
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.warning("periodic.failed", task=task.name, error=f"{type(exc).__name__}: {exc}"[:300])
        return False


async def _loop(ctx: dict[str, Any], task: PeriodicTask) -> None:
    if not task.run_at_startup:
        await asyncio.sleep(task.every_seconds)
    while True:
        started = time.monotonic()
        await run_once(ctx, task)
        # If the task took longer than the interval the next one starts at once; missed
        # triggers do NOT PILE UP (that pile-up was the problem with cron).
        await asyncio.sleep(max(0.0, task.every_seconds - (time.monotonic() - started)))


def start(ctx: dict[str, Any], tasks: list[PeriodicTask]) -> list[asyncio.Task[None]]:
    handles = [
        asyncio.create_task(_loop(ctx, task), name=f"periodic:{task.name}") for task in tasks
    ]
    log.info("periodic.started", tasks=[task.name for task in tasks])
    return handles


async def stop(handles: list[asyncio.Task[None]] | None) -> None:
    for handle in handles or []:
        handle.cancel()
    for handle in handles or []:
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await handle
