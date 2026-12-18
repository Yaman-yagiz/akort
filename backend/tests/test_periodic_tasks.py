"""Periodic maintenance tasks hold no job slot, do not pile up, run once across replicas.

Live (2026-10-03, legal SFT): maintenance tasks were arq crons and waited for the
GPU worker's SINGLE slot. They could not run during a 3 h 51 min training; 1,146
entries piled up in the queue (417 pulse, 625 system status, 104 sweep) and the
inference session opened right after training waited 20+ min "in queue" behind
that pile.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from app.workers import periodic


class _Redis:
    """Behaviour of `SET NX PX`; two worker replicas share the same instance."""

    def __init__(self) -> None:
        self._keys: dict[str, float] = {}

    async def set(self, key: str, value: str, *, nx: bool, px: int) -> bool:
        now = time.monotonic()
        if nx and self._keys.get(key, 0.0) > now:
            return False
        self._keys[key] = now + px / 1000
        return True


async def test_maintenance_keeps_running_while_the_only_job_slot_is_busy() -> None:
    beats: list[float] = []

    async def heartbeat(_ctx: dict[str, Any]) -> None:
        beats.append(time.monotonic())

    slot = asyncio.Lock()  # the GPU worker's single slot: held by a long training
    await slot.acquire()
    handles = periodic.start({}, [periodic.PeriodicTask(heartbeat, every_seconds=0.05)])
    try:
        await asyncio.sleep(0.4)
    finally:
        await periodic.stop(handles)
        slot.release()
    assert len(beats) >= 5, "the heartbeat must keep beating while training holds the slot"
    count = len(beats)
    await asyncio.sleep(0.15)
    assert len(beats) == count, "a stopped loop must not run"


async def test_missed_ticks_do_not_pile_up() -> None:
    """If a task runs longer than its interval, missed triggers do NOT RUN in a batch later."""
    runs: list[float] = []

    async def slow(_ctx: dict[str, Any]) -> None:
        runs.append(time.monotonic())
        await asyncio.sleep(0.2)

    handles = periodic.start({}, [periodic.PeriodicTask(slow, every_seconds=0.02)])
    try:
        await asyncio.sleep(0.5)
    finally:
        await periodic.stop(handles)
    # 0.5 s would mean 25 triggers; each run takes 0.2 s, so at most 3.
    assert 2 <= len(runs) <= 3, runs


async def test_an_exclusive_task_runs_once_per_interval_across_replicas() -> None:
    redis = _Redis()
    calls: list[str] = []

    def task_for(replica: str) -> periodic.PeriodicTask:
        async def keep_inference_sessions(_ctx: dict[str, Any]) -> None:
            calls.append(replica)

        return periodic.PeriodicTask(keep_inference_sessions, every_seconds=0.2, exclusive=True)

    first = periodic.start({"redis": redis}, [task_for("a")])
    second = periodic.start({"redis": redis}, [task_for("b")])
    try:
        await asyncio.sleep(0.5)
    finally:
        await periodic.stop(first + second)
    # Three intervals (0, 0.2, 0.4): in each, ONLY one of the two replicas.
    assert 2 <= len(calls) <= 3, calls


async def test_a_failing_or_hanging_run_does_not_stop_the_loop() -> None:
    calls = 0

    async def flaky(_ctx: dict[str, Any]) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("database temporarily unavailable")
        if calls == 2:
            await asyncio.sleep(10)  # a hanging run: the timeout cuts it off

    task = periodic.PeriodicTask(flaky, every_seconds=0.02, timeout_seconds=0.05)
    handles = periodic.start({}, [task])
    try:
        await asyncio.sleep(0.3)
    finally:
        await periodic.stop(handles)
    assert calls >= 4


async def test_a_single_cancel_stops_the_loop_even_as_a_run_finishes() -> None:
    """`stop()` cancels the task once; the loop must be able to stop at any moment.

    Python 3.11's `asyncio.wait_for` swallows a cancellation that arrives just as
    the wrapped work finishes (CPython gh-86296, fixed in 3.12): `run_once` returns
    normally, the loop continues, `stop()` waits forever. On 2026-10-21 the
    coverage-measured suite hung like this for 26 min in the test above; worker
    shutdown could get stuck the same way. Cancellation is tried at every step of
    the loop (after yielding n times), so the race is caught without depending on
    timing.
    """

    async def quick(_ctx: dict[str, Any]) -> None:
        return None

    task = periodic.PeriodicTask(quick, every_seconds=0.0, timeout_seconds=5)
    still_running = []
    for yields in range(12):
        (handle,) = periodic.start({}, [task])
        for _ in range(yields):
            await asyncio.sleep(0)
        handle.cancel()
        await asyncio.wait({handle}, timeout=1)
        if not handle.done():
            still_running.append(yields)
            while not handle.done():  # no task may leak out of the test
                handle.cancel()
                await asyncio.sleep(0.01)
    assert still_running == []


def test_frequent_maintenance_is_no_longer_an_arq_cron() -> None:
    """Frequent tasks are in the slotless loop; infrequent tasks stay as crons."""
    from app.workers import cpu_worker, gpu_worker
    from app.workers.inference_runner import keep_inference_sessions
    from app.workers.tasks import (
        gc_checkpoints,
        gc_workspaces,
        node_heartbeat,
        publish_system_state,
        reap_workloads,
        sweep_orphans,
    )

    frequent = {
        node_heartbeat,
        publish_system_state,
        reap_workloads,
        sweep_orphans,
        keep_inference_sessions,
    }
    for worker in (gpu_worker, cpu_worker):
        scheduled = {job.coroutine for job in worker.WorkerSettings.cron_jobs}
        assert not scheduled & frequent, worker.__name__
    assert {t.func for t in gpu_worker.PERIODIC} == {
        node_heartbeat,
        publish_system_state,
        reap_workloads,
    }
    assert {t.func for t in cpu_worker.PERIODIC} == {
        sweep_orphans,
        reap_workloads,
        keep_inference_sessions,
        gc_workspaces,
    }
    assert gc_checkpoints in {job.coroutine for job in cpu_worker.WorkerSettings.cron_jobs}
    # Node-specific tasks run in every process; shared state in a single replica.
    exclusive = {t.name for w in (gpu_worker, cpu_worker) for t in w.PERIODIC if t.exclusive}
    assert exclusive == {
        "publish_system_state",
        "sweep_orphans",
        "keep_inference_sessions",
        "gc_workspaces",
    }
