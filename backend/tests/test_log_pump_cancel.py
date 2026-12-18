"""The log pump stops on a single cancellation.

If the stream does not close in time (e.g. an orphaned child process holding the pipe),
`_drain_logs` cancels the pump once and waits for it to finish. While waiting for a line
the pump used Python 3.11's `asyncio.wait_for`: it swallows a cancellation that
arrives just as the wrapped task finishes (CPython gh-86296, fixed in 3.12). If the
cancellation arrived while a line was being received the pump did not stop, and the
job finalization step waited forever. The same bug made the periodic maintenance
loop unstoppable (test_periodic_tasks).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from app.workers import runner


class _EndlessLogs:
    """A log stream that does not close by itself; `closed` is only for test cleanup."""

    def __init__(self) -> None:
        self.closed = False

    async def stream_logs(self, container_id: str) -> Any:
        index = 0
        while not self.closed:
            index += 1
            yield f"satir {index}"
            await asyncio.sleep(0)


async def test_a_single_cancel_stops_the_log_pump(monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_write(lines: list[str], run_id: uuid.UUID, job_id: uuid.UUID) -> None:
        return None

    monkeypatch.setattr(runner, "_flush_logs", no_write)
    still_running = []
    # Cancellation is tried at every step of the pump (after yielding n times).
    for yields in range(12):
        logs = _EndlessLogs()
        task = asyncio.create_task(
            runner._pump_logs(logs, "c", uuid.uuid4(), uuid.uuid4())  # type: ignore[arg-type]
        )
        for _ in range(yields):
            await asyncio.sleep(0)
        task.cancel()
        await asyncio.wait({task}, timeout=1)
        if not task.done():
            still_running.append(yields)
            logs.closed = True  # EOF: the pump ends by itself, no task leaks
            await asyncio.wait({task}, timeout=5)
    assert still_running == []
