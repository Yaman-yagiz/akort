"""Log pompasi tek bir iptalle durur.

`_drain_logs`, akis zamaninda kapanmazsa (or. boruyu tutan sahipsiz bir alt
surec) pompayi bir kez iptal eder ve bitmesini bekler. Pompa satir beklerken
Python 3.11'in `asyncio.wait_for`'unu kullaniyordu: sardigi is tam bittigi
anda gelen iptali yutar (CPython gh-86296, 3.12'de duzeldi). Iptal bir satir
alinirken gelirse pompa durmuyor, is sonlandirma adimi sonsuza kadar
bekliyordu. Ayni hata periyodik bakim dongusunu durdurulamaz yapiyordu
(test_periodic_tasks).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from app.workers import runner


class _EndlessLogs:
    """Kendiliginden kapanmayan log akisi; `closed` yalnizca test temizligi icin."""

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
    # Iptal pompanin her adiminda (n kez sira verildikten sonra) denenir.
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
            logs.closed = True  # EOF: pompa kendiliginden biter, gorev sizmaz
            await asyncio.wait({task}, timeout=5)
    assert still_running == []
