"""Periyodik bakim gorevleri is yuvasi tutmaz, birikmez, kopyalarda tek calisir.

Canli (2026-10-03, hukuk SFT): bakim gorevleri arq cron'uydu ve GPU worker'in
TEK yuvasini bekliyordu. 3 sa 51 dk'lik egitim boyunca calisamadilar; kuyrukta
1.146 kayit birikti (417 nabiz, 625 sistem durumu, 104 supurme) ve egitimden
hemen sonra acilan cikarim oturumu bu yiginin arkasinda 20+ dk "kuyrukta"
bekledi.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from app.workers import periodic


class _Redis:
    """`SET NX PX`in davranisi; iki worker kopyasi ayni ornegi paylasir."""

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

    slot = asyncio.Lock()  # GPU worker'in tek yuvasi: uzun bir egitim tutuyor
    await slot.acquire()
    handles = periodic.start({}, [periodic.PeriodicTask(heartbeat, every_seconds=0.05)])
    try:
        await asyncio.sleep(0.4)
    finally:
        await periodic.stop(handles)
        slot.release()
    assert len(beats) >= 5, "egitim yuvayi tutarken nabiz atmaya devam etmeli"
    count = len(beats)
    await asyncio.sleep(0.15)
    assert len(beats) == count, "durdurulan dongu calismamali"


async def test_missed_ticks_do_not_pile_up() -> None:
    """Gorev araliktan uzun surerse kacirilan tetikler sonradan topluca KOSMAZ."""
    runs: list[float] = []

    async def slow(_ctx: dict[str, Any]) -> None:
        runs.append(time.monotonic())
        await asyncio.sleep(0.2)

    handles = periodic.start({}, [periodic.PeriodicTask(slow, every_seconds=0.02)])
    try:
        await asyncio.sleep(0.5)
    finally:
        await periodic.stop(handles)
    # 0.5 sn'de 25 tetik olurdu; her calisma 0.2 sn surdugu icin en fazla 3.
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
    # Uc aralik (0, 0.2, 0.4): her birinde iki kopyadan YALNIZCA biri.
    assert 2 <= len(calls) <= 3, calls


async def test_a_failing_or_hanging_run_does_not_stop_the_loop() -> None:
    calls = 0

    async def flaky(_ctx: dict[str, Any]) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("veritabani gecici olarak yok")
        if calls == 2:
            await asyncio.sleep(10)  # asili kalan calisma: zaman asimi keser

    task = periodic.PeriodicTask(flaky, every_seconds=0.02, timeout_seconds=0.05)
    handles = periodic.start({}, [task])
    try:
        await asyncio.sleep(0.3)
    finally:
        await periodic.stop(handles)
    assert calls >= 4


async def test_a_single_cancel_stops_the_loop_even_as_a_run_finishes() -> None:
    """`stop()` gorevi bir kez iptal eder; dongu her an durabilmeli.

    Python 3.11'in `asyncio.wait_for`'u, sardigi is tam bittigi anda gelen
    iptali yutar (CPython gh-86296, 3.12'de duzeldi): `run_once` normal doner,
    dongu surer, `stop()` sonsuza kadar bekler. 2026-10-21'de kapsama olcumlu
    takim bir ustteki testte boyle 26 dk asili kaldi; worker kapanisi da ayni
    sekilde takilabilirdi. Iptal, dongunun her adiminda (n kez sira verildikten
    sonra) denenir; boylece yaris ani zamanlamaya bagli kalmadan yakalanir.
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
            while not handle.done():  # testten sizan gorev kalmasin
                handle.cancel()
                await asyncio.sleep(0.01)
    assert still_running == []


def test_frequent_maintenance_is_no_longer_an_arq_cron() -> None:
    """Sik gorevler yuvasiz dongude; seyrek gorevler cron olarak kalir."""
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
    # Dugume ozgu gorevler her surecte; paylasilan durum tek kopyada.
    exclusive = {t.name for w in (gpu_worker, cpu_worker) for t in w.PERIODIC if t.exclusive}
    assert exclusive == {
        "publish_system_state",
        "sweep_orphans",
        "keep_inference_sessions",
        "gc_workspaces",
    }
