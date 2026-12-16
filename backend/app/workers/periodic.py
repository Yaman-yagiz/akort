"""Is yuvasi TUKETMEYEN periyodik bakim gorevleri.

arq cron'lari normal isler gibi kuyruga yazilir ve worker'in is yuvasini
bekler. GPU worker'da yuva tektir (`max_jobs=1`). Canli (2026-10-03, hukuk
SFT): 3 sa 51 dk suren egitim boyunca 15 sn'lik dugum nabzi, 10 sn'lik
sistem durumu ve dakikalik supurme hic calisamadi; kuyrukta 1.146 kayit
birikti. Egitimden hemen sonra acilan cikarim oturumu bu yiginin arkasinda
20 dakikadan fazla "kuyrukta" bekledi. Egitim boyunca dugum nabzi ve sistem
durumu da 4 saat dondu. Spark'ta CPU worker da tek yuvalidir: uzun bir CPU
isi, oturumun kirasini yenileyen gorevi bekletip oturumu dusurebilirdi.

Sik calisan bakim gorevleri artik worker surecinin KENDI asyncio
dongusunde kosar: is yuvasi tutmaz, birikmez, uzun bir is sirasinda da
calisir. Seyrek (saatlik/gunluk) gorevler arq cron'u olarak kalir; en kotu
durumda bir is bitene kadar gecikirler, yigilmazlar.

`exclusive`: gorev butun worker kopyalarinda bir aralikta BIR KEZ calisir
(Redis `SET NX PX` kilidi). arq cron'u bunu her tetik icin ayni is
kimligini kullanarak sagliyordu. Dugume ozgu gorevler (nabiz, sahipsiz
surec supurme) her surecte calisir: her worker KENDI dugumunu anlatir.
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
# Kilit araliktan biraz kisa tutulur: bir sonraki tetik onu yeniden alabilsin.
LOCK_TTL_RATIO = 0.9


@dataclass(frozen=True)
class PeriodicTask:
    func: Callable[[dict[str, Any]], Awaitable[Any]]
    every_seconds: float
    run_at_startup: bool = True
    exclusive: bool = False
    # Tek bir calismanin ust siniri: asili kalan bir gorev (or. yanit vermeyen
    # `nvidia-smi`) donguyu kalici olarak durdurmasin.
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
        return True  # tek surec (testler, betikler): kilitlenecek kopya yok
    ttl_ms = max(1, int(task.every_seconds * 1000 * LOCK_TTL_RATIO))
    return bool(await redis.set(f"{LOCK_PREFIX}{task.name}", _owner(), nx=True, px=ttl_ms))


async def run_once(ctx: dict[str, Any], task: PeriodicTask) -> bool:
    """Gorevi bir kez calistirir; calistiysa True. Hata donguyu durdurmaz."""
    try:
        if not await _claim(ctx, task):
            return False
        # `asyncio.wait_for` degil: Python 3.11'de sardigi is tam bittigi anda
        # gelen iptali yutar (CPython gh-86296); dongu surer ve `stop()`
        # sonsuza kadar bekler. `asyncio.timeout` kendi zaman asimini disaridan
        # gelen iptalden ayirir, iptali her zaman iletir.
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
        # Gorev araliktan uzun surduyse bir sonraki hemen baslar; kacirilan
        # tetikler BIRIKMEZ (cron'daki yiginin kendisi buydu).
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
