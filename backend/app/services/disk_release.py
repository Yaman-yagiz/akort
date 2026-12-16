"""Silinen nesnelerin disk alaninin gecikmeli iadesi.

Nesne deposu (MinIO) silinen nesneleri once kendi cop alanina
(`.minio.sys/tmp/.trash`) tasir ve birkac dakika icinde bosaltir; canli
olcumde 3,1 GB yeniden baslatma olmadan ~2-5 dakikada iade edildi. Bu arada
disk dolu gorunur: kullanici checkpoint siler, hemen yeni is dener ve yine
507 alir - neden gecmedigini bilemez.

Burada son `RELEASE_WINDOW` icinde silinen baytlar tutulur; disk durumu ve
507 mesaji "su kadar alan birkac dakika icinde iade edilecek" diyebilir.
Kayit en iyi caba ile yapilir: Redis'e yazilamazsa silme ETKILENMEZ.
"""

from __future__ import annotations

import time
import uuid

from app.core.logging import get_logger

log = get_logger(__name__)

RELEASE_WINDOW_SECONDS = 15 * 60
_KEY = "disk:pending_release"


async def record(deleted_bytes: int) -> None:
    """Silinen bayt miktarini pencereye ekler (hata yutulur, loglanir)."""
    if deleted_bytes <= 0:
        return
    try:
        from app.services.queue import get_redis

        redis = await get_redis()
        now = time.time()
        await redis.zadd(_KEY, {f"{uuid.uuid4().hex}:{int(deleted_bytes)}": now})
        await redis.zremrangebyscore(_KEY, 0, now - RELEASE_WINDOW_SECONDS)
        await redis.expire(_KEY, RELEASE_WINDOW_SECONDS * 2)
    except Exception as exc:  # silme bu kayit yuzunden basarisiz olmamali
        log.warning("disk_release.record_failed", error=str(exc))


async def pending_bytes() -> int:
    """Son pencerede silinen toplam bayt; olculemezse 0."""
    try:
        from app.services.queue import get_redis

        redis = await get_redis()
        now = time.time()
        members = await redis.zrangebyscore(_KEY, now - RELEASE_WINDOW_SECONDS, now)
    except Exception as exc:
        log.warning("disk_release.read_failed", error=str(exc))
        return 0
    total = 0
    for member in members:
        try:
            total += int(str(member).rsplit(":", 1)[1])
        except (IndexError, ValueError):
            continue
    return total
