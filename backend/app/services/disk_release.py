"""Delayed return of disk space from deleted objects.

The object store (MinIO) first moves deleted objects to its own trash
(`.minio.sys/tmp/.trash`) and empties it within a few minutes; in a live
measurement 3.1 GB were returned in ~2-5 minutes without a restart. Meanwhile
the disk looks full: the user deletes a checkpoint, immediately tries a new job
and gets 507 again - without knowing why it did not go through.

Here the bytes deleted within the last `RELEASE_WINDOW` are kept; the disk status
and the 507 message can say "this much space will be returned within a few minutes".
Recording is best effort: if Redis cannot be written, the deletion is NOT AFFECTED.
"""

from __future__ import annotations

import time
import uuid

from app.core.logging import get_logger

log = get_logger(__name__)

RELEASE_WINDOW_SECONDS = 15 * 60
_KEY = "disk:pending_release"


async def record(deleted_bytes: int) -> None:
    """Adds the deleted byte count to the window (errors are swallowed and logged)."""
    if deleted_bytes <= 0:
        return
    try:
        from app.services.queue import get_redis

        redis = await get_redis()
        now = time.time()
        await redis.zadd(_KEY, {f"{uuid.uuid4().hex}:{int(deleted_bytes)}": now})
        await redis.zremrangebyscore(_KEY, 0, now - RELEASE_WINDOW_SECONDS)
        await redis.expire(_KEY, RELEASE_WINDOW_SECONDS * 2)
    except Exception as exc:  # deletion must not fail because of this record
        log.warning("disk_release.record_failed", error=str(exc))


async def pending_bytes() -> int:
    """Total bytes deleted in the last window; 0 if it cannot be measured."""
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
