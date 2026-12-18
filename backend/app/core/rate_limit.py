"""Redis-based sliding window rate limit.

The window is kept as timestamped entries in a Redis sorted set: it does not
have the fixed-window ("10 per minute") problem of allowing twice the attempts
at the boundary. Check and insert are done atomically in ONE Lua script;
concurrent requests cannot all see "9" at the same time and pass together (in a
live test, 24 concurrent login attempts passed the check at once like this).
"""

from __future__ import annotations

import hashlib
import math
import time
import uuid
from dataclasses import dataclass
from typing import Any

# KEYS[1] key; ARGV: now (ms), window (ms), limit, member to add
# ("" = check only). Returns: {allowed (1/0), count, retry after (ms)}.
_SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
redis.call('ZREMRANGEBYSCORE', key, '-inf', now - window)
local count = redis.call('ZCARD', key)
if count >= limit then
  local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
  local retry = window
  if oldest[2] then retry = tonumber(oldest[2]) + window - now end
  return {0, count, retry}
end
if ARGV[4] ~= '' then
  redis.call('ZADD', key, now, ARGV[4])
  redis.call('PEXPIRE', key, window)
  count = count + 1
end
return {1, count, 0}
"""


@dataclass(frozen=True, slots=True)
class WindowDecision:
    allowed: bool
    count: int
    retry_after_seconds: int


def hashed_key(prefix: str, *parts: str) -> str:
    """Key: prefix + digest of the parts. Email and address are not stored in clear in Redis."""
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:32]
    return f"{prefix}:{digest}"


class SlidingWindowLimiter:
    """If `limit` <= 0 the limit is OFF (always allows)."""

    def __init__(self, *, limit: int, window_seconds: int) -> None:
        self.limit = int(limit)
        self.window_ms = max(1, int(window_seconds)) * 1000

    @property
    def enabled(self) -> bool:
        return self.limit > 0

    async def _run(self, redis: Any, key: str, member: str) -> WindowDecision:
        if not self.enabled:
            return WindowDecision(True, 0, 0)
        now_ms = int(time.time() * 1000)
        raw = await redis.eval(
            _SLIDING_WINDOW_LUA, 1, key, now_ms, self.window_ms, self.limit, member
        )
        allowed, count, retry_ms = (int(value) for value in raw)
        return WindowDecision(
            allowed=bool(allowed),
            count=count,
            retry_after_seconds=max(1, math.ceil(retry_ms / 1000)) if not allowed else 0,
        )

    async def hit(self, redis: Any, key: str) -> WindowDecision:
        """Count this attempt if the limit is not exceeded (atomic check + insert)."""
        return await self._run(redis, key, f"{time.time_ns()}-{uuid.uuid4().hex[:8]}")

    async def check(self, redis: Any, key: str) -> WindowDecision:
        """Check only: is the window full?"""
        return await self._run(redis, key, "")

    async def add(self, redis: Any, key: str) -> None:
        """Record an event (for example a failed login) unconditionally."""
        if not self.enabled:
            return
        now_ms = int(time.time() * 1000)
        pipeline = redis.pipeline(transaction=True)
        pipeline.zadd(key, {f"{time.time_ns()}-{uuid.uuid4().hex[:8]}": now_ms})
        pipeline.zremrangebyscore(key, "-inf", now_ms - self.window_ms)
        pipeline.pexpire(key, self.window_ms)
        await pipeline.execute()

    async def reset(self, redis: Any, key: str) -> None:
        await redis.delete(key)
