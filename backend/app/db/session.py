"""Async engine and session management.

The engine is kept per running event loop: the API, the arq worker and helper
servers in tests can use DIFFERENT loops in the same process, and asyncpg
connections cannot be shared between loops.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import settings

_engines: dict[int, AsyncEngine] = {}
_sessionmakers: dict[int, async_sessionmaker[AsyncSession]] = {}


def _loop_key() -> int:
    try:
        return id(asyncio.get_running_loop())
    except RuntimeError:
        return 0


def get_engine() -> AsyncEngine:
    key = _loop_key()
    engine = _engines.get(key)
    if engine is None:
        url = settings.database_url
        kwargs: dict[str, object] = {"echo": False, "future": True, "pool_pre_ping": True}
        if not url.startswith("sqlite"):
            kwargs["pool_size"] = settings.db_pool_size
            kwargs["max_overflow"] = settings.db_max_overflow
        engine = create_async_engine(url, **kwargs)
        # One engine per loop; when tracing is on, each one is instrumented.
        from app.core import telemetry

        telemetry.instrument_engine(engine)
        _engines[key] = engine
    return engine


def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    key = _loop_key()
    maker = _sessionmakers.get(key)
    if maker is None:
        maker = async_sessionmaker(get_engine(), expire_on_commit=False, class_=AsyncSession)
        _sessionmakers[key] = maker
    return maker


async def get_db() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency: one session per request."""
    async with get_sessionmaker()() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


@asynccontextmanager
async def session_scope() -> AsyncIterator[AsyncSession]:
    """Transaction scope for workers and scripts."""
    async with get_sessionmaker()() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def dispose_engine() -> None:
    """Close only the engine that belongs to the current loop."""
    key = _loop_key()
    engine = _engines.pop(key, None)
    _sessionmakers.pop(key, None)
    if engine is not None:
        await engine.dispose()
