"""Two concurrent `alembic upgrade` runs execute one after the other (Postgres advisory lock).

Live (Mac, 2026-10-25): while the API container's entrypoint script applied the
migrations, the deploy script's `alembic upgrade head` applied the same migration a
second time and failed with `DuplicateColumnError`; the script stopped without
restarting the host workers. The same race existed for `make up` followed by
`make migrate` and with two API replicas.
"""

from __future__ import annotations

import asyncio
import os
import re
import sys
from pathlib import Path

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

BACKEND = Path(__file__).resolve().parents[1]


def _lock_id() -> int:
    source = (BACKEND / "alembic" / "env.py").read_text(encoding="utf-8")
    match = re.search(r"^MIGRATION_LOCK_ID = (0x[0-9A-Fa-f]+|\d+)", source, re.M)
    assert match, "env.py does not define a migration lock"
    return int(match.group(1), 0)


async def test_a_second_upgrade_waits_for_the_one_holding_the_lock() -> None:
    from app.core.config import settings
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine

    engine = create_async_engine(settings.database_url)
    try:
        async with engine.connect() as holder:
            await holder.execute(text("SELECT pg_advisory_lock(:id)"), {"id": _lock_id()})
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "alembic",
                "upgrade",
                "head",
                cwd=BACKEND,
                env={
                    **os.environ,
                    "DATABASE_URL_OVERRIDE": settings.database_url,
                    "PYTHONPATH": str(BACKEND),
                },
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            try:
                # While the lock is held the second process waits without reading the version.
                await asyncio.sleep(4)
                assert process.returncode is None, "the upgrade finished while the lock was held"
            finally:
                await holder.execute(text("SELECT pg_advisory_unlock(:id)"), {"id": _lock_id()})
                await holder.commit()
            raw, _ = await asyncio.wait_for(process.communicate(), timeout=120)
            output = raw.decode(errors="replace")
        assert process.returncode == 0, output
    finally:
        await engine.dispose()
