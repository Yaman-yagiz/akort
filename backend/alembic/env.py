"""Alembic ortami (async engine).

Sema yalnizca migration'larla degisir; `Base.metadata.create_all()` hicbir
yerde cagrilmaz (Bolum 0.2).
"""

from __future__ import annotations

import asyncio
from logging.config import fileConfig

from alembic import context
from app.core.config import settings
from app.models import Base
from sqlalchemy import pool, text
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

config.set_main_option("sqlalchemy.url", settings.database_url)
target_metadata = Base.metadata

# Ayni anda iki `alembic upgrade` (API giris betigi + elle `make migrate`, ya da iki
# API kopyasi) ayni migration'i iki kez uygulamaya calisiyordu. Canli (Mac,
# 2026-10-25): ikincisi `DuplicateColumnError` ile dustu, dagitim betigi orada durdu.
# Oturum duzeyi kilit: CONCURRENTLY indeksler (0019) autocommit blogunda commit
# eder; islem duzeyi kilit orada birakilirdi. Ikinci surec kilidi bekler, surumu
# kilitten SONRA okur ve yapacak is bulmaz.
MIGRATION_LOCK_ID = 0x44415649  # "DAVI"


def run_migrations_offline() -> None:
    context.configure(
        url=settings.database_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    locked = connection.dialect.name == "postgresql"
    if locked:
        connection.execute(text("SELECT pg_advisory_lock(:id)"), {"id": MIGRATION_LOCK_ID})
        # Kilidi alan sorgunun actigi islem kapanir; kilit oturumda kalir ve
        # migration'lar Alembic'in kendi isleminde kosar.
        connection.commit()
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=True,
    )
    try:
        with context.begin_transaction():
            context.run_migrations()
    finally:
        if locked:
            connection.execute(text("SELECT pg_advisory_unlock(:id)"), {"id": MIGRATION_LOCK_ID})
            connection.commit()


async def run_async_migrations() -> None:
    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
