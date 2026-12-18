"""0019_perf_indexes: in the chain, correct offline SQL and two-way in the database.

The rationale for the indexes (EXPLAIN measurements) is at the top of the migration
file. CONCURRENTLY is used so large tables are not locked; that requires running
outside a transaction block and, if written wrongly, the migration fails in
production - so both the generated SQL and a real database are tried up/down.
"""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path
from types import ModuleType

import pytest

from .conftest import requires_docker

BACKEND = Path(__file__).resolve().parents[1]
REVISION = "0019_perf_indexes"
INDEXES = {"ix_gpu_telemetry_ts_brin", "ix_gpu_telemetry_run_ts", "ix_training_logs_run_seq"}
REPLACED = "ix_gpu_telemetry_run_id"


def _config(buffer: io.StringIO | None = None):  # type: ignore[no-untyped-def]
    from alembic.config import Config

    config = Config(str(BACKEND / "alembic.ini"), output_buffer=buffer)
    config.set_main_option("script_location", str(BACKEND / "alembic"))
    return config


def _migration() -> ModuleType:
    path = BACKEND / "alembic" / "versions" / f"{REVISION}.py"
    spec = importlib.util.spec_from_file_location(REVISION, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_revision_sits_on_the_single_head_chain() -> None:
    from alembic.script import ScriptDirectory

    script = ScriptDirectory.from_config(_config())
    assert len(script.get_heads()) == 1, "more than one head: the chain is broken"
    assert REVISION in {revision.revision for revision in script.walk_revisions()}
    assert script.get_revision(REVISION).down_revision is not None


def test_offline_sql_builds_the_indexes_concurrently_outside_a_transaction() -> None:
    from alembic import command
    from alembic.script import ScriptDirectory

    buffer = io.StringIO()
    config = _config(buffer)
    previous = ScriptDirectory.from_config(config).get_revision(REVISION).down_revision
    command.upgrade(config, f"{previous}:{REVISION}", sql=True)
    sql = buffer.getvalue()

    assert "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_gpu_telemetry_ts_brin" in sql
    assert "USING brin (ts)" in sql
    assert "ix_gpu_telemetry_run_ts ON gpu_telemetry (run_id, ts)" in sql
    assert "ix_training_logs_run_seq ON training_logs (run_id, seq)" in sql
    assert f"DROP INDEX CONCURRENTLY IF EXISTS {REPLACED}" in sql
    # CONCURRENTLY does not run in a transaction block: a COMMIT must come first.
    first_index = sql.index("CREATE INDEX CONCURRENTLY")
    assert "COMMIT;" in sql[:first_index]


def test_models_declare_the_same_indexes() -> None:
    """The schema changes only through migrations; the model definition must match it."""
    from app.models.training import GpuTelemetry, TrainingLog

    declared = {index.name for index in GpuTelemetry.__table__.indexes} | {
        index.name for index in TrainingLog.__table__.indexes
    }
    assert declared >= INDEXES
    assert REPLACED not in declared


async def _index_names() -> set[str]:
    from app.db.session import get_engine
    from sqlalchemy import text

    async with get_engine().connect() as connection:
        rows = await connection.execute(
            text(
                "SELECT indexname FROM pg_indexes "
                "WHERE tablename IN ('gpu_telemetry', 'training_logs')"
            )
        )
        return {row[0] for row in rows}


async def _run(direction: str) -> None:
    from alembic.migration import MigrationContext
    from alembic.operations import Operations
    from app.db.session import get_engine

    module = _migration()

    def apply(sync_connection) -> None:  # type: ignore[no-untyped-def]
        context = MigrationContext.configure(sync_connection)
        with Operations.context(context):
            getattr(module, direction)()

    async with get_engine().connect() as connection:
        await connection.run_sync(apply)
        await connection.commit()


@pytest.mark.integration
@requires_docker
async def test_downgrade_and_upgrade_against_the_database(seeded: object) -> None:
    before = await _index_names()
    assert before >= INDEXES, "the test database must be upgraded to head"
    assert REPLACED not in before

    try:
        await _run("downgrade")
        after_down = await _index_names()
        assert not (after_down & INDEXES)
        assert REPLACED in after_down
        # Running twice is also safe (IF EXISTS / IF NOT EXISTS).
        await _run("downgrade")
    finally:
        await _run("upgrade")

    after_up = await _index_names()
    assert after_up >= INDEXES
    assert REPLACED not in after_up
    await _run("upgrade")
