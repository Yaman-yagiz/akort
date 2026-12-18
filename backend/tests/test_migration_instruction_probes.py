"""0028: instruction-following probe table (instruction_probe_runs)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from .conftest import requires_docker

BACKEND = Path(__file__).resolve().parents[1]
REVISION = "0028_instruction_probe_runs"


def _migration() -> ModuleType:
    path = BACKEND / "alembic" / "versions" / f"{REVISION}.py"
    spec = importlib.util.spec_from_file_location(REVISION, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_revision_is_in_the_single_chain_after_0027() -> None:
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    config = Config(str(BACKEND / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND / "alembic"))
    script = ScriptDirectory.from_config(config)
    assert len(script.get_heads()) == 1, "more than one head: the chain is broken"
    assert REVISION in {revision.revision for revision in script.walk_revisions()}
    assert _migration().down_revision == "0027_secret_env_var_nullable"


def test_the_model_matches_the_migration_columns() -> None:
    from app.models.inference import InstructionProbeRun

    columns = set(InstructionProbeRun.__table__.c.keys())
    assert {
        "project_id",
        "session_id",
        "session_snapshot_json",
        "probe_set_version",
        "status",
        "results_json",
        "summary_json",
        "error_message",
        "started_at",
        "finished_at",
        "created_by_id",
    } <= columns


@pytest.mark.integration
@requires_docker
async def test_downgrade_and_upgrade_round_trip(seeded: object) -> None:
    from alembic.migration import MigrationContext
    from alembic.operations import Operations
    from app.db.session import get_engine
    from sqlalchemy import inspect

    module = _migration()

    def apply(direction: str):  # type: ignore[no-untyped-def]
        def run(sync_connection) -> None:  # type: ignore[no-untyped-def]
            context = MigrationContext.configure(sync_connection)
            with Operations.context(context):
                getattr(module, direction)()

        return run

    def tables(sync_connection) -> set[str]:  # type: ignore[no-untyped-def]
        return set(inspect(sync_connection).get_table_names())

    async with get_engine().connect() as connection:
        await connection.run_sync(apply("downgrade"))
        assert "instruction_probe_runs" not in await connection.run_sync(tables)
        await connection.run_sync(apply("upgrade"))
        assert "instruction_probe_runs" in await connection.run_sync(tables)
        await connection.commit()
