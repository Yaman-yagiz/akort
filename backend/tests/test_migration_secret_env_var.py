"""0027: `env_var` is optional on a secret reference; a misleading variable name is cleared.

Real bug (2026-10-03): when the publish token (`hf_publish_token`) was first saved
from the UI, the row was created with `env_var=None` and the NOT NULL constraint
returned 500. The Kaggle row also showed a non-existent `KAGGLE_TOKEN` fallback.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from .conftest import requires_docker

BACKEND = Path(__file__).resolve().parents[1]
REVISION = "0027_secret_env_var_nullable"


def _migration() -> ModuleType:
    path = BACKEND / "alembic" / "versions" / f"{REVISION}.py"
    spec = importlib.util.spec_from_file_location(REVISION, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_revision_is_in_the_single_chain() -> None:
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    config = Config(str(BACKEND / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND / "alembic"))
    script = ScriptDirectory.from_config(config)
    heads = script.get_heads()
    assert len(heads) == 1, "more than one head: the chain is broken"
    chain = {revision.revision for revision in script.walk_revisions()}
    assert REVISION in chain


def test_the_model_allows_an_empty_env_var() -> None:
    from app.models.identity import SecretReference

    assert SecretReference.__table__.c.env_var.nullable is True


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


async def _rows() -> dict[str, str | None]:
    from app.db.session import get_engine
    from sqlalchemy import text

    async with get_engine().connect() as connection:
        rows = await connection.execute(text("SELECT name, env_var FROM secret_references"))
        return {row[0]: row[1] for row in rows}


@pytest.mark.integration
@requires_docker
async def test_upgrade_clears_only_unbacked_managed_names(seeded: object) -> None:
    from app.db.session import get_engine, session_scope
    from app.seed.core import seed_secret_references
    from sqlalchemy import text

    async with session_scope() as session:
        await seed_secret_references(session)
    async with get_engine().connect() as connection:
        # A row left by the old behaviour: a variable name on a secret with no fallback.
        await connection.execute(
            text(
                "INSERT INTO secret_references (id, name, provider, env_var, created_at, updated_at) "
                "VALUES (gen_random_uuid(), 'kaggle_token_eski', 'managed', 'KAGGLE_TOKEN_ESKI', "
                "now(), now()) ON CONFLICT (name) DO NOTHING"
            )
        )
        await connection.commit()
    try:
        await _run("downgrade")
        await _run("upgrade")
        rows = await _rows()
        assert rows["kaggle_token_eski"] is None
        assert rows["hf_token"] == "HF_TOKEN"  # the only real fallback is kept
        assert rows["postgres_password"] == "POSTGRES_PASSWORD"  # env references are not touched
    finally:
        async with get_engine().connect() as connection:
            await connection.execute(
                text("DELETE FROM secret_references WHERE name = 'kaggle_token_eski'")
            )
            await connection.commit()
