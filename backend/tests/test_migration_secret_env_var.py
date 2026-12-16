"""0027: sir referansinda `env_var` istege bagli; yaniltici degisken adi temizlenir.

Gercek hata (2026-10-03): yayin token'i (`hf_publish_token`) ilk kez
arayuzden kaydedilirken satir `env_var=None` ile olusuyor, NOT NULL kisiti
500 donduruyordu. Kaggle satirinda da var olmayan `KAGGLE_TOKEN` yedegi
gosteriliyordu.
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
    assert len(heads) == 1, "birden fazla head: zincir kopuk"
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
        # Eski davranisin biraktigi satir: yedegi olmayan sirda degisken adi.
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
        assert rows["hf_token"] == "HF_TOKEN"  # tek gercek yedek korunur
        assert rows["postgres_password"] == "POSTGRES_PASSWORD"  # env referanslari dokunulmaz
    finally:
        async with get_engine().connect() as connection:
            await connection.execute(
                text("DELETE FROM secret_references WHERE name = 'kaggle_token_eski'")
            )
            await connection.commit()
