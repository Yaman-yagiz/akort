"""Stored image names follow the product name: 0020 (`mtp/` -> `davinci/`) and
0040 (`davinci/` -> `akort/`).

`training_templates.image_ref` is the only stored column holding an image name. A
data migration keeps an install with seeding turned off from keeping the old name;
at run time the image always comes from the code registry.
"""

from __future__ import annotations

import importlib.util
import io
import uuid
from pathlib import Path
from types import ModuleType

import pytest

from .conftest import requires_docker

BACKEND = Path(__file__).resolve().parents[1]
# (revision, previous revision, old prefix, new prefix)
RENAMES = [
    ("0020_davinci_image_names", "0019_perf_indexes", "mtp/", "davinci/"),
    ("0040_akort_image_names", "0039_run_post_processed_at", "davinci/", "akort/"),
]


def _config(buffer: io.StringIO | None = None):  # type: ignore[no-untyped-def]
    from alembic.config import Config

    config = Config(str(BACKEND / "alembic.ini"), output_buffer=buffer)
    config.set_main_option("script_location", str(BACKEND / "alembic"))
    return config


def _migration(revision: str) -> ModuleType:
    path = BACKEND / "alembic" / "versions" / f"{revision}.py"
    spec = importlib.util.spec_from_file_location(revision, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("revision", "previous", "old", "new"), RENAMES)
def test_revision_follows_the_previous_head(
    revision: str, previous: str, old: str, new: str
) -> None:
    from alembic.script import ScriptDirectory

    script = ScriptDirectory.from_config(_config())
    assert len(script.get_heads()) == 1, "more than one head: the chain is broken"
    assert script.get_revision(revision).down_revision == previous


@pytest.mark.parametrize(("revision", "previous", "old", "new"), RENAMES)
def test_offline_sql_only_touches_old_prefixes(
    revision: str, previous: str, old: str, new: str
) -> None:
    from alembic import command

    buffer = io.StringIO()
    command.upgrade(_config(buffer), f"{previous}:{revision}", sql=True)
    sql = buffer.getvalue()
    # The expected text of the migration's own SQL, built from the test table above.
    expected = (
        f"UPDATE training_templates SET image_ref = '{new}' "  # noqa: S608
        f"|| substr(image_ref, {len(old) + 1})"
    )
    assert expected in sql
    assert f"WHERE image_ref LIKE '{old}%'" in sql


def test_the_code_registry_uses_the_product_name() -> None:
    from app.compute.local_docker import allowed_images

    assert allowed_images(), "the allowlist cannot be empty"
    assert all(image.startswith("akort/") for image in allowed_images())


async def _run(revision: str, direction: str) -> None:
    from alembic.migration import MigrationContext
    from alembic.operations import Operations
    from app.db.session import get_engine

    module = _migration(revision)

    def apply(sync_connection) -> None:  # type: ignore[no-untyped-def]
        context = MigrationContext.configure(sync_connection)
        with Operations.context(context):
            getattr(module, direction)()

    async with get_engine().connect() as connection:
        await connection.run_sync(apply)
        await connection.commit()


@pytest.mark.integration
@requires_docker
@pytest.mark.parametrize(("revision", "previous", "old", "new"), RENAMES)
async def test_stored_template_images_are_renamed_both_ways(
    seeded: object, revision: str, previous: str, old: str, new: str
) -> None:
    from app.db.session import session_scope
    from app.models.training import TrainingTemplate
    from sqlalchemy import select

    key = f"eski-{uuid.uuid4().hex[:8]}"
    async with session_scope() as session:
        session.add(
            TrainingTemplate(
                key=key,
                version="1",
                name="eski kurulum",
                task_type="llm-sft",
                image_ref=f"{old}training-llm-sft-lora:1",
                entrypoint="python -u /app/train.py",
            )
        )

    async def image() -> str:
        async with session_scope() as session:
            row = (
                await session.execute(select(TrainingTemplate).where(TrainingTemplate.key == key))
            ).scalar_one()
            return row.image_ref

    try:
        await _run(revision, "upgrade")
        assert await image() == f"{new}training-llm-sft-lora:1"
        await _run(revision, "downgrade")
        assert await image() == f"{old}training-llm-sft-lora:1"
    finally:
        await _run(revision, "upgrade")
        async with session_scope() as session:
            row = (
                await session.execute(select(TrainingTemplate).where(TrainingTemplate.key == key))
            ).scalar_one()
            await session.delete(row)
