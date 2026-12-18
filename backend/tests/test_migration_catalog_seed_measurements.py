"""0029: the fictional VRAM "measurements" of the seed catalog leave the calibration.

Since the first release the catalog wrote a peak memory "measured on an RTX 4060" for
some models; at that time the platform had not run on any NVIDIA card. For
Qwen2.5-0.5B the record "4-bit, 2048 tokens, batch 2 -> 2600 MB" pulled down the
estimate for the same setting; that setting does not fit an 8 GB card at full
length (measured). Measurements that come from runs (`run_id`) must be kept.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from .conftest import requires_docker

BACKEND = Path(__file__).resolve().parents[1]
REVISION = "0029_catalog_seed_measurements"

FICTIONAL = {"quantization": "4bit-nf4", "seq": 2048, "batch": 2, "peak_mb": 2600}
FROM_A_RUN = {
    "quantization": "4bit-nf4",
    "seq": 1024,
    "batch": 1,
    "peak_mb": 2311,
    "run_id": "f1b0fb4f-c99d-424f-8934-dc8083df4811",
    "backend": "hf",
    "device": "cuda",
}
# Same values but from a run: the run measurement is not deleted.
SAME_VALUES_FROM_A_RUN = {**FICTIONAL, "run_id": "13a1c0de-0000-4000-8000-000000000000"}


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
    assert len(script.get_heads()) == 1, "more than one head: the chain is broken"
    assert REVISION in {revision.revision for revision in script.walk_revisions()}


def test_only_unmeasured_seed_entries_are_recognised() -> None:
    module = _migration()
    assert module._is_seeded("qwen2.5-0.5b-instruct", FICTIONAL)
    assert not module._is_seeded("qwen2.5-0.5b-instruct", SAME_VALUES_FROM_A_RUN)
    assert not module._is_seeded("qwen2.5-0.5b-instruct", FROM_A_RUN)
    assert not module._is_seeded("vit-base-patch16-224", FICTIONAL)


def test_the_catalog_no_longer_seeds_measurements() -> None:
    from app.seed.models_catalog import CATALOG

    for entry in CATALOG:
        assert not (entry.get("vram_profile_json") or {}).get("measured_peaks"), entry["key"]


async def _run_upgrade() -> None:
    from alembic.migration import MigrationContext
    from alembic.operations import Operations
    from app.db.session import get_engine

    module = _migration()

    def apply(sync_connection: Any) -> None:
        context = MigrationContext.configure(sync_connection)
        with Operations.context(context):
            module.upgrade()

    async with get_engine().connect() as connection:
        await connection.run_sync(apply)
        await connection.commit()


@pytest.mark.integration
@requires_docker
async def test_upgrade_removes_the_fictional_entry_and_keeps_run_measurements(
    seeded: object,
) -> None:
    from app.db.session import session_scope
    from app.models.model import BaseModelCatalog
    from sqlalchemy import select

    async with session_scope() as session:
        row = (
            await session.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.key == "qwen2.5-0.5b-instruct")
            )
        ).scalar_one()
        row.vram_profile_json = {
            **(row.vram_profile_json or {}),
            "measured_peaks": [FICTIONAL, FROM_A_RUN, SAME_VALUES_FROM_A_RUN],
        }

    await _run_upgrade()

    async with session_scope() as session:
        row = (
            await session.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.key == "qwen2.5-0.5b-instruct")
            )
        ).scalar_one()
        assert row.vram_profile_json["measured_peaks"] == [FROM_A_RUN, SAME_VALUES_FROM_A_RUN]
