"""0030: `tie_word_embeddings` column on the base model (Unsloth memory estimate)."""

from __future__ import annotations

from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory

BACKEND = Path(__file__).resolve().parents[1]
REVISION = "0030_base_model_tie_embeddings"


def _script() -> ScriptDirectory:
    config = Config(str(BACKEND / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND / "alembic"))
    return ScriptDirectory.from_config(config)


def test_revision_follows_the_catalog_seed_measurements() -> None:
    script = _script()
    assert len(script.get_heads()) == 1, "more than one head: the chain is broken"
    revision = script.get_revision(REVISION)
    assert revision is not None
    assert revision.down_revision == "0029_catalog_seed_measurements"


def test_the_column_matches_the_model() -> None:
    from app.models.model import BaseModelCatalog

    column = BaseModelCatalog.__table__.columns["tie_word_embeddings"]
    assert column.nullable
    source = (BACKEND / "alembic" / "versions" / f"{REVISION}.py").read_text(encoding="utf-8")
    assert '"tie_word_embeddings", sa.Boolean(), nullable=True' in source
