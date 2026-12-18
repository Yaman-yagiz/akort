"""`tie_word_embeddings` on the base model: whether the embedding and output layers are shared.

Needed for Unsloth's memory estimate. In a model with a large vocabulary a separate
output matrix exceeds 1 GB (Qwen3-8B: embedding and output are separate, ~1.2 GB
each); if it is assumed to be shared, the estimate accepts a model that does not fit
on the card. Empty (None) = unknown; the seed catalog and the Hugging Face import fill it.

Revision ID: 0030_base_model_tie_embeddings
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0030_base_model_tie_embeddings"
down_revision: str | None = "0029_catalog_seed_measurements"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("base_models", sa.Column("tie_word_embeddings", sa.Boolean(), nullable=True))


def downgrade() -> None:
    op.drop_column("base_models", "tie_word_embeddings")
