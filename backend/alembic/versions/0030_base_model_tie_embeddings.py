"""Taban modelde `tie_word_embeddings`: gomme ile cikis katmani paylasiliyor mu.

Unsloth'un bellek tahmini icin gerekli. Buyuk sozluklu modelde ayri cikis
matrisi 1 GB'i asar (Qwen3-8B: gomme ve cikis ayri, her biri ~1,2 GB);
paylasiliyor varsayilirsa tahmin karta sigmayan modeli kabul eder. Bos (None)
= bilinmiyor; tohum katalog ve Hugging Face ice aktarmasi doldurur.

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
