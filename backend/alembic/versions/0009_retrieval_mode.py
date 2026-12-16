"""degerlendirmenin hangi arama stratejisiyle kosuldugu

Retrieval yalnizca anlamsal aramaya dayaniyordu. Anahtar kelime ve hibrit
secenekleri eklendi; hangi strateji ile olculdugu kaydedilmezse iki
degerlendirme KARSILASTIRILAMAZ - fark modelden mi stratejiden mi geldigi
bilinmez.

Mevcut kayitlar anlamsal arama ile uretildi; `vector` olarak isaretlenir.

Revision ID: 0009_retrieval_mode
Revises: 0008_rag_keyword
Create Date: 2026-09-20 02:25:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0009_retrieval_mode"
down_revision: str | None = "0008_rag_keyword"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "rag_evaluations",
        sa.Column(
            "retrieval_mode",
            sa.String(length=16),
            nullable=False,
            server_default="vector",
        ),
    )


def downgrade() -> None:
    op.drop_column("rag_evaluations", "retrieval_mode")
