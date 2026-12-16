"""parcalara ust baglam eklenmesi

Bir parca tek basina alindiginda hangi belgeden geldigi kaybolur:
"Azaltma: Etkilenen modulu devre disi birakin" satiri HANGI zafiyetten
soz ettigini soylemez. Olculdu: guvenlik korpusunda parcalarin %51'i
baslik kimligini kaybediyordu.

Iki kaynak, ikisi de istege bagli:
  - `context_fields`: satirdaki acik alanlar (title, section, source...)
  - `context_from_heading`: belgenin ilk satiri. Cogu veri setinde ayri
    bir baslik alani YOKTUR; bu, ozel alan gerektirmeden her veri setinde
    calisan tek kaynaktir.

Mevcut korpuslar degismez: ikisi de kapali baslar.

Revision ID: 0010_chunk_context
Revises: 0009_retrieval_mode
Create Date: 2026-09-20 03:10:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0010_chunk_context"
down_revision: str | None = "0009_retrieval_mode"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "rag_corpora",
        sa.Column(
            "context_fields",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default="[]",
        ),
    )
    op.add_column(
        "rag_corpora",
        sa.Column(
            "context_from_heading",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
    )
    # Parca metni artik baglam + govde olabilir; ikisi ayrica saklanir ki
    # arayuz neyin gommeye gittigini gosterebilsin.
    op.add_column("rag_chunks", sa.Column("context", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("rag_chunks", "context")
    op.drop_column("rag_corpora", "context_from_heading")
    op.drop_column("rag_corpora", "context_fields")
