"""adding parent context to chunks

When a chunk is taken on its own, the document it came from is lost:
the line "Azaltma: Etkilenen modulu devre disi birakin" does not say WHICH
vulnerability it is about. Measured: in the security corpus 51% of the chunks
lost the identity of their heading.

Two sources, both optional:
  - `context_fields`: explicit fields in the row (title, section, source...)
  - `context_from_heading`: the first line of the document. Most datasets have
    NO separate title field; this is the only source that works on every
    dataset without requiring a special field.

Existing corpora do not change: both start disabled.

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
    # Chunk text can now be context + body; both are also stored separately so
    # the UI can show what went into the embedding.
    op.add_column("rag_chunks", sa.Column("context", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("rag_chunks", "context")
    op.drop_column("rag_corpora", "context_from_heading")
    op.drop_column("rag_corpora", "context_fields")
