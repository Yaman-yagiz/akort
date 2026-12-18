"""full-text (keyword) index for retrieval

Retrieval only looked at semantic similarity. That fails on queries where the
word ITSELF matters: a product code, an error number, a proper
name. The embedding model often does not find the difference between "XK-4471"
and "XK-4472" meaningful.

The `simple` configuration was chosen on purpose: NO stemming and no stopwords.
That is exactly what code and number matching needs; it is language independent
and gives no surprises on mixed-language corpora (Turkish + English). The
semantic side is already covered by vector search.

Revision ID: 0008_rag_keyword
Revises: 0007_verified_gpu
Create Date: 2026-09-20 02:10:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0008_rag_keyword"
down_revision: str | None = "0007_verified_gpu"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        "CREATE INDEX ix_rag_chunks_text_search ON rag_chunks "
        "USING gin (to_tsvector('simple', text))"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_rag_chunks_text_search")
