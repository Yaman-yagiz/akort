"""which search strategy the evaluation was run with

Retrieval relied only on semantic search. Keyword and hybrid options were
added; if the strategy a measurement used is not recorded, two
evaluations CANNOT BE COMPARED - it is unknown whether the difference comes
from the model or from the strategy.

Existing records were produced with semantic search; they are marked `vector`.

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
