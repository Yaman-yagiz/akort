"""RAG indexing and evaluation: cancel request and the device it ran on.

`cancel_requested_at`: a queued record becomes `cancelled` at the moment of the
request; for a running record the executor watches this field, stops the
container and closes the record as `cancelled`. RAG jobs used to have no way to
be cancelled: reranking 19,470 pairs on the CPU with bge-reranker-v2-m3 took more
than 6 hours and the job only stopped at the time limit (2026-10-09).

`device`: the device the embedding/reranking container REALLY used
(`cuda` / `cpu`; reported by the container). Empty: a record from before this version.

The status columns are free text (no constraint); the new value needs no schema change.

Revision ID: 0033_rag_cancel_and_device
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0033_rag_cancel_and_device"
down_revision: str | None = "0032_evaluation_cancel"
branch_labels = None
depends_on = None

TABLES = ("rag_indexes", "rag_evaluations")


def upgrade() -> None:
    for table in TABLES:
        op.add_column(
            table, sa.Column("cancel_requested_at", sa.DateTime(timezone=True), nullable=True)
        )
        op.add_column(table, sa.Column("device", sa.String(length=8), nullable=True))


def downgrade() -> None:
    for table in TABLES:
        op.drop_column(table, "device")
        op.drop_column(table, "cancel_requested_at")
