"""Memory ledger: the memory reserved by GPU jobs that run at the same time.

The GPU worker had a single slot (`max_jobs=1`): training, evaluation, export and
session start went through the same slot one after another; no new session could
be opened while a training ran. With several slots, jobs request memory from this
ledger (services/admission): a job that fits the budget becomes `held` and starts,
one that does not stays `waiting` and the reason (required and free memory) shows
in `detail_json`.

Revision ID: 0034_memory_reservations
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0034_memory_reservations"
down_revision: str | None = "0033_rag_cancel_and_device"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "memory_reservations",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(length=24), nullable=False),
        sa.Column("ref_id", sa.Uuid(), nullable=False),
        sa.Column("label", sa.String(length=200), nullable=False, server_default=""),
        sa.Column("memory_mb", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="waiting"),
        sa.Column("priority", sa.Integer(), nullable=False, server_default="100"),
        sa.Column("requested_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("admitted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("released_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "detail_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default="{}",
        ),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_memory_reservations_status", "memory_reservations", ["status"])
    op.create_index("ix_memory_reservations_ref_id", "memory_reservations", ["ref_id"])


def downgrade() -> None:
    op.drop_index("ix_memory_reservations_ref_id", table_name="memory_reservations")
    op.drop_index("ix_memory_reservations_status", table_name="memory_reservations")
    op.drop_table("memory_reservations")
