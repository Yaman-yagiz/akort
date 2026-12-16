"""Bellek defteri: ayni anda kosan GPU islerinin ayirdigi bellek.

GPU isci tek yuvaliydi (`max_jobs=1`): egitim, degerlendirme, disa aktarim ve
oturum baslatma ayni yuvadan sirayla geciyordu; bir egitim koserken yeni oturum
acilamiyordu. Birden fazla yuvada isler bellegi bu defterden ister
(services/admission): butceye sigan is `held` olur ve baslar, sigmayan `waiting`
kalir ve nedeni (gereken ve bos bellek) `detail_json`'da gorunur.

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
