"""Degerlendirme kosusu iptali: iptal isteginin zamani.

Kuyruktaki kosu istek aninda `cancelled` olur; calisan kosuda yurutucu bu
alani izler, konteyneri durdurur ve kosuyu `cancelled` kapatir. Durum
sutunu serbest metindir (kisit yok); yeni deger icin sema degismez.

Revision ID: 0032_evaluation_cancel
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0032_evaluation_cancel"
down_revision: str | None = "0031_run_peak_host_ram"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "evaluation_runs",
        sa.Column("cancel_requested_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("evaluation_runs", "cancel_requested_at")
