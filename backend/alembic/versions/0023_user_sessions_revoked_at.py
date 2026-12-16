"""Kullanicinin oturumlarini toplu sonlandirma damgasi.

Parola degisince yalnizca yenileme belirtecleri iptal ediliyordu; oncesinde
verilmis erisim belirtecleri (30 dk) gecerli kaliyordu ve parola degisikligi
eski oturumlari hic kapatmiyordu. `sessions_revoked_at`'ten ONCE verilmis
erisim belirteci reddedilir (`api/deps.get_current_user`).

Revision ID: 0023_user_sessions_revoked_at
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0023_user_sessions_revoked_at"
down_revision: str | None = "0022_dataset_modality"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column("sessions_revoked_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("users", "sessions_revoked_at")
