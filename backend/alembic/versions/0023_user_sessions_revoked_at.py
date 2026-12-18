"""Timestamp for ending all of a user's sessions at once.

When the password changed, only the refresh tokens were revoked; access tokens
issued before that (30 min) stayed valid, and a password change never closed
the old sessions. An access token issued BEFORE `sessions_revoked_at` is
rejected (`api/deps.get_current_user`).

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
