"""Two-step verification (TOTP) and recovery codes.

The user row gets the encrypted TOTP secret, the secret during enrollment, the
last used step (against replay) and consecutive failure/lockout fields.
Recovery codes live in a separate table, stored only as their hashes.

MFA starts off for existing users; it is made mandatory with
`MFA_REQUIRED_ROLES`.

Revision ID: 0026_mfa
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0026_mfa"
down_revision: str | None = "0025_index_integrity"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("users", sa.Column("mfa_secret_enc", sa.LargeBinary(), nullable=True))
    op.add_column("users", sa.Column("mfa_enabled_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("users", sa.Column("mfa_pending_secret_enc", sa.LargeBinary(), nullable=True))
    op.add_column("users", sa.Column("mfa_pending_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("users", sa.Column("mfa_last_step", sa.BigInteger(), nullable=True))
    op.add_column(
        "users",
        sa.Column("mfa_failed_count", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column("users", sa.Column("mfa_locked_until", sa.DateTime(timezone=True), nullable=True))
    op.create_table(
        "mfa_recovery_codes",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "user_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("code_hash", sa.String(64), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index("ix_mfa_recovery_codes_user_id", "mfa_recovery_codes", ["user_id"])


def downgrade() -> None:
    op.drop_index("ix_mfa_recovery_codes_user_id", table_name="mfa_recovery_codes")
    op.drop_table("mfa_recovery_codes")
    for column in (
        "mfa_locked_until",
        "mfa_failed_count",
        "mfa_last_step",
        "mfa_pending_at",
        "mfa_pending_secret_enc",
        "mfa_enabled_at",
        "mfa_secret_enc",
    ):
        op.drop_column("users", column)
