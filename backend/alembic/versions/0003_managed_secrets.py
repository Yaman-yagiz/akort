"""encrypted storage of secrets entered in the UI

Until now the `secret_references` table only held "this secret is in that env
variable". Encrypted value fields are added so that the Hugging Face token can
be entered in the UI and stored without being embedded in the repository or
the `.env` file.

No plain text is stored: `ciphertext` is Fernet output (see app/core/crypto.py).

Reversible: column additions only.

Revision ID: 0003_secrets
Revises: 0002_hardware
Create Date: 2026-09-19 04:30:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_secrets"
down_revision: str | None = "0002_hardware"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("secret_references", sa.Column("ciphertext", sa.LargeBinary(), nullable=True))
    op.add_column("secret_references", sa.Column("hint", sa.String(length=64), nullable=True))
    op.add_column(
        "secret_references", sa.Column("rotated_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.add_column(
        "secret_references", sa.Column("rotated_by_id", sa.Uuid(as_uuid=True), nullable=True)
    )
    op.create_foreign_key(
        "fk_secret_references_rotated_by_id_users",
        "secret_references",
        "users",
        ["rotated_by_id"],
        ["id"],
        ondelete="SET NULL",
    )


def downgrade() -> None:
    op.drop_constraint(
        "fk_secret_references_rotated_by_id_users", "secret_references", type_="foreignkey"
    )
    op.drop_column("secret_references", "rotated_by_id")
    op.drop_column("secret_references", "rotated_at")
    op.drop_column("secret_references", "hint")
    op.drop_column("secret_references", "ciphertext")
