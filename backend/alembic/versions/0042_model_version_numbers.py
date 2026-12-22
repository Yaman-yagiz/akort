"""Model versions can be deleted; a deleted version's number is not reused.

Version numbers used to be "highest existing + 1". With version deletion that
would hand out "v2" again after v2 is deleted, while the audit log, model cards and
published repositories still name the old v2. `fine_tuned_models.last_version_no`
keeps the highest number ever given out; it starts at each model's current highest.

Revision ID: 0042_model_version_numbers
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0042_model_version_numbers"
down_revision: str | None = "0041_export_from_base_model"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "fine_tuned_models",
        sa.Column("last_version_no", sa.Integer(), nullable=False, server_default="0"),
    )
    op.execute(
        "UPDATE fine_tuned_models AS m SET last_version_no = COALESCE("
        "(SELECT max(v.version_no) FROM model_versions AS v"
        " WHERE v.fine_tuned_model_id = m.id), 0)"
    )


def downgrade() -> None:
    op.drop_column("fine_tuned_models", "last_version_no")
