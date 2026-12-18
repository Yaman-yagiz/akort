"""Datasheet and model declarations.

- `datasets.datasheet_json`: the DECLARED half of the dataset (purpose,
  origin, consent, personal data, known gaps). The measured half
  comes from the version statistics.
- `model_versions.declarations_json`: intended use and the acceptable
  use policy. Annex XI 1(a)/1(b) requires these;
  they cannot be measured, they are declared.

Revision ID: 0015_datasheet_declarations
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0015_datasheet_declarations"
down_revision: str | None = "0014_labeling_guideline"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for table, column in (("datasets", "datasheet_json"), ("model_versions", "declarations_json")):
        op.add_column(
            table,
            sa.Column(column, sa.JSON(), nullable=False, server_default=sa.text("'{}'")),
        )
        op.alter_column(table, column, server_default=None)


def downgrade() -> None:
    op.drop_column("model_versions", "declarations_json")
    op.drop_column("datasets", "datasheet_json")
