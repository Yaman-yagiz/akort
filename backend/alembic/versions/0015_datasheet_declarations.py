"""Datasheet ve model beyanlari.

- `datasets.datasheet_json`: veri setinin BEYAN edilen yarisi (amac,
  koken, riza, kisisel veri, bilinen eksikler). Olculen yarisi
  versiyon istatistiklerinden gelir.
- `model_versions.declarations_json`: amaclanan kullanim ve kabul
  edilebilir kullanim politikasi. Ek XI 1(a)/1(b) bunlari ister;
  olculemezler, beyan edilirler.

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
