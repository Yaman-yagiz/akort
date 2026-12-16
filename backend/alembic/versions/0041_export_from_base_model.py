"""An export can start from a catalog base model, without training.

Until now every export came from a trained model version. Quantizing an open model
as-is (for example a GGUF series with an importance matrix) needs the base model as
the source:

- `export_jobs.model_version_id` becomes nullable and `base_model_id` is added
  (ON DELETE RESTRICT: a catalog entry used by an export is deactivated, not deleted);
- a check constraint keeps exactly one of the two sources;
- `quality_json` holds the GGUF quality measurement (KLD, perplexity, top-token
  agreement against the BF16 reference) shown next to the files.

Existing rows all have a model version, so the constraint holds for them.

Revision ID: 0041_export_from_base_model
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0041_export_from_base_model"
down_revision: str | None = "0040_akort_image_names"
branch_labels = None
depends_on = None

JSON = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    op.alter_column("export_jobs", "model_version_id", existing_type=sa.Uuid(), nullable=True)
    op.add_column("export_jobs", sa.Column("base_model_id", sa.Uuid(), nullable=True))
    op.create_foreign_key(
        op.f("fk_export_jobs_base_model_id_base_models"),
        "export_jobs",
        "base_models",
        ["base_model_id"],
        ["id"],
        ondelete="RESTRICT",
    )
    op.create_index(op.f("ix_export_jobs_base_model_id"), "export_jobs", ["base_model_id"])
    op.add_column(
        "export_jobs",
        sa.Column("quality_json", JSON, nullable=False, server_default=sa.text("'{}'")),
    )
    op.create_check_constraint(
        op.f("ck_export_jobs_one_source"),
        "export_jobs",
        "(model_version_id IS NULL) <> (base_model_id IS NULL)",
    )


def downgrade() -> None:
    # Base-model exports have no model version; they cannot survive the old schema.
    op.execute("DELETE FROM export_jobs WHERE model_version_id IS NULL")
    op.drop_constraint(op.f("ck_export_jobs_one_source"), "export_jobs", type_="check")
    op.drop_column("export_jobs", "quality_json")
    op.drop_index(op.f("ix_export_jobs_base_model_id"), table_name="export_jobs")
    op.drop_constraint(
        op.f("fk_export_jobs_base_model_id_base_models"), "export_jobs", type_="foreignkey"
    )
    op.drop_column("export_jobs", "base_model_id")
    op.alter_column("export_jobs", "model_version_id", existing_type=sa.Uuid(), nullable=False)
