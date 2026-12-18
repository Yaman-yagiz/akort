"""Labeling guideline, golden examples and the judge reference set.

Adds three things:

- `label_projects.guideline_md`: the guideline shown to the labeler.
  A guideline that is not written down is a different guideline in each
  labeler's head.
- `label_tasks.is_golden` + `expected_value_json`: tasks whose correct answer
  is known. They are mixed into the queue so they cannot be told apart.
- `label_projects.source_eval_run_id`: which evaluation the projects created
  for judge validity came from. Needed so Kappa can be computed on the SAME
  examples.

Revision ID: 0014_labeling_guideline
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0014_labeling_guideline"
down_revision: str | None = "0013_init_from_model_version"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("label_projects", sa.Column("guideline_md", sa.Text(), nullable=True))
    op.add_column(
        "label_projects",
        sa.Column("source_eval_run_id", sa.Uuid(as_uuid=True), nullable=True),
    )
    op.create_index(
        "ix_label_projects_source_eval_run_id",
        "label_projects",
        ["source_eval_run_id"],
    )
    op.create_foreign_key(
        "fk_label_projects_source_eval_run_id",
        "label_projects",
        "evaluation_runs",
        ["source_eval_run_id"],
        ["id"],
        ondelete="SET NULL",
    )

    # For existing rows the default is set on the server side; it is removed
    # afterwards so the application layer stays the single source of truth.
    op.add_column(
        "label_tasks",
        sa.Column("is_golden", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.alter_column("label_tasks", "is_golden", server_default=None)
    op.add_column(
        "label_tasks",
        sa.Column(
            "expected_value_json",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'{}'"),
        ),
    )
    op.alter_column("label_tasks", "expected_value_json", server_default=None)


def downgrade() -> None:
    op.drop_column("label_tasks", "expected_value_json")
    op.drop_column("label_tasks", "is_golden")
    op.drop_constraint("fk_label_projects_source_eval_run_id", "label_projects", type_="foreignkey")
    op.drop_index("ix_label_projects_source_eval_run_id", table_name="label_projects")
    op.drop_column("label_projects", "source_eval_run_id")
    op.drop_column("label_projects", "guideline_md")
