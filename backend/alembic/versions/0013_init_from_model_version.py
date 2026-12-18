"""Starting training from the weights of an earlier model version.

SFT -> DPO is the standard step of the LLM pipeline and the platform had both
templates, but they COULD NOT BE CHAINED: training could only start from a
base model in the catalog.

`resume_from_checkpoint_id` cannot and must not replace this:

  - resume: the SAME template; the training STATE, including the optimizer,
    scheduler and step counter, is restored and the run continues where it left off.
  - init-from: ONLY the weights are taken, the optimizer is built from
    scratch, the step counter starts at 0, the template MAY differ.

Keeping both in one field would mean training from scratch for a user who
thinks "I am resuming".
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0013_init_from_model_version"
down_revision: str | None = "0012_rag_container_log"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "training_jobs",
        sa.Column("init_from_model_version_id", sa.Uuid(as_uuid=True), nullable=True),
    )
    op.create_foreign_key(
        "fk_training_jobs_init_from_model_version_id_model_versions",
        "training_jobs",
        "model_versions",
        ["init_from_model_version_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index(
        "ix_training_jobs_init_from_model_version_id",
        "training_jobs",
        ["init_from_model_version_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_training_jobs_init_from_model_version_id", table_name="training_jobs")
    op.drop_constraint(
        "fk_training_jobs_init_from_model_version_id_model_versions",
        "training_jobs",
        type_="foreignkey",
    )
    op.drop_column("training_jobs", "init_from_model_version_id")
