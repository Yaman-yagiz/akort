"""Hyperparameter sweep: the sweep record and the link to its trials.

Section 18 left hyperparameter optimization out of scope; the user
explicitly reopened that decision. NO separate runner is
added: every trial is a normal training job and goes through the existing
preflight, queue and VRAM gates.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0011_hyperparameter_sweep"
down_revision: str | None = "0010_chunk_context"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "hyperparameter_sweeps",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("project_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("template_key", sa.String(length=80), nullable=False),
        sa.Column("dataset_version_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column("base_model_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column("strategy", sa.String(length=20), nullable=False, server_default="grid"),
        sa.Column("seed", sa.Integer(), nullable=False, server_default="42"),
        sa.Column(
            "search_space_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default="{}",
        ),
        sa.Column(
            "base_config_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default="{}",
        ),
        sa.Column("metric_key", sa.String(length=80), nullable=False, server_default="eval/loss"),
        sa.Column("requested_trials", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("queued_trials", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "rejected_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default="[]",
        ),
        sa.Column("status", sa.String(length=20), nullable=False, server_default="running"),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("created_by_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_hyperparameter_sweeps")),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["projects.id"],
            name=op.f("fk_hyperparameter_sweeps_project_id_projects"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["dataset_version_id"],
            ["dataset_versions.id"],
            name=op.f("fk_hyperparameter_sweeps_dataset_version_id_dataset_versions"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["base_model_id"],
            ["base_models.id"],
            name=op.f("fk_hyperparameter_sweeps_base_model_id_base_models"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["created_by_id"],
            ["users.id"],
            name=op.f("fk_hyperparameter_sweeps_created_by_id_users"),
            ondelete="SET NULL",
        ),
    )
    op.create_index(
        op.f("ix_hyperparameter_sweeps_project_id"),
        "hyperparameter_sweeps",
        ["project_id"],
    )
    # Trial = normal training job. It is linked to the sweep record; if the sweep
    # is deleted the jobs stay but the link is cut (a sweep groups, it does not own).
    op.add_column(
        "training_jobs", sa.Column("sweep_id", sa.Uuid(as_uuid=True), nullable=True)
    )
    op.create_foreign_key(
        op.f("fk_training_jobs_sweep_id_hyperparameter_sweeps"),
        "training_jobs",
        "hyperparameter_sweeps",
        ["sweep_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index(op.f("ix_training_jobs_sweep_id"), "training_jobs", ["sweep_id"])


def downgrade() -> None:
    op.drop_index(op.f("ix_training_jobs_sweep_id"), table_name="training_jobs")
    op.drop_constraint(
        op.f("fk_training_jobs_sweep_id_hyperparameter_sweeps"),
        "training_jobs",
        type_="foreignkey",
    )
    op.drop_column("training_jobs", "sweep_id")
    op.drop_index(
        op.f("ix_hyperparameter_sweeps_project_id"), table_name="hyperparameter_sweeps"
    )
    op.drop_table("hyperparameter_sweeps")
