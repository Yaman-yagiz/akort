"""Run: the moment post-processing finished (`training_runs.post_processed_at`).

AFTER the verdict (completed/failed/cancelled) is written, the repro bundle,
retention, VRAM profile, model version, log archive and MLflow close-out run as
separate steps. The client had no field to know when these were done: the run
page asked for the model version once at the moment of the verdict and, if the
version did not exist yet, showed "no version" until the page was reloaded
(live, Arch 2026-10-25).

For existing finished runs post-processing finished long ago: the field is filled
with the job's end time (or now if there is none), so the UI does not wait on old runs.

Revision ID: 0039_run_post_processed_at
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0039_run_post_processed_at"
down_revision: str | None = "0038_local_models"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "training_runs",
        sa.Column("post_processed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.execute(
        """
        UPDATE training_runs AS r
        SET post_processed_at = COALESCE(j.finished_at, now())
        FROM training_jobs AS j
        WHERE r.job_id = j.id
          AND j.status IN ('completed', 'failed', 'cancelled', 'orphaned')
        """
    )


def downgrade() -> None:
    op.drop_column("training_runs", "post_processed_at")
