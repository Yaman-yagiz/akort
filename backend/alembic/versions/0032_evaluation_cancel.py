"""Evaluation run cancellation: the time of the cancel request.

A queued run becomes `cancelled` at the moment of the request; for a running run
the executor watches this field, stops the container and closes the run as
`cancelled`. The status column is free text (no constraint); the new value needs
no schema change.

Revision ID: 0032_evaluation_cancel
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0032_evaluation_cancel"
down_revision: str | None = "0031_run_peak_host_ram"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "evaluation_runs",
        sa.Column("cancel_requested_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("evaluation_runs", "cancel_requested_at")
