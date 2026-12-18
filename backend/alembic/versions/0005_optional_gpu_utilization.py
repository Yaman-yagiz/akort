"""gpu_telemetry.utilization_percent nullable

Hosts with unified memory (Apple Silicon) do not report the GPU busy
percentage without privileges. While the column was NOT NULL DEFAULT 0,
every sample that could not be measured was stored as "GPU 0%" and looked
like a real measurement in the chart; that is a made-up metric, which
Section 0.2 forbids. A value that cannot be measured now stays empty.

On downgrade, empty values become 0 (the column is NOT NULL again);
this is a lossy conversion but it satisfies the schema constraint.

Revision ID: 0005_gpu_util
Revises: 0004_rag
Create Date: 2026-09-19 19:20:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005_gpu_util"
down_revision: str | None = "0004_rag"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.alter_column(
        "gpu_telemetry",
        "utilization_percent",
        existing_type=sa.Float(),
        nullable=True,
        server_default=None,
    )


def downgrade() -> None:
    op.execute("UPDATE gpu_telemetry SET utilization_percent = 0 WHERE utilization_percent IS NULL")
    op.alter_column(
        "gpu_telemetry",
        "utilization_percent",
        existing_type=sa.Float(),
        nullable=False,
        server_default="0",
    )
