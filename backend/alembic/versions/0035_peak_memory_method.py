"""HOW the run's peak memory was measured.

`peak_vram_mb` could come from three different measurements and the UI called all
of them "Tepe VRAM": the rise in device usage with a single slot (NVML; on unified
memory the rise in system memory), the training process's own report with several
slots (torch allocator + RSS) and the RSS of the process tree on Mac. The
measurement method is now written to the run; the report and the UI say from
here what the number measures.

Revision ID: 0035_peak_memory_method
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0035_peak_memory_method"
down_revision: str | None = "0034_memory_reservations"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "training_runs", sa.Column("peak_vram_method", sa.String(length=24), nullable=True)
    )


def downgrade() -> None:
    op.drop_column("training_runs", "peak_vram_method")
