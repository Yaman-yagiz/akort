"""The run's host RAM peak: the job container's cgroup anon + shmem memory.

Unsloth checkpointing moves layer boundaries to host RAM; with a long context
the limit is host RAM, not the GPU. The measured peak is written to the base
model profile like VRAM and calibrates the host RAM estimate. Empty (None) = not measured.

Revision ID: 0031_run_peak_host_ram
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0031_run_peak_host_ram"
down_revision: str | None = "0030_base_model_tie_embeddings"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("training_runs", sa.Column("peak_host_ram_mb", sa.Integer(), nullable=True))


def downgrade() -> None:
    op.drop_column("training_runs", "peak_host_ram_mb")
