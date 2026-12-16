"""Kosunun host RAM tepesi: is konteynerinin cgroup anon + shmem bellegi.

Unsloth checkpointing'i katman sinirlarini host RAM'e tasir; uzun baglamda
sinir GPU degil host RAM'dir. Olculen tepe VRAM gibi taban model profiline
yazilir ve host RAM tahminini kalibre eder. Bos (None) = olculmedi.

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
