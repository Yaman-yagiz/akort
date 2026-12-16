"""Kosunun tepe bellegi NASIL olculdu.

`peak_vram_mb` uc farkli olcumden gelebiliyordu ve arayuz hepsine "Tepe VRAM"
diyordu: tek yuvada cihaz kullanimindaki artis (NVML; birlesik bellekte sistem
belleginin artisi), cok yuvada egitim surecinin kendi bildirimi (torch ayiricisi
+ RSS) ve Mac'te surec agacinin RSS'i. Olcum yontemi artik kosuya yazilir; rapor
ve arayuz sayinin neyi olctugunu buradan soyler.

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
