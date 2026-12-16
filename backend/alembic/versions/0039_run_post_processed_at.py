"""Kosu: son-islemin bittigi an (`training_runs.post_processed_at`).

Hukum (completed/failed/cancelled) yazildiktan SONRA repro paketi, retention,
VRAM profili, model versiyonu, log arsivi ve MLflow kapanisi ayri adimlarda
kosar. Istemcinin bunlarin bittigini bilecegi bir alan yoktu: kosu sayfasi
model versiyonunu hukum aninda bir kez soruyor, versiyon henuz yoksa sayfa
yenilenene kadar "versiyon yok" gosteriyordu (canli, Arch 2026-10-25).

Var olan bitmis kosular icin son-islem coktan bitmistir: alan isin bitis
aniyla (yoksa simdi) doldurulur, arayuz eski kosularda beklemez.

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
