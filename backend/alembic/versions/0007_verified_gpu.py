"""dogrulamanin HANGI GPU'da yapildigi

`is_verified_on_this_gpu` global bir bayrakti ve seed'den geliyordu.
Sonuc: Apple Silicon bir makinede arayuz 14 model icin "bu GPU'da
dogrulandi" diyordu - oysa o dogrulama RTX 4060 icin yazilmisti ve bu
makinede hicbir olcum yapilmamisti. Olculmemis bir guven satmak, Bolum
0.2'nin yasakladigi uydurma metrikle ayni sinifta.

Dogrulama artik bir GPU adina baglanir; "bu GPU" iddiasi yalnizca ad
eslestiginde kurulur.

Revision ID: 0007_verified_gpu
Revises: 0006_ds_source
Create Date: 2026-09-19 23:55:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007_verified_gpu"
down_revision: str | None = "0006_ds_source"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "base_models",
        sa.Column("verified_gpu_model", sa.String(length=120), nullable=True),
    )
    # Mevcut "dogrulanmis" kayitlar seed'den geliyordu ve hedef makine
    # RTX 4060'ti; iddia o donanima baglanir.
    op.execute(
        "UPDATE base_models SET verified_gpu_model = 'NVIDIA GeForce RTX 4060' "
        "WHERE is_verified_on_this_gpu IS TRUE"
    )


def downgrade() -> None:
    op.drop_column("base_models", "verified_gpu_model")
