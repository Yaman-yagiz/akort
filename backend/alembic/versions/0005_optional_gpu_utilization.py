"""gpu_telemetry.utilization_percent nullable

Birlesik bellekli host'lar (Apple Silicon) GPU mesguliyet yuzdesini
ayricalik olmadan raporlamaz. Sutun NOT NULL DEFAULT 0 oldugu surece
olculemeyen her ornek "GPU %0" olarak kaydediliyor ve grafikte gercek
bir olcum gibi gorunuyordu; bu, Bolum 0.2'nin yasakladigi uydurma
metriktir. Olculemeyen deger artik bos kalir.

Geri alinirken bos degerler 0'a cevrilir (sutun yeniden NOT NULL olur);
bu kayipli bir donusumdur ama sema kisitini saglar.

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
