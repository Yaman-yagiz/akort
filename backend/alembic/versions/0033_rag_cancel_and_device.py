"""RAG indeksleme ve degerlendirmesi: iptal istegi ve calistigi cihaz.

`cancel_requested_at`: kuyruktaki kayit istek aninda `cancelled` olur;
calisan kayitta yurutucu bu alani izler, konteyneri durdurur ve kaydi
`cancelled` kapatir. Eskiden RAG isinin iptal yolu yoktu: bge-reranker-v2-m3
ile 19.470 cifti CPU'da yeniden siralamak 6 saati asti ve is ancak sure
sinirinda durdu (2026-10-09).

`device`: gomme/yeniden siralama konteynerinin GERCEKTEN kullandigi cihaz
(`cuda` / `cpu`; konteyner bildirir). Bos: bu surumden onceki kayit.

Durum sutunlari serbest metindir (kisit yok); yeni deger icin sema degismez.

Revision ID: 0033_rag_cancel_and_device
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0033_rag_cancel_and_device"
down_revision: str | None = "0032_evaluation_cancel"
branch_labels = None
depends_on = None

TABLES = ("rag_indexes", "rag_evaluations")


def upgrade() -> None:
    for table in TABLES:
        op.add_column(
            table, sa.Column("cancel_requested_at", sa.DateTime(timezone=True), nullable=True)
        )
        op.add_column(table, sa.Column("device", sa.String(length=8), nullable=True))


def downgrade() -> None:
    for table in TABLES:
        op.drop_column(table, "device")
        op.drop_column(table, "cancel_requested_at")
