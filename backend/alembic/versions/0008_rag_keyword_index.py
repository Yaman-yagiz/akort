"""retrieval icin tam metin (anahtar kelime) indeksi

Retrieval yalnizca anlamsal benzerlige bakiyordu. Bu, kelimenin KENDISININ
onemli oldugu sorgularda basarisiz olur: urun kodu, hata numarasi, ozel
isim. Gomme modeli "XK-4471" ile "XK-4472" arasindaki farki cogu zaman
anlamli bulmaz.

`simple` konfigurasyonu bilincli secildi: stemming ve stopword YOK. Kod ve
numara eslemesinde istenen tam da budur; dil bagimsizdir ve karisik dilli
korpuslarda (Turkce + Ingilizce) surpriz uretmez. Anlamsal taraf zaten
vektor aramasiyla karsilaniyor.

Revision ID: 0008_rag_keyword
Revises: 0007_verified_gpu
Create Date: 2026-09-20 02:10:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0008_rag_keyword"
down_revision: str | None = "0007_verified_gpu"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        "CREATE INDEX ix_rag_chunks_text_search ON rag_chunks "
        "USING gin (to_tsvector('simple', text))"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_rag_chunks_text_search")
