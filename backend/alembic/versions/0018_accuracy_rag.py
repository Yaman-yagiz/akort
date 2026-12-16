"""RAG olcum dogrulugu: Turkce harf katlama, katlanmis tam metin indeksi, gomme bilgisi

Iki degisiklik:

1. `rag_search_fold(text)`: Turkce harfleri ASCII taban harflere katlayan
   IMMUTABLE bir SQL fonksiyonu: buyuk/kucuk, noktali/noktasiz I -> i;
   yumusak g -> g; cengelli/noktali u, s, o, c -> u, s, o, c; sapkali
   a, i, u -> a, i, u. `translate()` `lower()`'dan ONCE calisir; boylece
   sonuc veritabaninin ctype ayarina bagli degildir. Onceki indeks
   `to_tsvector('simple', text)` idi ve `en_US` ctype ile cumle basindaki
   buyuk noktasiz I noktali i'ye donuyor, noktasiz kucuk i oldugu gibi
   kaliyordu: metinde birebir gecen "isigin" (noktasiz yazimla) sorgusu
   eslesmiyordu (BUG-rag-5). Tam metin indeksi ayni adla, katlanmis ifade
   uzerinde yeniden kurulur. Python tarafindaki ayna
   `app.services.rag.search_fold` (esitlik testle korunur).

2. `rag_indexes.embedding_info` (JSONB): vektorlerin NASIL uretildigi -
   uygulanan onek politikasi (e5 "passage: "/"query: ", BUG-rag-7) ve
   modelin azami dizi uzunlugunu asip KESILEN parca sayisi. Bu bilgi
   olmadan sonraki okuyucu bir indeksin sayilarini yorumlayamaz.

Geri alinabilir: sutun ve yeni indeks dusurulur, eski indeks aynen
geri kurulur, fonksiyon silinir.

Revision ID: 0018_accuracy_rag
Revises: 0017_enterprise_layer
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0018_accuracy_rag"
down_revision: str | None = "0017_enterprise_layer"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Kaynak -> hedef harfler (birebir ayni uzunlukta). Python aynasi:
# `app.services.rag._SEARCH_FOLD_SOURCE/_TARGET`. U+0307 (birlesik ust
# nokta; NFD yazilmis noktali I = "I" + U+0307) hedefte karsiligi olmadigi icin
# `translate()` tarafindan SILINIR.
FOLD_SOURCE = (
    "I\u0130\u0131\u011e\u011f\u00dc\u00fc\u015e\u015f\u00d6\u00f6"
    "\u00c7\u00e7\u00c2\u00e2\u00ce\u00ee\u00db\u00fb"
)
FOLD_TARGET = "iiigguussooccaaiiuu"
COMBINING_DOT_ABOVE = "\u0307"


def upgrade() -> None:
    assert len(FOLD_SOURCE) == len(FOLD_TARGET)
    op.execute(
        sa.text(
            "CREATE OR REPLACE FUNCTION rag_search_fold(input text) RETURNS text "
            "LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE AS "
            f"$$ SELECT lower(translate($1, '{FOLD_SOURCE}{COMBINING_DOT_ABOVE}', "
            f"'{FOLD_TARGET}')) $$"
        )
    )
    op.execute("DROP INDEX IF EXISTS ix_rag_chunks_text_search")
    op.execute(
        "CREATE INDEX ix_rag_chunks_text_search ON rag_chunks "
        "USING gin (to_tsvector('simple'::regconfig, rag_search_fold(text)))"
    )

    op.add_column(
        "rag_indexes",
        sa.Column(
            "embedding_info",
            sa.JSON().with_variant(postgresql.JSONB(), "postgresql"),
            nullable=False,
            server_default="{}",
        ),
    )


def downgrade() -> None:
    op.drop_column("rag_indexes", "embedding_info")
    op.execute("DROP INDEX IF EXISTS ix_rag_chunks_text_search")
    op.execute(
        "CREATE INDEX ix_rag_chunks_text_search ON rag_chunks "
        "USING gin (to_tsvector('simple', text))"
    )
    op.execute("DROP FUNCTION IF EXISTS rag_search_fold(text)")
