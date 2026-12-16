"""Metin indekslerinin butunlugu ve proje basina tek gold set.

Olay (canli veritabani, 2026-10-01): terfi kapisi 500 dondu
(`registry.gold_suite` -> MultipleResultsFound). Demo projesinde ayni adla iki
gold set ve ayni adla ucer veri seti vardi; `(project_id, name)` tekil kisiti
bunlari engellememisti.

Neden: veritabani Alpine (musl) Postgres imajiyla olusturuldu; imaj sonra
`pgvector/pgvector:pg16` (Debian, glibc) oldu ve ayni veri dizini kullanildi
(ADR-0012). musl ile glibc metni farkli siralar. Eski siraya gore kurulmus
btree indeksi yeni sirayla tutarsiz kalir: indeks taramasi var olan satiri
bulamaz (olculdu: ayni sorgu indeksle 1, tam taramayla 2 satir), tekil kisit
kopyayi kacirir. Demo seed'inin "var mi?" sorgusu bu yuzden bos dondu ve
kopya ekledi.

Veritabaninin collation surumu kayitsizsa (musl surum bildirmez) ya da
calisan surumden farkliysa:

1. Tekil metin anahtarlarindaki kopyalar giderilir. En eski kayit adini
   korur; digerleri " (yinelenen N)" ekiyle yeniden adlandirilir. HICBIR
   satir silinmez. Ad sutunu olmayan bir anahtarda (e-posta, anahtar, slug)
   kopya varsa migration durur ve tabloyu soyler: orada karar elle verilir.
2. Collation'li sutun iceren her indeks yeniden kurulur.
3. Kayitli surum calisan surumden farkliysa guncellenir (`REFRESH COLLATION
   VERSION`). Kayitsiz (musl) surum Postgres'te sonradan kaydedilemez; orada
   yalnizca yeniden indeksleme yapilir.

Her kurulumda: proje basina en fazla bir gold set, kismi tekil indeksle
(kural eskiden yalnizca kodda korunuyordu). Fazla gold setlerin EN ESKISI
gold kalir (terfi kapisinin bugune dek kullandigi referans).

Revision ID: 0025_index_integrity
"""

from __future__ import annotations

from typing import Any

import sqlalchemy as sa
from alembic import op

revision: str = "0025_index_integrity"
down_revision: str | None = "0024_inference_sessions"
branch_labels = None
depends_on = None

GOLD_INDEX = "uq_evaluation_suites_one_gold"
SUFFIX = " (yinelenen {n})"

# Tekil anahtari bir "ad" sutunu tasiyan tablolar: kopya yeniden adlandirilir.
RENAMABLE: dict[str, str] = {
    "datasets": "name",
    "evaluation_suites": "name",
    "fine_tuned_models": "name",
    "rag_corpora": "name",
    "rag_query_sets": "name",
    "rag_indexes": "label",
    "saved_views": "name",
}

UNIQUE_TEXT_KEYS = sa.text(
    """
    SELECT t.relname AS table_name,
           array_agg(a.attname::text ORDER BY k.ord) AS columns
    FROM pg_index i
    JOIN pg_class t ON t.oid = i.indrelid
    JOIN pg_namespace n ON n.oid = t.relnamespace
    CROSS JOIN LATERAL unnest(i.indkey) WITH ORDINALITY AS k(attnum, ord)
    JOIN pg_attribute a ON a.attrelid = t.oid AND a.attnum = k.attnum
    WHERE n.nspname = current_schema()
      AND i.indisunique AND NOT i.indisprimary AND i.indpred IS NULL
    GROUP BY i.indexrelid, t.relname
    HAVING bool_or(a.attcollation <> 0)
    """
)

COLLATED_INDEXES = sa.text(
    """
    SELECT quote_ident(n.nspname) || '.' || quote_ident(c.relname)
    FROM pg_index i
    JOIN pg_class c ON c.oid = i.indexrelid
    JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE n.nspname = current_schema()
      AND EXISTS (SELECT 1 FROM unnest(i.indcollation) AS coll WHERE coll <> 0)
    ORDER BY 1
    """
)


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def collation_outdated(bind: Any) -> bool:
    """Collation surumu kayitsiz ya da calisan surumden farkli mi."""
    return bool(
        bind.execute(
            sa.text(
                "SELECT datcollversion IS DISTINCT FROM pg_database_collation_actual_version(oid) "
                "FROM pg_database WHERE datname = current_database()"
            )
        ).scalar()
    )


def _without_index_scans(bind: Any) -> None:
    # Kopyalar indeksten okunamaz (indeks tutarsiz): tam tarama zorlanir.
    for setting in ("enable_indexscan", "enable_indexonlyscan", "enable_bitmapscan"):
        bind.execute(sa.text(f"SET LOCAL {setting} = off"))


def unique_text_keys(bind: Any) -> list[tuple[str, list[str]]]:
    """Collation'li sutun iceren tekil anahtarlar: (tablo, sutunlar)."""
    return [(str(t), list(c)) for t, c in bind.execute(UNIQUE_TEXT_KEYS).all()]


def dedupe_text_keys(
    bind: Any, keys: list[tuple[str, list[str]]] | None = None
) -> dict[str, int]:
    """Tekil metin anahtarlarindaki kopyalari ayirir; tablo -> yeniden adlandirilan."""
    _without_index_scans(bind)
    renamed: dict[str, int] = {}
    for table, columns in keys if keys is not None else unique_text_keys(bind):
        keys = ", ".join(_quote(column) for column in columns)
        groups = bind.execute(
            sa.text(f"SELECT count(*) FROM (SELECT 1 FROM {_quote(table)} "  # noqa: S608
                    f"GROUP BY {keys} HAVING count(*) > 1) AS d")
        ).scalar()
        if not groups:
            continue
        column = RENAMABLE.get(table)
        if column is None or column not in columns:
            raise RuntimeError(
                f"{table}({', '.join(columns)}) anahtarinda {groups} kopya grup var ve "
                "otomatik ayrilamaz. Indeksler bozuk (collation degisimi); kopyalari "
                "elle giderip migration'i yeniden calistirin."
            )
        limit = bind.execute(
            sa.text(
                "SELECT character_maximum_length FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND table_name = :t AND column_name = :c"
            ),
            {"t": table, "c": column},
        ).scalar()
        keep = f"left(t.{_quote(column)}, {int(limit) - 24})" if limit else f"t.{_quote(column)}"
        result = bind.execute(
            sa.text(
                f"""
                WITH ranked AS (
                    SELECT id, row_number() OVER (
                        PARTITION BY {keys} ORDER BY created_at, id
                    ) AS n
                    FROM {_quote(table)}
                )
                UPDATE {_quote(table)} AS t
                SET {_quote(column)} = {keep} || ' (yinelenen ' || r.n || ')'
                FROM ranked AS r
                WHERE r.id = t.id AND r.n > 1
                """  # noqa: S608
            )
        )
        renamed[table] = int(result.rowcount or 0)
    for setting in ("enable_indexscan", "enable_indexonlyscan", "enable_bitmapscan"):
        bind.execute(sa.text(f"SET LOCAL {setting} = on"))
    return renamed


def reindex_collated(bind: Any) -> int:
    indexes = [row[0] for row in bind.execute(COLLATED_INDEXES).all()]
    for index in indexes:
        bind.execute(sa.text(f"REINDEX INDEX {index}"))
    return len(indexes)


def refresh_collation_version(bind: Any) -> None:
    """Kayitli surum calisan surumden farkliysa gunceller.

    Kayitsiz (NULL) surum Postgres'te sonradan kaydedilemez ("invalid collation
    version change"): musl surum bildirmez. O durumda yalnizca yeniden indeksleme
    yapilir; sahibi olmayan kullanici da atlar.
    """
    bind.execute(
        sa.text(
            """
            DO $$
            BEGIN
                IF (SELECT datcollversion FROM pg_database
                    WHERE datname = current_database()) IS NOT NULL THEN
                    EXECUTE format(
                        'ALTER DATABASE %I REFRESH COLLATION VERSION', current_database()
                    );
                END IF;
            EXCEPTION WHEN insufficient_privilege THEN
                RAISE NOTICE 'collation surumu kaydedilemedi: veritabani sahibi degil';
            END
            $$;
            """
        )
    )


def ensure_single_gold(bind: Any) -> int:
    """Projede birden fazla gold set varsa en eskisi kalir; donen: kaldirilan."""
    result = bind.execute(
        sa.text(
            """
            UPDATE evaluation_suites AS s SET is_gold = false
            WHERE s.is_gold AND EXISTS (
                SELECT 1 FROM evaluation_suites AS o
                WHERE o.project_id = s.project_id AND o.is_gold
                  AND (o.created_at, o.id) < (s.created_at, s.id)
            )
            """
        )
    )
    return int(result.rowcount or 0)


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql" and collation_outdated(bind):
        dedupe_text_keys(bind)
        reindex_collated(bind)
        refresh_collation_version(bind)
    ensure_single_gold(bind)
    op.create_index(
        GOLD_INDEX,
        "evaluation_suites",
        ["project_id"],
        unique=True,
        postgresql_where=sa.text("is_gold"),
    )


def downgrade() -> None:
    # Yeniden adlandirma ve yeniden indeksleme geri alinmaz (veri dogrulugu).
    op.drop_index(GOLD_INDEX, table_name="evaluation_suites")
