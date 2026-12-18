"""Integrity of text indexes and a single gold set per project.

Incident (live database, 2026-10-01): the promotion gate returned 500
(`registry.gold_suite` -> MultipleResultsFound). The demo project had two gold
sets with the same name and three datasets each with the same name; the
`(project_id, name)` unique constraint had not prevented them.

Cause: the database was created with the Alpine (musl) Postgres image; the image
later became `pgvector/pgvector:pg16` (Debian, glibc) and the same data directory
was used (ADR-0012). musl and glibc sort text differently. A btree index built
in the old order is inconsistent with the new order: an index scan cannot find
an existing row (measured: the same query returns 1 row with the index, 2 with a
full scan), and the unique constraint misses the duplicate. That is why the demo
seed's "does it exist?" query came back empty and added a duplicate.

If the database's collation version is not recorded (musl reports no version)
or differs from the running version:

1. Duplicates in unique text keys are resolved. The oldest record keeps its
   name; the others are renamed with the suffix " (yinelenen N)". NO
   row is deleted. If a key without a name column (email, key, slug) has a
   duplicate, the migration stops and names the table: the decision there is
   made by hand.
2. Every index that contains a column with a collation is rebuilt.
3. If the recorded version differs from the running version it is updated
   (`REFRESH COLLATION VERSION`). An unrecorded (musl) version cannot be
   recorded later in Postgres; there only reindexing is done.

On every install: at most one gold set per project, enforced by a partial unique
index (the rule used to be enforced only in code). The OLDEST of the extra gold
sets stays gold (the reference the promotion gate has used so far).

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

# Tables whose unique key has a "name" column: the duplicate is renamed.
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
    """Whether the collation version is unrecorded or differs from the running version."""
    return bool(
        bind.execute(
            sa.text(
                "SELECT datcollversion IS DISTINCT FROM pg_database_collation_actual_version(oid) "
                "FROM pg_database WHERE datname = current_database()"
            )
        ).scalar()
    )


def _without_index_scans(bind: Any) -> None:
    # Duplicates cannot be read from the index (the index is inconsistent): force a full scan.
    for setting in ("enable_indexscan", "enable_indexonlyscan", "enable_bitmapscan"):
        bind.execute(sa.text(f"SET LOCAL {setting} = off"))


def unique_text_keys(bind: Any) -> list[tuple[str, list[str]]]:
    """Unique keys that contain a column with a collation: (table, columns)."""
    return [(str(t), list(c)) for t, c in bind.execute(UNIQUE_TEXT_KEYS).all()]


def dedupe_text_keys(
    bind: Any, keys: list[tuple[str, list[str]]] | None = None
) -> dict[str, int]:
    """Separate duplicates in unique text keys; table -> number renamed."""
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
    """Update the recorded version if it differs from the running version.

    An unrecorded (NULL) version cannot be recorded later in Postgres ("invalid
    collation version change"): musl reports no version. In that case only
    reindexing is done; a user who is not the owner skips it as well.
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
    """If a project has more than one gold set the oldest stays; returns: number removed."""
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
    # Renaming and reindexing are not undone (data correctness).
    op.drop_index(GOLD_INDEX, table_name="evaluation_suites")
