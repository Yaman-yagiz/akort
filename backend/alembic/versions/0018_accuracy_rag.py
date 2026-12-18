"""RAG measurement accuracy: Turkish letter folding, folded full-text index, embedding info

Two changes:

1. `rag_search_fold(text)`: an IMMUTABLE SQL function that folds Turkish letters
   to ASCII base letters: upper/lower case, dotted/dotless I -> i;
   soft g -> g; cedilla/umlaut u, s, o, c -> u, s, o, c; circumflex
   a, i, u -> a, i, u. `translate()` runs BEFORE `lower()`, so the
   result does not depend on the database's ctype setting. The previous index
   was `to_tsvector('simple', text)`, and with the `en_US` ctype a capital
   dotless I at the start of a sentence turned into a dotted i, while a lowercase
   dotless i stayed as it was: a query for "isigin" (spelled with dotless i),
   which occurs verbatim in the text, did not match (BUG-rag-5). The full-text
   index is rebuilt under the same name on the folded expression. The mirror on
   the Python side is `app.services.rag.search_fold` (a test keeps them equal).

2. `rag_indexes.embedding_info` (JSONB): HOW the vectors were produced -
   the prefix policy applied (e5 "passage: "/"query: ", BUG-rag-7) and the
   number of chunks CUT because they exceeded the model's maximum sequence
   length. Without this information a later reader cannot interpret an index's numbers.

Reversible: the column and the new index are dropped, the old index is rebuilt
exactly as it was, the function is deleted.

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

# Source -> target letters (exactly the same length). Python mirror:
# `app.services.rag._SEARCH_FOLD_SOURCE/_TARGET`. U+0307 (combining dot
# above; a dotted I written in NFD = "I" + U+0307) has no counterpart in the target,
# so `translate()` DELETES it.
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
