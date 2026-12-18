"""RAG query set from a dataset's columns.

A query set needs the RELEVANT chunk numbers for each query. Preparing them by
hand is the most laborious step of RAG; yet many question-answer datasets also
carry the source text each question was generated from (law dataset: 13,954
questions, each linked to one of 240 law texts through a `context` column). This
module builds relevance from that column: the relevant chunks of a question are
the corpus chunks of its source text (document-level relevance).

Matching is by text: the corpus source row and the question's source column
must be IDENTICAL after whitespace normalization. The chunk -> row link is
`RagChunk.source_row`; row order must match the reader used when the corpus was
built. This assumption is verified on every build (is the chunk body inside the
source text); if it does not hold, we stop instead of silently producing wrong
labels.
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from app.core.errors import ValidationError

# Query set schema limit (schemas/rag.py: QuerySetCreate, QueryEntry).
MAX_QUERIES = 2000
MAX_QUERY_CHARS = 2000
MAX_REFERENCE_CHARS = 8000
MAX_RELEVANT = 200
# Verifying the chunk -> row mapping: if more than this ratio fails, we stop.
MAX_MISMATCH_RATIO = 0.05


def normalize(text: str) -> str:
    return " ".join(text.split())


def field_value(row: dict[str, Any], name: str) -> Any:
    """Looks up the field in the row first, then in the validator's extra fields (`__meta__`)."""
    if name in row:
        return row[name]
    meta = row.get("__meta__")
    if isinstance(meta, dict):
        return meta.get(name)
    return None


@dataclass(frozen=True)
class CorpusChunkRef:
    ordinal: int
    source_row: int | None
    text: str
    context: str | None


@dataclass
class BuildStats:
    rows: int = 0
    matched: int = 0
    unmatched: int = 0
    empty: int = 0
    used: int = 0
    documents: int = 0
    # Questions whose document is split into more than `MAX_RELEVANT` chunks: a
    # truncated label would make the metric wrong, so they are skipped and counted.
    oversized: int = 0
    unmatched_examples: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "matched": self.matched,
            "unmatched": self.unmatched,
            "empty": self.empty,
            "used": self.used,
            "documents": self.documents,
            "oversized": self.oversized,
            "unmatched_examples": self.unmatched_examples,
        }


def _chunk_body(chunk: CorpusChunkRef) -> str:
    if chunk.context and chunk.text.startswith(f"{chunk.context}\n"):
        return chunk.text[len(chunk.context) + 1 :]
    return chunk.text


def document_ordinals(
    corpus_rows: list[dict[str, Any]],
    chunks: Iterable[CorpusChunkRef],
    *,
    text_field: str,
) -> dict[str, list[int]]:
    """Normalized document text -> chunk numbers of that document.

    If several rows carry the same text (duplicates not removed), all of their
    chunks are relevant: it does not matter which one is retrieved.
    """
    texts: dict[int, str] = {}
    for index, row in enumerate(corpus_rows):
        value = row.get(text_field)
        if isinstance(value, str) and value.strip():
            texts[index] = normalize(value)

    by_document: dict[str, list[int]] = {}
    checked = mismatched = 0
    seen_rows: set[int] = set()
    for chunk in chunks:
        if chunk.source_row is None or chunk.source_row not in texts:
            continue
        document = texts[chunk.source_row]
        if chunk.source_row not in seen_rows:
            seen_rows.add(chunk.source_row)
            checked += 1
            if normalize(_chunk_body(chunk)) not in document:
                mismatched += 1
        by_document.setdefault(document, []).append(chunk.ordinal)
    if checked and mismatched / checked > MAX_MISMATCH_RATIO:
        raise ValidationError(
            "The corpus chunks do not match the source rows "
            f"({mismatched}/{checked} documents). The corpus's source version may have "
            "changed; a query set is not built with wrong relevance labels.",
            code="corpus_rows_mismatch",
            detail={"checked": checked, "mismatched": mismatched},
        )
    return by_document


def build_queries(
    query_rows: list[dict[str, Any]],
    documents: dict[str, list[int]],
    *,
    query_field: str,
    source_field: str,
    reference_field: str | None,
    limit: int = MAX_QUERIES,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], BuildStats]:
    """Queries and relevance labels. If more rows than `limit` match, a STABLE
    sample is taken with `seed` (same input -> same query set)."""
    stats = BuildStats(rows=len(query_rows), documents=len(documents))
    matched: list[dict[str, Any]] = []
    for row in query_rows:
        query = field_value(row, query_field)
        source = field_value(row, source_field)
        if not isinstance(query, str) or not query.strip() or not isinstance(source, str):
            stats.empty += 1
            continue
        relevant = documents.get(normalize(source))
        if not relevant:
            stats.unmatched += 1
            if len(stats.unmatched_examples) < 3:
                stats.unmatched_examples.append(normalize(source)[:120])
            continue
        if len(relevant) > MAX_RELEVANT:
            stats.oversized += 1
            continue
        entry: dict[str, Any] = {
            "query": normalize(query)[:MAX_QUERY_CHARS],
            "relevant_chunk_ordinals": sorted(relevant),
        }
        if reference_field:
            reference = field_value(row, reference_field)
            if isinstance(reference, str) and reference.strip():
                entry["reference_answer"] = reference.strip()[:MAX_REFERENCE_CHARS]
        matched.append(entry)
    stats.matched = len(matched)
    if len(matched) > limit:
        picked = sorted(random.Random(seed).sample(range(len(matched)), limit))
        matched = [matched[index] for index in picked]
    stats.used = len(matched)
    return matched, stats
