"""Retrieval evaluation (ADR-0012).

The question it answers: *"Does the embedding model I fine-tuned really
retrieve better than the base model on this corpus?"*

Out of scope: chat, generation, a live query service. The platform does not serve.

Metrics follow the same principle as `metrics_compute`: computed on the server
and coming from a single source of truth.
"""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

from sqlalchemy import Row, delete, func, select
from sqlalchemy import text as sql_text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.core.logging import get_logger
from app.db.base import utcnow
from app.models.rag import (
    MAX_EMBEDDING_DIM,
    RagChunk,
    RagCorpus,
    RagEmbedding,
    RagEvaluation,
    RagIndex,
    RagQuerySet,
)

log = get_logger(__name__)

# Rough token estimate: ~4 characters/token in mixed Turkish/English text.
CHARS_PER_TOKEN = 4


# --- Chunking ----------------------------------------------------------------


@dataclass(slots=True)
class Chunk:
    ordinal: int
    # The text that GOES to embedding and keyword search: context + body.
    text: str
    source_row: int | None
    token_estimate: int
    # Context and body are kept separately: so the UI can show which one was
    # added and the user can see what goes into the embedding.
    context: str | None = None
    body: str | None = None
    # The overlap budget REALLY applied on this chunk's row. When the context
    # prefix narrows the chunk budget, the requested overlap may be trimmed
    # (see `effective_overlap`); the preview reports this to the user.
    effective_overlap: int = 0


# Sentence boundary CANDIDATE. Two traps are explicitly excluded:
#
#   - Ordinal numbers: "3. madde", "2024. yilinda", "Bu 2. cumledir".
#     If the period comes after a digit and continues with a lowercase letter,
#     the sentence has not ended. Measured: without this rule "Bu oldukca uzun
#     bir 2." and "cumledir ve devam eder." were counted as separate sentences,
#     i.e. chunks were cut in the MIDDLE of a sentence, not AT A FULL SENTENCE
#     BOUNDARY.
#   - Abbreviations and name initials: "Prof. A. Ozturk", "II. Dunya".
#     These are filtered by `_ends_with_abbreviation`, not by the regex; Python
#     `re` does not allow variable-width lookbehind. In the previous version
#     this exception existed only in the comment and the text was split as
#     "Prof. A." | "Ozturk" (BUG-rag-4).
#
# Paragraph boundaries (blank line) are always boundaries.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?![a-z\u00e7\u011f\u0131\u00f6\u015f\u00fc])|\n{2,}")

# Words that end with a period but do NOT END the sentence: titles and
# addressing abbreviations (always followed by a name or number). Ones that
# also often appear at the end of a sentence ("vb.", "vs.") are deliberately
# NOT in the list: counting them as abbreviations would merge two sentences.
_ABBREVIATIONS = frozenset(
    {
        "prof",
        "dr",
        "do\u00e7",
        "doc",
        "yrd",
        "\u00f6\u011fr",
        "ogr",
        "g\u00f6r",
        "gor",
        "uzm",
        "op",
        "av",
        "sn",
        "mr",
        "mrs",
        "ms",
        "st",
        "jr",
        "sr",
        "no",
        "nr",
        "bkz",
        "\u00f6rn",
        "orn",
    }
)
_ROMAN_ORDINAL = re.compile(r"^[IVX]{2,5}$")
_LEADING_PUNCTUATION = "([{\"'\u201c\u2018\u00ab"


def _ends_with_abbreviation(text: str) -> bool:
    """Does the text end with an abbreviation or initial ("... Prof.", "... A.")?"""
    if not text.endswith("."):
        return False
    parts = text.rsplit(None, 1)
    word = parts[-1].rstrip(".").lstrip(_LEADING_PUNCTUATION)
    if not word:
        return False
    # A single uppercase letter: a name initial ("A. Yilmaz", "J. R. R. Tolkien").
    if len(word) == 1:
        return word.isalpha() and word.isupper()
    # Ordinal in Roman numerals: "II. Dunya Savasi", "XIV. Louis".
    if _ROMAN_ORDINAL.match(word):
        return True
    return word.casefold() in _ABBREVIATIONS


def split_sentences(text: str) -> list[str]:
    """Splits text into sentences (and paragraphs).

    A period after an abbreviation is not a boundary; a paragraph boundary (two
    newlines), however, is a boundary even after an abbreviation.
    """
    pieces: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        before = text[start : match.start()]
        if match.group().count("\n") < 2 and _ends_with_abbreviation(before):
            continue
        if before.strip():
            pieces.append(before.strip())
        start = match.end()
    tail = text[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces


def _split_characters(piece: str, *, chunk_size: int, overlap: int) -> list[str]:
    """Splits a block without sentence boundaries with a sliding window.

    Stops when the last window reaches the end of the text. The previous
    version advanced with a `range` step and produced a short tail chunk lying
    ENTIRELY inside the previous one (700 chars, 200/64 -> [..., 156, 20]):
    a duplicated, meaningless chunk in the index (BUG-rag-3).
    """
    step = max(1, chunk_size - overlap)
    windows: list[str] = []
    start = 0
    while True:
        windows.append(piece[start : start + chunk_size])
        if start + chunk_size >= len(piece):
            return windows
        start += step


def split_text(text: str, *, chunk_size: int, overlap: int) -> list[str]:
    """Splits text into overlapping chunks.

    Sentence boundaries are preferred: splitting in the middle of a sentence
    makes that chunk's embedding meaningless. Very long blocks with no
    sentence boundary are split by character count.

    Invariant: no chunk exceeds `chunk_size`.
    """
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    pieces = split_sentences(cleaned)
    chunks: list[str] = []
    # The SENTENCES making up the current chunk are kept separately: so the
    # overlap can be carried as whole sentences instead of a character slice.
    current: list[str] = []

    def joined(items: list[str]) -> str:
        return " ".join(items).strip()

    for piece in pieces:
        # A piece that does not fit on its own: split by characters. There is
        # no sentence boundary here, nothing else to do.
        if len(piece) > chunk_size:
            if current:
                chunks.append(joined(current))
                current = []
            chunks.extend(_split_characters(piece, chunk_size=chunk_size, overlap=overlap))
            continue

        candidate = joined([*current, piece])
        if len(candidate) <= chunk_size:
            current = [*current, piece]
            continue

        chunks.append(joined(current))
        carried = _overlap_sentences(current, overlap)
        # The carried sentences + the new sentence must also fit the budget. The
        # previous version did not check this: 200/64 produced a 211-character
        # chunk (BUG-rag-1). The oldest carried sentence that does not fit is
        # dropped; the new sentence fits on its own anyway (checked above).
        while carried and len(joined([*carried, piece])) > chunk_size:
            carried = carried[1:]
        current = [*carried, piece]

    if current:
        chunks.append(joined(current))
    return chunks


def _overlap_sentences(sentences: list[str], overlap: int) -> list[str]:
    """The LAST SENTENCES to carry for the overlap.

    Previously a raw character slice (`current[-overlap:]`) was carried;
    measured, the next chunk started mid-word like "uzde 60'i gecerse...".
    This is both unreadable and harms the embedding: the chunk's first tokens
    become a meaningless fragment.

    Rule: the last sentences that fit are carried whole. If not even a single
    sentence fits, no overlap is made - carrying nothing is preferred over
    carrying half a sentence.
    """
    if overlap <= 0 or not sentences:
        return []
    carried: list[str] = []
    total = 0
    for sentence in reversed(sentences):
        # +1: the space between sentences.
        needed = len(sentence) + (1 if carried else 0)
        if total + needed > overlap:
            break
        carried.insert(0, sentence)
        total += needed
    return carried


# The context prefix cannot exceed this ratio: the prefix takes room from the
# chunk budget, and a very long title leaves no room for content at all.
MAX_CONTEXT_RATIO = 0.4

# The title is derived from the document's first line. A first line longer than
# this is not a title but the paragraph itself.
MAX_HEADING_CHARS = 200


def derive_heading(text: str) -> str:
    """Takes the document's first line as the title.

    Most datasets have NO separate `title` field; in plain text the title is
    the first line. This is the only context source that works on every
    dataset without requiring a special field.

    If the first line is too long it is not a title (it is the paragraph
    itself) and an empty string is returned: adding no context is preferred
    over adding wrong context.
    """
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        return stripped if len(stripped) <= MAX_HEADING_CHARS else ""
    return ""


def build_context(
    row: dict[str, Any],
    *,
    context_fields: list[str],
    from_heading: bool,
    text: str,
    limit: int,
) -> str:
    """The upper context the chunk carries.

    Sources are joined in order: first explicit fields (`title`, `section`,
    `source`...), then the document's first line if requested.
    When the budget is exceeded it is NOT TRUNCATED; the last part is dropped
    - a half title misleads.
    """
    parts: list[str] = []
    for name in context_fields:
        value = row.get(name)
        if value is None:
            continue
        cleaned = " ".join(str(value).split())
        if cleaned:
            parts.append(cleaned)
    if from_heading:
        heading = derive_heading(text)
        # If one of the explicit fields already carries the title, it is not repeated.
        if heading and not any(heading in part for part in parts):
            parts.append(heading)

    context = ""
    for part in parts:
        candidate = f"{context} {CONTEXT_SEPARATOR} {part}".strip() if context else part
        if len(candidate) > limit:
            break
        context = candidate
    return context


# Separator between context and content. Neutral for the embedding model,
# readable for humans, and a marker that does not match on its own in keyword search.
CONTEXT_SEPARATOR = "\u00b7"
CONTEXT_JOIN = "\n"


def effective_overlap(overlap: int, *, budget: int, chunk_size: int) -> int:
    """Overlap to apply when the context prefix narrows the chunk budget.

    The prefix lowers the body's budget to `chunk_size - len(prefix)`; if the
    overlap is not trimmed, the budget can drop below the overlap and the
    character split's step drops to 1 character: a 60-char title + 160/100
    produced 2400 chunks from 2400 characters (BUG-rag-2). In a narrowed
    budget the overlap is capped at half the budget; so each window advances
    at least half a budget.

    Without a prefix (budget not narrowed) the user's value is applied AS IS.
    """
    if budget >= chunk_size:
        return overlap
    return min(overlap, budget // 2)


def build_chunks(
    rows: list[dict[str, Any]],
    *,
    text_field: str,
    chunk_size: int,
    overlap: int,
    context_fields: list[str] | None = None,
    context_from_heading: bool = False,
) -> list[Chunk]:
    """Splits rows into chunks and, if requested, adds the upper context to each chunk.

    When a chunk is taken on its own, the document it came from is lost: the
    line "Azaltma: Etkilenen modulu devre disi birakin" does not say WHICH
    vulnerability it is about. Measured: in the security corpus 51% of chunks
    lost the title identity.

    The prefix TAKES ROOM from the chunk budget: the content share becomes
    `chunk_size - len(prefix)`. Otherwise the configured size would be exceeded
    silently. Invariant: no chunk, prefix included, exceeds `chunk_size`.
    """
    fields = list(context_fields or [])
    chunks: list[Chunk] = []
    ordinal = 0
    for row_index, row in enumerate(rows):
        raw = row.get(text_field)
        if not isinstance(raw, str):
            continue

        context = build_context(
            row,
            context_fields=fields,
            from_heading=context_from_heading,
            text=raw,
            limit=int(chunk_size * MAX_CONTEXT_RATIO),
        )
        prefix = f"{context}{CONTEXT_JOIN}" if context else ""
        budget = max(CHARS_PER_TOKEN, chunk_size - len(prefix))
        row_overlap = effective_overlap(overlap, budget=budget, chunk_size=chunk_size)

        for piece in split_text(raw, chunk_size=budget, overlap=row_overlap):
            # If the first chunk already starts with the title, it is not added again.
            text = piece if not context or piece.startswith(context) else f"{prefix}{piece}"
            chunks.append(
                Chunk(
                    ordinal=ordinal,
                    text=text,
                    source_row=row_index,
                    token_estimate=max(1, len(text) // CHARS_PER_TOKEN),
                    context=context or None,
                    body=piece,
                    effective_overlap=row_overlap,
                )
            )
            ordinal += 1
    return chunks


# --- Metrics -----------------------------------------------------------------


@dataclass(slots=True)
class QueryOutcome:
    query: str
    relevant: set[int]
    retrieved: list[int]
    scores: list[float] = field(default_factory=list)


# Cutoffs reported in every evaluation (in addition to top_k itself).
# @10 is a common comparison point; it should be there when top_k is 20 or 100 too.
METRIC_K_VALUES = (1, 3, 5, 10)


def metric_k_values(top_k: int) -> list[int]:
    """k values to report: only RETRIEVED ranks (k <= top_k).

    The previous version used `{1, 3, 5, top_k}`: with top_k=2, recall@5 and
    precision@5 (= found / 5) reported ranks that were never retrieved as if
    measured (BUG-rag-6); with top_k=20/100, @10 was missing altogether.
    """
    return sorted({k for k in (*METRIC_K_VALUES, top_k) if 1 <= k <= top_k})


def _dcg(gains: list[float]) -> float:
    return sum(gain / math.log2(position + 1) for position, gain in enumerate(gains, start=1))


def retrieval_metrics(outcomes: list[QueryOutcome], k_values: list[int]) -> dict[str, float]:
    """recall@k, precision@k, MRR@k, nDCG@k and hit-rate@k.

    Queries without relevant documents are SKIPPED: recall is undefined for
    them and counting them as zero would unfairly lower the mean.
    """
    usable = [o for o in outcomes if o.relevant]
    if not usable:
        return {}

    results: dict[str, float] = {"evaluated_queries": float(len(usable))}
    for k in sorted(set(k_values)):
        recalls, precisions, reciprocals, ndcgs, hits = [], [], [], [], []
        for outcome in usable:
            top = outcome.retrieved[:k]
            found = [ordinal for ordinal in top if ordinal in outcome.relevant]
            recalls.append(len(found) / len(outcome.relevant))
            precisions.append(len(found) / k if k else 0.0)
            hits.append(1.0 if found else 0.0)

            rank = next(
                (
                    index
                    for index, ordinal in enumerate(top, start=1)
                    if ordinal in outcome.relevant
                ),
                None,
            )
            reciprocals.append(1.0 / rank if rank else 0.0)

            gains = [1.0 if ordinal in outcome.relevant else 0.0 for ordinal in top]
            ideal = [1.0] * min(k, len(outcome.relevant))
            denominator = _dcg(ideal)
            ndcgs.append(_dcg(gains) / denominator if denominator else 0.0)

        count = len(usable)
        results[f"recall@{k}"] = round(sum(recalls) / count, 6)
        results[f"precision@{k}"] = round(sum(precisions) / count, 6)
        results[f"mrr@{k}"] = round(sum(reciprocals) / count, 6)
        results[f"ndcg@{k}"] = round(sum(ndcgs) / count, 6)
        results[f"hit_rate@{k}"] = round(sum(hits) / count, 6)
    return results


# Answer scores compared in end-to-end measurement (higher = better for both).
# Latency and token count depend on the session's engine; they are not compared here.
ANSWER_COMPARED = (
    "answer_rouge_l",
    "answer_exact_match",
    "answer_rouge_l_normalized",
    "answer_exact_match_normalized",
)


def comparable_metrics(results: dict[str, Any]) -> dict[str, float]:
    """Comparable numbers: retrieval metrics + answer scores (if any).

    In end-to-end measurement `results_json` carries a nested `answers` block;
    non-numeric values are not compared.
    """
    flat = {
        key: float(value)
        for key, value in results.items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    }
    answers = results.get("answers")
    if isinstance(answers, dict):
        for key in ANSWER_COMPARED:
            value = answers.get(key)
            if isinstance(value, int | float) and not isinstance(value, bool):
                flat[key] = float(value)
    return flat


def compare_metrics(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, dict[str, float]]:
    """Difference of two measurements. Only (numeric) metrics present in BOTH."""
    base_values = comparable_metrics(baseline)
    comparison: dict[str, dict[str, float]] = {}
    for key, value in comparable_metrics(candidate).items():
        if key == "evaluated_queries" or key not in base_values:
            continue
        reference = base_values[key]
        comparison[key] = {
            "baseline": round(reference, 6),
            "candidate": round(value, 6),
            "delta": round(value - reference, 6),
            "relative": round((value - reference) / reference, 6) if reference else 0.0,
        }
    return comparison


# --- Chunking preview --------------------------------------------------------


def measure_document_overlap(chunks: list[Chunk]) -> tuple[float, int]:
    """Share of consecutive chunks where overlap was REALLY applied: (ratio, in-doc boundaries).

    The overlap carries whole sentences; if the configured value is smaller
    than a typical sentence, no sentence fits and the overlap is silently
    disabled.

    Two fixes (BUG-rag-13):
      - Only consecutive chunks of the SAME document are counted. There can be
        no overlap at the boundary between two documents anyway; counting them
        as "no overlap" artificially pulls the ratio to zero in corpora of
        short documents.
      - The BODY is compared, not the context prefix. Since the next chunk
        starts with the prefix it never matches the end of the previous chunk;
        in a corpus with context the real ratio was 0.75 but 0.04 was measured.
    """
    boundaries = shared = 0
    for previous, following in pairwise(chunks):
        if previous.source_row != following.source_row:
            continue
        boundaries += 1
        if _shared_boundary(previous.body or previous.text, following.body or following.text):
            shared += 1
    if not boundaries:
        return 0.0, 0
    return round(shared / boundaries, 4), boundaries


# Common strings shorter than this may be coincidental.
_MIN_OVERLAP_CHARS = 12


def _shared_boundary(previous: str, following: str) -> bool:
    """Does the next chunk start with the same text as the END of the previous one?

    The position is compared, the content is not searched: the case "this
    sentence also appears elsewhere in the corpus" must not count as overlap.
    The previous version said `head in previous` and reported 0.67 on
    repetitive texts even when there was NO overlap.
    """
    previous, following = previous.strip(), following.strip()
    limit = min(len(previous), len(following))
    for length in range(limit, _MIN_OVERLAP_CHARS - 1, -1):
        if previous.endswith(following[:length]):
            return True
    return False


def preview_chunks(
    rows: list[dict[str, Any]],
    *,
    text_field: str,
    chunk_size: int,
    chunk_overlap: int,
    sample_rows: int,
    preview_chunks: int,
    context_fields: list[str] | None = None,
    context_from_heading: bool = False,
) -> dict[str, Any]:
    """Computes the result of the chunking settings WITHOUT CREATING a corpus.

    Chunking is an irreversible decision: once a corpus is built, embeddings
    are produced and evaluation is tied to it. The settings can be tried here
    instead of being chosen blindly.

    On a large dataset chunking all rows slows the preview down; so the first
    `sample_rows` rows are processed and the total is reported as an ESTIMATE.
    If the sample covers the whole dataset the number is exact and
    `is_estimate` is false.
    """
    if chunk_overlap >= chunk_size:
        raise ValidationError(
            "Overlap must be smaller than the chunk size.", code="invalid_chunk_overlap"
        )

    total_rows = len(rows)
    sample = rows[:sample_rows]
    chunks = build_chunks(
        sample,
        text_field=text_field,
        chunk_size=chunk_size,
        overlap=chunk_overlap,
        context_fields=context_fields,
        context_from_heading=context_from_heading,
    )

    missing = sum(1 for row in sample if not isinstance(row.get(text_field), str))
    # Field names are collected from the first rows: if the user picked the
    # wrong field, they cannot fix it without seeing the right one.
    fields: list[str] = []
    for row in sample[:50]:
        for key in row:
            if key not in fields:
                fields.append(key)

    lengths = [len(chunk.text) for chunk in chunks]
    is_estimate = total_rows > len(sample)
    estimated_total = (
        round(len(chunks) / len(sample) * total_rows) if sample and is_estimate else len(chunks)
    )

    overlap_ratio, overlap_boundaries = measure_document_overlap(chunks)
    # Overlap trimmed when the context prefix narrows the budget (BUG-rag-2).
    # The trimming does not stay silent: the smallest applied value is reported.
    applied_overlap = min((chunk.effective_overlap for chunk in chunks), default=chunk_overlap)

    # How much of the chunk the context covers. When the same prefix repeats
    # across many chunks, those chunks' embeddings converge and the model cannot
    # tell which one is more relevant ("context dilution"). Measured: in the
    # security corpus adding the title dropped semantic nDCG from 0.166 to
    # 0.067; the keyword side did not change.
    context_requested = bool(context_fields) or context_from_heading
    context_lengths = [len(chunk.context or "") for chunk in chunks if chunk.context]
    context_ratio = (
        round(sum(context_lengths) / sum(len(chunk.text) for chunk in chunks), 4)
        if context_lengths and chunks
        else 0.0
    )

    warnings: list[str] = []
    if missing == len(sample) and sample:
        warnings.append("text_field_not_found")
    elif missing:
        warnings.append("text_field_missing_in_some_rows")
    if not chunks:
        warnings.append("no_chunks")
    if chunk_overlap and chunk_overlap > chunk_size // 2:
        # High overlap multiplies the index size and the embedding cost.
        warnings.append("overlap_over_half")
    if context_requested and chunks and not context_lengths:
        # Requested but could not be added to any chunk: either the fields are
        # empty or the context does not fit the chunk budget. Staying silent
        # makes the user think "I added it".
        warnings.append("context_not_applied")
    if context_ratio > 0.3:
        warnings.append("context_dominates")
    if chunk_overlap and applied_overlap < chunk_overlap:
        warnings.append("overlap_clamped_by_context")
    if chunk_overlap and overlap_boundaries and overlap_ratio < 0.2:
        # Overlap was requested but almost never applied: whole sentences are
        # carried and the configured value is smaller than the sentences. Only
        # IN-document boundaries are counted; single-chunk documents do not
        # trigger this warning.
        warnings.append("overlap_ineffective")

    return {
        "total_rows": total_rows,
        "sampled_rows": len(sample),
        "chunks_from_sample": len(chunks),
        "estimated_total_chunks": estimated_total,
        "is_estimate": is_estimate,
        "rows_missing_text_field": missing,
        "overlap_effective_ratio": overlap_ratio,
        "effective_overlap_min": applied_overlap,
        "context_ratio": context_ratio,
        "available_fields": fields[:40],
        "chunk_chars_min": min(lengths) if lengths else 0,
        "chunk_chars_mean": round(sum(lengths) / len(lengths), 1) if lengths else 0.0,
        "chunk_chars_max": max(lengths) if lengths else 0,
        "estimated_tokens_per_chunk": (
            max(1, round(sum(lengths) / len(lengths) / CHARS_PER_TOKEN)) if lengths else 0
        ),
        "chunks": [
            {
                "ordinal": chunk.ordinal,
                "text": chunk.text,
                "source_row": chunk.source_row,
                "token_estimate": chunk.token_estimate,
                "context": chunk.context,
            }
            for chunk in chunks[:preview_chunks]
        ],
        "warnings": warnings,
        "warning_details": [
            {
                "code": code,
                "message": PREVIEW_WARNING_MESSAGES.get(code, code).format(
                    overlap=chunk_overlap,
                    applied=applied_overlap,
                    percent=round(overlap_ratio * 100),
                ),
            }
            for code in warnings
        ],
    }


# Readable explanation of the preview warnings. The UI uses the `warnings` code
# as a translation key; if the translation is missing, this text can be shown
# instead of the raw key (the backend share of BUG-rag-12).
PREVIEW_WARNING_MESSAGES: dict[str, str] = {
    "text_field_not_found": (
        "The selected text field is in no row; pick one of the available fields."
    ),
    "text_field_missing_in_some_rows": (
        "Some rows have no text field or its value is not text; those rows are skipped."
    ),
    "no_chunks": "These settings produced no chunks.",
    "overlap_over_half": (
        "Overlap ({overlap}) is more than half the chunk size; the index size and the "
        "embedding cost multiply."
    ),
    "context_not_applied": (
        "Context was requested but could not be added to any chunk: the fields are empty "
        "or the context does not fit in 40% of the chunk budget."
    ),
    "context_dominates": (
        "The context prefix takes up more than 30% of the chunk text; the embeddings may converge."
    ),
    "overlap_clamped_by_context": (
        "The context prefix narrows the chunk budget, so the overlap was applied as at "
        "least {applied} characters instead of {overlap}."
    ),
    "overlap_ineffective": (
        "Overlap carries whole sentences; it was applied at only {percent}% of the "
        "boundaries inside documents. The sentences are longer than the overlap value."
    ),
}


# --- Corpus operations -------------------------------------------------------


async def create_corpus(
    session: AsyncSession,
    *,
    project_id: uuid.UUID,
    name: str,
    description: str | None,
    rows: list[dict[str, Any]],
    text_field: str,
    chunk_size: int,
    chunk_overlap: int,
    context_fields: list[str] | None,
    context_from_heading: bool,
    source_dataset_version_id: uuid.UUID | None,
    user_id: uuid.UUID | None,
) -> RagCorpus:
    if chunk_overlap >= chunk_size:
        raise ValidationError(
            "Overlap must be smaller than the chunk size.", code="invalid_chunk_overlap"
        )

    duplicate = (
        await session.execute(
            select(RagCorpus).where(RagCorpus.project_id == project_id, RagCorpus.name == name)
        )
    ).scalar_one_or_none()
    if duplicate is not None:
        raise ConflictError("A corpus with this name already exists.", code="corpus_exists")

    chunks = build_chunks(
        rows,
        text_field=text_field,
        chunk_size=chunk_size,
        overlap=chunk_overlap,
        context_fields=context_fields,
        context_from_heading=context_from_heading,
    )
    if not chunks:
        raise ValidationError(
            f"No text could be extracted from the '{text_field}' field.",
            code="empty_corpus",
            detail={"text_field": text_field, "rows": len(rows)},
        )

    corpus = RagCorpus(
        project_id=project_id,
        name=name,
        description=description,
        source_dataset_version_id=source_dataset_version_id,
        text_field=text_field,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        context_fields=list(context_fields or []),
        context_from_heading=context_from_heading,
        chunk_count=len(chunks),
        created_by_id=user_id,
    )
    session.add(corpus)
    await session.flush()

    session.add_all(
        [
            RagChunk(
                corpus_id=corpus.id,
                ordinal=chunk.ordinal,
                text=chunk.text,
                source_row=chunk.source_row,
                token_estimate=chunk.token_estimate,
                context=chunk.context,
            )
            for chunk in chunks
        ]
    )
    await session.flush()
    log.info("rag.corpus_created", corpus=str(corpus.id), chunks=len(chunks))
    return corpus


async def get_corpus(session: AsyncSession, corpus_id: uuid.UUID) -> RagCorpus:
    corpus = (
        await session.execute(select(RagCorpus).where(RagCorpus.id == corpus_id))
    ).scalar_one_or_none()
    if corpus is None:
        raise NotFoundError("Corpus not found.")
    return corpus


async def count_corpus_dependents(session: AsyncSession, corpus_id: uuid.UUID) -> dict[str, int]:
    """Number of records that would go with a cascade if the corpus is deleted.

    The answer to "what am I losing" on the confirmation screen and in the
    audit log. The numbers are read BEFORE deletion; read afterwards, they
    would all come out zero.
    """
    chunk_count = int(
        (
            await session.execute(
                select(func.count(RagChunk.id)).where(RagChunk.corpus_id == corpus_id)
            )
        ).scalar_one()
    )
    index_ids = list(
        (
            await session.execute(select(RagIndex.id).where(RagIndex.corpus_id == corpus_id))
        ).scalars()
    )
    # Query sets also go with the cascade and they are hand-made relevance labels
    # (the most laborious step of RAG); they used to be missing from the audit log count.
    query_set_count = int(
        (
            await session.execute(
                select(func.count(RagQuerySet.id)).where(RagQuerySet.corpus_id == corpus_id)
            )
        ).scalar_one()
    )
    evaluation_count = 0
    embedding_count = 0
    if index_ids:
        evaluation_count = int(
            (
                await session.execute(
                    select(func.count(RagEvaluation.id)).where(
                        RagEvaluation.index_id.in_(index_ids)
                    )
                )
            ).scalar_one()
        )
        embedding_count = int(
            (
                await session.execute(
                    select(func.count(RagEmbedding.id)).where(RagEmbedding.index_id.in_(index_ids))
                )
            ).scalar_one()
        )
    return {
        "chunks": chunk_count,
        "indexes": len(index_ids),
        "embeddings": embedding_count,
        "evaluations": evaluation_count,
        "query_sets": query_set_count,
    }


async def purge_corpus_artifacts(session: AsyncSession, corpus_id: uuid.UUID) -> int:
    """Deletes the corpus's index/evaluation objects from the object store.

    Database rows go with `ON DELETE CASCADE`; the bytes in MinIO DO NOT.
    Once the row is gone, the owner of those bytes is lost too and nothing
    ever looks for them again - a permanent, invisible occupation.
    Deletion must cover ALL of what is deleted.
    """
    from app.core.config import settings
    from app.services import storage

    index_ids = list(
        (
            await session.execute(select(RagIndex.id).where(RagIndex.corpus_id == corpus_id))
        ).scalars()
    )
    prefixes = [f"rag/{row}" for row in index_ids]
    if index_ids:
        prefixes += [
            f"rag/{row}"
            for row in (
                await session.execute(
                    select(RagEvaluation.id).where(RagEvaluation.index_id.in_(index_ids))
                )
            ).scalars()
        ]
    removed = 0
    for prefix in prefixes:
        removed += await storage.delete_prefix(settings.s3_bucket_artifacts, prefix)
    return removed


# --- Index -------------------------------------------------------------------

# Hugging Face repo id: "org/model". Each part starts with a letter or digit
# and contains only letters, digits, "-", "_", "." (huggingface_hub
# `validate_repo_id` rules; ".." and "--" are rejected separately).
# `org/name` or an old-style single-part id (`gpt2`, `bert-base-uncased`).
# An id resolving to a LOCAL directory is blocked separately in the container
# (`embed.assert_hub_reference`): the format check cannot see the file system.
_HF_REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}(/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?$")


def validate_model_ref(value: str | None, *, field_name: str) -> None:
    """A model reference given by the user can ONLY be an HF repo id.

    In the previous version `model_ref` was a free string and a HOST PATH
    (`/var/folders/.../wide-1600`) was accepted and loaded (BUG-rag-16): any
    directory the worker could read (other projects' checkpoints,
    `volumes/...`) could be loaded outside project isolation. Absolute/relative
    paths, "~", "..", and URL schemes ("file://", "https://") are rejected.

    The `local_path` of a base model in the catalog (defined by an admin) does
    not go through this check; that path is not user input.
    """
    if not value:
        # Empty: no reference given; the caller reports the missing value
        # (`model_reference_required`).
        return
    # Nothing is trimmed, whitespace included: the string checked is the string loaded.
    candidate = value
    if (
        not _HF_REPO_ID.fullmatch(candidate)
        or ".." in candidate
        or "--" in candidate
        or candidate.endswith((".", "-"))
    ):
        raise ValidationError(
            f"'{field_name}' must be a Hugging Face repo id (example: "
            "'intfloat/multilingual-e5-small'). File paths and URLs are not accepted; "
            "local models are used through the catalog (base_model_id).",
            code="invalid_model_ref",
            detail={"field": field_name, "value": value[:120]},
        )


MODEL_VERSION_REF_PREFIX = "model-version:"

# A model version can be used in RAG only with weights produced by these
# templates: a sentence-transformers model for embedding, a cross-encoder for
# reranking. A classifier or LoRA adapter cannot be loaded with SentenceTransformer;
# this used to surface only in the container, with an unclear error.
MODEL_VERSION_TEMPLATES = {
    "embed": frozenset({"embedding-finetune"}),
    "rerank": frozenset({"cross-encoder-rerank"}),
}


@dataclass(slots=True)
class ModelVersionWeights:
    version_id: uuid.UUID
    checkpoint_prefix: str
    template_key: str
    base_model_ref: str | None


async def model_version_weights(
    session: AsyncSession, version_id: uuid.UUID, *, purpose: str
) -> ModelVersionWeights:
    """Resolves the weights of the model version to use in RAG (BUG-rag-8).

    The version's weights are the prefix of the SOURCE checkpoint, as in
    evaluation and export. The index used to pass the
    `model-version:<uuid>` reference to the container as is; no code resolved
    it and the embedding script treated it as an HF id and failed.

    `purpose`: "embed" (index, query embedding) or "rerank".
    """
    from app.models.model import BaseModelCatalog, ModelVersion
    from app.models.outputs import Checkpoint
    from app.models.training import TrainingJob, TrainingRun

    version = (
        await session.execute(select(ModelVersion).where(ModelVersion.id == version_id))
    ).scalar_one_or_none()
    if version is None:
        raise NotFoundError("Model version not found.")
    checkpoint = (
        (
            await session.execute(
                select(Checkpoint).where(Checkpoint.id == version.source_checkpoint_id)
            )
        ).scalar_one_or_none()
        if version.source_checkpoint_id is not None
        else None
    )
    if checkpoint is None or checkpoint.deleted_at is not None:
        raise ValidationError(
            "The model version has no weights: its source checkpoint is not recorded or "
            "was deleted.",
            code="model_version_weights_missing",
            detail={"model_version_id": str(version_id)},
        )
    job = (
        await session.execute(
            select(TrainingJob)
            .join(TrainingRun, TrainingRun.job_id == TrainingJob.id)
            .where(TrainingRun.id == checkpoint.run_id)
        )
    ).scalar_one_or_none()
    template_key = job.template_key if job is not None else ""
    allowed = MODEL_VERSION_TEMPLATES[purpose]
    if template_key not in allowed:
        raise ValidationError(
            f"This model version was trained with the '{template_key or 'unknown'}' "
            f"template; {'embedding' if purpose == 'embed' else 'reranking'} needs a "
            f"version trained with the {', '.join(sorted(allowed))} template.",
            code="model_version_template_mismatch",
            detail={
                "model_version_id": str(version_id),
                "template_key": template_key,
                "allowed": sorted(allowed),
            },
        )
    base_model_ref: str | None = None
    if job is not None and job.base_model_id is not None:
        base_model_ref = (
            await session.execute(
                select(BaseModelCatalog.hf_id).where(BaseModelCatalog.id == job.base_model_id)
            )
        ).scalar_one_or_none()
    return ModelVersionWeights(
        version_id=version_id,
        checkpoint_prefix=checkpoint.s3_prefix.rstrip("/"),
        template_key=template_key,
        base_model_ref=base_model_ref,
    )


def model_version_id_from_ref(model_ref: str) -> uuid.UUID | None:
    """Extracts the id from a `model-version:<uuid>` reference; None otherwise."""
    if not model_ref.startswith(MODEL_VERSION_REF_PREFIX):
        return None
    try:
        return uuid.UUID(model_ref.removeprefix(MODEL_VERSION_REF_PREFIX))
    except ValueError:
        return None


async def create_index(
    session: AsyncSession,
    *,
    corpus_id: uuid.UUID,
    label: str,
    model_ref: str,
    dimensions: int,
    base_model_id: uuid.UUID | None,
    model_version_id: uuid.UUID | None,
    normalized: bool,
    user_id: uuid.UUID | None,
) -> RagIndex:
    if dimensions <= 0 or dimensions > MAX_EMBEDDING_DIM:
        raise ValidationError(
            f"Embedding dimension must be between 1 and {MAX_EMBEDDING_DIM}.",
            code="invalid_dimensions",
        )
    await get_corpus(session, corpus_id)

    duplicate = (
        await session.execute(
            select(RagIndex).where(RagIndex.corpus_id == corpus_id, RagIndex.label == label)
        )
    ).scalar_one_or_none()
    if duplicate is not None:
        raise ConflictError("An index with this label already exists.", code="index_exists")

    index = RagIndex(
        corpus_id=corpus_id,
        label=label,
        model_ref=model_ref,
        dimensions=dimensions,
        base_model_id=base_model_id,
        model_version_id=model_version_id,
        normalized=normalized,
        status="pending",
        created_by_id=user_id,
    )
    session.add(index)
    await session.flush()
    return index


async def clear_index(session: AsyncSession, index_id: uuid.UUID) -> None:
    await session.execute(delete(RagEmbedding).where(RagEmbedding.index_id == index_id))


# --- Vector dimension --------------------------------------------------------


def pad_vector(vector: list[float], target: int = MAX_EMBEDDING_DIM) -> list[float]:
    """Pads the vector with zeros to a fixed dimension.

    pgvector's `vector(n)` column requires EXACTLY n dimensions; a
    384-dimensional MiniLM vector cannot be written directly into a 1536 column.

    Zero padding **preserves cosine similarity exactly**: the added components
    contribute zero to both the dot product and the norms. Comparison is
    always done within a SINGLE index, i.e. between vectors of the same model
    and the same dimension.

    Alternatives were considered: a dimensionless `vector` column does not
    allow an HNSW index; a separate table per dimension makes the query path
    needlessly complex. The cost is storage (~4x for a 384-dimensional model).
    """
    if len(vector) > target:
        raise ValidationError(
            f"Embedding dimension is {len(vector)}; the largest supported dimension is {target}.",
            code="embedding_too_large",
        )
    if len(vector) == target:
        return vector
    return [*vector, *([0.0] * (target - len(vector)))]


# --- Search ------------------------------------------------------------------


# EXACT cosine search. Evaluation is a MEASUREMENT; approximate search pollutes
# the measurement with noise unrelated to what is being measured.
#
# The previous version said `WHERE index_id = X ORDER BY embedding <=> q LIMIT k`.
# The vectors of all indexes (all projects, all models) sit in ONE table and ONE
# HNSW graph; with fresh statistics the planner picked HNSW, and HNSW produced
# at most `hnsw.ef_search` (40) candidates and applied the `index_id` filter
# AFTERWARDS (BUG-rag-10). Measured: with top_k=100, 10-41 results per query
# and 0 results for some queries; measuring the same model twice, recall@10
# swung between 0.774 and 0.850 and the difference between two models was
# exaggerated 2.3x. The result depended on when autovacuum ran: an
# unrepeatable measurement.
#
# Fix: FILTER first, then SORT. The `MATERIALIZED` CTE structurally prevents
# the planner from folding the query into a single "ORDER BY <=> LIMIT" scan
# (and thus from using HNSW); the index's rows are read via the `index_id`
# btree (or a full scan) and the distance is computed for EACH of them. Ties
# in distance are ordered by `ordinal`; the same input always gives the same
# order.
#
# Two stages: first the k-th smallest distance (`cutoff`) is found, and ONLY
# rows equal to or closer than it are joined with the chunk table (on ties all
# rows at the boundary are included, so the `ordinal` order is still
# complete). It gives the same result as joining all rows and cutting
# afterwards; measured (20k chunks, 384 dimensions): 130 ms -> 80-90 ms.
#
# There is deliberately NO ANN path: there is no endpoint that searches outside
# evaluation (serving) and the measurement requires exactness.
EXACT_VECTOR_SEARCH_SQL = """
WITH candidates AS MATERIALIZED (
    SELECT e.chunk_id, e.embedding <=> CAST(:query_vector AS vector) AS distance
    FROM rag_embeddings AS e
    WHERE e.index_id = :index_id
),
cutoff AS (
    SELECT distance FROM candidates ORDER BY distance OFFSET :top_k - 1 LIMIT 1
)
SELECT c.ordinal, candidates.distance
FROM candidates
JOIN rag_chunks AS c ON c.id = candidates.chunk_id
WHERE candidates.distance <= COALESCE((SELECT distance FROM cutoff), 'Infinity'::float8)
ORDER BY candidates.distance, c.ordinal
LIMIT :top_k
"""


def vector_search_params(
    *, index_id: uuid.UUID, query_vector: list[float], top_k: int
) -> dict[str, Any]:
    """Parameters of `EXACT_VECTOR_SEARCH_SQL` (tests also use them for EXPLAIN)."""
    # The query vector is also padded to the column dimension; otherwise
    # pgvector raises a dimension mismatch error. The text form is pgvector's
    # input format; `CAST(... AS vector)` turns it into a vector.
    padded = pad_vector(query_vector)
    return {
        "query_vector": "[" + ",".join(repr(float(value)) for value in padded) + "]",
        "index_id": index_id,
        "top_k": int(top_k),
    }


async def search(
    session: AsyncSession,
    *,
    index_id: uuid.UUID,
    query_vector: list[float],
    top_k: int,
) -> list[tuple[int, float]]:
    """Returns the nearest `top_k` chunks as (ordinal, similarity).

    It is an EXACT search: it always returns min(top_k, number of chunks in
    the index) rows, and the order is the same as the cosine order computed
    over the vectors (see `EXACT_VECTOR_SEARCH_SQL`).

    pgvector returns cosine DISTANCE (`<=>`); similarity is 1 - distance.
    It is converted to similarity so comparisons are readable.
    """
    # Textual SQL carries no column types: (ordinal, cosine distance).
    rows: Sequence[Row[int, float]] = (
        await session.execute(
            sql_text(EXACT_VECTOR_SEARCH_SQL),
            vector_search_params(index_id=index_id, query_vector=query_vector, top_k=top_k),
        )
    ).all()
    return [(int(ordinal), round(1.0 - float(value), 6)) for ordinal, value in rows]


# --- Keyword and hybrid search ----------------------------------------------

# Reciprocal Rank Fusion constant. The SCORES of two rankings cannot be compared
# (cosine similarity vs ts_rank); RRF needs no normalization because it uses
# only the RANKS. 60 is the common default in the literature.
RRF_K = 60


# Turkish letter folding. The document side is `rag_search_fold` in SQL
# (migration 0018), the query side is `search_fold`; both use the SAME table and
# a test keeps them equal. `translate` is applied BEFORE `lower`: `lower`
# depends on the database's ctype (in `en_US` "I" -> "i" but dotless i (U+0131)
# stays as is; in `tr_TR` "I" -> U+0131). After folding no Turkish letters
# remain.
_SEARCH_FOLD_SOURCE = (
    "I\u0130\u0131\u011e\u011f\u00dc\u00fc\u015e\u015f\u00d6\u00f6"
    "\u00c7\u00e7\u00c2\u00e2\u00ce\u00ee\u00db\u00fb"
)
_SEARCH_FOLD_TARGET = "iiigguussooccaaiiuu"
_SEARCH_FOLD_TABLE = {
    **str.maketrans(_SEARCH_FOLD_SOURCE, _SEARCH_FOLD_TARGET),
    # Combining dot above (dotted I written in NFD = "I" + U+0307): removed.
    0x0307: None,
}


def search_fold(value: str) -> str:
    """Python mirror of the `rag_search_fold` SQL function."""
    return value.translate(_SEARCH_FOLD_TABLE).lower()


# Question words and function words (in folded spelling). Since query terms are
# joined with OR, if these stayed almost every chunk would match and the ranking
# would break. Kept short on purpose: words that may carry content ("zaman",
# "yok", "sonra") are not in the list. "su" (water) is NOT in the list because
# after folding it equals "su" (demonstrative, with s-cedilla).
KEYWORD_STOPWORDS = frozenset(
    {
        # Turkish question words and question suffixes
        "ne",
        "neler",
        "nedir",
        "nelerdir",
        "neydi",
        "neden",
        "nicin",
        "niye",
        "nasil",
        "nasildir",
        "hangi",
        "hangisi",
        "hangisidir",
        "hangileri",
        "kim",
        "kimdir",
        "kimler",
        "kimin",
        "kime",
        "kac",
        "kactir",
        "kacinci",
        "nerede",
        "nereye",
        "nereden",
        "neresi",
        "neresidir",
        "mi",
        "mu",
        "midir",
        "mudur",
        "miydi",
        "muydu",
        "acaba",
        # Turkish function words
        "bir",
        "birkac",
        "bu",
        "bunu",
        "bunun",
        "buna",
        "bunda",
        "bundan",
        "sunu",
        "sunun",
        "onu",
        "onun",
        "ona",
        "onda",
        "ondan",
        "ve",
        "veya",
        "ya",
        "yahut",
        "ile",
        "icin",
        "gibi",
        "kadar",
        "da",
        "de",
        "ki",
        "ama",
        "fakat",
        "ancak",
        "ise",
        "hem",
        "daha",
        "en",
        "cok",
        "her",
        "hic",
        "olan",
        "olarak",
        "diye",
        "yani",
        "hakkinda",
        "var",
        "vardir",
        # English (for mixed corpora)
        "the",
        "an",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "what",
        "which",
        "who",
        "how",
        "why",
        "when",
        "where",
        "does",
        "do",
        "did",
    }
)

# Turkish F5 stemming: the first 5 letters of each term (Can et al. 2008,
# "Information retrieval on Turkish texts", JASIST). In an agglutinative
# language exact word matching misses inflections like "hasat"/"hasadi",
# "kurulur"/"kuruldu"; the first 5 letters are a simple baseline measured to be
# effective. The document side is not truncated; the query term is matched as
# `prefix:*`, which means "the word in the document starts with these 5 letters".
KEYWORD_PREFIX_CHARS = 5
# Letter terms shorter than this are dropped (single letters).
KEYWORD_MIN_TERM_CHARS = 2
# Terms up to this length are matched as WHOLE words, not prefixes: "ab:*"
# matches "abd", "abdullah", "abone"... and breaks the ranking; two-letter
# words like "AB", "uc" (3), "ay" are meaningful with exact matching.
# Measured (dolly-15k-tr, 132 questions): exact matching recall@10 0.719 ->
# 0.726, MRR@10 0.757 -> 0.765; the same result as dropping them, without
# losing the word.
KEYWORD_EXACT_MAX_CHARS = 2

_APOSTROPHES = re.compile("['\u2019\u2018`\u00b4]")
_TOKEN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True, slots=True)
class KeywordQuery:
    """The parsed form of the user query (see `parse_keyword_query`)."""

    # F5 prefixes: only [a-z0-9] characters; matched as `prefix:*`.
    prefixes: tuple[str, ...]
    # Words to match exactly (folded): those containing digits (product code,
    # year, version, error no.) and two-letter ones. Parsed on the server.
    exact_words: tuple[str, ...]

    def is_empty(self) -> bool:
        return not self.prefixes and not self.exact_words


def parse_keyword_query(query: str) -> KeywordQuery:
    """Splits the user query into search terms.

    The previous version used `plainto_tsquery`: every word was joined with
    AND and NONE of the Turkish natural language questions (52/52) returned a
    result; hybrid search was reduced to pure vector search (BUG-rag-5).

    Steps:
      1. The suffix after an apostrophe is dropped ("Igdir'in" -> "Igdir").
      2. A word containing a digit (product code "XK-4471", year "1923",
         version "v2.6") is NOT TRUNCATED and not matched as a prefix: it is
         tokenized THE SAME WAY as by the Postgres parser on the document side
         and joined with AND (`'xk' & '-4471'`); it does not match "XK-4472".
         Python does not try to copy these rules (signed number, decimal,
         file name...); parsing is done on the server.
      3. Other words are folded (`search_fold`) and split into tokens with
         `[a-z0-9]+`; question/function words and single letters are dropped.
      4. Each remaining term becomes an F5 prefix: "baslar" -> basla:*.
         Two-letter terms are matched as whole words (see
         KEYWORD_EXACT_MAX_CHARS).

    Terms are joined with OR (|) and ranked with `ts_rank_cd`.
    The expression is built ONLY from these terms and fixed operators;
    the user cannot write tsquery syntax.
    """
    prefixes: list[str] = []
    exact_words: list[str] = []
    for raw_word in query.split():
        base = _APOSTROPHES.split(raw_word, maxsplit=1)[0]
        folded = search_fold(base)
        if any(ch.isdigit() for ch in folded):
            exact_words.append(folded)
            continue
        for token in _TOKEN.findall(folded):
            if len(token) < KEYWORD_MIN_TERM_CHARS or token in KEYWORD_STOPWORDS:
                continue
            if len(token) <= KEYWORD_EXACT_MAX_CHARS:
                exact_words.append(token)
                continue
            prefixes.append(token[:KEYWORD_PREFIX_CHARS])
    return KeywordQuery(
        prefixes=tuple(dict.fromkeys(prefixes)), exact_words=tuple(dict.fromkeys(exact_words))
    )


# Builds the tsquery from the terms. Prefixes are quoted with `quote_literal`;
# words with digits are given to the SAME parser as the document side
# (`plainto_tsquery('simple')`). The result is the canonical text form of the
# tsquery; an empty query returns NULL.
KEYWORD_QUERY_SQL = """
SELECT string_agg(part, ' | ')
FROM (
    SELECT quote_literal(term) || ':*' AS part
    FROM unnest(CAST(:prefixes AS text[])) AS term
    UNION ALL
    SELECT '(' || CAST(plainto_tsquery('simple'::regconfig, word) AS text) || ')'
    FROM unnest(CAST(:exact_words AS text[])) AS word
    WHERE numnode(plainto_tsquery('simple'::regconfig, word)) > 0
) AS parts
"""

# The document expression must be EXACTLY the same as the GIN index expression
# in migration 0018; otherwise the index is not used. Ties in score are ordered
# by `ordinal`: otherwise the LIMIT boundary was nondeterministic and the same
# evaluation could give different results when run twice.
KEYWORD_DOCUMENT_SQL = "to_tsvector('simple'::regconfig, rag_search_fold(c.text))"
KEYWORD_SEARCH_SQL = """
SELECT c.ordinal,
       ts_rank_cd(
           to_tsvector('simple'::regconfig, rag_search_fold(c.text)),
           CAST(:tsquery AS tsquery)
       ) AS rank
FROM rag_chunks AS c
WHERE c.corpus_id = :corpus_id
  AND to_tsvector('simple'::regconfig, rag_search_fold(c.text)) @@ CAST(:tsquery AS tsquery)
ORDER BY rank DESC, c.ordinal
LIMIT :top_k
"""


async def compile_keyword_query(session: AsyncSession, query: str) -> str | None:
    """tsquery equivalent of the user query (canonical text); None if there are no terms."""
    parsed = parse_keyword_query(query)
    if parsed.is_empty():
        return None
    compiled: str | None = (
        await session.execute(
            sql_text(KEYWORD_QUERY_SQL),
            {"prefixes": list(parsed.prefixes), "exact_words": list(parsed.exact_words)},
        )
    ).scalar_one_or_none()
    return str(compiled) if compiled else None


async def keyword_search(
    session: AsyncSession, *, corpus_id: uuid.UUID, query: str, top_k: int
) -> list[tuple[int, float]]:
    """Full-text search; returns (ordinal, score).

    An OR query with Turkish letter folding (`rag_search_fold`), question
    words removed and F5 prefixes (see `parse_keyword_query`). Codes and
    numbers are matched exactly.
    """
    tsquery = await compile_keyword_query(session, query)
    if tsquery is None:
        return []
    # Textual SQL carries no column types: (ordinal, ts_rank).
    rows: Sequence[Row[int, float]] = (
        await session.execute(
            sql_text(KEYWORD_SEARCH_SQL),
            {"tsquery": tsquery, "corpus_id": corpus_id, "top_k": int(top_k)},
        )
    ).all()
    return [(int(ordinal), round(float(value), 6)) for ordinal, value in rows]


def reciprocal_rank_fusion(
    rankings: list[list[int]], *, top_k: int, k: int = RRF_K
) -> list[tuple[int, float]]:
    """Merges several rankings into one ranking.

    An item's contribution in each ranking is `1 / (k + rank)`. Because RANKS
    are used rather than scores, systems with different scales (cosine vs
    ts_rank) become comparable.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for position, ordinal in enumerate(ranking, start=1):
            scores[ordinal] = scores.get(ordinal, 0.0) + 1.0 / (k + position)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [(ordinal, round(score, 6)) for ordinal, score in ordered[:top_k]]


async def hybrid_search(
    session: AsyncSession,
    *,
    index_id: uuid.UUID,
    corpus_id: uuid.UUID,
    query_vector: list[float],
    query_text: str,
    top_k: int,
) -> list[tuple[int, float]]:
    """Merge of semantic + keyword search with RRF.

    Semantic search alone loses on queries where the word itself matters;
    keyword search alone misses synonyms. The two work together.

    Twice `top_k` is pulled from each side: in the fusion some items rise
    from lower ranks, and a narrow window would cut them off.
    """
    window = top_k * 2
    semantic = await search(session, index_id=index_id, query_vector=query_vector, top_k=window)
    lexical = await keyword_search(session, corpus_id=corpus_id, query=query_text, top_k=window)
    return reciprocal_rank_fusion(
        [[ordinal for ordinal, _ in semantic], [ordinal for ordinal, _ in lexical]],
        top_k=top_k,
    )


# --- Query set ---------------------------------------------------------------


def validate_queries(queries: list[dict[str, Any]], *, chunk_count: int) -> list[dict[str, Any]]:
    """Validates the query set.

    The most common mistake is referring to a chunk ordinal that does not
    exist; this silently produces zero recall and the model is thought to be bad.
    """
    if not queries:
        raise ValidationError("The query set cannot be empty.", code="empty_query_set")

    cleaned: list[dict[str, Any]] = []
    for position, entry in enumerate(queries, start=1):
        text = str(entry.get("query", "")).strip()
        if not text:
            raise ValidationError(f"Query {position} is empty.", code="empty_query")

        raw = entry.get("relevant_chunk_ordinals") or []
        if not isinstance(raw, list):
            raise ValidationError(
                f"Query {position}: 'relevant_chunk_ordinals' must be a list.",
                code="invalid_relevant",
            )
        ordinals = sorted({int(value) for value in raw})
        out_of_range = [o for o in ordinals if o < 0 or o >= chunk_count]
        if out_of_range:
            raise ValidationError(
                f"Query {position} refers to chunks that do not exist: {out_of_range}. "
                f"The corpus has {chunk_count} chunks.",
                code="ordinal_out_of_range",
            )
        reference = str(entry.get("reference_answer") or "").strip()
        cleaned.append(
            {
                "query": text,
                "relevant_chunk_ordinals": ordinals,
                "note": (str(entry["note"]).strip() if entry.get("note") else None),
                # In end-to-end measurement the answer is scored against this; empty: not scored.
                "reference_answer": reference or None,
            }
        )
    return cleaned


async def create_query_set(
    session: AsyncSession,
    *,
    corpus_id: uuid.UUID,
    name: str,
    description: str | None,
    queries: list[dict[str, Any]],
    user_id: uuid.UUID | None,
) -> RagQuerySet:
    corpus = await get_corpus(session, corpus_id)
    cleaned = validate_queries(queries, chunk_count=corpus.chunk_count)

    duplicate = (
        await session.execute(
            select(RagQuerySet).where(RagQuerySet.corpus_id == corpus_id, RagQuerySet.name == name)
        )
    ).scalar_one_or_none()
    if duplicate is not None:
        raise ConflictError("A query set with this name already exists.", code="query_set_exists")

    query_set = RagQuerySet(
        corpus_id=corpus_id,
        name=name,
        description=description,
        query_count=len(cleaned),
        queries_json=cleaned,
        created_by_id=user_id,
    )
    session.add(query_set)
    await session.flush()
    return query_set


# --- Evaluation --------------------------------------------------------------


async def create_evaluation(
    session: AsyncSession,
    *,
    project_id: uuid.UUID,
    index_id: uuid.UUID,
    query_set_id: uuid.UUID,
    top_k: int,
    retrieval_mode: str,
    rerank_top_n: int | None,
    reranker_model_version_id: uuid.UUID | None,
    reranker_model_ref: str | None,
    user_id: uuid.UUID | None,
    inference_session_id: uuid.UUID | None = None,
    generation: dict[str, Any] | None = None,
) -> RagEvaluation:
    index = (
        await session.execute(select(RagIndex).where(RagIndex.id == index_id))
    ).scalar_one_or_none()
    if index is None:
        raise NotFoundError("Index not found.")
    if index.status != "ready":
        raise ConflictError(
            f"The index is not ready (status: {index.status}). Finish indexing first.",
            code="index_not_ready",
        )

    query_set = (
        await session.execute(select(RagQuerySet).where(RagQuerySet.id == query_set_id))
    ).scalar_one_or_none()
    if query_set is None:
        raise NotFoundError("Query set not found.")
    if query_set.corpus_id != index.corpus_id:
        raise ValidationError(
            "The query set and the index must belong to the same corpus; otherwise "
            "the chunk ordinals point at different chunks.",
            code="corpus_mismatch",
        )
    if rerank_top_n is not None and rerank_top_n < top_k:
        raise ValidationError(
            "The number of candidates to rerank cannot be smaller than the measured k.",
            code="invalid_rerank_top_n",
        )

    if inference_session_id is not None:
        from app.models.inference import InferenceSession
        from app.services import inference

        record = await session.get(InferenceSession, inference_session_id)
        if record is None:
            raise NotFoundError("Inference session not found.", code="inference_session_not_found")
        if record.project_id != project_id:
            raise ValidationError(
                "The session that generates the answers must be in this project.",
                code="target_project_mismatch",
            )
        inference.require_ready(record)
        inference.require_engine(record, pooling=False)
        if generation and int(generation.get("context_top_n") or 0) > top_k:
            raise ValidationError(
                "The number of chunks put in the context cannot exceed the number of "
                "retrieved chunks (top_k).",
                code="invalid_context_top_n",
            )

    evaluation = RagEvaluation(
        project_id=project_id,
        index_id=index_id,
        query_set_id=query_set_id,
        reranker_model_version_id=reranker_model_version_id,
        reranker_model_ref=reranker_model_ref,
        top_k=top_k,
        retrieval_mode=retrieval_mode,
        rerank_top_n=rerank_top_n,
        inference_session_id=inference_session_id,
        generation_json=dict(generation or {}) if inference_session_id else {},
        status="queued",
        created_by_id=user_id,
    )
    session.add(evaluation)
    await session.flush()
    return evaluation


# --- Cancellation and execution lane -------------------------------------------

# Finished record: cannot be cancelled.
INDEX_TERMINAL = frozenset({"ready", "failed", "cancelled"})
EVALUATION_TERMINAL = frozenset({"completed", "failed", "cancelled"})


def request_index_cancel(index: RagIndex) -> bool:
    """Indexing cancel request; returns whether it was running.

    A queued record becomes `cancelled` right away. A running one is shut down
    by the executor: it sees the request and stops the container; half-written
    vectors are not written, the index's previous vectors are not deleted
    (`workers/rag_runner.py`).
    """
    if index.status in INDEX_TERMINAL:
        raise ConflictError("Indexing has already finished.", code="rag_terminal")
    index.cancel_requested_at = utcnow()
    if index.status == "running":
        return True
    mark_index_cancelled(index)
    return False


def mark_index_cancelled(index: RagIndex) -> None:
    index.status = "cancelled"
    index.error_message = "Indexing was cancelled by the user."
    index.finished_at = utcnow()


def request_evaluation_cancel(evaluation: RagEvaluation) -> bool:
    """RAG evaluation cancel request; returns whether it was running."""
    if evaluation.status in EVALUATION_TERMINAL:
        raise ConflictError("The evaluation has already finished.", code="rag_terminal")
    evaluation.cancel_requested_at = utcnow()
    if evaluation.status == "running":
        return True
    mark_evaluation_cancelled(evaluation)
    return False


def mark_evaluation_cancelled(evaluation: RagEvaluation) -> None:
    evaluation.status = "cancelled"
    evaluation.error_message = "Retrieval evaluation was cancelled by the user."
    evaluation.finished_at = utcnow()


async def gpu_lane_busy(session: AsyncSession) -> bool:
    """Whether any job holds or waits for the GPU.

    The GPU lane is busy if there is training, model evaluation, a GPU export
    or an open inference session (it holds its memory share).
    """
    from app.models.enums import ExportStatus, JobStatus
    from app.models.evaluation import EvaluationRun
    from app.models.inference import InferenceSession
    from app.models.outputs import ExportJob
    from app.models.training import TrainingJob
    from app.services import inference
    from app.services.exports import GPU_TARGETS

    checks = (
        select(TrainingJob.id).where(
            TrainingJob.status.in_(
                [str(JobStatus.QUEUED), str(JobStatus.PREPARING), str(JobStatus.RUNNING)]
            )
        ),
        select(EvaluationRun.id).where(EvaluationRun.status.in_(["queued", "running"])),
        select(ExportJob.id).where(
            ExportJob.status.in_(
                [str(ExportStatus.QUEUED), str(ExportStatus.PREPARING), str(ExportStatus.RUNNING)]
            ),
            ExportJob.target.in_([str(target) for target in GPU_TARGETS]),
        ),
        select(InferenceSession.id).where(InferenceSession.status.in_(sorted(inference.ACTIVE))),
    )
    for query in checks:
        if (await session.execute(query.limit(1))).first() is not None:
            return True
    return False


async def rag_queue(session: AsyncSession) -> tuple[str, str]:
    """The RAG job's queue and the reason for the choice.

    Reasons: `single_lane` (unified memory: every container job is in the GPU
    queue), `configured_cpu`, `no_cuda`, `configured_gpu`, `gpu_idle`,
    `gpu_busy`. A RAG container in the GPU queue gets a GPU
    (`workers/rag_runner.py`).
    """
    from app.core.config import settings
    from app.services.nodes import current_node
    from app.services.queue import QUEUE_CPU, QUEUE_GPU

    if settings.unified_memory_single_lane:
        return QUEUE_GPU, "single_lane"
    if settings.rag_device == "cpu":
        return QUEUE_CPU, "configured_cpu"
    node = await current_node(session)
    if node is None or str(node.backend or "") != "cuda":
        return QUEUE_CPU, "no_cuda"
    if settings.rag_device == "gpu":
        return QUEUE_GPU, "configured_gpu"
    if await gpu_lane_busy(session):
        return QUEUE_CPU, "gpu_busy"
    return QUEUE_GPU, "gpu_idle"
