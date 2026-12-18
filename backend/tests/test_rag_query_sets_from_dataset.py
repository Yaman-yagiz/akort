"""Query set from dataset columns: relevance is built from the question's source text.

Legal dataset: 13,954 questions, 240 law texts (`context`). Preparing relevance
labels by hand was practically impossible; the API asked for the relevant chunk numbers
by hand.
"""

from __future__ import annotations

import pytest
from app.core.errors import ValidationError
from app.services import rag
from app.services.rag_query_sets import (
    CorpusChunkRef,
    build_queries,
    document_ordinals,
    normalize,
)

ANAYASA = "BASLANGIC  Turk Vatani ve Milletinin ebedi varligini... " * 20
TCK = "Ceza Kanununun amaci; kisi hak ve ozgurluklerini korumaktir. " * 30
CORPUS = [
    {"text": ANAYASA, "kaynak": "Anayasa"},
    {"text": TCK, "kaynak": "Turk Ceza Kanunu"},
]


def _chunks(rows: list[dict[str, str]]) -> list[CorpusChunkRef]:
    built = rag.build_chunks(
        rows, text_field="text", chunk_size=400, overlap=40, context_fields=["kaynak"]
    )
    return [CorpusChunkRef(c.ordinal, c.source_row, c.text, c.context) for c in built]


def test_a_question_is_relevant_to_every_chunk_of_its_source_text() -> None:
    chunks = _chunks(CORPUS)
    documents = document_ordinals(CORPUS, chunks, text_field="text")
    anayasa = [c.ordinal for c in chunks if c.source_row == 0]
    tck = [c.ordinal for c in chunks if c.source_row == 1]
    assert len(anayasa) > 1 and len(tck) > 1

    rows = [
        # The source text may also be in the validator's extra field (`__meta__`).
        {"instruction": "Anayasa neyi amaclar?", "output": "Ebedi varligi.", "context": ANAYASA},
        {
            "instruction": "TCK'nin amaci nedir?",
            "output": "Hak ve ozgurlukleri korumak.",
            "__meta__": {"context": "  " + TCK.replace(" ", "  ")},  # different whitespace
        },
        {"instruction": "Baska kanun?", "output": "-", "context": "Korpusta olmayan metin"},
        {"instruction": "", "output": "-", "context": ANAYASA},
    ]
    queries, stats = build_queries(
        rows, documents, query_field="instruction", source_field="context", reference_field="output"
    )
    assert [q["relevant_chunk_ordinals"] for q in queries] == [anayasa, tck]
    assert queries[0]["reference_answer"] == "Ebedi varligi."
    assert stats.to_dict() | {"unmatched_examples": []} == {
        "rows": 4,
        "matched": 2,
        "unmatched": 1,
        "empty": 1,
        "used": 2,
        "documents": 2,
        "oversized": 0,
        "unmatched_examples": [],
    }
    assert stats.unmatched_examples == ["Korpusta olmayan metin"]


def test_more_matches_than_the_limit_are_sampled_stably() -> None:
    documents = {normalize(ANAYASA): [0, 1]}
    rows = [{"q": f"soru {i}", "c": ANAYASA} for i in range(50)]
    first, stats = build_queries(
        rows, documents, query_field="q", source_field="c", reference_field=None, limit=10
    )
    again, _ = build_queries(
        rows, documents, query_field="q", source_field="c", reference_field=None, limit=10
    )
    assert len(first) == 10 and first == again
    assert stats.matched == 50 and stats.used == 10
    assert "reference_answer" not in first[0]


def test_a_corpus_whose_rows_no_longer_match_its_chunks_is_refused() -> None:
    """The chunk -> row mapping relies on row order; if it does not hold, no wrong label is made."""
    chunks = _chunks(CORPUS)
    with pytest.raises(ValidationError) as caught:
        document_ordinals(list(reversed(CORPUS)), chunks, text_field="text")
    assert caught.value.code == "corpus_rows_mismatch"


def test_a_document_split_into_too_many_chunks_is_skipped_not_truncated() -> None:
    documents = {normalize(TCK): list(range(250))}
    queries, stats = build_queries(
        [{"q": "soru", "c": TCK}],
        documents,
        query_field="q",
        source_field="c",
        reference_field=None,
    )
    assert queries == [] and stats.oversized == 1
