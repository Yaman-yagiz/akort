"""Retrieval evaluation (ADR-0012).

The most important of these tests are the metric tests: if `recall@5` is
computed wrongly, the user thinks fine-tuning helped, or the opposite.
The expected values were computed BY HAND and shown in the comments.
"""

from __future__ import annotations

import re

import pytest
from app.core.errors import ValidationError
from app.services.rag import (
    QueryOutcome,
    build_chunks,
    compare_metrics,
    retrieval_metrics,
    split_text,
    validate_queries,
)

# --- Chunking ---------------------------------------------------------------


def test_short_text_is_one_chunk() -> None:
    assert split_text("Kisa bir cumle.", chunk_size=512, overlap=64) == ["Kisa bir cumle."]


def test_empty_text_yields_nothing() -> None:
    assert split_text("   \n  ", chunk_size=512, overlap=64) == []


def test_split_prefers_sentence_boundaries() -> None:
    """Splitting mid-sentence makes the chunk embedding meaningless."""
    text = " ".join(f"Bu {index}. cumledir ve yeterince uzundur." for index in range(20))
    chunks = split_text(text, chunk_size=120, overlap=20)
    assert len(chunks) > 1
    # No chunk may cut a sentence in the middle.
    for chunk in chunks[:-1]:
        assert chunk.rstrip().endswith(".") or chunk.rstrip().endswith("uzundur")


def test_oversized_sentence_is_split_by_characters() -> None:
    """Without a sentence boundary splitting must still happen, with no endless chunks."""
    text = "a" * 1000
    chunks = split_text(text, chunk_size=100, overlap=10)
    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert "".join(chunks).count("a") >= 1000  # >= because of the overlap


def test_overlap_carries_context_forward() -> None:
    text = " ".join(f"Cumle {index} burada." for index in range(40))
    with_overlap = split_text(text, chunk_size=150, overlap=50)
    without = split_text(text, chunk_size=150, overlap=0)
    # Overlap increases the chunk count or leaves it equal, never reduces it.
    assert len(with_overlap) >= len(without)


def test_build_chunks_tracks_source_row() -> None:
    rows = [{"text": "Birinci belge. " * 30}, {"text": "Ikinci belge."}, {"other": "atlanir"}]
    chunks = build_chunks(rows, text_field="text", chunk_size=120, overlap=20)
    assert {chunk.source_row for chunk in chunks} == {0, 1}
    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.token_estimate > 0 for chunk in chunks)


# --- Metrics ----------------------------------------------------------------


def test_metrics_match_hand_computed_values() -> None:
    """Expected values computed by hand.

    Query A: relevant = {1, 7}, retrieved = [1, 3, 5, 7, 9]
      recall@5    = 2/2 = 1.0        precision@5 = 2/5 = 0.4
      mrr@5       = 1/1 = 1.0        hit@5       = 1
      ndcg@5: DCG = 1/log2(2) + 1/log2(5) = 1.0 + 0.430677 = 1.430677
              IDCG = 1/log2(2) + 1/log2(3) = 1.0 + 0.630930 = 1.630930
              -> 1.430677 / 1.630930 = 0.877216
    Query B: relevant = {2}, retrieved = [4, 6, 2, 8, 0]
      recall@5    = 1/1 = 1.0        precision@5 = 1/5 = 0.2
      mrr@5       = 1/3 = 0.333333   hit@5       = 1
      ndcg@5: DCG = 1/log2(4) = 0.5  IDCG = 1.0   -> 0.5

    Mean: recall 1.0, precision 0.3, mrr 0.666667,
          ndcg = (0.877216 + 0.5) / 2 = 0.688608
    """
    outcomes = [
        QueryOutcome(query="A", relevant={1, 7}, retrieved=[1, 3, 5, 7, 9]),
        QueryOutcome(query="B", relevant={2}, retrieved=[4, 6, 2, 8, 0]),
    ]
    metrics = retrieval_metrics(outcomes, [5])
    assert metrics["recall@5"] == 1.0
    assert metrics["precision@5"] == pytest.approx(0.3)
    assert metrics["mrr@5"] == pytest.approx(0.666667, abs=1e-5)
    assert metrics["hit_rate@5"] == 1.0
    assert metrics["ndcg@5"] == pytest.approx(0.688608, abs=1e-5)
    assert metrics["evaluated_queries"] == 2.0


def test_smaller_k_reduces_recall_when_hit_is_late() -> None:
    outcomes = [QueryOutcome(query="B", relevant={2}, retrieved=[4, 6, 2, 8, 0])]
    metrics = retrieval_metrics(outcomes, [1, 3, 5])
    assert metrics["recall@1"] == 0.0
    assert metrics["recall@3"] == 1.0
    assert metrics["mrr@1"] == 0.0
    assert metrics["mrr@3"] == pytest.approx(1 / 3, abs=1e-6)


def test_queries_without_relevant_docs_are_skipped_not_zeroed() -> None:
    """For a query with no relevant document, recall is UNDEFINED.

    Counting it as zero unfairly lowers the mean and makes the model look worse
    than it is.
    """
    outcomes = [
        QueryOutcome(query="A", relevant={1}, retrieved=[1, 2, 3]),
        QueryOutcome(query="etiketsiz", relevant=set(), retrieved=[9, 8, 7]),
    ]
    metrics = retrieval_metrics(outcomes, [3])
    assert metrics["evaluated_queries"] == 1.0
    assert metrics["recall@3"] == 1.0


def test_no_usable_queries_returns_empty_not_zeros() -> None:
    """An empty result is more honest than saying 'everything is zero'."""
    outcomes = [QueryOutcome(query="x", relevant=set(), retrieved=[1])]
    assert retrieval_metrics(outcomes, [5]) == {}


def test_perfect_ranking_scores_one() -> None:
    outcomes = [QueryOutcome(query="A", relevant={0, 1}, retrieved=[0, 1, 2, 3, 4])]
    metrics = retrieval_metrics(outcomes, [2])
    assert metrics["recall@2"] == 1.0
    assert metrics["precision@2"] == 1.0
    assert metrics["ndcg@2"] == 1.0
    assert metrics["mrr@2"] == 1.0


def test_comparison_reports_delta_and_relative_change() -> None:
    baseline = {"recall@5": 0.5, "ndcg@5": 0.4, "evaluated_queries": 10.0}
    candidate = {"recall@5": 0.75, "ndcg@5": 0.4, "evaluated_queries": 10.0}
    comparison = compare_metrics(baseline, candidate)
    assert comparison["recall@5"]["delta"] == pytest.approx(0.25)
    assert comparison["recall@5"]["relative"] == pytest.approx(0.5)
    assert comparison["ndcg@5"]["delta"] == 0.0
    # The query count is not a metric; it is not part of the comparison.
    assert "evaluated_queries" not in comparison


def test_comparison_ignores_metrics_missing_from_baseline() -> None:
    comparison = compare_metrics({"recall@5": 0.5}, {"recall@5": 0.6, "recall@10": 0.9})
    assert set(comparison) == {"recall@5"}


def test_comparison_includes_answer_scores_and_skips_nested_blocks() -> None:
    """In an end-to-end measurement `answers` is a nested block; only its scores are compared."""
    baseline = {
        "recall@5": 0.5,
        "answers": {"answer_rouge_l": 0.4, "answer_exact_match": 0.0, "model": "a"},
    }
    candidate = {
        "recall@5": 0.5,
        "answers": {"answer_rouge_l": 0.5, "answer_exact_match": None, "latency_ms_p50": 9.0},
    }
    comparison = compare_metrics(baseline, candidate)
    assert set(comparison) == {"recall@5", "answer_rouge_l"}
    assert comparison["answer_rouge_l"]["delta"] == pytest.approx(0.1)
    # Two measurements where only one has answers: no answer row, and no error.
    assert set(compare_metrics({"recall@5": 0.5}, candidate)) == {"recall@5"}


# --- Query set validation ---------------------------------------------------


def test_valid_query_set_is_normalised() -> None:
    cleaned = validate_queries(
        [{"query": "  ssh saldirisi  ", "relevant_chunk_ordinals": [3, 1, 1]}],
        chunk_count=10,
    )
    assert cleaned[0]["query"] == "ssh saldirisi"
    # Duplicates are removed and sorted.
    assert cleaned[0]["relevant_chunk_ordinals"] == [1, 3]
    assert cleaned[0]["note"] is None
    assert cleaned[0]["reference_answer"] is None


def test_reference_answers_survive_normalisation() -> None:
    """Found in a live run: the reference answer was dropped, end-to-end never scored."""
    cleaned = validate_queries(
        [
            {"query": "q1", "relevant_chunk_ordinals": [0], "reference_answer": "  Ankara "},
            {"query": "q2", "relevant_chunk_ordinals": [1], "reference_answer": "   "},
        ],
        chunk_count=5,
    )
    assert [row["reference_answer"] for row in cleaned] == ["Ankara", None]


def test_out_of_range_ordinal_is_refused() -> None:
    """The most common mistake: citing a chunk that does not exist. Silently yields zero recall."""
    with pytest.raises(ValidationError, match="do not exist"):
        validate_queries([{"query": "x", "relevant_chunk_ordinals": [99]}], chunk_count=10)


def test_negative_ordinal_is_refused() -> None:
    with pytest.raises(ValidationError):
        validate_queries([{"query": "x", "relevant_chunk_ordinals": [-1]}], chunk_count=10)


def test_empty_query_text_is_refused() -> None:
    with pytest.raises(ValidationError, match="is empty"):
        validate_queries([{"query": "   ", "relevant_chunk_ordinals": [0]}], chunk_count=10)


def test_empty_query_set_is_refused() -> None:
    with pytest.raises(ValidationError, match="cannot be empty"):
        validate_queries([], chunk_count=10)


def test_query_without_relevant_docs_is_allowed() -> None:
    """An unlabelled query is accepted; it is skipped in the metric calculation."""
    cleaned = validate_queries([{"query": "henuz etiketlenmedi"}], chunk_count=10)
    assert cleaned[0]["relevant_chunk_ordinals"] == []


# --- Enqueueing --------------------------------------------------------------


def test_enqueue_is_called_with_the_right_argument_order() -> None:
    """`enqueue(function, *args, queue=...)` - the queue is NOT the FIRST argument.

    The first version passed the queue name as the first argument; arq took it
    for the function name, enqueued a job named "cpu" and no worker ever picked
    it up. The job vanished silently; the index stayed `pending` forever.
    No error was logged either.
    """
    import inspect

    from app.api.v1 import rag as rag_api

    source = inspect.getsource(rag_api)
    assert 'enqueue("build_rag_index"' in source
    assert 'enqueue("run_rag_evaluation"' in source
    assert "enqueue(QUEUE_CPU" not in source, "the queue name was passed as the first argument"


def test_every_enqueue_call_names_its_queue() -> None:
    """The queue default is GPU; CPU jobs must state it explicitly.

    A simple regex stops at the parenthesis inside `str(index.id)`; so the check
    is done line by line.
    """
    import inspect

    from app.api.v1 import rag as rag_api

    lines = [line for line in inspect.getsource(rag_api).splitlines() if "enqueue(" in line]
    assert lines, "no enqueue call was found"
    for line in lines:
        assert "queue=" in line, f"no queue given: {line.strip()}"


# --- Vector dimension -------------------------------------------------------


def test_padding_preserves_cosine_similarity_exactly() -> None:
    """Zero padding must preserve cosine EXACTLY.

    The pgvector column has a fixed dimension; a 384-dimensional model can only
    be written to a 1536 column by padding. If this broke similarity, the whole
    measurement would be meaningless.
    """
    import math
    import random

    from app.services.rag import pad_vector

    rng = random.Random(7)
    for dimensions in (8, 64, 384, 768):
        a = [rng.gauss(0, 1) for _ in range(dimensions)]
        b = [rng.gauss(0, 1) for _ in range(dimensions)]

        def cosine(x: list[float], y: list[float]) -> float:
            dot = sum(p * q for p, q in zip(x, y, strict=True))
            return dot / (math.sqrt(sum(p * p for p in x)) * math.sqrt(sum(q * q for q in y)))

        before = cosine(a, b)
        after = cosine(pad_vector(a), pad_vector(b))
        assert after == pytest.approx(before, abs=1e-12), dimensions


def test_padding_reaches_the_column_width() -> None:
    from app.models.rag import MAX_EMBEDDING_DIM
    from app.services.rag import pad_vector

    assert len(pad_vector([1.0, 2.0, 3.0])) == MAX_EMBEDDING_DIM
    assert pad_vector([1.0, 2.0, 3.0])[:3] == [1.0, 2.0, 3.0]
    assert set(pad_vector([1.0])[1:]) == {0.0}


def test_already_sized_vector_is_returned_unchanged() -> None:
    from app.models.rag import MAX_EMBEDDING_DIM
    from app.services.rag import pad_vector

    vector = [0.5] * MAX_EMBEDDING_DIM
    assert pad_vector(vector) is vector


def test_oversized_vector_is_refused() -> None:
    """Silently truncating would change the meaning of the vector."""
    from app.models.rag import MAX_EMBEDDING_DIM
    from app.services.rag import pad_vector

    with pytest.raises(ValidationError, match="largest supported"):
        pad_vector([0.1] * (MAX_EMBEDDING_DIM + 1))


# --- Chunking preview -------------------------------------------------------


def test_chunk_preview_reacts_to_chunk_size() -> None:
    """The preview MUST CHANGE when the setting changes.

    The UI had chunk size and overlap boxes, but the preview next to them showed
    the chunks of an already built corpus: the settings did not affect the result
    at all.
    """
    from app.services.rag import preview_chunks

    rows = [{"text": "Cumle bir. " * 80}]
    small = preview_chunks(
        rows, text_field="text", chunk_size=128, chunk_overlap=0, sample_rows=10, preview_chunks=5
    )
    large = preview_chunks(
        rows, text_field="text", chunk_size=1024, chunk_overlap=0, sample_rows=10, preview_chunks=5
    )
    assert small["chunks_from_sample"] > large["chunks_from_sample"]
    assert small["chunk_chars_max"] <= 128
    assert small["chunks"][0]["text"] != large["chunks"][0]["text"]


def test_chunk_preview_persists_nothing() -> None:
    """The preview is a pure calculation: it takes no session and writes no record."""
    import inspect

    from app.services.rag import preview_chunks

    parameters = inspect.signature(preview_chunks).parameters
    assert "session" not in parameters
    assert not inspect.iscoroutinefunction(preview_chunks)


def test_chunk_preview_reports_a_wrong_text_field() -> None:
    """A wrong field name must produce an explicit warning instead of a silent empty corpus."""
    from app.services.rag import preview_chunks

    result = preview_chunks(
        [{"content": "metin"}, {"content": "baska"}],
        text_field="text",
        chunk_size=256,
        chunk_overlap=0,
        sample_rows=10,
        preview_chunks=5,
    )
    assert result["chunks_from_sample"] == 0
    assert result["rows_missing_text_field"] == 2
    assert "text_field_not_found" in result["warnings"]
    assert "content" in result["available_fields"], "the right field name must be shown to the user"


def test_chunk_preview_marks_extrapolated_totals_as_estimates() -> None:
    from app.services.rag import preview_chunks

    rows = [{"text": "Kisa bir cumle."} for _ in range(100)]
    sampled = preview_chunks(
        rows, text_field="text", chunk_size=256, chunk_overlap=0, sample_rows=10, preview_chunks=3
    )
    assert sampled["sampled_rows"] == 10
    assert sampled["is_estimate"] is True
    assert sampled["estimated_total_chunks"] == 100

    full = preview_chunks(
        rows, text_field="text", chunk_size=256, chunk_overlap=0, sample_rows=500, preview_chunks=3
    )
    assert full["is_estimate"] is False
    assert full["estimated_total_chunks"] == full["chunks_from_sample"] == 100


def test_chunk_preview_rejects_overlap_at_or_above_chunk_size() -> None:
    from app.core.errors import ValidationError
    from app.services.rag import preview_chunks

    with pytest.raises(ValidationError):
        preview_chunks(
            [{"text": "x"}],
            text_field="text",
            chunk_size=128,
            chunk_overlap=128,
            sample_rows=10,
            preview_chunks=3,
        )


def test_chunk_preview_warns_on_expensive_overlap() -> None:
    """If the overlap exceeds half the chunk size, the index cost multiplies."""
    from app.services.rag import preview_chunks

    result = preview_chunks(
        [{"text": "Cumle. " * 100}],
        text_field="text",
        chunk_size=256,
        chunk_overlap=200,
        sample_rows=10,
        preview_chunks=3,
    )
    assert "overlap_over_half" in result["warnings"]


# --- Chunking: overlap must carry whole sentences ---------------------------


def test_overlap_carries_whole_sentences_not_character_slices() -> None:
    """A raw character slice started the chunk in the middle of a word.

    Measured: `"uzde 60'i gecerse garanti gecersiz olur. ..."` - the first
    tokens are a meaningless fragment. The embedding model also tries to
    represent this fragment at the start of the chunk.
    """
    from app.services.rag import split_text

    text = (
        "Urun kodu XK-4471 icin garanti suresi 24 aydir. "
        "Bu urun yalnizca kapali alanda kullanilmalidir. "
        "Nem orani yuzde 60'i gecerse garanti gecersiz olur. "
        "Ariza durumunda once seri numarasi kontrol edilmelidir."
    )
    chunks = split_text(text, chunk_size=120, overlap=60)

    assert len(chunks) > 1
    for chunk in chunks[1:]:
        first_word = chunk.split()[0]
        # The carried tail starts with a whole sentence, not mid-word.
        assert first_word in text.split(), f"broken start: {chunk[:40]!r}"


def test_no_chunk_ends_mid_sentence_when_sentences_fit() -> None:
    from app.services.rag import split_text

    text = " ".join(f"Bu {i}. cumledir." for i in range(12))
    for size in (60, 120, 240):
        for chunk in split_text(text, chunk_size=size, overlap=0):
            assert chunk.rstrip().endswith("."), f"size={size}: {chunk!r}"


def test_overlap_smaller_than_a_sentence_is_reported() -> None:
    """Carrying nothing is preferred over carrying half a sentence - but it is NOT SILENT."""
    from app.services.rag import preview_chunks

    long_sentences = " ".join(
        f"Bu cumle oldukca uzundur ve {i} numarali ornegi olusturur burada." for i in range(8)
    )
    result = preview_chunks(
        [{"text": long_sentences}],
        text_field="text",
        chunk_size=120,
        chunk_overlap=8,  # much smaller than a typical sentence
        sample_rows=10,
        preview_chunks=10,
    )
    assert result["overlap_effective_ratio"] < 0.2
    assert "overlap_ineffective" in result["warnings"]


def test_effective_overlap_is_not_reported_as_a_problem() -> None:
    from app.services.rag import preview_chunks

    text = " ".join(f"Kisa {i}. cumle." for i in range(40))
    result = preview_chunks(
        [{"text": text}],
        text_field="text",
        chunk_size=120,
        chunk_overlap=60,
        sample_rows=10,
        preview_chunks=10,
    )
    assert result["overlap_effective_ratio"] > 0.5
    assert "overlap_ineffective" not in result["warnings"]


# --- Hybrid search: RRF ----------------------------------------------------


def test_rrf_ranks_items_found_by_both_systems_first() -> None:
    """An item found by both systems comes before one found by a single system."""
    from app.services.rag import reciprocal_rank_fusion

    semantic = [10, 20, 30]
    lexical = [30, 40, 50]
    fused = reciprocal_rank_fusion([semantic, lexical], top_k=5)

    assert fused[0][0] == 30, "the item in both lists must come first"


def test_rrf_needs_no_score_normalisation() -> None:
    """Cosine similarity and ts_rank are not comparable; RRF uses RANK."""
    import inspect

    from app.services.rag import reciprocal_rank_fusion

    parameters = inspect.signature(reciprocal_rank_fusion).parameters
    assert "rankings" in parameters
    # Takes no scores: only ordered ID lists.
    assert reciprocal_rank_fusion([[1, 2]], top_k=2)[0][0] == 1


def test_rrf_keeps_items_a_narrow_window_would_drop() -> None:
    """Items that rise from lower ranks must be kept."""
    from app.services.rag import reciprocal_rank_fusion

    semantic = [1, 2, 3, 4, 99]
    lexical = [5, 6, 7, 8, 99]
    fused = reciprocal_rank_fusion([semantic, lexical], top_k=3)

    # 99 is 5th in both lists; on its own it is in neither top-3, but
    # the sum of the two contributions lifts it up.
    assert 99 in [ordinal for ordinal, _ in fused]


def test_ordinal_numbers_are_not_sentence_boundaries() -> None:
    """Ordinal numbers are very common in Turkish: "3. madde", "2024. yilinda".

    A period after a digit was taken as a sentence end and chunks were cut
    MID-SENTENCE - exactly the bug the text describes.
    """
    from app.services.rag import split_text

    text = (
        "Sozlesmenin 3. maddesi acikca boyle diyor. "
        "2024. yilinda yururluge girdi. "
        "Bu 2. istisna yalnizca kapali alanda gecerlidir."
    )
    chunks = split_text(text, chunk_size=1000, overlap=0)
    assert chunks == [text.strip()], "must fit in one chunk, not be split"

    parts = split_text(text, chunk_size=60, overlap=0)
    for part in parts:
        # No chunk may end with an ordinal number ("... bir 2.").
        assert not re.search(r"\b\d+\.$", part.strip()), part


def test_overlap_measurement_is_positional_not_content_search() -> None:
    """In repetitive text, no overlap must be reported when there is NO overlap."""
    from app.services.rag import Chunk, measure_document_overlap

    def chunks(*bodies: str, rows: tuple[int, ...] | None = None) -> list[Chunk]:
        return [
            Chunk(
                ordinal=i,
                text=f"[baglam] {b}",
                source_row=(rows or (0,) * len(bodies))[i],
                token_estimate=1,
                context="[baglam]",
                body=b,
            )
            for i, b in enumerate(bodies)
        ]

    repeated = "Ayni cumle tekrar ediyor burada."
    # Consecutive chunks contain the same sentence, but one is not the
    # CONTINUATION of the other: no overlap.
    assert measure_document_overlap(chunks(f"A. {repeated}", f"B. {repeated}")) == (0.0, 1)
    # Real overlap: the second chunk starts with the end of the first. The body
    # is compared, not the context prefix (the prefix starts every chunk).
    real = chunks("bir iki uc dort bes alti", "dort bes alti yedi sekiz")
    assert measure_document_overlap(real) == (1.0, 1)
    # Boundaries between different documents do not count.
    assert measure_document_overlap(
        chunks("bir iki uc dort bes alti", "dort bes alti yedi sekiz", rows=(0, 1))
    ) == (0.0, 0)


# --- Parent context ---------------------------------------------------------

DOCUMENT = (
    "CVE-2024-3094 - nginx bileseninde kullanildiktan sonra serbest birakma\n"
    "\n"
    "Etki: Kimligi dogrulanmamis bir saldirgan uzaktan kod calistirabilir. "
    "Zafiyet 2.6.x surumlerini etkiler. Yama en kisa surede uygulanmalidir.\n"
    "\n"
    "Azaltma: Etkilenen modulu devre disi birakin ve alternatif "
    "yapilandirmaya gecin. Erisimi guvenilir aglarla sinirlandirin."
)


def test_chunks_lose_their_document_identity_without_context() -> None:
    """Evidence of the problem: the second chunk does NOT SAY what it is about."""
    from app.services.rag import build_chunks

    chunks = build_chunks([{"text": DOCUMENT}], text_field="text", chunk_size=160, overlap=0)
    assert len(chunks) > 1
    assert "CVE-2024-3094" not in chunks[-1].text


def test_heading_context_makes_every_chunk_self_describing() -> None:
    from app.services.rag import build_chunks

    chunks = build_chunks(
        [{"text": DOCUMENT}],
        text_field="text",
        chunk_size=400,
        overlap=0,
        context_from_heading=True,
    )
    assert len(chunks) > 1
    assert all("CVE-2024-3094" in chunk.text for chunk in chunks)


def test_explicit_fields_are_used_when_the_dataset_has_them() -> None:
    """`title`/`section` are common in HF datasets."""
    from app.services.rag import build_chunks

    row = {"body": "Garanti suresi 24 aydir. Kapali alanda kullanilmalidir.", "title": "XK-4471"}
    chunks = build_chunks(
        [row], text_field="body", chunk_size=200, overlap=0, context_fields=["title"]
    )
    assert chunks[0].context == "XK-4471"
    assert chunks[0].text.startswith("XK-4471")


def test_context_is_not_duplicated_on_the_first_chunk() -> None:
    """The first chunk already starts with the title; it is not added twice."""
    from app.services.rag import build_chunks

    chunks = build_chunks(
        [{"text": DOCUMENT}],
        text_field="text",
        chunk_size=400,
        overlap=0,
        context_from_heading=True,
    )
    assert chunks[0].text.count("CVE-2024-3094") == 1


def test_context_is_charged_against_the_chunk_budget() -> None:
    """The prefix takes room from the chunk budget; the configured size is not exceeded."""
    from app.services.rag import build_chunks

    size = 200
    chunks = build_chunks(
        [{"text": DOCUMENT}],
        text_field="text",
        chunk_size=size,
        overlap=0,
        context_from_heading=True,
    )
    # The budget holds apart from the rounding margin to a sentence boundary.
    for chunk in chunks:
        assert len(chunk.text) <= size + len(chunk.context or "") + 2


def test_a_paragraph_is_not_mistaken_for_a_heading() -> None:
    """If the first line is very long it is not a title; no wrong context is added."""
    from app.services.rag import derive_heading

    assert derive_heading("Kisa baslik\n\ngovde") == "Kisa baslik"
    assert derive_heading("x" * 400 + "\n\ngovde") == ""
    assert derive_heading("   \n\nIkinci satir baslik\n") == "Ikinci satir baslik"


def test_datasets_without_context_behave_exactly_as_before() -> None:
    """With context off and no field, the behaviour does NOT CHANGE."""
    from app.services.rag import build_chunks

    plain = build_chunks([{"text": DOCUMENT}], text_field="text", chunk_size=160, overlap=0)
    empty_context = build_chunks(
        [{"text": DOCUMENT}],
        text_field="text",
        chunk_size=160,
        overlap=0,
        context_fields=["olmayan_alan"],
    )
    assert [c.text for c in plain] == [c.text for c in empty_context]


def test_dominant_context_is_reported() -> None:
    """When the same prefix repeats across many chunks, the embeddings converge.

    Measured: adding the title dropped semantic nDCG from 0.166 to 0.067.
    The user must see this risk in the PREVIEW.
    """
    from app.services.rag import preview_chunks

    long_heading = "Cok uzun bir belge basligi burada yer aliyor"
    body = " ".join(f"Kisa {i}. cumle." for i in range(40))
    result = preview_chunks(
        [{"text": f"{long_heading}\n\n{body}"}],
        text_field="text",
        chunk_size=130,
        chunk_overlap=0,
        sample_rows=5,
        preview_chunks=10,
        context_from_heading=True,
    )
    assert result["context_ratio"] > 0.3
    assert "context_dominates" in result["warnings"]


def test_context_requested_but_not_applied_is_reported() -> None:
    """If the title does not fit the chunk budget, no context is added - NOT SILENTLY."""
    from app.services.rag import preview_chunks

    heading = "Bu baslik parca butcesine sigmayacak kadar uzundur ve elenir"
    body = " ".join(f"Kisa {i}. cumle." for i in range(20))
    result = preview_chunks(
        [{"text": f"{heading}\n\n{body}"}],
        text_field="text",
        chunk_size=120,  # context limit 48 < title
        chunk_overlap=0,
        sample_rows=5,
        preview_chunks=5,
        context_from_heading=True,
    )
    assert result["context_ratio"] == 0.0
    assert "context_not_applied" in result["warnings"]


def test_vector_wider_than_the_column_is_rejected_with_a_clear_error() -> None:
    """An embedding wider than 1536 (for example a 1600-dimensional model) is not silently cut.

    In the live test this was measured with a local model loaded from a host path;
    since host paths are no longer accepted, the rule is verified here.
    """
    from app.core.errors import ValidationError
    from app.models.rag import MAX_EMBEDDING_DIM
    from app.services.rag import pad_vector

    with pytest.raises(ValidationError) as caught:
        pad_vector([0.1] * (MAX_EMBEDDING_DIM + 64))
    assert caught.value.code == "embedding_too_large"
    assert str(MAX_EMBEDDING_DIM + 64) in caught.value.message
