"""Retrieval degerlendirmesi (ADR-0012).

Bu testlerin en onemlisi metrik testleridir: `recall@5` yanlis
hesaplanirsa kullanici ince ayarin ise yaradigini sanir ya da tersi.
Beklenen degerler ELLE hesaplandi ve yorumda gosterildi.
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

# --- Parcalama --------------------------------------------------------------


def test_short_text_is_one_chunk() -> None:
    assert split_text("Kisa bir cumle.", chunk_size=512, overlap=64) == ["Kisa bir cumle."]


def test_empty_text_yields_nothing() -> None:
    assert split_text("   \n  ", chunk_size=512, overlap=64) == []


def test_split_prefers_sentence_boundaries() -> None:
    """Cumle ortasindan bolmek parcanin gommesini anlamsizlastirir."""
    text = " ".join(f"Bu {index}. cumledir ve yeterince uzundur." for index in range(20))
    chunks = split_text(text, chunk_size=120, overlap=20)
    assert len(chunks) > 1
    # Hicbir parca bir cumleyi ortasindan kesmemis olmali.
    for chunk in chunks[:-1]:
        assert chunk.rstrip().endswith(".") or chunk.rstrip().endswith("uzundur")


def test_oversized_sentence_is_split_by_characters() -> None:
    """Cumle siniri yoksa bolme yine de yapilmali, sonsuz parca olmamali."""
    text = "a" * 1000
    chunks = split_text(text, chunk_size=100, overlap=10)
    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert "".join(chunks).count("a") >= 1000  # cakisma yuzunden >=


def test_overlap_carries_context_forward() -> None:
    text = " ".join(f"Cumle {index} burada." for index in range(40))
    with_overlap = split_text(text, chunk_size=150, overlap=50)
    without = split_text(text, chunk_size=150, overlap=0)
    # Cakisma parca sayisini artirir veya esit birakir, azaltmaz.
    assert len(with_overlap) >= len(without)


def test_build_chunks_tracks_source_row() -> None:
    rows = [{"text": "Birinci belge. " * 30}, {"text": "Ikinci belge."}, {"other": "atlanir"}]
    chunks = build_chunks(rows, text_field="text", chunk_size=120, overlap=20)
    assert {chunk.source_row for chunk in chunks} == {0, 1}
    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.token_estimate > 0 for chunk in chunks)


# --- Metrikler --------------------------------------------------------------


def test_metrics_match_hand_computed_values() -> None:
    """Elle hesaplanmis beklenen degerler.

    Sorgu A: ilgili = {1, 7}, getirilen = [1, 3, 5, 7, 9]
      recall@5    = 2/2 = 1.0        precision@5 = 2/5 = 0.4
      mrr@5       = 1/1 = 1.0        hit@5       = 1
      ndcg@5: DCG = 1/log2(2) + 1/log2(5) = 1.0 + 0.430677 = 1.430677
              IDCG = 1/log2(2) + 1/log2(3) = 1.0 + 0.630930 = 1.630930
              -> 1.430677 / 1.630930 = 0.877216
    Sorgu B: ilgili = {2}, getirilen = [4, 6, 2, 8, 0]
      recall@5    = 1/1 = 1.0        precision@5 = 1/5 = 0.2
      mrr@5       = 1/3 = 0.333333   hit@5       = 1
      ndcg@5: DCG = 1/log2(4) = 0.5  IDCG = 1.0   -> 0.5

    Ortalama: recall 1.0, precision 0.3, mrr 0.666667,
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
    """Ilgili belgesi olmayan sorgu icin recall TANIMSIZDIR.

    Sifir saymak ortalamayi haksizca dusurur ve modeli oldugundan kotu
    gosterir.
    """
    outcomes = [
        QueryOutcome(query="A", relevant={1}, retrieved=[1, 2, 3]),
        QueryOutcome(query="etiketsiz", relevant=set(), retrieved=[9, 8, 7]),
    ]
    metrics = retrieval_metrics(outcomes, [3])
    assert metrics["evaluated_queries"] == 1.0
    assert metrics["recall@3"] == 1.0


def test_no_usable_queries_returns_empty_not_zeros() -> None:
    """Bos sonuc, 'her sey sifir' demekten daha durusttur."""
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
    # Sorgu sayisi bir metrik degil; karsilastirmaya girmez.
    assert "evaluated_queries" not in comparison


def test_comparison_ignores_metrics_missing_from_baseline() -> None:
    comparison = compare_metrics({"recall@5": 0.5}, {"recall@5": 0.6, "recall@10": 0.9})
    assert set(comparison) == {"recall@5"}


def test_comparison_includes_answer_scores_and_skips_nested_blocks() -> None:
    """Uctan uca olcumde `answers` ic ice bir bloktur; yalnizca puanlari karsilastirilir."""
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
    # Yalnizca birinde yanit olan iki olcum: yanit satiri yok, hata da yok.
    assert set(compare_metrics({"recall@5": 0.5}, candidate)) == {"recall@5"}


# --- Sorgu kumesi dogrulamasi ----------------------------------------------


def test_valid_query_set_is_normalised() -> None:
    cleaned = validate_queries(
        [{"query": "  ssh saldirisi  ", "relevant_chunk_ordinals": [3, 1, 1]}],
        chunk_count=10,
    )
    assert cleaned[0]["query"] == "ssh saldirisi"
    # Tekrarlar temizlenir ve siralanir.
    assert cleaned[0]["relevant_chunk_ordinals"] == [1, 3]
    assert cleaned[0]["note"] is None
    assert cleaned[0]["reference_answer"] is None


def test_reference_answers_survive_normalisation() -> None:
    """Canli kosuda bulundu: referans yanit atiliyordu, uctan uca olcum hic puanlamiyordu."""
    cleaned = validate_queries(
        [
            {"query": "q1", "relevant_chunk_ordinals": [0], "reference_answer": "  Ankara "},
            {"query": "q2", "relevant_chunk_ordinals": [1], "reference_answer": "   "},
        ],
        chunk_count=5,
    )
    assert [row["reference_answer"] for row in cleaned] == ["Ankara", None]


def test_out_of_range_ordinal_is_refused() -> None:
    """En sik hata: var olmayan parcaya atif. Sessizce sifir recall uretir."""
    with pytest.raises(ValidationError, match="var olmayan"):
        validate_queries([{"query": "x", "relevant_chunk_ordinals": [99]}], chunk_count=10)


def test_negative_ordinal_is_refused() -> None:
    with pytest.raises(ValidationError):
        validate_queries([{"query": "x", "relevant_chunk_ordinals": [-1]}], chunk_count=10)


def test_empty_query_text_is_refused() -> None:
    with pytest.raises(ValidationError, match="bos"):
        validate_queries([{"query": "   ", "relevant_chunk_ordinals": [0]}], chunk_count=10)


def test_empty_query_set_is_refused() -> None:
    with pytest.raises(ValidationError, match="bos olamaz"):
        validate_queries([], chunk_count=10)


def test_query_without_relevant_docs_is_allowed() -> None:
    """Etiketsiz sorgu kabul edilir; metrik hesabinda atlanir."""
    cleaned = validate_queries([{"query": "henuz etiketlenmedi"}], chunk_count=10)
    assert cleaned[0]["relevant_chunk_ordinals"] == []


# --- Kuyruga alma ------------------------------------------------------------


def test_enqueue_is_called_with_the_right_argument_order() -> None:
    """`enqueue(fonksiyon, *args, queue=...)` — kuyruk ILK argüman DEGIL.

    Ilk yazimda kuyruk adi ilk argüman olarak gecirilmisti; arq bunu
    fonksiyon adi sanip "cpu" adinda bir is kuyruga aldi ve hicbir worker
    onu almadi. Is sessizce kayboldu; indeks sonsuza kadar `pending`
    kaldi. Hicbir hata da loglanmadi.
    """
    import inspect

    from app.api.v1 import rag as rag_api

    source = inspect.getsource(rag_api)
    assert 'enqueue("build_rag_index"' in source
    assert 'enqueue("run_rag_evaluation"' in source
    assert "enqueue(QUEUE_CPU" not in source, "kuyruk adi ilk argüman olarak gecirilmis"


def test_every_enqueue_call_names_its_queue() -> None:
    """Kuyruk varsayilani GPU'dur; CPU isleri bunu acikca belirtmeli.

    Basit bir regex `str(index.id)` icindeki parantezde durur; bu yuzden
    satir bazinda bakilir.
    """
    import inspect

    from app.api.v1 import rag as rag_api

    lines = [line for line in inspect.getsource(rag_api).splitlines() if "enqueue(" in line]
    assert lines, "hic enqueue cagrisi bulunamadi"
    for line in lines:
        assert "queue=" in line, f"kuyruk belirtilmemis: {line.strip()}"


# --- Vektor boyutu -----------------------------------------------------------


def test_padding_preserves_cosine_similarity_exactly() -> None:
    """Sifirla doldurma kosinusu BIREBIR korumali.

    pgvector kolonu sabit boyutludur; 384 boyutlu bir model 1536'lik
    kolona ancak doldurularak yazilir. Bu islem benzerligi bozsaydi tum
    olcum anlamsiz olurdu.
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
    """Sessizce kirpmak, vektorun anlamini degistirirdi."""
    from app.models.rag import MAX_EMBEDDING_DIM
    from app.services.rag import pad_vector

    with pytest.raises(ValidationError, match="desteklenen en buyuk"):
        pad_vector([0.1] * (MAX_EMBEDDING_DIM + 1))


# --- Parcalama onizlemesi ---------------------------------------------------


def test_chunk_preview_reacts_to_chunk_size() -> None:
    """Ayar degistiginde onizleme DEGISMELI.

    Arayuzde parca boyutu ve cakisma kutulari vardi ama yandaki onizleme
    zaten kurulmus bir korpusun parcalarini gosteriyordu: ayarlar sonucu
    hic etkilemiyordu.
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
    """Onizleme saf bir hesaptir: oturum almaz, kayit yazmaz."""
    import inspect

    from app.services.rag import preview_chunks

    parameters = inspect.signature(preview_chunks).parameters
    assert "session" not in parameters
    assert not inspect.iscoroutinefunction(preview_chunks)


def test_chunk_preview_reports_a_wrong_text_field() -> None:
    """Yanlis alan adi sessiz bos korpus yerine acik uyari uretmeli."""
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
    assert "content" in result["available_fields"], "dogru alan adi kullaniciya gosterilmeli"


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
    """Cakisma parca boyutunun yarisini gecerse indeks maliyeti katlanir."""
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


# --- Chunk'lama: cakisma tam cumle tasimali --------------------------------


def test_overlap_carries_whole_sentences_not_character_slices() -> None:
    """Ham karakter dilimi, parcayi kelime ortasindan baslatiyordu.

    Olculdu: `"uzde 60'i gecerse garanti gecersiz olur. ..."` - ilk
    token'lar anlamsiz bir kirik. Gomme modeli parcanin basindaki bu
    kirigi de temsil etmeye calisir.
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
        # Tasinan kuyruk tam cumleyle baslar; kelime ortasindan degil.
        assert first_word in text.split(), f"kirik baslangic: {chunk[:40]!r}"


def test_no_chunk_ends_mid_sentence_when_sentences_fit() -> None:
    from app.services.rag import split_text

    text = " ".join(f"Bu {i}. cumledir." for i in range(12))
    for size in (60, 120, 240):
        for chunk in split_text(text, chunk_size=size, overlap=0):
            assert chunk.rstrip().endswith("."), f"size={size}: {chunk!r}"


def test_overlap_smaller_than_a_sentence_is_reported() -> None:
    """Yarim cumle tasimaktansa hic tasimamak yeglenir - ama SESSIZ kalmaz."""
    from app.services.rag import preview_chunks

    long_sentences = " ".join(
        f"Bu cumle oldukca uzundur ve {i} numarali ornegi olusturur burada." for i in range(8)
    )
    result = preview_chunks(
        [{"text": long_sentences}],
        text_field="text",
        chunk_size=120,
        chunk_overlap=8,  # tipik cumleden cok kucuk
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


# --- Hibrit arama: RRF -----------------------------------------------------


def test_rrf_ranks_items_found_by_both_systems_first() -> None:
    """Iki sistemin de bulduğu oge, tek sistemin bulduğundan once gelir."""
    from app.services.rag import reciprocal_rank_fusion

    semantic = [10, 20, 30]
    lexical = [30, 40, 50]
    fused = reciprocal_rank_fusion([semantic, lexical], top_k=5)

    assert fused[0][0] == 30, "iki listede de olan oge basta olmali"


def test_rrf_needs_no_score_normalisation() -> None:
    """Kosinus benzerligi ile ts_rank karsilastirilamaz; RRF SIRA kullanir."""
    import inspect

    from app.services.rag import reciprocal_rank_fusion

    parameters = inspect.signature(reciprocal_rank_fusion).parameters
    assert "rankings" in parameters
    # Puan almaz: yalnizca sirali kimlik listeleri.
    assert reciprocal_rank_fusion([[1, 2]], top_k=2)[0][0] == 1


def test_rrf_keeps_items_a_narrow_window_would_drop() -> None:
    """Alt siralardan yukari cikan ogeler korunmali."""
    from app.services.rag import reciprocal_rank_fusion

    semantic = [1, 2, 3, 4, 99]
    lexical = [5, 6, 7, 8, 99]
    fused = reciprocal_rank_fusion([semantic, lexical], top_k=3)

    # 99 her iki listede de 5. sirada; tek basina hicbirinde top-3'te degil
    # ama iki katkinin toplami onu yukari tasir.
    assert 99 in [ordinal for ordinal, _ in fused]


def test_ordinal_numbers_are_not_sentence_boundaries() -> None:
    """Turkcede sira sayisi cok yaygin: "3. madde", "2024. yilinda".

    Nokta bir rakamdan sonra gelince cumle bitmis saniliyordu ve parcalar
    CUMLE ORTASINDAN kesiliyordu - yazinin tarif ettigi hatanin ta kendisi.
    """
    from app.services.rag import split_text

    text = (
        "Sozlesmenin 3. maddesi acikca boyle diyor. "
        "2024. yilinda yururluge girdi. "
        "Bu 2. istisna yalnizca kapali alanda gecerlidir."
    )
    chunks = split_text(text, chunk_size=1000, overlap=0)
    assert chunks == [text.strip()], "tek parcaya sigmali, bolunmemeli"

    parts = split_text(text, chunk_size=60, overlap=0)
    for part in parts:
        # Hicbir parca sira sayisiyla bitmemeli ("... bir 2.").
        assert not re.search(r"\b\d+\.$", part.strip()), part


def test_overlap_measurement_is_positional_not_content_search() -> None:
    """Tekrarli metinde cakisma YOKKEN cakisma raporlanmamali."""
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
    # Ardisik parcalar ayni cumleyi iceriyor ama biri digerinin
    # DEVAMI degil: cakisma yok.
    assert measure_document_overlap(chunks(f"A. {repeated}", f"B. {repeated}")) == (0.0, 1)
    # Gercek cakisma: ikinci parca birincinin sonuyla basliyor. Baglam
    # oneki degil govde karsilastirilir (onek her parcanin basinda).
    real = chunks("bir iki uc dort bes alti", "dort bes alti yedi sekiz")
    assert measure_document_overlap(real) == (1.0, 1)
    # Farkli belgelerin siniri sayilmaz.
    assert measure_document_overlap(
        chunks("bir iki uc dort bes alti", "dort bes alti yedi sekiz", rows=(0, 1))
    ) == (0.0, 0)


# --- Ust baglam ------------------------------------------------------------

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
    """Sorunun kaniti: ikinci parca neyin hakkinda oldugunu SOYLEMIYOR."""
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
    """HF veri setlerinde `title`/`section` yaygindir."""
    from app.services.rag import build_chunks

    row = {"body": "Garanti suresi 24 aydir. Kapali alanda kullanilmalidir.", "title": "XK-4471"}
    chunks = build_chunks(
        [row], text_field="body", chunk_size=200, overlap=0, context_fields=["title"]
    )
    assert chunks[0].context == "XK-4471"
    assert chunks[0].text.startswith("XK-4471")


def test_context_is_not_duplicated_on_the_first_chunk() -> None:
    """Ilk parca zaten baslikla basliyor; ikinci kez eklenmez."""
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
    """Onek parca butcesinden yer yer; yapilandirilan boyut asilmaz."""
    from app.services.rag import build_chunks

    size = 200
    chunks = build_chunks(
        [{"text": DOCUMENT}],
        text_field="text",
        chunk_size=size,
        overlap=0,
        context_from_heading=True,
    )
    # Cumle sinirina yuvarlama payi disinda butce korunur.
    for chunk in chunks:
        assert len(chunk.text) <= size + len(chunk.context or "") + 2


def test_a_paragraph_is_not_mistaken_for_a_heading() -> None:
    """Ilk satir cok uzunsa baslik degildir; yanlis baglam eklenmez."""
    from app.services.rag import derive_heading

    assert derive_heading("Kisa baslik\n\ngovde") == "Kisa baslik"
    assert derive_heading("x" * 400 + "\n\ngovde") == ""
    assert derive_heading("   \n\nIkinci satir baslik\n") == "Ikinci satir baslik"


def test_datasets_without_context_behave_exactly_as_before() -> None:
    """Baglam kapaliyken ve alan yokken davranis DEGISMEZ."""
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
    """Ayni onek cok parcada tekrarlaninca gommeler yakinsar.

    Olculdu: baslik eklemek anlamsal nDCG'yi 0.166'dan 0.067'ye dusurdu.
    Kullanici bu riski ONIZLEMEDE gormeli.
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
    """Baslik parca butcesine sigmazsa baglam eklenmez - SESSIZ kalmaz."""
    from app.services.rag import preview_chunks

    heading = "Bu baslik parca butcesine sigmayacak kadar uzundur ve elenir"
    body = " ".join(f"Kisa {i}. cumle." for i in range(20))
    result = preview_chunks(
        [{"text": f"{heading}\n\n{body}"}],
        text_field="text",
        chunk_size=120,  # baglam siniri 48 < baslik
        chunk_overlap=0,
        sample_rows=5,
        preview_chunks=5,
        context_from_heading=True,
    )
    assert result["context_ratio"] == 0.0
    assert "context_not_applied" in result["warnings"]


def test_vector_wider_than_the_column_is_rejected_with_a_clear_error() -> None:
    """1536'dan genis gomme (ornegin 1600 boyutlu model) sessizce kesilmez.

    Canli testte bu durum host yolundan yuklenen yerel bir modelle olculuyordu;
    host yolu artik kabul edilmedigi icin kural burada dogrulanir.
    """
    from app.core.errors import ValidationError
    from app.models.rag import MAX_EMBEDDING_DIM
    from app.services.rag import pad_vector

    with pytest.raises(ValidationError) as caught:
        pad_vector([0.1] * (MAX_EMBEDDING_DIM + 64))
    assert caught.value.code == "embedding_too_large"
    assert str(MAX_EMBEDDING_DIM + 64) in caught.value.message
