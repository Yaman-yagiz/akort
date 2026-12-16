"""LLM degerlendirmesinde ham ve normalize ROUGE-L / tam eslesme AYRI raporlanir.

Kiyaslama (2026-10-13, Turkce Dolly, 222 ornek): platformun ham ROUGE-L'si
0,270, bagimsiz puanlayicinin (kucuk harf, noktalama ayri) 0,323 idi. Ham puan
bosluktan boler ve buyuk/kucuk harfe duyarlidir: "Ankara." ile "ankara"
eslesmez. RAG yanit metrikleri ikisini zaten ayri veriyordu; degerlendirme
setleri yalnizca hami veriyordu.
"""

from __future__ import annotations

from app.services import metrics_compute as mc
from app.services.evaluation import score_llm


def _rows(pairs: list[tuple[str, str]]) -> list[dict[str, object]]:
    return [{"y_true": reference, "y_pred": prediction} for reference, prediction in pairs]


def test_case_and_punctuation_only_change_the_normalized_scores() -> None:
    results = score_llm(
        _rows(
            [
                ("Ankara.", "ankara"),
                ("İstanbul Boğazı'ndadır", "istanbul boğazındadır"),
                ("Evet", "Evet"),
            ]
        )
    )
    assert results["exact_match"] == round(1 / 3, 6)
    # "İ" ve "I" ayni katlanir; noktalama bosluga doner (Boğazı'ndadır -> boğazi ndadir).
    assert results["exact_match_normalized"] == round(2 / 3, 6)
    assert results["rouge_l_normalized"] > results["rouge_l"]
    intervals = results["confidence"]["intervals"]
    assert intervals["rouge_l_normalized"] is not None
    assert results["confidence"]["methods"]["exact_match_normalized"] == "bootstrap"


def test_turkish_dotted_and_dotless_i_fold_together() -> None:
    assert mc.normalize_text("IŞIK İzmir ılık") == mc.normalize_text("ışık izmir ilik")


def test_rag_answers_use_the_same_rule() -> None:
    from app.services.rag_answers import normalize_answer

    text = "Parametreli Sorgular, SQL enjeksiyonunu önler."
    assert normalize_answer(text) == mc.normalize_text(text)
