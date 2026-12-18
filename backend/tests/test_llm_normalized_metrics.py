"""In LLM evaluation, raw and normalized ROUGE-L / exact match are reported SEPARATELY.

Comparison (2026-10-13, Turkish Dolly, 222 examples): the platform's raw ROUGE-L was
0.270, an independent scorer's (lowercase, punctuation split) 0.323. The raw score
splits on whitespace and is case-sensitive: "Ankara." and "ankara" do not
match. RAG answer metrics already gave both separately; evaluation sets gave
only the raw one.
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
    # "İ" and "I" fold the same; punctuation becomes a space (Boğazı'ndadır -> boğazi ndadir).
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
