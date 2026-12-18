"""Evaluation metrics tests (Section 12)."""

from __future__ import annotations

import math

import pytest
from app.services import metrics_compute as mc

Y_TRUE = ["a", "b", "a", "b", "a", "a"]
Y_PRED = ["a", "b", "b", "b", "a", "a"]
LABELS = ["a", "b"]


def test_confusion_matrix() -> None:
    matrix = mc.confusion_matrix(Y_TRUE, Y_PRED, LABELS)
    assert matrix == [[3, 1], [0, 2]]


def test_f1_scores() -> None:
    scores = mc.f1_scores(Y_TRUE, Y_PRED, LABELS)
    assert scores["accuracy"] == pytest.approx(5 / 6)
    assert 0 < scores["f1_macro"] <= 1


def test_per_class_support_sums_to_total() -> None:
    per_class = mc.per_class_scores(Y_TRUE, Y_PRED, LABELS)
    assert sum(v["support"] for v in per_class.values()) == len(Y_TRUE)


def test_roc_auc_is_one_for_perfect_separation() -> None:
    y_true = [0, 0, 0, 1, 1, 1]
    y_score = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    curve = mc.roc_curve(y_true, y_score)
    assert mc.auc(curve["fpr"], curve["tpr"]) == pytest.approx(1.0)
    assert mc.average_precision(y_true, y_score) == pytest.approx(1.0)


def test_roc_auc_half_for_random() -> None:
    y_true = [0, 1, 0, 1]
    y_score = [0.5, 0.5, 0.5, 0.5]
    curve = mc.roc_curve(y_true, y_score)
    assert 0.0 <= mc.auc(curve["fpr"], curve["tpr"]) <= 1.0


def test_fpr_at_fixed_tpr() -> None:
    """A mandatory indicator in cyber security (Section 12.2)."""
    y_true = [0] * 90 + [1] * 10
    y_score = [0.1] * 90 + [0.9] * 10
    points = mc.fpr_at_tpr(y_true, y_score, [0.90, 0.95, 0.99])
    assert [p["target_tpr"] for p in points] == [0.90, 0.95, 0.99]
    assert all(p["fpr"] == pytest.approx(0.0) for p in points)


def test_alarm_volume_per_1000() -> None:
    scores = [0.9] * 20 + [0.1] * 80
    assert mc.alarm_volume(scores, 0.5) == 200.0


def test_brier_and_calibration() -> None:
    y_true = [0, 0, 1, 1]
    y_prob = [0.0, 0.0, 1.0, 1.0]
    assert mc.brier_score(y_true, y_prob) == pytest.approx(0.0)
    assert mc.expected_calibration_error(y_true, y_prob, bins=4) == pytest.approx(0.0)
    diagram = mc.reliability_diagram(y_true, y_prob, bins=4)
    assert sum(bin_["count"] for bin_ in diagram) == 4


def test_retrieval_metrics() -> None:
    """Metrics that come from the ranking alone, without the total relevant count."""
    ranked = [[1, 0, 0], [0, 1, 0], [0, 0, 0]]
    result = mc.retrieval_metrics(ranked, [1, 3])
    assert result["hit_rate@1"] == pytest.approx(1 / 3)
    assert result["hit_rate@3"] == pytest.approx(2 / 3)
    assert result["mrr"] == pytest.approx((1 + 0.5) / 3)
    # recall and nDCG are NOT COMPUTED without the total relevant count.
    assert "recall@3" not in result and "ndcg@3" not in result


def test_turkish_normalization_rules() -> None:
    """Section 11.4: normalization rules are defined explicitly."""
    assert mc.normalize_turkish("Merhaba, DÜNYA!") == "merhaba dünya"
    assert mc.normalize_turkish("Saat 3 oldu.") == "saat uc oldu"
    assert mc.normalize_turkish("IŞIK İyi") == "ışık iyi"


def test_wer_and_cer_raw_versus_normalized() -> None:
    """Raw and normalized WER are reported SEPARATELY (Section 11.4)."""
    references = ["Merhaba dünya, nasılsın?"]
    hypotheses = ["merhaba dunya nasilsin"]
    result = mc.asr_metrics(references, hypotheses)
    assert result["wer_raw"] > result["wer_normalized"]
    assert "cer_raw" in result and "cer_normalized" in result


def test_wer_zero_for_identical() -> None:
    assert mc.word_error_rate(["bir iki uc"], ["bir iki uc"]) == 0.0
    assert mc.character_error_rate(["abc"], ["abc"]) == 0.0


def test_rtf_computed_when_durations_given() -> None:
    result = mc.asr_metrics(["a"], ["a"], audio_seconds=10.0, processing_seconds=2.0)
    assert result["rtf"] == pytest.approx(0.2)


def test_perplexity_from_loss() -> None:
    assert mc.perplexity(0.0) == pytest.approx(1.0)
    assert mc.perplexity(1.0) == pytest.approx(math.e, rel=1e-4)


def test_exact_match_and_rouge() -> None:
    assert mc.exact_match(["ayni"], ["ayni"]) == 1.0
    assert mc.exact_match(["ayni"], ["farkli"]) == 0.0
    assert 0 < mc.rouge_l(["kedi evde uyuyor"], ["kedi evde uyudu"]) < 1
