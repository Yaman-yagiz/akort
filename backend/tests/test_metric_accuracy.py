"""Metric ACCURACY: tied scores, achievable threshold, positive class, undefined values.

Each test in this file reproduces an audit finding (BUG-perf-12..16, BUG-evalexp-23/24).
Reference values were computed with sklearn 1.9.1 and written as CONSTANTS:
sklearn is not a dependency of this environment and the test must run without it.
If sklearn is present, an extra exact comparison on random data is run.
"""

from __future__ import annotations

import random
from typing import Any

import pytest
from app.services import evaluation as e
from app.services import metrics_compute as mc
from app.services import uncertainty as unc

# --- BUG-perf-12: ROC-AUC / PR-AUC with tied scores ----------------------------

# sklearn.metrics.roc_auc_score / average_precision_score references.
TIED_TRUE = [0, 0, 1, 1, 0, 1, 0, 1, 1, 0]
TIED_SCORE = [0.1, 0.4, 0.4, 0.8, 0.4, 0.8, 0.2, 0.1, 0.9, 0.8]
HARD_TRUE = [1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1]
HARD_SCORE = [1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]


def _roc_auc(y_true: list[int], y_score: list[float]) -> float:
    curve = mc.roc_curve(y_true, y_score)
    return mc.auc(curve["fpr"], curve["tpr"])


@pytest.mark.parametrize(
    ("y_true", "y_score", "roc", "ap"),
    [
        (TIED_TRUE, TIED_SCORE, 0.7, 0.7142857142857142),
        # Constant score: no discrimination. AUC used to come out as 0.44.
        (TIED_TRUE, [0.5] * 10, 0.5, 0.5),
        # Hard-label (0/1 score) classifier: AP used to be 0.72, correct is 0.70.
        (HARD_TRUE, HARD_SCORE, 0.75, 0.7),
    ],
)
def test_tied_scores_match_the_reference(
    y_true: list[int], y_score: list[float], roc: float, ap: float
) -> None:
    assert _roc_auc(y_true, y_score) == pytest.approx(roc, abs=1e-12)
    assert mc.average_precision(y_true, y_score) == pytest.approx(ap, abs=1e-12)


def test_auc_does_not_depend_on_the_order_of_tied_examples() -> None:
    """Shuffling the same data changed the AUC (0.7291 -> 0.7382)."""
    rng = random.Random(3)
    pairs = list(zip(HARD_TRUE * 5, HARD_SCORE * 5, strict=True))
    reference = _roc_auc(*map(list, zip(*pairs, strict=True)))  # type: ignore[arg-type]
    for _ in range(10):
        rng.shuffle(pairs)
        truth = [t for t, _ in pairs]
        score = [s for _, s in pairs]
        assert _roc_auc(truth, score) == pytest.approx(reference, abs=1e-12)
        assert mc.average_precision(truth, score) == pytest.approx(0.7, abs=1e-12)


def test_matches_sklearn_on_random_data_when_available() -> None:
    skm = pytest.importorskip("sklearn.metrics")
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    for trial in range(60):
        n = int(rng.integers(5, 300))
        truth = rng.integers(0, 2, n)
        if truth.min() == truth.max():
            continue
        score = np.round(rng.random(n), 1) if trial % 2 else rng.random(n)
        assert _roc_auc(truth.tolist(), score.tolist()) == pytest.approx(
            skm.roc_auc_score(truth, score), abs=1e-9
        )
        assert mc.average_precision(truth.tolist(), score.tolist()) == pytest.approx(
            skm.average_precision_score(truth, score), abs=1e-9
        )


def test_reported_fpr_at_tpr_is_achievable_with_the_reported_threshold() -> None:
    """The reported (FPR, threshold) pair must be reproduced EXACTLY when the threshold is applied.

    For a target TPR of 0.90 the report used to say "FPR 0.911 @ threshold 0.1",
    while applying the threshold gave FPR 0.942.
    """
    rng = random.Random(11)
    truth = [rng.randint(0, 1) for _ in range(400)]
    score = [round(rng.random(), 1) for _ in range(400)]
    positives = sum(truth)
    negatives = len(truth) - positives
    for point in mc.fpr_at_tpr(truth, score, [0.8, 0.9, 0.95, 0.99]):
        predicted = [s >= point["threshold"] for s in score]
        tp = sum(1 for t, p in zip(truth, predicted, strict=True) if t and p)
        fp = sum(1 for t, p in zip(truth, predicted, strict=True) if not t and p)
        assert tp / positives == pytest.approx(point["tpr"], abs=1e-6)
        assert fp / negatives == pytest.approx(point["fpr"], abs=1e-6)
        assert point["tpr"] >= point["target_tpr"]
        # Alarm volume is computed with the same threshold; consistent with FPR.
        assert mc.alarm_volume(score, point["threshold"]) == pytest.approx(
            (tp + fp) / len(score) * 1000, abs=0.01
        )


def test_fpr_at_tpr_is_empty_when_a_class_is_missing() -> None:
    assert mc.fpr_at_tpr([1, 1, 1], [0.2, 0.5, 0.9], [0.9]) == []


# --- BUG-perf-15: micro F1 with out-of-label predictions -------------------


def test_micro_f1_counts_out_of_label_predictions_correctly() -> None:
    """sklearn f1_score(labels=['a','b'], average='micro') = 0.5714285714."""
    scores = mc.f1_scores(["a", "b", "a", "b"], ["a", "x", "b", "b"], ["a", "b"])
    assert scores["f1_micro"] == pytest.approx(0.571429, abs=1e-6)
    assert scores["accuracy"] == pytest.approx(0.5)


def test_micro_f1_equals_accuracy_when_every_prediction_is_a_label() -> None:
    scores = mc.f1_scores(["a", "b", "a", "b"], ["a", "a", "b", "b"], ["a", "b"])
    assert scores["f1_micro"] == scores["accuracy"] == 0.5


# --- BUG-perf-16: WER/CER with an empty reference ---------------------------


def test_empty_reference_error_rate_is_undefined_not_perfect() -> None:
    assert mc.word_error_rate([""], ["merhaba dunya"]) is None
    assert mc.character_error_rate([""], ["x"]) is None
    result = mc.asr_metrics([""], ["merhaba dunya"])
    assert "wer_raw" not in result and "wer_normalized" not in result
    assert set(result["undefined_metrics"]) >= {"wer_raw", "cer_raw"}


def test_asr_scoring_does_not_report_an_undefined_wer() -> None:
    results = e.score_asr([{"y_true": "", "y_pred": "bir iki"} for _ in range(4)])
    assert "wer_raw" not in results
    assert "wer_raw" in results["undefined_metrics"]


# --- BUG-perf-14: retrieval metrics ------------------------------------------


def test_recall_and_ndcg_use_the_total_number_of_relevant_documents() -> None:
    """1 of 3 relevant documents in first place: recall@3 = 1/3, nDCG@3 = 0.4693.

    Both used to come out as 1.0 (recall was really hit rate, and the ideal DCG
    was built only from the retrieved relevant documents).
    """
    result = mc.retrieval_metrics([[1, 0, 0]], [3], relevant_counts=[3])
    assert result["recall@3"] == pytest.approx(1 / 3, abs=1e-6)
    assert result["ndcg@3"] == pytest.approx(0.469279, abs=1e-6)
    assert result["hit_rate@3"] == 1.0
    assert result["mrr"] == 1.0


def test_queries_without_relevant_documents_are_excluded() -> None:
    result = mc.retrieval_metrics([[1, 0], [0, 0]], [2], relevant_counts=[1, 0])
    assert result["recall@2"] == 1.0
    assert result["mrr"] == 1.0


def test_embedding_scoring_without_relevant_counts_reports_no_recall() -> None:
    predictions = [{"relevance": [1, 0, 0]}, {"relevance": [0, 0, 1]}]
    results = e.score_embedding(predictions, [3])
    assert "recall@3" not in results and "ndcg@3" not in results
    assert results["hit_rate@3"] == 1.0
    assert "recall@3" in results["undefined_metrics"]
    with_counts = e.score_embedding([{**p, "relevant_count": 3} for p in predictions], [3])
    assert with_counts["recall@3"] == pytest.approx(1 / 3, abs=1e-6)


# --- BUG-evalexp-24: collapsed bootstrap interval on a perfect score ----------


def _perfect_rows(n: int = 60) -> list[dict[str, Any]]:
    rows = []
    for i in range(n):
        label = "attack" if i % 3 == 0 else "benign"
        attack = 0.9 if label == "attack" else 0.1
        rows.append(
            {
                "y_true": label,
                "y_pred": label,
                "probabilities": [attack, 1 - attack],
                "probability_labels": ["attack", "benign"],
            }
        )
    return rows


def test_a_collapsed_bootstrap_interval_is_widened_and_marked() -> None:
    results = e.score_classification(
        _perfect_rows(),
        domain="general",
        tpr_targets=[0.9],
        subgroup_field=None,
        compute_calibration=False,
    )
    confidence = results["confidence"]
    for key in ("f1_macro", "roc_auc", "pr_auc"):
        low, high = confidence["intervals"][key]
        assert high == 1.0 and low < 1.0, (key, low, high)
        assert confidence["methods"][key] == unc.METHOD_WILSON_BOUNDARY
        assert key in confidence["degenerate_intervals"]
    # The Wilson interval of accuracy was already wide; same n, same lower bound.
    assert confidence["intervals"]["f1_macro"][0] == confidence["intervals"]["accuracy"][0]


def test_a_collapsed_interval_off_the_boundary_is_only_marked() -> None:
    repaired, overrides, notes = unc.repair_degenerate(
        {"judge_score": (3.0, 3.0), "rouge_l": (0.4, 0.6)}, sample_count=10
    )
    assert repaired["judge_score"] == (3.0, 3.0)
    assert "judge_score" not in overrides and "judge_score" in notes
    assert "rouge_l" not in notes


# --- BUG-perf-13 / BUG-evalexp-23: positive class --------------------------


def _rows(labels: list[str], truths: list[str], scores: list[list[float]]) -> list[dict[str, Any]]:
    out = []
    for truth, probs in zip(truths, scores, strict=True):
        predicted = labels[max(range(len(probs)), key=lambda i: probs[i])]
        out.append(
            {
                "y_true": truth,
                "y_pred": predicted,
                "y_score": probs[-1],
                "y_score_label": labels[-1],
                "probabilities": probs,
                "probability_labels": labels,
            }
        )
    return out


def _score(rows: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
    return e.score_classification(
        rows,
        domain=kwargs.pop("domain", "cybersecurity"),
        tpr_targets=[0.9],
        subgroup_field=None,
        compute_calibration=False,
        **kwargs,
    )


ATTACK_TRUTHS = ["attack", "benign", "attack", "benign", "attack", "benign", "benign", "attack"]
# P(attack) order: the model separates ATTACK well (with one error).
P_ATTACK = [0.9, 0.2, 0.8, 0.3, 0.4, 0.6, 0.1, 0.7]


def test_attack_is_the_positive_class_not_the_alphabetically_last_label() -> None:
    """It used to be `sorted(labels)[-1]` = 'benign' as positive; FPR@TPR was for normal traffic."""
    rows = _rows(["benign", "attack"], ATTACK_TRUTHS, [[1 - p, p] for p in P_ATTACK])
    results = _score(rows)
    assert results["positive_label"] == "attack"
    assert results["binary_task"]["source"] == "label_semantics"
    assert results["binary_task"]["negative_labels"] == ["benign"]
    expected = _roc_auc([1 if t == "attack" else 0 for t in ATTACK_TRUTHS], P_ATTACK)
    assert results["roc_auc"] == pytest.approx(expected, abs=1e-6)


def test_the_score_comes_from_the_positive_class_whatever_the_model_order() -> None:
    """Even if the model's last class is 'benign', the score is P(attack).

    The old runner wrote `y_score = probabilities[-1]`; if the model order was
    [attack, benign] the score was P(benign) while the positive was the other
    class - the ROC came out inverted.
    """
    ordered = _score(_rows(["benign", "attack"], ATTACK_TRUTHS, [[1 - p, p] for p in P_ATTACK]))
    reversed_ = _score(_rows(["attack", "benign"], ATTACK_TRUTHS, [[p, 1 - p] for p in P_ATTACK]))
    assert ordered["roc_auc"] == reversed_["roc_auc"]
    assert ordered["pr_auc"] == reversed_["pr_auc"]
    assert ordered["fpr_at_tpr"] == reversed_["fpr_at_tpr"]


def test_configured_positive_label_wins() -> None:
    rows = _rows(["benign", "attack"], ATTACK_TRUTHS, [[1 - p, p] for p in P_ATTACK])
    results = _score(rows, positive_label="benign")
    assert results["positive_label"] == "benign"
    assert results["binary_task"]["source"] == "config"


def test_multiclass_security_set_is_reduced_to_attack_versus_benign() -> None:
    """FPR@TPR was never computed on the demo's 5-class set."""
    labels = ["benign", "dos", "probe", "sqli"]
    truths = ["benign", "dos", "benign", "probe", "sqli", "benign", "dos", "benign"]
    probs = [
        [0.7, 0.1, 0.1, 0.1],
        [0.1, 0.7, 0.1, 0.1],
        [0.6, 0.2, 0.1, 0.1],
        [0.2, 0.1, 0.6, 0.1],
        [0.3, 0.1, 0.1, 0.5],
        [0.4, 0.3, 0.2, 0.1],
        [0.2, 0.6, 0.1, 0.1],
        [0.9, 0.05, 0.03, 0.02],
    ]
    results = _score(_rows(labels, truths, probs))
    task = results["binary_task"]
    assert task["applicable"] is True
    assert task["reduction"] == "grouped"
    assert task["positive_labels"] == ["dos", "probe", "sqli"]
    assert task["negative_labels"] == ["benign"]
    attack_score = [1 - p[0] for p in probs]
    expected = _roc_auc([0 if t == "benign" else 1 for t in truths], attack_score)
    assert results["roc_auc"] == pytest.approx(expected, abs=1e-6)
    assert results["fpr_at_tpr"]


def test_multiclass_without_a_negative_class_is_explicitly_not_applicable() -> None:
    labels = ["negative", "neutral", "positive"]
    truths = ["negative", "neutral", "positive", "neutral"]
    probs = [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.3, 0.4, 0.3]]
    results = _score(_rows(labels, truths, probs), domain="general")
    assert results["binary_task"]["applicable"] is False
    assert "positive_label" in results["binary_task"]["reason"]
    assert "roc_auc" not in results and "fpr_at_tpr" not in results


def test_multiclass_one_vs_rest_with_a_configured_positive_label() -> None:
    labels = ["negative", "neutral", "positive"]
    truths = ["negative", "neutral", "positive", "neutral"]
    probs = [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.3, 0.4, 0.3]]
    results = _score(_rows(labels, truths, probs), domain="general", positive_label="neutral")
    assert results["binary_task"]["reduction"] == "one_vs_rest"
    assert results["roc_auc"] == pytest.approx(1.0)


def test_a_score_without_a_known_class_is_not_used() -> None:
    """No ROC is produced from a `y_score` whose class probability is unknown."""
    rows = [
        {"y_true": t, "y_pred": t, "y_score": p}
        for t, p in zip(ATTACK_TRUTHS, P_ATTACK, strict=True)
    ]
    results = _score(rows)
    assert results["binary_task"]["applicable"] is False
    assert "roc_auc" not in results


def test_legacy_probability_lists_are_mapped_through_the_predictions() -> None:
    """Old rows have no label list; used if the argmax -> y_pred mapping is consistent."""
    rows = _rows(["benign", "attack"], ATTACK_TRUTHS, [[1 - p, p] for p in P_ATTACK])
    for row in rows:
        row.pop("probability_labels")
        row.pop("y_score_label")
    results = _score(rows)
    assert results["binary_task"]["score_source"] == "argmax_inferred"
    assert results["positive_label"] == "attack"


def test_binary_labels_without_semantics_use_the_model_positive_class() -> None:
    rows = _rows(
        ["kedi", "kopek"],
        ["kedi", "kopek", "kopek", "kedi"],
        [[0.8, 0.2], [0.3, 0.7], [0.4, 0.6], [0.6, 0.4]],
    )
    results = _score(rows, domain="general")
    assert results["binary_task"]["source"] == "model_positive_class"
    assert results["positive_label"] == "kopek"


def test_long_curves_are_sampled_not_truncated() -> None:
    """A curve with more than 500 thresholds is not cut; the last point (1, 1) is kept."""
    rng = random.Random(5)
    truths = ["attack" if rng.random() < 0.3 else "benign" for _ in range(1500)]
    scores = [rng.random() for _ in truths]
    rows = _rows(["benign", "attack"], truths, [[1 - s, s] for s in scores])
    results = _score(rows)
    assert len(results["roc_curve"]["fpr"]) <= e.CURVE_MAX_POINTS
    assert results["roc_curve"]["fpr"][-1] == 1.0 and results["roc_curve"]["tpr"][-1] == 1.0
    assert results["roc_curve"]["point_count"] > e.CURVE_MAX_POINTS
    assert results["pr_curve"]["recall"][-1] == 1.0
