"""Evaluation trend (E) and per-example diff (F).

Two gaps are closed:

  - A single result is not a CURVE. "How did this suite go over the last ten
    versions" had no answer; a regression is only seen when looked at in order.
  - A drop in the total score does not say WHAT broke. The average can stay
    the same while half improves and half breaks, and that is a completely
    different situation.
"""

from __future__ import annotations

from typing import Any

from app.services import eval_history

# --- Trend ----------------------------------------------------------------


def _point(value: float, *, detectable: float | None = None) -> dict[str, Any]:
    return {"value": value, "minimum_detectable_difference": detectable}


def test_rising_accuracy_is_marked_as_improvement() -> None:
    points = eval_history.annotate_trend([_point(0.80), _point(0.88)], "accuracy")
    assert points[1]["improved"] is True
    assert points[1]["delta"] == 0.08


def test_falling_loss_is_also_an_improvement() -> None:
    """The direction depends on the metric; for loss a drop is good."""
    points = eval_history.annotate_trend([_point(2.1), _point(1.4)], "eval_loss")
    assert points[1]["improved"] is True
    assert points[1]["delta"] < 0


def test_the_first_point_has_no_delta() -> None:
    """There is no previous point to compare; zero is NOT WRITTEN."""
    points = eval_history.annotate_trend([_point(0.80), _point(0.88)], "accuracy")
    assert "delta" not in points[0]


def test_movement_below_the_detectable_threshold_is_called_noise() -> None:
    """The real value is here.

    A 51-example gold set cannot distinguish a difference smaller than 0.198. On
    the chart a 0.86 -> 0.88 move looks like a real improvement; it is not.
    """
    points = eval_history.annotate_trend(
        [_point(0.86, detectable=0.198), _point(0.88, detectable=0.198)], "accuracy"
    )
    assert points[1]["improved"] is True
    assert points[1]["noise"] is True, "a 0.02 difference cannot be measured on this set"


def test_large_movement_is_not_noise() -> None:
    points = eval_history.annotate_trend(
        [_point(0.55, detectable=0.198), _point(0.88, detectable=0.198)], "accuracy"
    )
    assert points[1]["noise"] is False


def test_noise_is_unknown_without_a_threshold() -> None:
    """If the threshold is unknown, "not noise" is NOT SAID; it stays None."""
    points = eval_history.annotate_trend([_point(0.86), _point(0.88)], "accuracy")
    assert points[1]["noise"] is None


def test_metric_direction_matches_the_registry() -> None:
    assert eval_history.is_lower_better("eval_loss") is True
    assert eval_history.is_lower_better("wer_normalized") is True
    assert eval_history.is_lower_better("f1_macro") is False


# --- Per-example diff -----------------------------------------------------

CLASSIFICATION = "text-classification"


def _row(example_id: str, true_label: str, predicted: str) -> dict[str, Any]:
    return {
        "id": example_id,
        "y_true": true_label,
        "y_pred": predicted,
        "text": f"ornek {example_id}",
    }


def test_the_average_can_hide_a_changed_model() -> None:
    """The reason this test exists.

    The accuracy of the two evaluations is exactly the same (2/4), but they are
    not the same model: two examples got fixed, two broke. Someone looking at
    the average says "nothing changed".
    """
    base = [_row("1", "a", "a"), _row("2", "a", "a"), _row("3", "b", "a"), _row("4", "b", "a")]
    candidate = [_row("1", "a", "b"), _row("2", "a", "b"), _row("3", "b", "b"), _row("4", "b", "b")]

    diff = eval_history.compare_predictions(base, candidate, task_type=CLASSIFICATION)

    assert diff["counts"]["regressed"] == 2
    assert diff["counts"]["improved"] == 2
    assert diff["churn"] == 4, "same mean but four samples swapped places"


def test_regressed_examples_are_listed_with_both_predictions() -> None:
    base = [_row("1", "a", "a")]
    candidate = [_row("1", "a", "b")]
    diff = eval_history.compare_predictions(base, candidate, task_type=CLASSIFICATION)
    assert diff["counts"]["regressed"] == 1
    worst = diff["regressed"][0]
    assert worst["base_pred"] == "a"
    assert worst["candidate_pred"] == "b"
    assert worst["y_true"] == "a"


def test_unchanged_examples_are_counted_not_listed() -> None:
    base = [_row("1", "a", "a"), _row("2", "b", "a")]
    diff = eval_history.compare_predictions(base, list(base), task_type=CLASSIFICATION)
    assert diff["counts"]["both_correct"] == 1
    assert diff["counts"]["both_wrong"] == 1
    assert diff["regressed"] == [] and diff["improved"] == []
    assert diff["churn"] == 0


def test_examples_missing_on_one_side_are_reported_not_silently_dropped() -> None:
    base = [_row("1", "a", "a"), _row("2", "a", "a")]
    candidate = [_row("1", "a", "a")]
    diff = eval_history.compare_predictions(base, candidate, task_type=CLASSIFICATION)
    assert diff["counts"]["compared"] == 1
    assert diff["counts"]["unmatched"] == 1


def test_matching_is_by_id_not_position() -> None:
    """Even if the order changes, the same example must be paired with the same example."""
    base = [_row("1", "a", "a"), _row("2", "b", "b")]
    candidate = [_row("2", "b", "b"), _row("1", "a", "a")]
    diff = eval_history.compare_predictions(base, candidate, task_type=CLASSIFICATION)
    assert diff["matched_by"] == "id"
    assert diff["churn"] == 0


def test_missing_ids_fall_back_to_position_and_say_so() -> None:
    """Without an id it falls back to order - but that is an ASSUMPTION and it is written down."""
    base = [{"y_true": "a", "y_pred": "a"}, {"y_true": "b", "y_pred": "a"}]
    candidate = [{"y_true": "a", "y_pred": "a"}, {"y_true": "b", "y_pred": "b"}]
    diff = eval_history.compare_predictions(base, candidate, task_type=CLASSIFICATION)
    assert diff["matched_by"] == "index"
    assert diff["counts"]["improved"] == 1


def test_duplicate_ids_fall_back_to_position() -> None:
    """A duplicate id must not silently DROP examples."""
    base = [_row("1", "a", "a"), _row("1", "b", "b")]
    diff = eval_history.compare_predictions(base, list(base), task_type=CLASSIFICATION)
    assert diff["matched_by"] == "index"
    assert diff["counts"]["compared"] == 2


# --- Generative tasks -----------------------------------------------------


def test_loss_uses_a_threshold_because_floats_never_match() -> None:
    """Two loss values never come out exactly equal; a small wobble does not count as "changed"."""
    base = [{"id": "1", "loss": 1.500}, {"id": "2", "loss": 2.000}]
    candidate = [{"id": "1", "loss": 1.502}, {"id": "2", "loss": 2.900}]
    diff = eval_history.compare_predictions(base, candidate, task_type="llm-sft", min_delta=0.01)
    assert diff["counts"]["unchanged"] == 1, "a 0.002 wobble is noise"
    assert diff["counts"]["regressed"] == 1, "an INCREASE in loss is a regression"
    assert diff["lower_is_better"] is True


def test_asr_compares_per_example_word_error_rate() -> None:
    base = [{"id": "1", "y_true": "merhaba dunya", "y_pred": "merhaba dunya"}]
    candidate = [{"id": "1", "y_true": "merhaba dunya", "y_pred": "merhaba"}]
    diff = eval_history.compare_predictions(base, candidate, task_type="asr")
    assert diff["counts"]["regressed"] == 1
    assert diff["regressed"][0]["candidate_score"] > 0


def test_biggest_movers_come_first() -> None:
    base = [{"id": str(i), "loss": 1.0} for i in range(3)]
    candidate = [
        {"id": "0", "loss": 1.2},
        {"id": "1", "loss": 3.0},
        {"id": "2", "loss": 1.5},
    ]
    diff = eval_history.compare_predictions(base, candidate, task_type="llm-sft")
    assert [r["id"] for r in diff["regressed"]] == ["1", "2", "0"]


# --- Mock evaluations -----------------------------------------------------


def test_mock_evaluations_must_not_share_the_curve() -> None:
    """A measurement derived from a mock version does not measure a REAL model.

    This is the contract of the filter in `suite_trend`: mock runs are not put
    on the curve and their count stays VISIBLE via `excluded_mock` - they are
    not silently dropped.
    """
    import inspect

    from app.services import eval_history as module

    source = inspect.getsource(module.suite_trend)
    assert "excluded_mock" in source
    assert "if not run.is_mock" in source


def test_the_excluded_count_survives_serialization() -> None:
    """If the service returns it but the schema does not carry it, Pydantic SILENTLY drops the key.

    Exactly this happened: the service produced `excluded_mock`, the schema had no
    field and it never appeared in the response. The user could not know about the
    runs left out.
    """
    from app.schemas.evaluation import SuiteTrend

    payload = SuiteTrend.model_validate(
        {
            "suite_id": "s",
            "suite_name": "gold",
            "task_type": "text-classification",
            "metric": "f1_macro",
            "lower_is_better": False,
            "points": [],
            "excluded_mock": 3,
        }
    )
    assert payload.excluded_mock == 3
    assert payload.model_dump()["excluded_mock"] == 3
