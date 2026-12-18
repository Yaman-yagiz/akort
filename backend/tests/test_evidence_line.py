"""The evidence line contract.

The job of these tests is to show that the information that must stand next
to a number REALLY does. If the evidence line silently stays incomplete
nothing breaks - the platform just presents a number it cannot defend.
Silent breakage only becomes visible through tests.
"""

from __future__ import annotations

import random
from typing import Any

import pytest
from app.services import evaluation as e
from app.services import evidence as ev
from app.services import uncertainty as unc

LABELS = ["spam", "ham"]


def _classification(n: int = 120) -> list[dict[str, Any]]:
    rng = random.Random(7)
    rows = []
    for _ in range(n):
        truth = rng.choice(LABELS)
        spam = rng.random()
        rows.append(
            {
                "y_true": truth,
                "y_pred": truth if rng.random() < 0.85 else rng.choice(LABELS),
                "y_score": spam,
                "y_score_label": "spam",
                # Which probability belongs to which class, in the format the
                # runner writes (see evaluate.py).
                "probabilities": [round(1 - spam, 6), round(spam, 6)],
                "probability_labels": ["ham", "spam"],
                "processing_seconds": rng.uniform(0.01, 0.2),
            }
        )
    return rows


def _llm(n: int = 60) -> list[dict[str, Any]]:
    rng = random.Random(11)
    return [
        {
            "loss": rng.uniform(0.5, 2.0),
            "loss_scope": "completion",
            "y_true": "cevap bir iki",
            "y_pred": "cevap bir" if i % 3 else "cevap bir iki",
            # Every seventh example cannot be scored: the judge is considered
            # not to have produced a readable number.
            "judge_score": rng.choice([3, 4, 5]) if i % 7 else None,
        }
        for i in range(n)
    ]


def _asr(n: int = 50) -> list[dict[str, Any]]:
    return [
        {
            "y_true": "bir iki uc",
            "y_pred": "bir iki" if i % 4 else "bir iki uc",
            "duration": 2.0,
            "processing_seconds": 0.3,
        }
        for i in range(n)
    ]


def _embedding(n: int = 80) -> list[dict[str, Any]]:
    rng = random.Random(3)
    return [{"relevance": [1 if rng.random() < 0.4 else 0 for _ in range(10)]} for _ in range(n)]


def _build(results: dict[str, Any]) -> dict[str, Any]:
    return ev.build(
        results,
        split_hash="split-hash",
        content_hash="content-hash",
        dataset_version_id="dataset-version",
        suite_version_value="sv1-abcdef012345",
        row_count=100,
    )


ALL_SCORERS = {
    "text_classification": lambda: e.score_classification(
        _classification(),
        domain="general",
        tpr_targets=[0.9],
        subgroup_field=None,
        compute_calibration=True,
    ),
    "llm": lambda: e.score_llm(_llm()),
    "asr": lambda: e.score_asr(_asr()),
    "embedding": lambda: e.score_embedding(_embedding(), [1, 5, 10]),
}


@pytest.mark.parametrize("task_type", sorted(ALL_SCORERS))
def test_every_metric_the_platform_produces_has_a_complete_evidence_line(task_type: str) -> None:
    """Every metric produced must carry all eight fields.

    This is the test that fails on its own when a new metric is added: if a
    number with an undefined denominator is added, the line stays incomplete
    and this says so.
    """
    results = ALL_SCORERS[task_type]()
    block = _build(results)
    assert block["lines"], f"{task_type}: no metric produced"
    assert block["complete"], f"{task_type}: metrics with incomplete evidence -> " + ", ".join(
        f"{key} ({block['lines'][key]['missing']})" for key in block["incomplete_keys"]
    )


@pytest.mark.parametrize("task_type", sorted(ALL_SCORERS))
def test_every_metric_carries_a_confidence_interval(task_type: str) -> None:
    """A number shown without an interval looks more precise than it was measured.

    Three of the four task types had an interval; the embedding path had NONE
    and nobody noticed. `recall@5` stood as a single decimal number.
    """
    block = _build(ALL_SCORERS[task_type]())
    without = [key for key, line in block["lines"].items() if not line["ci"]]
    assert not without, f"{task_type}: metrics without an interval {without}"


def test_the_judge_score_counts_only_the_answers_it_could_read() -> None:
    """The n of the judge average is not the TOTAL number of examples.

    Unreadable answers do not enter the average. Had the total example count
    been written, an average covering 51 of 60 examples would have been
    presented as one over 60 examples.
    """
    results = e.score_llm(_llm())
    line = _build(results)["lines"]["judge_score"]
    assert line["sample_count"] == results["judge"]["scored_count"]
    assert line["sample_count"] < results["support"]


def test_a_metric_without_a_denominator_is_reported_as_missing_not_hidden() -> None:
    """An undefined metric does not SILENTLY disappear.

    The recurring bug class in this repo is a hand-maintained mapping drifting
    from what it represents. Here the drift is not invisibility but an
    "incomplete evidence" in the UI.
    """
    results = {"gelecekte_eklenen_metrik": 0.5, "support": 10}
    block = _build(results)
    line = block["lines"]["gelecekte_eklenen_metrik"]
    assert not block["complete"]
    assert block["incomplete_keys"] == ["gelecekte_eklenen_metrik"]
    assert {"unit", "denominator", "ci", "ci_method", "source"} <= set(line["missing"])


def test_the_denominator_carries_a_stable_code_for_the_interface() -> None:
    """The denominator is the server's sentence; the UI builds the description from the code.

    The code is not part of the evidence contract (EVIDENCE_FIELDS): its absence
    does not make the line "incomplete evidence".
    """
    block = _build({"accuracy": 0.9, "recall@5": 0.4, "yeni_metrik": 0.1, "support": 10})
    assert block["lines"]["accuracy"]["denominator_code"] == "accuracy"
    assert block["lines"]["recall@5"]["denominator_code"] == "recall_at_k"
    assert block["lines"]["yeni_metrik"]["denominator_code"] is None
    assert "denominator_code" not in ev.EVIDENCE_FIELDS


def test_bookkeeping_numbers_are_not_presented_as_metrics() -> None:
    """`support` is not a measurement, it is how many examples were looked at."""
    results = {"accuracy": 0.9, "support": 100, "error_count": 10}
    assert ev.metric_keys(results) == ["accuracy"]


def test_the_suite_version_changes_when_the_measurement_changes() -> None:
    """Same version = comparable result.

    The fingerprint is computed from the content; if it were a hand-incremented
    number, two DIFFERENT measurements would carry the same version when someone
    forgot to bump it, and would be taken as comparable.
    """
    base = {
        "task_type": "text_classification",
        "modality": "text",
        "dataset_version_id": "dv-1",
        "metric_config": {"tpr_operating_points": [0.9]},
    }
    same = ev.suite_version(**base)  # type: ignore[arg-type]
    assert same == ev.suite_version(**base)  # type: ignore[arg-type]
    for changed in (
        {**base, "dataset_version_id": "dv-2"},
        {**base, "metric_config": {"tpr_operating_points": [0.95]}},
        {**base, "task_type": "asr"},
    ):
        assert ev.suite_version(**changed) != same, changed  # type: ignore[arg-type]


def test_completeness_is_derived_from_the_field_list_not_hand_written() -> None:
    """When a field is added to the contract, completeness must tighten on its own.

    If completeness were a hand-written condition, old lines would keep looking
    COMPLETE after a new field was added.
    """
    results = e.score_llm(_llm())
    block = _build(results)
    line = block["lines"]["eval_loss"]
    assert line["complete"]
    for field in ev.EVIDENCE_FIELDS:
        assert field in line, f"{field} missing from the evidence line"
        assert line[field] is not None, f"{field} empty in a line counted as complete"


def test_the_same_key_set_feeds_the_metric_rows_and_the_evidence_lines() -> None:
    """Both lists must come from a single source.

    With separate conditions a metric row without evidence could be created in
    the database.
    """
    results = e.score_classification(
        _classification(),
        domain="general",
        tpr_targets=[0.9],
        subgroup_field=None,
        compute_calibration=True,
    )
    block = _build(results)
    assert set(block["lines"]) == set(ev.metric_keys(results))


def test_a_single_computation_is_not_repeated_once_per_metric() -> None:
    """`asr_metrics` produces the four metrics in ONE call.

    With a separate function per metric the same computation would run four
    times PER resample. Measured: on a 200-utterance evaluation, separate calls
    took 80 seconds, a single pass 20 seconds.

    This test protects that gain - a slowdown is silent and nobody notices.
    """
    from unittest.mock import patch

    from app.services import metrics_compute as mc

    calls = 0
    original = mc.asr_metrics

    def counting(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    with patch.object(mc, "asr_metrics", counting):
        e.score_asr(_asr(20))

    # 1 (the real measurement) + the number of resamples. With a separate call
    # per metric it would be four times as much.
    ceiling = 1 + unc.DEFAULT_RESAMPLES
    assert calls <= ceiling, (
        f"asr_metrics called {calls} times, must be at most {ceiling}; "
        "the single pass is broken (recomputed per metric)"
    )


def test_the_perplexity_interval_method_is_language_neutral() -> None:
    """The interval method is shown in the UI; "eval_loss araliginin exp'i" used to show up
    in Turkish in the English UI. The UI translates `exp(<key>)`."""
    results = e.score_llm(_llm())
    methods = results["confidence"]["methods"]
    perplexity_key = next(key for key in methods if key.startswith("perplexity"))
    loss_key = perplexity_key.replace("perplexity", "eval_loss")
    assert methods[perplexity_key] == f"exp({loss_key})"
    line = results.get("evidence", {}).get("lines", {}).get(perplexity_key)
    if line is not None:
        assert line["ci_method"] == methods[perplexity_key]
