"""Inference latency measurement and carrying it to the promotion gate.

"This change raised accuracy by 3% but increased latency by 10%" is the only
kind of sentence a CTO can trust. This platform could not build that sentence:
`processing_seconds` was recorded only for some task types, aggregated nowhere
and did not show up in comparison.
"""

from __future__ import annotations

from typing import Any

from app.services.evaluation import latency_metrics
from app.services.registry import _latency_delta


def _predictions(seconds: list[float]) -> list[dict[str, Any]]:
    return [{"id": i, "processing_seconds": value} for i, value in enumerate(seconds)]


def test_unmeasured_latency_is_reported_as_unmeasured() -> None:
    """If not measured it is not made up - not even zero is written."""
    result = latency_metrics([{"id": 1, "y_pred": "a"}])
    assert result == {"measured": False, "sample_count": 0}


def test_percentiles_expose_slow_examples_that_the_mean_hides() -> None:
    """The mean hides a few slow examples; p95 makes them visible."""
    # 19 fast examples + 1 very slow one.
    result = latency_metrics(_predictions([0.01] * 19 + [2.0]))

    assert result["measured"] is True
    assert result["sample_count"] == 20
    assert result["mean_ms"] < 150
    assert result["max_ms"] == 2000.0
    assert result["p95_ms"] > result["p50_ms"]


def test_throughput_is_derived_from_the_same_samples() -> None:
    result = latency_metrics(_predictions([0.1] * 10))
    assert result["p50_ms"] == 100.0
    assert result["examples_per_second"] == 10.0


def test_single_sample_does_not_crash_percentiles() -> None:
    result = latency_metrics(_predictions([0.25]))
    assert result["p50_ms"] == result["p95_ms"] == 250.0


def test_promote_gate_reports_the_latency_cost_of_a_quality_gain() -> None:
    """The promotion decision must show quality and cost TOGETHER."""
    candidate = {"f1_macro": 0.91, "latency": latency_metrics(_predictions([0.11] * 10))}
    incumbent = {"f1_macro": 0.88, "latency": latency_metrics(_predictions([0.10] * 10))}

    delta = _latency_delta(candidate, incumbent)

    assert delta["measured"] is True
    assert delta["p50_ms"]["candidate"] == 110.0
    assert delta["p50_ms"]["incumbent"] == 100.0
    # 10% slowdown.
    assert delta["p50_ms"]["relative"] == 0.1


def test_latency_delta_is_silent_when_either_side_is_unmeasured() -> None:
    measured = {"latency": latency_metrics(_predictions([0.1]))}
    assert _latency_delta(measured, {"latency": {"measured": False}}) == {"measured": False}
    assert _latency_delta({}, {}) == {"measured": False}


def test_every_task_type_gets_latency_in_results() -> None:
    """Latency is added in ONE place, not per task type.

    It used to be aggregated only on the LLM path; classification - the most
    common task - was never measured.
    """
    import inspect

    from app.services import evaluation

    source = inspect.getsource(evaluation.score_evaluation_run)
    assert 'results["latency"] = latency_metrics(predictions)' in source
    # It must be OUTSIDE the branching by task type.
    assert source.index('results["latency"]') > source.index("results = score_llm(predictions")
