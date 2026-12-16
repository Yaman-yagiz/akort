"""Cikarim gecikmesi olcumu ve terfi kapisina tasinmasi.

"Bu degisiklik dogrulugu %3 artirdi ama gecikmeyi %10 yukseltti" cumlesi
bir CTO'nun guvenebilecegi tek cumle turu. Bu platform o cumleyi
kuramiyordu: `processing_seconds` yalnizca bazi gorev tiplerinde
kaydediliyor, hicbir yerde toplanmiyor ve karsilastirmada gorunmuyordu.
"""

from __future__ import annotations

from typing import Any

from app.services.evaluation import latency_metrics
from app.services.registry import _latency_delta


def _predictions(seconds: list[float]) -> list[dict[str, Any]]:
    return [{"id": i, "processing_seconds": value} for i, value in enumerate(seconds)]


def test_unmeasured_latency_is_reported_as_unmeasured() -> None:
    """Olculmediyse uydurulmaz - sifir da yazilmaz."""
    result = latency_metrics([{"id": 1, "y_pred": "a"}])
    assert result == {"measured": False, "sample_count": 0}


def test_percentiles_expose_slow_examples_that_the_mean_hides() -> None:
    """Ortalama birkac yavas ornegi gizler; p95 onlari gorunur kilar."""
    # 19 hizli ornek + 1 cok yavas.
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
    """Terfi karari kaliteyi ve maliyeti BIRLIKTE gostermeli."""
    candidate = {"f1_macro": 0.91, "latency": latency_metrics(_predictions([0.11] * 10))}
    incumbent = {"f1_macro": 0.88, "latency": latency_metrics(_predictions([0.10] * 10))}

    delta = _latency_delta(candidate, incumbent)

    assert delta["measured"] is True
    assert delta["p50_ms"]["candidate"] == 110.0
    assert delta["p50_ms"]["incumbent"] == 100.0
    # %10 yavaslama.
    assert delta["p50_ms"]["relative"] == 0.1


def test_latency_delta_is_silent_when_either_side_is_unmeasured() -> None:
    measured = {"latency": latency_metrics(_predictions([0.1]))}
    assert _latency_delta(measured, {"latency": {"measured": False}}) == {"measured": False}
    assert _latency_delta({}, {}) == {"measured": False}


def test_every_task_type_gets_latency_in_results() -> None:
    """Gecikme gorev tipine gore degil, TEK yerden eklenir.

    Once yalnizca LLM yolunda toplaniyordu; siniflandirma - en yaygin
    gorev - hic olculmuyordu.
    """
    import inspect

    from app.services import evaluation

    source = inspect.getsource(evaluation.score_evaluation_run)
    assert 'results["latency"] = latency_metrics(predictions)' in source
    # Gorev tipine gore dallanmanin DISINDA olmali.
    assert source.index('results["latency"]') > source.index("results = score_llm(predictions")
