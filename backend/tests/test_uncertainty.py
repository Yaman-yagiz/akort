"""Reporting measurement uncertainty.

Real complaint: the platform wrote `accuracy: 0.882353, support: 51`.
With 51 samples the 95% interval of this value is [0.766, 0.945] - a number
written with six decimal places had an uncertainty of +-8.9 points.

Worse was the promote gate: it compared two models with these numbers and
called one "good". With 51 samples 0.85 and 0.90 CANNOT be distinguished.
"""

from __future__ import annotations

import pytest
from app.services import uncertainty as unc

# --- Wilson interval ---------------------------------------------------


def test_reported_accuracy_carries_nine_points_of_uncertainty() -> None:
    """The complaint itself: how precise is 0.882 with 51 samples?"""
    low, high = unc.wilson_interval(45, 51)  # 45/51 = 0.882
    assert low == pytest.approx(0.766, abs=0.01)
    assert high == pytest.approx(0.945, abs=0.01)
    half_width = (high - low) / 2
    assert half_width > 0.08, "with 51 samples the interval cannot be narrow"


def test_interval_narrows_as_samples_grow() -> None:
    """More samples -> a narrower interval. The expected basic behaviour."""
    widths = []
    for n in (50, 200, 1000, 5000):
        low, high = unc.wilson_interval(int(0.88 * n), n)
        widths.append(high - low)
    assert widths == sorted(widths, reverse=True)


def test_interval_stays_inside_zero_one() -> None:
    """The Wald interval gives [1,1] at p=1 and exceeds 1 at p=0.99; Wilson does not."""
    for successes, total in ((10, 10), (0, 10), (99, 100)):
        low, high = unc.wilson_interval(successes, total)
        assert 0.0 <= low <= high <= 1.0


def test_perfect_score_still_has_uncertainty() -> None:
    """10/10 correct DOES NOT MEAN the true accuracy is 1.0."""
    low, high = unc.wilson_interval(10, 10)
    assert low < 0.8, "even with a perfect score the lower bound cannot be 1.0"
    assert high == 1.0


def test_empty_sample_returns_zero_width() -> None:
    assert unc.wilson_interval(0, 0) == (0.0, 0.0)


# --- Bootstrap ---------------------------------------------------------


def test_bootstrap_brackets_the_point_estimate() -> None:
    items = [{"v": 1.0}] * 80 + [{"v": 0.0}] * 20  # mean 0.8
    interval = unc.bootstrap_ci(items, lambda sample: sum(i["v"] for i in sample) / len(sample))
    assert interval is not None
    assert interval[0] < 0.8 < interval[1]


def test_bootstrap_is_deterministic() -> None:
    """The same estimates must give the same interval.

    Otherwise a report looked at twice shows two different numbers and
    inspires no confidence.
    """
    items = [{"v": float(i % 3)} for i in range(120)]
    metric = lambda sample: sum(i["v"] for i in sample) / len(sample)  # noqa: E731
    assert unc.bootstrap_ci(items, metric) == unc.bootstrap_ci(items, metric)


def test_bootstrap_refuses_tiny_samples() -> None:
    """Producing an interval from a single sample is meaningless; returns None."""
    assert unc.bootstrap_ci([{"v": 1.0}], lambda s: s[0]["v"]) is None


def test_bootstrap_returns_none_when_metric_is_undefined() -> None:
    """If the metric is undefined for most samples, the interval is NOT MADE UP."""
    items = [{"v": 1.0}] * 10
    assert unc.bootstrap_ci(items, lambda _s: None) is None


# --- Distinguishability ------------------------------------------------


def test_fifty_samples_cannot_separate_five_points() -> None:
    """The second half of the complaint: the gate was comparing noise.

    With 51 samples the smallest difference distinguishable at 80% power is
    ~0.20 - that is, about TWENTY POINTS. On this gold set the difference
    between 0.85 and 0.90 cannot be measured.
    """
    detectable = unc.minimum_detectable_difference(51)
    assert detectable is not None
    assert detectable > 0.15, "with 51 samples the detection threshold is around twenty points"


def test_eight_hundred_samples_can() -> None:
    """Distinguishing a five-point difference at 80% power needs ~800 samples.

    Note: a calculation that only looks for STATISTICAL SIGNIFICANCE (ignoring
    power) says ~500. The threshold here is stricter because "the probability
    of actually catching the difference" is also required.
    """
    assert unc.minimum_detectable_difference(800) <= 0.05
    assert unc.minimum_detectable_difference(500) > 0.05


def test_detectable_difference_shrinks_with_samples() -> None:
    values = [unc.minimum_detectable_difference(n) for n in (100, 500, 2000)]
    assert all(v is not None for v in values)
    assert values == sorted(values, reverse=True)  # type: ignore[type-var]


# --- Summary and formatting --------------------------------------------


def test_summary_flags_small_gold_sets() -> None:
    summary = unc.summarize(sample_count=51, intervals={"accuracy": (0.77, 0.95)})
    assert summary["underpowered"] is True
    assert summary["minimum_detectable_difference"] > 0.05


def test_summary_does_not_flag_large_gold_sets() -> None:
    assert unc.summarize(sample_count=2000, intervals={})["underpowered"] is False


def test_summary_drops_missing_intervals() -> None:
    """An interval that cannot be computed does not enter the report as EMPTY."""
    summary = unc.summarize(sample_count=100, intervals={"a": (0.1, 0.2), "b": None})
    assert set(summary["intervals"]) == {"a"}
