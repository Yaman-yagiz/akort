"""Verifies that metric downsampling keeps the shape (BUG-perf-3).

If downsampling were "every k-th point" or an average, one-step spikes such as
a loss explosion would vanish from the chart. Rules: the first and last points
are always included, each bucket's min/max value is kept, the output does not
exceed `max_points`.
"""

from __future__ import annotations

import math
import random

import pytest
from app.services.metric_sampling import MIN_POINTS, downsample_minmax, split_budget


def _series(count: int, seed: int = 7) -> list[tuple[int, float]]:
    rng = random.Random(seed)
    return [(step, math.sin(step / 50) + rng.uniform(-0.1, 0.1)) for step in range(count)]


def _values(points: list[tuple[int, float]]) -> list[float]:
    return [value for _step, value in points]


def test_short_series_is_returned_unchanged() -> None:
    points = _series(50)
    assert downsample_minmax(points, 100, value=lambda p: p[1]) == points


@pytest.mark.parametrize("max_points", [4, 5, 10, 101, 1000])
def test_output_never_exceeds_max_points(max_points: int) -> None:
    points = _series(20_000)
    kept = downsample_minmax(points, max_points, value=lambda p: p[1])
    assert len(kept) <= max_points


def test_first_and_last_points_are_always_kept() -> None:
    points = _series(10_000)
    kept = downsample_minmax(points, 64, value=lambda p: p[1])
    assert kept[0] == points[0]
    assert kept[-1] == points[-1], "a live run must show 'where it is now'"


def test_global_spike_and_dip_survive() -> None:
    points = _series(20_000)
    points[7_777] = (7_777, 50.0)  # loss explosion
    points[12_345] = (12_345, -50.0)
    kept = downsample_minmax(points, 100, value=lambda p: p[1])
    assert (7_777, 50.0) in kept
    assert (12_345, -50.0) in kept
    assert max(_values(kept)) == max(_values(points))
    assert min(_values(kept)) == min(_values(points))


def test_every_bucket_keeps_its_extremes() -> None:
    """Not only the global extremes: each bucket's min/max is kept."""
    points = _series(1_002)
    max_points = 102  # 50 buckets x 20 inner points
    kept = set(downsample_minmax(points, max_points, value=lambda p: p[1]))
    interior = points[1:-1]
    buckets = (max_points - 2) // 2
    for bucket in range(buckets):
        chunk = interior[bucket * 20 : (bucket + 1) * 20]
        assert min(chunk, key=lambda p: p[1]) in kept
        assert max(chunk, key=lambda p: p[1]) in kept


def test_order_is_preserved() -> None:
    points = _series(5_000)
    kept = downsample_minmax(points, 200, value=lambda p: p[1])
    steps = [step for step, _value in kept]
    assert steps == sorted(steps)
    assert len(set(steps)) == len(steps), "the same point must not be returned twice"


def test_constant_series_does_not_explode() -> None:
    """On ties one point per bucket: a constant series cannot exceed 2 x bucket points."""
    points = [(step, 1.0) for step in range(10_000)]
    kept = downsample_minmax(points, 100, value=lambda p: p[1])
    assert len(kept) <= 100
    assert kept[0] == points[0] and kept[-1] == points[-1]


def test_tiny_budget_is_raised_to_the_minimum() -> None:
    points = _series(1_000)
    kept = downsample_minmax(points, 1, value=lambda p: p[1])
    assert len(kept) <= MIN_POINTS
    assert kept[0] == points[0] and kept[-1] == points[-1]


def test_works_on_index_ranges() -> None:
    """The read endpoint works with array aggregation: points are indices."""
    values = [float(v) for v in _values(_series(3_000))]
    kept = downsample_minmax(range(len(values)), 50, value=values.__getitem__)
    assert kept[0] == 0 and kept[-1] == len(values) - 1
    assert values.index(max(values)) in kept


def test_budget_keeps_small_keys_whole() -> None:
    counts = {"train/loss": 30_000, "train/lr": 30_000, "eval/f1": 40, "eval/loss": 40}
    budget = split_budget(counts, 10_000, floor=200)
    assert budget["eval/f1"] == 40 and budget["eval/loss"] == 40
    assert budget["train/loss"] == budget["train/lr"] == (10_000 - 80) // 2
    assert sum(budget.values()) <= 10_000


def test_budget_floor_applies_when_many_keys() -> None:
    counts = {f"k{i}": 5_000 for i in range(100)}
    budget = split_budget(counts, 1_000, floor=200)
    assert all(value == 200 for value in budget.values())
