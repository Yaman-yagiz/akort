"""Shape-preserving downsampling of metric series (min/max buckets).

Why: in a 20,000-step run, 10 metric keys make 200,000 points.
The screen cannot draw all of them (a chart is ~1000 pixels wide); the endpoint
used to load all points as ORM objects (1.7 s of event loop) and send 20 MB of
JSON.

Rule: the series is split into buckets with an equal number of points; from each
bucket the smallest and largest value (in step order) are taken. The first and last
points are ALWAYS kept. So:

- the series' peaks/troughs (loss spike, the spike before going NaN)
  are not lost - downsampling by averaging or taking every k-th point would
  erase them;
- the last value ("where it is now" in a live run) is always visible;
- the output length does not exceed `max_points`.

The same function is used both at the read endpoint (to the requested number of
points) and at write time (row limit per run, see `events.compact_run_metrics`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")

# Read endpoint default: more than enough for a typical chart width.
DEFAULT_MAX_POINTS = 1000
MAX_POINTS_LIMIT = 10_000
MIN_POINTS = 4


def downsample_minmax(points: Sequence[T], max_points: int, value: Callable[[T], float]) -> list[T]:
    """Reduces `points` (sorted by step) to at most `max_points` points.

    Returns at most two points per bucket (smallest, largest); one if both are
    the same point. On ties the first one seen is picked (stable, not order
    dependent). `max_points < 4` is treated as 4: first, last and the
    min/max of one bucket are the fewest points needed to carry the shape.
    """
    count = len(points)
    limit = max(MIN_POINTS, int(max_points))
    if count <= limit:
        return list(points)

    buckets = (limit - 2) // 2
    interior = count - 2
    out: list[T] = [points[0]]
    for bucket in range(buckets):
        start = 1 + (bucket * interior) // buckets
        end = 1 + ((bucket + 1) * interior) // buckets
        if start >= end:
            continue
        low = high = start
        low_value = high_value = value(points[start])
        for index in range(start + 1, end):
            current = value(points[index])
            if current < low_value:
                low, low_value = index, current
            elif current > high_value:
                high, high_value = index, current
        if low == high:
            out.append(points[low])
        else:
            first, second = (low, high) if low < high else (high, low)
            out.append(points[first])
            out.append(points[second])
    out.append(points[-1])
    return out


def split_budget(counts: dict[str, int], total: int, floor: int) -> dict[str, int]:
    """Splits the total point budget among keys (water filling).

    Keys with few points (evaluation metrics: a few points) are kept
    entirely; the remaining budget is split equally among keys with many points.
    Each key gets at least `floor` points.
    """
    budget: dict[str, int] = {}
    remaining = total
    ordered = sorted(counts.items(), key=lambda item: item[1])
    for index, (key, count) in enumerate(ordered):
        share = max(floor, remaining // max(1, len(ordered) - index))
        keep = min(count, share)
        budget[key] = keep
        remaining = max(0, remaining - keep)
    return budget
