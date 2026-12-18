"""Measurement uncertainty: confidence interval and distinguishability.

Why this module exists
----------------------
The platform wrote `accuracy: 0.882353`. On 51 samples the 95% confidence
interval of this value is [0.766, 0.945] - i.e. +-8.9 points. A number written
with six decimal places had an uncertainty of nine points.

This is the other side of the contract's "unmeasured values are not made up"
principle: the value was not made up, but it was shown MORE PRECISELY THAN IT
WAS MEASURED.

Worse was the promote gate: it compared two models with these numbers and
did not say whether the difference was noise. On 51 samples 0.85 and 0.90
CANNOT be told apart; that takes about 500 samples.

Two methods
-----------
`wilson_interval` is for proportions (like accuracy): closed form, fast and
more accurate than the normal approximation on small samples. The Wald
interval (p +- z*se) pushes the interval past the bounds at small n; Wilson
does not.

`bootstrap_ci` works for any metric (F1, WER, nDCG...): predictions are
resampled with replacement and the metric is recomputed every time. F1 is
NOT a proportion, so Wilson does not apply to it.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import Any

# Default confidence level. If changed, `Z_SCORES` must be extended.
DEFAULT_LEVEL = 0.95

# z values of common levels. A table is used because `scipy` is not a dependency
# of this layer and adding it for a single number makes no sense.
Z_SCORES = {0.90: 1.6449, 0.95: 1.9600, 0.99: 2.5758}

# Number of bootstrap iterations. 1000 is a common and sufficient baseline for
# a percentile interval; more does not narrow the interval meaningfully but
# grows the duration linearly.
DEFAULT_RESAMPLES = 1000

# Below this number the confidence interval is wider than the metric itself and
# comparison becomes meaningless. The value is not a threshold but a WARNING limit.
SMALL_SAMPLE_THRESHOLD = 200


def _z(level: float) -> float:
    return Z_SCORES.get(round(level, 2), Z_SCORES[DEFAULT_LEVEL])


def wilson_interval(
    successes: int, total: int, *, level: float = DEFAULT_LEVEL
) -> tuple[float, float]:
    """Wilson score interval for a PROPORTION.

    The Wald interval (p +- z*se) spills outside [0,1] on small samples and its
    width comes out as zero when p=0 or p=1 - both are wrong. Wilson stays
    meaningful in both cases.
    """
    if total <= 0:
        return (0.0, 0.0)
    z = _z(level)
    p = successes / total
    denominator = 1 + z * z / total
    center = p + z * z / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    low = (center - spread) / denominator
    high = (center + spread) / denominator
    return (max(0.0, round(low, 6)), min(1.0, round(high, 6)))


def _percentile_interval(
    values: list[float], *, level: float, resamples: int
) -> tuple[float, float] | None:
    if len(values) < resamples // 2:
        # The metric stayed undefined in more than half the samples; NOTHING is
        # returned instead of producing an interval.
        return None
    values.sort()
    tail = (1 - level) / 2
    low = values[max(0, int(tail * len(values)) - 1)]
    high = values[min(len(values) - 1, int((1 - tail) * len(values)))]
    return (round(low, 6), round(high, 6))


def bootstrap_vector(
    items: Sequence[Any],
    compute: Callable[[Sequence[Any]], dict[str, Any]],
    keys: Sequence[str],
    *,
    level: float = DEFAULT_LEVEL,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 42,
) -> dict[str, tuple[float, float] | None]:
    """Used when a single computation returns several metrics.

    `mc.asr_metrics` produces the raw and normalized forms of WER and CER
    together in one call; `mc.retrieval_metrics` produces recall and nDCG
    together for each k. If a separate function were given for each metric,
    the same computation would run four or seven times PER resample.

    Measured: on a 200-utterance ASR evaluation, separate calls take 80
    seconds, a single pass 20 seconds. Same numbers, a quarter of the
    cost.
    """
    n = len(items)
    if n < 2 or not keys:
        return dict.fromkeys(keys)
    rng = random.Random(seed)
    collected: dict[str, list[float]] = {key: [] for key in keys}
    for _ in range(resamples):
        sample = [items[rng.randrange(n)] for _ in range(n)]
        produced = compute(sample)
        for key in keys:
            value = produced.get(key)
            if (
                isinstance(value, int | float)
                and not isinstance(value, bool)
                and math.isfinite(value)
            ):
                collected[key].append(float(value))
    return {
        key: _percentile_interval(values, level=level, resamples=resamples)
        for key, values in collected.items()
    }


def bootstrap_many(
    items: Sequence[Any],
    metrics: dict[str, Callable[[Sequence[Any]], float | None]],
    *,
    level: float = DEFAULT_LEVEL,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 42,
) -> dict[str, tuple[float, float] | None]:
    """Computes several metrics on the SAME resamples.

    Calling `bootstrap_ci` separately for each metric costs two things:
    resampling is repeated N times and each metric sees DIFFERENT samples.
    The second matters more - two intervals in the same report come from
    different universes and cannot be interpreted together.

    Use this when the metrics are SEPARATE computations; use
    `bootstrap_vector` when a single computation returns several metrics.
    """

    def compute(sample: Sequence[Any]) -> dict[str, Any]:
        return {key: metric(sample) for key, metric in metrics.items()}

    return bootstrap_vector(
        items, compute, list(metrics), level=level, resamples=resamples, seed=seed
    )


def bootstrap_ci(
    items: Sequence[Any],
    metric: Callable[[Sequence[Any]], float | None],
    *,
    level: float = DEFAULT_LEVEL,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Percentile bootstrap interval for any metric.

    `items` are prediction records, `metric` is a function that produces a
    single number from them. Samples are drawn WITH REPLACEMENT; the metric
    is recomputed from scratch on every iteration.

    The seed is fixed: the same predictions give the same interval. Otherwise
    a report viewed twice would show two different intervals and inspire no
    confidence.
    """
    return bootstrap_many(items, {"_": metric}, level=level, resamples=resamples, seed=seed)["_"]


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    level: float = DEFAULT_LEVEL,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Bootstrap interval for the mean of PER-sample scores.

    Metrics like `exact_match` and `rouge_l` are the mean of per-sample
    scores. In this case recomputing the metric on every iteration is
    unnecessary: the scores are computed once and resampling is done over
    them. The result is MATHEMATICALLY IDENTICAL, and the cost is a sum
    instead of ROUGE-L's quadratic LCS.

    For metrics that are not means (like WER; total edit distance divided by
    total words) this shortcut is WRONG - they are fully recomputed with
    `bootstrap_many`.
    """
    n = len(values)
    if n < 2:
        return None
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        means.append(total / n)
    return _percentile_interval(means, level=level, resamples=resamples)


def minimum_detectable_difference(
    total: int, *, baseline: float = 0.85, level: float = DEFAULT_LEVEL, power: float = 0.80
) -> float | None:
    """The SMALLEST difference that can be distinguished with this sample count.

    Standard power calculation for comparing two proportions. The returned
    value means "with this gold set only a difference of this size can count
    as meaningful"; smaller differences cannot be separated from noise.
    """
    if total < 2:
        return None
    z_alpha = _z(level)
    # One-sided z for power: 0.80 -> 0.8416
    z_beta = {0.80: 0.8416, 0.90: 1.2816}.get(round(power, 2), 0.8416)
    variance = baseline * (1 - baseline)
    if variance <= 0:
        return None
    difference = (z_alpha + z_beta) * math.sqrt(2 * variance / total)
    return round(min(1.0, difference), 4)


# Metrics defined on [0, 1]. When the bootstrap interval collapses to a single
# point at the scale BOUNDARY (0 or 1), the Wilson boundary interval can be used
# for these; metrics whose range is undefined (like WER) are only flagged.
UNIT_INTERVAL_KEYS = frozenset(
    {
        "accuracy",
        "f1_macro",
        "f1_micro",
        "f1_weighted",
        "roc_auc",
        "pr_auc",
        "exact_match",
        "rouge_l",
        "exact_match_normalized",
        "rouge_l_normalized",
        "mrr",
        "brier_score",
        "expected_calibration_error",
    }
)
UNIT_INTERVAL_PREFIXES = ("recall@", "ndcg@", "hit_rate@", "precision@")

METHOD_WILSON_BOUNDARY = "wilson_boundary"

_BOUNDARY_EPS = 1e-9


def _unit_interval(key: str) -> bool:
    return key in UNIT_INTERVAL_KEYS or key.startswith(UNIT_INTERVAL_PREFIXES)


def repair_degenerate(
    intervals: dict[str, tuple[float, float] | None],
    *,
    sample_count: int,
    level: float = DEFAULT_LEVEL,
) -> tuple[dict[str, tuple[float, float] | None], dict[str, str], dict[str, str]]:
    """Finds intervals COLLAPSED to a single point and repairs them where possible.

    On a perfect result (F1 = 1.0) every resample also gives 1.0 and the
    percentile interval becomes [1.0, 1.0]. That means "zero uncertainty";
    yet the real interval of a 1.0 measured on 75 samples is wide. In the
    same report, F1 showing [1, 1] while accuracy's Wilson interval was
    [0.951, 1.0] was a claim of excessive precision.

    Returns: (new intervals, method changes, collapse notes).
    For [0, 1] metrics whose value is at the boundary, the Wilson boundary
    interval (n = `sample_count`) is used and the method is written as
    `wilson_boundary`. Other collapses are not changed but are flagged with
    a NOTE; they do not stay silent.
    """
    repaired = dict(intervals)
    method_overrides: dict[str, str] = {}
    notes: dict[str, str] = {}
    for key, interval in intervals.items():
        if interval is None:
            continue
        low, high = interval
        if high - low > _BOUNDARY_EPS:
            continue
        at_top = low >= 1.0 - _BOUNDARY_EPS
        at_bottom = high <= _BOUNDARY_EPS
        if _unit_interval(key) and sample_count > 0 and (at_top or at_bottom):
            successes = sample_count if at_top else 0
            repaired[key] = wilson_interval(successes, sample_count, level=level)
            method_overrides[key] = METHOD_WILSON_BOUNDARY
            notes[key] = (
                "The bootstrap interval collapsed to a single point (every resample gave the "
                f"same value). The value is at the edge of the scale, so a Wilson boundary "
                f"interval with n={sample_count} was used; the real uncertainty is NOT zero."
            )
        else:
            notes[key] = (
                "The bootstrap interval collapsed to a single point; this does NOT mean the "
                "uncertainty is zero (few or identical samples). Do not read the interval "
                "as certainty."
            )
    return repaired, method_overrides, notes


def summarize(
    *,
    sample_count: int,
    intervals: dict[str, tuple[float, float] | None],
    level: float = DEFAULT_LEVEL,
    method: str = "bootstrap",
    methods: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The uncertainty block added to the report.

    `method` is the block's overall method, `methods` is the method PER METRIC.
    They are separate because two methods coexist in a single report:
    `accuracy` is a proportion and is computed with Wilson, `f1_macro` is not
    a proportion and needs bootstrap. A single field saying "wilson+bootstrap"
    DOES NOT SAY which number was produced with which.

    Intervals collapsed to a single point are repaired by `repair_degenerate`
    or flagged (`degenerate_intervals`).
    """
    detectable = minimum_detectable_difference(sample_count, level=level)
    intervals, overrides, degenerate = repair_degenerate(
        intervals, sample_count=sample_count, level=level
    )
    resolved = {
        key: overrides.get(key) or (methods or {}).get(key, method)
        for key, value in intervals.items()
        if value is not None
    }
    return {
        "level": level,
        "method": method,
        "methods": resolved,
        "sample_count": sample_count,
        "intervals": {k: list(v) for k, v in intervals.items() if v is not None},
        "degenerate_intervals": degenerate,
        # A small gold set is not an error; but if a comparison will be made,
        # the user MUST KNOW it.
        "underpowered": sample_count < SMALL_SAMPLE_THRESHOLD,
        "minimum_detectable_difference": detectable,
    }
