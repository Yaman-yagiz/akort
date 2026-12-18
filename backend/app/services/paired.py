"""Paired comparison: two results measured on the SAME samples.

Why this module exists
----------------------
The comparison screen and the promote gate named a winner only when the two
confidence intervals did not overlap. That rule treats the two results as two
INDEPENDENT measurements. They are not: both models answered the same
questions, and a question that is hard for one is usually hard for the other.
The per-sample difference cancels that shared difficulty; comparing two
separate intervals does not, so the overlap rule misses most real differences.

Measured with this module on a simulation (500 shared questions, the two
models' correctness correlated at about 0.4, 400 trials per case):

    true gap about 4.5 points:  overlap rule 3.5% of trials, paired 56%
    no true gap:                overlap rule 0%,             paired 3.3%

The paired interval stays within the 5% error its 95% level allows when there
is no difference, and finds a real one about sixteen times as often.

Method
------
The rows of the two prediction files are matched by sample `id`. The samples
are resampled TOGETHER (one bootstrap draw picks the same samples on both
sides), the metric is recomputed on each side, and the interval is the
percentile interval of the difference. A winner is named only when the
interval excludes zero.

A draw is written as a WEIGHT per sample (how many times it was drawn), so the
metric of 1000 draws is a matrix product, not 1000 Python loops: the
comparison screen computes this on request. The seed is fixed; the same two
files always give the same interval.

Which metrics
-------------
  - means of per-sample scores: accuracy, exact_match(_normalized),
    judge_score, eval_loss(_full_sequence);
  - perplexity: exp of the mean loss;
  - F1 (macro, micro, weighted), recomputed from the labels.

Every definition here must give the SAME number as the scorer in
`evaluation.py` on the whole file; `tests/test_paired.py` checks it.

The rest (ROUGE-L, WER, ROC-AUC, nDCG, latency...) keep the overlap rule and
the result says so (`unsupported_metric`). ROUGE-L's per-sample score is a
quadratic LCS, too slow to recompute on request; the others are not computed
from per-sample rows here.

When there is no paired result
------------------------------
  - `no_sample_ids`: a row has no `id`, or an id repeats; rows cannot be matched.
  - `different_samples`: the two files do not hold the same ids (a run cut
    short, a sample limit).
  - `missing_values`: a sample has no value for the metric on one side (an
    unreadable judge answer, a row without a loss). Comparing only the shared
    rows would compare something else than the two reported numbers.
  - `predictions_unavailable`: a prediction file could not be read.

The caller then falls back to the overlap rule; nothing is guessed.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from app.core.logging import get_logger
from app.services import metrics_compute as mc
from app.services import uncertainty as unc

log = get_logger(__name__)

METHOD_PAIRED = "paired_bootstrap"
METHOD_OVERLAP = "interval_overlap"

NO_SAMPLE_IDS = "no_sample_ids"
DIFFERENT_SAMPLES = "different_samples"
MISSING_VALUES = "missing_values"
UNSUPPORTED_METRIC = "unsupported_metric"
PREDICTIONS_UNAVAILABLE = "predictions_unavailable"

# Bootstrap draws are processed in blocks of this many: a draw over n samples is a
# row of n weights, and 1000 x n at once would hold n thousand integers in memory.
_BLOCK = 100

# Same value as `evaluation.LOSS_SCOPE_COMPLETION` (imported there lazily to keep
# this module free of the evaluation service's imports).
_LOSS_SCOPE_COMPLETION = "completion"

Rows = list[dict[str, Any]]
# A statistic receives the rows and a (draws x samples) weight matrix and returns
# one value per draw. With a single row of ones it is the metric on the whole file.
Statistic = Callable[[Rows, np.ndarray], np.ndarray | None]


def index_rows(predictions: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]] | None:
    """Prediction rows by sample id; None if an id is missing or repeated."""
    indexed: dict[str, dict[str, Any]] = {}
    for row in predictions:
        sample_id = row.get("id")
        if sample_id is None or str(sample_id) in indexed:
            return None
        indexed[str(sample_id)] = row
    return indexed


async def load_indexed_rows(eval_run_id: uuid.UUID | str) -> dict[str, dict[str, Any]] | str:
    """The indexed rows of one evaluation, or the reason code why there are none."""
    from app.services.evaluation import load_predictions

    try:
        predictions = await load_predictions(uuid.UUID(str(eval_run_id)))
    except Exception:
        log.warning("paired.predictions_unavailable", eval_run_id=str(eval_run_id))
        return PREDICTIONS_UNAVAILABLE
    indexed = index_rows(predictions)
    return NO_SAMPLE_IDS if indexed is None else indexed


# --- Statistics -------------------------------------------------------------


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    result: np.ndarray = (weights @ values) / values.shape[0]
    return result


def _mean_of(value: Callable[[dict[str, Any]], float | None]) -> Statistic:
    def statistic(rows: Rows, weights: np.ndarray) -> np.ndarray | None:
        values = [value(row) for row in rows]
        if any(v is None for v in values):
            return None
        return _weighted_mean(np.asarray(values, dtype=float), weights)

    return statistic


def _text_pair(row: dict[str, Any]) -> tuple[str, str] | None:
    if row.get("y_true") is None or row.get("y_pred") is None:
        return None
    return str(row["y_true"]), str(row["y_pred"])


def _exact_match(row: dict[str, Any]) -> float | None:
    pair = _text_pair(row)
    return None if pair is None else float(pair[0].strip() == pair[1].strip())


def _exact_match_normalized(row: dict[str, Any]) -> float | None:
    pair = _text_pair(row)
    if pair is None:
        return None
    return float(mc.normalize_text(pair[0]) == mc.normalize_text(pair[1]))


def _label_match(row: dict[str, Any]) -> float | None:
    pair = _text_pair(row)
    return None if pair is None else float(pair[0] == pair[1])


def _judge_score(row: dict[str, Any]) -> float | None:
    value = row.get("judge_score")
    return float(value) if isinstance(value, int | float) else None


def _loss(completion_scope: bool) -> Statistic:
    """Mean loss, under the same scope rule as `score_llm` chooses its key."""

    def statistic(rows: Rows, weights: np.ndarray) -> np.ndarray | None:
        values = [row.get("loss") for row in rows]
        if not all(isinstance(v, int | float) for v in values):
            return None
        all_completion = all(row.get("loss_scope") == _LOSS_SCOPE_COMPLETION for row in rows)
        if all_completion != completion_scope:
            return None
        return _weighted_mean(np.asarray(values, dtype=float), weights)

    return statistic


def _perplexity(completion_scope: bool) -> Statistic:
    loss = _loss(completion_scope)

    def statistic(rows: Rows, weights: np.ndarray) -> np.ndarray | None:
        mean_loss = loss(rows, weights)
        if mean_loss is None:
            return None
        with np.errstate(over="ignore"):
            values: np.ndarray = np.exp(mean_loss)
        return values if bool(np.all(np.isfinite(values))) else None

    return statistic


def _f1(kind: str) -> Statistic:
    """F1 from weighted TP/FP/FN, the definition of `mc.f1_scores`.

    The label set is the one `score_classification` uses: every label seen in
    `y_true` or `y_pred` of the whole file, fixed for every draw (a class that a
    draw happens to miss counts with F1 0, as it does in the scorer's interval).
    """

    def statistic(rows: Rows, weights: np.ndarray) -> np.ndarray | None:
        pairs = [_text_pair(row) for row in rows]
        if any(p is None for p in pairs):
            return None
        y_true = [p[0] for p in pairs if p is not None]
        y_pred = [p[1] for p in pairs if p is not None]
        labels = sorted({*y_true, *y_pred})
        position = {label: i for i, label in enumerate(labels)}
        actual = np.zeros((len(rows), len(labels)))
        predicted = np.zeros((len(rows), len(labels)))
        actual[np.arange(len(rows)), [position[v] for v in y_true]] = 1.0
        predicted[np.arange(len(rows)), [position[v] for v in y_pred]] = 1.0

        tp = weights @ (actual * predicted)
        support = weights @ actual
        fp = weights @ predicted - tp
        fn = support - tp
        denominator = 2 * tp + fp + fn
        per_class = np.divide(
            2 * tp, denominator, out=np.zeros_like(denominator), where=denominator > 0
        )
        if kind == "f1_macro":
            result: np.ndarray = per_class.mean(axis=1)
            return result
        if kind == "f1_weighted":
            total = support.sum(axis=1)
            weighted: np.ndarray = (per_class * support).sum(axis=1) / np.where(total > 0, total, 1)
            return weighted
        tp_all = tp.sum(axis=1)
        micro_denominator = 2 * tp_all + fp.sum(axis=1) + fn.sum(axis=1)
        micro: np.ndarray = np.divide(
            2 * tp_all,
            micro_denominator,
            out=np.zeros_like(micro_denominator),
            where=micro_denominator > 0,
        )
        return micro

    return statistic


STATISTICS: dict[str, Statistic] = {
    "accuracy": _mean_of(_label_match),
    "exact_match": _mean_of(_exact_match),
    "exact_match_normalized": _mean_of(_exact_match_normalized),
    "judge_score": _mean_of(_judge_score),
    "eval_loss": _loss(completion_scope=True),
    "eval_loss_full_sequence": _loss(completion_scope=False),
    "perplexity": _perplexity(completion_scope=True),
    "perplexity_full_sequence": _perplexity(completion_scope=False),
    "f1_macro": _f1("f1_macro"),
    "f1_micro": _f1("f1_micro"),
    "f1_weighted": _f1("f1_weighted"),
}


def whole_file_value(predictions: Sequence[dict[str, Any]], metric: str) -> float | None:
    """The metric on the whole file (every weight 1); the parity tests use it."""
    statistic = STATISTICS.get(metric)
    if statistic is None:
        return None
    rows = list(predictions)
    value = statistic(rows, np.ones((1, len(rows))))
    return None if value is None else float(value[0])


# --- Paired difference ------------------------------------------------------


def unavailable(reason: str) -> dict[str, Any]:
    return {"available": False, "reason": reason}


def paired_difference(
    baseline: Mapping[str, dict[str, Any]] | str,
    candidate: Mapping[str, dict[str, Any]] | str,
    metric: str,
    *,
    level: float = unc.DEFAULT_LEVEL,
    resamples: int = unc.DEFAULT_RESAMPLES,
    seed: int = 42,
) -> dict[str, Any]:
    """Interval of `candidate - baseline` over the same samples.

    `baseline` / `candidate` are indexed rows (`index_rows`) or the reason code
    `load_indexed_rows` returned. The result always carries `available`; when
    False, `reason` says why and the caller keeps the overlap rule.
    """
    statistic = STATISTICS.get(metric)
    if statistic is None:
        return unavailable(UNSUPPORTED_METRIC)
    if isinstance(baseline, str):
        return unavailable(baseline)
    if isinstance(candidate, str):
        return unavailable(candidate)
    if set(baseline) != set(candidate):
        return unavailable(DIFFERENT_SAMPLES)
    ids = sorted(baseline)
    n = len(ids)
    if n < 2:
        return unavailable(DIFFERENT_SAMPLES)
    base_rows = [baseline[i] for i in ids]
    cand_rows = [candidate[i] for i in ids]

    ones = np.ones((1, n))
    base_value = statistic(base_rows, ones)
    cand_value = statistic(cand_rows, ones)
    if base_value is None or cand_value is None:
        return unavailable(MISSING_VALUES)

    rng = np.random.default_rng(seed)
    probabilities = np.full(n, 1.0 / n)
    differences: list[np.ndarray] = []
    remaining = resamples
    while remaining > 0:
        block = min(_BLOCK, remaining)
        weights = rng.multinomial(n, probabilities, size=block).astype(float)
        base = statistic(base_rows, weights)
        cand = statistic(cand_rows, weights)
        if base is None or cand is None:  # pragma: no cover - same rows as above
            return unavailable(MISSING_VALUES)
        differences.append(cand - base)
        remaining -= block

    # The same percentile rule as `uncertainty._percentile_interval`.
    ordered = np.sort(np.concatenate(differences))
    tail = (1 - level) / 2
    low = float(ordered[max(0, int(tail * resamples) - 1)])
    high = float(ordered[min(resamples - 1, int((1 - tail) * resamples))])
    if not (math.isfinite(low) and math.isfinite(high)):
        return unavailable(MISSING_VALUES)
    low, high = round(low, 6), round(high, 6)
    return {
        "available": True,
        "method": METHOD_PAIRED,
        "pairs": n,
        "difference": round(float(cand_value[0] - base_value[0]), 6),
        "ci": [low, high],
        "level": level,
        "resamples": resamples,
        # An interval that touches zero cannot separate the two; zero itself counts.
        "distinguishable": not (low <= 0.0 <= high),
    }
