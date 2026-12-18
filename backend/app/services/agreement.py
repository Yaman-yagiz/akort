"""Agreement measurement: raw match and Cohen's kappa (judge vs. human).

Why this module exists
----------------------
The platform measured DETERMINISM for the judge: when the same answer is
scored twice, does the same number come out? It was measured and it held
(same mean across three runs, exactly: 1.2692). That is a good signal but
NOT ENOUGH.

A systematic study over 21 judges, 9 providers, 3 benchmark sets and about
541,000 judgements (arXiv 2606.19544) shows three things:

1. There is a **33-41 point** inflation between exact match and Cohen's kappa.
   Exact match makes the judge's discriminative power look BETTER than it is,
   because both sides can give the same answer by chance and exact match
   cannot tell that apart.

2. Judge rankings shift by **up to 14 places** depending on the benchmark set.

3. **Two production judges with test-retest reliability >0.95 also show
   serious position bias (>0.10).**

The third point concerns this platform directly: what we measure is
EXACTLY test-retest reliability. So a judge we call "reliable" today may
have position bias and we cannot see it.

What kappa corrects
-------------------
Raw match ignores that the two sides can also give the same answer BY
CHANCE. In a two-label task even blind guessing gives 50% agreement; more
if the label distribution is imbalanced. Kappa removes chance agreement
from the denominator:

    kappa = (observed - chance) / (1 - chance)

Zero means "no better than chance", 1 "full agreement", negative "WORSE
than chance". The last case is not an error but a meaningful finding: it
means the judge systematically judges the other way.

Thresholds
----------
In the literature the practical threshold is about 0.6, and 0.85 in critical
areas. And an important reverse reading: **if humans cannot reach ~0.7
with each other, the problem is in the rubric, not the automation.** This
is why human-human agreement is measured separately.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

# Practical thresholds from the literature. They are NOT a gate but a
# frame for interpretation: a judge above the threshold is not "correct",
# while the number of a judge below it should not be used in comparisons.
KAPPA_POOR = 0.20
KAPPA_FAIR = 0.40
KAPPA_MODERATE = 0.60
KAPPA_STRONG = 0.80

# Floor required for automation to replace humans.
KAPPA_PRACTICAL_FLOOR = 0.60
# Floor required in critical areas (health, safety).
KAPPA_CRITICAL_FLOOR = 0.85
# If humans agree with each other below this, the problem is in the rubric.
HUMAN_RUBRIC_FLOOR = 0.70

# Below this number kappa itself is noise; it is computed but does not
# count as "measured".
MIN_ITEMS = 20


def raw_agreement(a: Sequence[Any], b: Sequence[Any]) -> float:
    """Exact match rate.

    Must NOT be REPORTED on its own: it includes chance agreement and makes
    discriminative power look better than it is. It is computed here only to
    show the DIFFERENCE from kappa.
    """
    if not a:
        return 0.0
    matches = sum(1 for x, y in zip(a, b, strict=True) if x == y)
    return round(matches / len(a), 6)


def _weight(x: Any, y: Any, scheme: str | None, categories: list[Any]) -> float:
    """DISAGREEMENT weight between two categories (0 = full agreement)."""
    if x == y:
        return 0.0
    if scheme is None:
        return 1.0
    # On an ordinal scale the difference between 1 and 2 is not the same as
    # between 1 and 5. Unweighted kappa counts both as "disagreement" and
    # makes real agreement on rubric scores look WORSE than it is.
    try:
        index_x = categories.index(x)
        index_y = categories.index(y)
    except ValueError:
        return 1.0
    span = len(categories) - 1
    if span <= 0:
        return 0.0
    distance = abs(index_x - index_y) / span
    return distance if scheme == "linear" else distance * distance


def cohen_kappa(
    a: Sequence[Any],
    b: Sequence[Any],
    *,
    weights: str | None = None,
    categories: Sequence[Any] | None = None,
) -> float | None:
    """Chance-corrected agreement between TWO raters.

    `weights`:
      - `None`: unweighted. For categorical labels (label, preference).
      - `"linear"` / `"quadratic"`: for ordinal scales (rubric score).
        Disagreement between neighbouring scores is penalised less than
        between distant scores.

    `categories` sets the ORDER on ordinal scales; if not given, the observed
    values are sorted.

    If only one category was observed, kappa is UNDEFINED and None is
    returned: the denominator is zero. Returning zero would mean "no better
    than chance", whereas the correct statement is "cannot be computed".
    """
    if not a or len(a) != len(b):
        return None
    total = len(a)
    if categories is None:
        observed_categories = sorted({*a, *b}, key=lambda v: (isinstance(v, str), v))
    else:
        observed_categories = list(categories)
    if len(observed_categories) < 2:
        return None

    counts_a = Counter(a)
    counts_b = Counter(b)

    observed_disagreement = (
        sum(_weight(x, y, weights, observed_categories) for x, y in zip(a, b, strict=True)) / total
    )
    expected_disagreement = sum(
        (counts_a[x] / total) * (counts_b[y] / total) * _weight(x, y, weights, observed_categories)
        for x in observed_categories
        for y in observed_categories
    )
    if expected_disagreement == 0:
        return None
    return round(1 - observed_disagreement / expected_disagreement, 6)


def interpret(kappa: float | None) -> str:
    """Verbal meaning of a kappa value."""
    if kappa is None:
        return "hesaplanamadi"
    if kappa < 0:
        return "sanstan kotu"
    if kappa < KAPPA_POOR:
        return "yok denecek kadar az"
    if kappa < KAPPA_FAIR:
        return "zayif"
    if kappa < KAPPA_MODERATE:
        return "orta"
    if kappa < KAPPA_STRONG:
        return "iyi"
    return "cok iyi"


def compare(
    judge: Sequence[Any],
    human: Sequence[Any],
    *,
    weights: str | None = None,
    categories: Sequence[Any] | None = None,
    critical: bool = False,
) -> dict[str, Any]:
    """Agreement report between a judge and a human reference.

    Raw match and kappa are reported TOGETHER, plus the difference between
    them. The difference measures how much exact match is inflated; the
    literature found 33-41 points. Seeing what our own data shows is better
    than trusting someone else's number.
    """
    count = len(judge)
    kappa = cohen_kappa(judge, human, weights=weights, categories=categories)
    raw = raw_agreement(judge, human) if count else None
    floor = KAPPA_CRITICAL_FLOOR if critical else KAPPA_PRACTICAL_FLOOR
    return {
        "item_count": count,
        "raw_agreement": raw,
        "kappa": kappa,
        "weights": weights,
        # Inflation of exact match. If it is high, saying "the judge is good"
        # from the raw rate is MISLEADING.
        "inflation": (round(raw - kappa, 6) if raw is not None and kappa is not None else None),
        "interpretation": interpret(kappa),
        "floor": floor,
        "meets_floor": bool(kappa is not None and kappa >= floor),
        # With few samples kappa itself is noise.
        "underpowered": count < MIN_ITEMS,
        "minimum_items": MIN_ITEMS,
    }
