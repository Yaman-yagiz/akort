"""Agreement measurement: kappa must match textbook values.

A wrong kappa silently produces a wrong result: a judge gets a "valid"
stamp or is rejected unfairly. So the formula is checked against known
values, not against our own intuition.
"""

from __future__ import annotations

import pytest
from app.services import agreement as ag


def test_cohen_kappa_matches_the_textbook_example() -> None:
    """Classic 2x2 table: a=20, b=5, c=10, d=15 -> kappa 0.40.

    Po = 35/50 = 0.70, Pe = (25*30 + 25*20) / 2500 = 0.50,
    kappa = (0.70 - 0.50) / (1 - 0.50) = 0.40
    """
    a = ["E"] * 25 + ["H"] * 25
    b = ["E"] * 20 + ["H"] * 5 + ["E"] * 10 + ["H"] * 15
    assert ag.cohen_kappa(a, b) == pytest.approx(0.40, abs=1e-6)


def test_perfect_and_perfectly_opposite_agreement() -> None:
    assert ag.cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    # WORSE than chance. A negative kappa is not a bug, it is a finding: it means
    # judgements are systematically reversed.
    assert ag.cohen_kappa(["a", "b", "a", "b"], ["b", "a", "b", "a"]) == -1.0


def test_a_single_observed_category_is_undefined_not_zero() -> None:
    """The denominator is zero; kappa CANNOT BE COMPUTED.

    Returning zero would mean "no better than chance", whereas the correct
    statement is "cannot be computed". The two are different things and lead to
    different decisions.
    """
    assert ag.cohen_kappa(["a"] * 10, ["a"] * 10) is None


def test_ordinal_scales_are_weighted_because_a_near_miss_is_not_a_miss() -> None:
    """Saying 5 instead of 4 is not the same disagreement as saying 5 instead of 1.

    Unweighted kappa counts both as "did not match" and shows the real
    agreement on rubric scores as WORSE than it is.
    """
    judge = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    human = [1, 2, 3, 4, 5, 2, 3, 4, 5, 4]
    cats = [1, 2, 3, 4, 5]
    plain = ag.cohen_kappa(judge, human, categories=cats)
    linear = ag.cohen_kappa(judge, human, weights="linear", categories=cats)
    quadratic = ag.cohen_kappa(judge, human, weights="quadratic", categories=cats)
    assert plain is not None and linear is not None and quadratic is not None
    assert plain < linear < quadratic


def test_the_report_shows_how_much_exact_match_inflates() -> None:
    """The literature found an inflation of 33-41 points.

    If raw matching is reported alone, the judge looks better than it is.
    The report shows both together and the DIFFERENCE separately.
    """
    # Imbalanced distribution: both sides mostly say "5", matching looks
    # high but the discriminating power is low.
    judge = [5] * 45 + [1, 2, 3, 4, 5]
    human = [5] * 45 + [5, 5, 5, 5, 5]
    report = ag.compare(judge, human, categories=[1, 2, 3, 4, 5])
    assert report["raw_agreement"] > 0.85
    assert report["kappa"] is not None
    assert report["kappa"] < report["raw_agreement"]
    assert report["inflation"] == pytest.approx(report["raw_agreement"] - report["kappa"], abs=1e-6)


def test_a_small_reference_set_is_marked_underpowered() -> None:
    """With few samples kappa itself is noise; it is measured but no
    decision is built on it."""
    report = ag.compare(["a", "b", "a"], ["a", "b", "b"])
    assert report["underpowered"] is True
    assert report["minimum_items"] == ag.MIN_ITEMS


def test_the_floor_is_stricter_for_critical_domains() -> None:
    judge = human = ["a", "b"] * 20
    normal = ag.compare(judge, human)
    critical = ag.compare(judge, human, critical=True)
    assert normal["floor"] == ag.KAPPA_PRACTICAL_FLOOR
    assert critical["floor"] == ag.KAPPA_CRITICAL_FLOOR
    assert critical["floor"] > normal["floor"]


def test_interpretation_covers_every_band_including_worse_than_chance() -> None:
    assert ag.interpret(None) == "hesaplanamadi"
    assert ag.interpret(-0.3) == "sanstan kotu"
    assert ag.interpret(0.1) == "yok denecek kadar az"
    assert ag.interpret(0.3) == "zayif"
    assert ag.interpret(0.5) == "orta"
    assert ag.interpret(0.7) == "iyi"
    assert ag.interpret(0.9) == "cok iyi"
