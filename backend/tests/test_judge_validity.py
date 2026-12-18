"""The judge's VALIDITY: position bias and a three-valued verdict.

Determinism was measured and it held. But a study of 21 judges, 9 providers and
about 541,000 judgements (arXiv 2606.19544) found: in TWO PRODUCTION judges
with test-retest reliability >0.95, serious position bias (>0.10) is present
at the same time.

What we measured was exactly test-retest reliability.
"""

from __future__ import annotations

from typing import Any

import pytest
from app.core.errors import ValidationError
from app.services import judge
from app.services.evaluation import apply_judge_validity

MEASURED_BASE: dict[str, Any] = {
    "mean": 3.2,
    "distinct_scores": 3,
    "parse_failure_rate": 0.02,
    "degenerate": False,
    "degenerate_criteria": [],
    "scale": [1, 5],
    "reference_mean": 4.5,
    "position": {
        "measured": True,
        "first_position_rate": 0.5,
        "conflict_rate": 0.0,
        "position_biased": False,
        "inconsistent": False,
    },
    "human_agreement": {
        "kappa": 0.72,
        "meets_floor": True,
        "interpretation": "iyi",
        "raw_agreement": 0.88,
        "inflation": 0.16,
        "floor": 0.6,
    },
}


def _verdict(**overrides: Any) -> dict[str, Any]:
    return apply_judge_validity({**MEASURED_BASE, **overrides})["validity"]


# --- The math of position swapping ----------------------------------------


def _pairs(first: int | None, second: int | None, count: int = 40) -> list[dict[str, Any]]:
    return [{"first_order": first, "second_order": second} for _ in range(count)]


def test_a_content_driven_judge_shows_no_position_preference() -> None:
    """A judge that looks at content picks the same content in both orders.

    Answer 1 = model, answer 2 = gold. If gold wins in both orders the
    first-position rate comes out at exactly 0.50.
    """
    summary = judge.summarize_position_probe(_pairs(2, 1))
    assert summary is not None
    assert summary["first_position_rate"] == 0.5
    assert summary["conflict_rate"] == 0.0
    assert summary["position_biased"] is False
    assert summary["reference_win_rate"] == 1.0


def test_a_judge_that_always_picks_the_first_slot_is_caught() -> None:
    summary = judge.summarize_position_probe(_pairs(1, 1))
    assert summary is not None
    assert summary["first_position_rate"] == 1.0
    assert summary["position_bias"] == 0.5
    assert summary["position_biased"] is True
    # The same pair picked two different contents in the two orders: a conflict.
    assert summary["conflict_rate"] == 1.0
    assert summary["inconsistent"] is True


def test_a_judge_that_always_picks_the_second_slot_is_caught_too() -> None:
    """Bias can go either way; the absolute deviation is measured."""
    summary = judge.summarize_position_probe(_pairs(2, 2))
    assert summary is not None
    assert summary["first_position_rate"] == 0.0
    assert summary["position_bias"] == 0.5
    assert summary["position_biased"] is True


def test_unreadable_decisions_are_counted_not_treated_as_a_preference() -> None:
    """An unreadable decision is NOT a preference.

    Counting it in the rate would treat the judge's silence as a judgement.
    """
    mixed = _pairs(2, 1, count=30) + _pairs(None, None, count=10)
    summary = judge.summarize_position_probe(mixed)
    assert summary is not None
    assert summary["pair_count"] == 30
    assert summary["unreadable_count"] == 10
    assert summary["first_position_rate"] == 0.5


def test_a_judge_that_reads_nothing_is_reported_as_unmeasured() -> None:
    summary = judge.summarize_position_probe(_pairs(None, None, count=5))
    assert summary is not None
    assert summary["measured"] is False
    assert summary["reason"]


def test_a_small_probe_is_marked_underpowered() -> None:
    summary = judge.summarize_position_probe(_pairs(2, 1, count=6))
    assert summary is not None
    assert summary["underpowered"] is True
    assert any("pairs were compared" in w for w in summary["warnings"])


# --- Three-valued verdict --------------------------------------------------


def test_all_checks_measured_and_passed_is_trusted() -> None:
    verdict = _verdict()
    assert verdict["verdict"] == "trusted"
    assert verdict["failed"] == []
    assert verdict["not_measured"] == []


def test_an_unmeasured_check_never_counts_as_a_pass() -> None:
    """This is the whole point of the phase.

    Before, `trustworthy` looked at the two measured things and said "trustworthy".
    Now everything unmeasured is listed by name and the verdict is not
    rounded up.
    """
    verdict = _verdict(position=None, human_agreement=None, reference_mean=None)
    assert verdict["verdict"] == "unverified"
    assert verdict["failed"] == []
    assert set(verdict["not_measured"]) == {
        "position_bias",
        "human_agreement",
        "reference_discrimination",
    }


def test_position_bias_alone_makes_the_judge_untrusted() -> None:
    """Even if all other checks pass."""
    biased = {
        **MEASURED_BASE["position"],
        "position_biased": True,
        "first_position_rate": 0.78,
        "warnings": ["The judge systematically prefers the answer in the first slot."],
    }
    verdict = _verdict(position=biased)
    assert verdict["verdict"] == "untrusted"
    assert verdict["failed"] == ["position_bias"]


def test_a_kappa_below_the_floor_makes_the_judge_untrusted() -> None:
    verdict = _verdict(
        human_agreement={
            "kappa": 0.31,
            "meets_floor": False,
            "interpretation": "zayif",
            "raw_agreement": 0.72,
            "inflation": 0.41,
            "floor": 0.6,
        }
    )
    assert verdict["verdict"] == "untrusted"
    assert verdict["failed"] == ["human_agreement"]
    # The message SAYS how inflated the raw agreement is: of the apparent 72%
    # agreement, 41 points are due to chance.
    detail = next(c["detail"] for c in verdict["checks"] if c["name"] == "human_agreement")
    assert "41" in detail and "72" in detail


def test_the_reference_check_is_actually_performed_now() -> None:
    """The module description PROMISED this check but it was not done.

    `reference_mean` was computed and shown on screen, and never compared
    with the model's mean.
    """
    # The gold answer scored higher than the model's answer: passes.
    assert _verdict(reference_mean=4.5)["verdict"] == "trusted"
    # Scored the same: the judge CANNOT TELL the two apart.
    verdict = _verdict(reference_mean=3.2)
    assert verdict["verdict"] == "untrusted"
    assert verdict["failed"] == ["reference_discrimination"]


def test_the_reference_failure_names_both_readings() -> None:
    """There are two readings and both must be written.

    The judge MAY not discriminate; the model MAY also really be at reference
    level. Writing only one reading would hide the other.
    """
    verdict = _verdict(reference_mean=3.0)
    detail = next(c["detail"] for c in verdict["checks"] if c["name"] == "reference_discrimination")
    assert "may not discriminate" in detail
    assert "at reference level" in detail


def test_every_check_appears_with_a_status_and_a_reason() -> None:
    """A verdict without reasons is not a verdict."""
    verdict = _verdict(position=None)
    names = {c["name"] for c in verdict["checks"]}
    assert names == {
        "discrimination",
        "readability",
        "reference_discrimination",
        "position_bias",
        "human_agreement",
    }
    for check in verdict["checks"]:
        assert check["status"] in {"passed", "failed", "not_measured"}
        assert check["detail"], f"{check['name']} has no reason"


def test_every_check_carries_a_code_and_the_numbers_of_its_sentence() -> None:
    """The UI builds the sentence in its own language; the server text is an ASCII Turkish fallback.

    There used to be only `detail` ("Orneklerin %38'i puanlanamadi"), and it
    showed in Turkish in the English UI too; the number could not be
    formatted per language either.
    """
    verdict = _verdict(parse_failure_rate=0.375)
    by_name = {check["name"]: check for check in verdict["checks"]}
    for check in verdict["checks"]:
        assert check["code"], f"{check['name']} has no code"
        assert isinstance(check["params"], dict)
    readability = by_name["readability"]
    assert readability["code"] == "parse_failures_high"
    assert readability["params"] == {"unreadable_fraction": 0.375}
    assert "38%" in readability["detail"]  # the old text stays as a fallback
    assert by_name["discrimination"]["params"] == {"distinct_scores": 3}
    assert by_name["human_agreement"]["params"]["interpretation"] == "iyi"


def test_a_failed_position_check_names_each_reason_by_code() -> None:
    position = judge.summarize_position_probe(_pairs(1, 1, count=8))
    assert position is not None
    # A judge that picks the first position in both orders: biased, conflicting,
    # and 8 pairs are too few. Warning texts and codes are produced in the same order.
    assert [item["code"] for item in position["warning_items"]] == [
        "position_biased",
        "position_inconsistent",
        "position_underpowered",
    ]
    assert len(position["warning_items"]) == len(position["warnings"])
    biased = position["warning_items"][0]
    assert biased == {
        "code": "position_biased",
        "params": {"variant": "first", "first_position_rate": 1.0},
    }

    check = next(c for c in _verdict(position=position)["checks"] if c["name"] == "position_bias")
    assert check["code"] == "position_failed"
    codes = [part["code"] for part in check["parts"]]
    assert codes[: len(position["warning_items"])] == [i["code"] for i in position["warning_items"]]
    # 8 pairs is below the minimum of 20: the reasoning ends with a caveat.
    assert codes[-1] == "position_caveat"
    assert check["parts"][-1]["params"]["minimum_pairs"] == judge.MIN_POSITION_PROBE


def test_a_legacy_position_block_without_codes_keeps_the_server_sentence() -> None:
    """In an old position block without codes no reasons can be built; `parts` stays empty."""
    legacy = {
        **MEASURED_BASE["position"],
        "position_biased": True,
        "first_position_rate": 0.8,
        "pair_count": 30,
        "warnings": ["The judge systematically prefers the answer in the first slot."],
    }
    check = next(c for c in _verdict(position=legacy)["checks"] if c["name"] == "position_bias")
    assert check["code"] == "position_failed"
    assert "parts" not in check
    assert check["detail"].startswith("The judge systematically prefers")


def test_an_unreadable_position_probe_carries_a_reason_code() -> None:
    summary = judge.summarize_position_probe(_pairs(None, None, count=5))
    assert summary is not None
    assert summary["reason_code"] == "position_no_decision"
    assert summary["reason"]  # ASCII Turkish fallback


def test_applying_the_verdict_twice_gives_the_same_answer() -> None:
    """The function is called before and after observations arrive.

    If it were not idempotent, the second call could produce a different
    verdict from the first and it would be unclear which one is valid.
    """
    once = apply_judge_validity(dict(MEASURED_BASE))
    twice = apply_judge_validity(once)
    assert once["validity"] == twice["validity"]
    assert once["trustworthy"] == twice["trustworthy"]


def test_the_pairwise_prompt_is_not_part_of_the_fingerprint() -> None:
    """The fingerprint marks the comparability of SCORES.

    The swap prompt produces no score, it measures the judge itself. Had it
    been included, adding this measurement would have shown ALL past scores as
    not comparable - although the scores did not change.
    """
    rubric = [{"key": "dogruluk", "description": "Cevap dogru mu"}]
    config = {"judge": {"enabled": True, "rubric": rubric}}
    resolved = judge.resolve(config, model_ref="test/model")
    assert resolved is not None
    assert resolved["pairwise_template"] == judge.PAIRWISE_TEMPLATE

    without_pairwise = {k: v for k, v in resolved.items() if k != "pairwise_template"}
    assert judge.fingerprint(without_pairwise) == resolved["fingerprint"]


def test_the_position_probe_can_be_turned_off_but_not_set_negative() -> None:
    rubric = [{"key": "dogruluk", "description": "Cevap dogru mu"}]
    off = judge.resolve(
        {"judge": {"enabled": True, "rubric": rubric, "position_probe": 0}},
        model_ref="test/model",
    )
    assert off is not None and off["position_probe"] == 0

    with pytest.raises(ValidationError):
        judge.resolve(
            {"judge": {"enabled": True, "rubric": rubric, "position_probe": -1}},
            model_ref="test/model",
        )
