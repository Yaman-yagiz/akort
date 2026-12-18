"""ACCURACY of the judge report (BUG-evalexp-2, 9, 10, 11) and the loss name (BUG-evalexp-22).

Each test reproduces at unit level a case seen in the live review.
"""

from __future__ import annotations

from typing import Any

from app.services import agreement, judge
from app.services import evaluation as e

CRITERIA = ["dogruluk", "aciklik"]


def _row(index: int, scores: dict[str, int], unparsed: list[str] | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": index,
        "y_true": "altin cevap",
        "y_pred": "model cevabi",
        "loss": 1.0 + index / 10,
        "loss_scope": "completion",
        "judge_scores": scores,
        "judge_unparsed": unparsed if unparsed is not None else [],
    }
    if scores:
        row["judge_score"] = round(sum(scores.values()) / len(scores), 4)
    return row


def _check(summary: dict[str, Any], name: str) -> dict[str, Any]:
    return next(c for c in summary["validity"]["checks"] if c["name"] == name)


# --- BUG-evalexp-11: a fully unreadable judge STAYS in the report ----------


def test_a_fully_unreadable_judge_is_still_reported() -> None:
    """A 0.5B judge was unreadable in 12/12 calls and the `judge` block fell out of the report."""
    predictions = [_row(i, {}, list(CRITERIA)) for i in range(6)]
    results = e.score_llm(predictions, judge_criteria=CRITERIA)
    block = results["judge"]
    assert block["scored_count"] == 0
    assert block["mean"] is None
    assert block["parse_failure_rate"] == 1.0
    assert block["validity"]["verdict"] == e.JUDGE_UNTRUSTED
    assert _check(block, "readability")["status"] == e.CHECK_FAILED
    assert _check(block, "discrimination")["status"] == e.CHECK_NOT_MEASURED
    # An unmeasured score is not produced as a METRIC.
    assert "judge_score" not in results


def test_no_judge_block_when_the_judge_was_not_used() -> None:
    predictions = [{"y_true": "a", "y_pred": "a", "loss": 1.0, "loss_scope": "completion"}]
    assert "judge" not in e.score_llm(predictions)


# --- BUG-evalexp-10: unreadability per criterion ----------------------------


def test_per_criterion_parse_failures_are_not_hidden() -> None:
    """1 of 16 calls was unreadable: the container said 0.0625, the report 0.0."""
    predictions = [_row(i, {"dogruluk": 3 + i % 2, "aciklik": 4}) for i in range(8)]
    predictions[2] = _row(2, {"aciklik": 4}, ["dogruluk"])
    block = e.score_judge(predictions, CRITERIA)
    assert block is not None
    assert block["parse_failure_rate"] == 0.0625
    assert block["parse_failure_basis"] == "call"
    assert block["per_criterion_parse_failure_rate"] == {"dogruluk": 0.125, "aciklik": 0.0}
    # The old (per-sample) rate is carried separately: every sample has at least one score.
    assert block["unscored_sample_rate"] == 0.0


def test_criteria_are_recovered_from_rows_when_identity_is_missing() -> None:
    predictions = [_row(i, {"aciklik": 4}, ["dogruluk"]) for i in range(4)]
    block = e.score_judge(predictions)
    assert block is not None
    assert block["criteria"] == ["aciklik", "dogruluk"]
    assert block["parse_failure_rate"] == 0.5


# --- BUG-evalexp-2: human agreement on few samples does NOT say "passed" ---


def _measured_summary(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "mean": 3.2,
        "scored_count": 40,
        "distinct_scores": 3,
        "parse_failure_rate": 0.0,
        "degenerate": False,
        "degenerate_criteria": [],
        "scale": [1, 5],
        "reference_mean": 4.5,
        "position": {
            "measured": True,
            "pair_count": 40,
            "unreadable_count": 0,
            "first_position_rate": 0.5,
            "conflict_rate": 0.0,
            "position_biased": False,
            "inconsistent": False,
            "underpowered": False,
        },
        "human_agreement": agreement.compare(
            [1, 2, 3, 4, 5] * 5, [1, 2, 3, 4, 5] * 5, weights="linear"
        ),
    }
    base.update(overrides)
    return e.apply_judge_validity(base)


def test_everything_measured_with_enough_items_is_trusted() -> None:
    assert _measured_summary()["validity"]["verdict"] == e.JUDGE_TRUSTED


def test_underpowered_perfect_kappa_is_not_a_pass() -> None:
    """n=8, kappa=1.0 -> the live report said 'human_agreement: passed'."""
    human = agreement.compare([1, 2, 3, 4, 5, 1, 2, 3], [1, 2, 3, 4, 5, 1, 2, 3], weights="linear")
    assert human["kappa"] == 1.0 and human["underpowered"] is True
    summary = _measured_summary(human_agreement=human)
    assert _check(summary, "human_agreement")["status"] == e.CHECK_NOT_MEASURED
    assert summary["validity"]["verdict"] == e.JUDGE_UNVERIFIED


def test_underpowered_bad_kappa_still_fails() -> None:
    """The cautious direction: with little evidence no 'passed', but 'failed' is allowed."""
    human = agreement.compare([1, 2, 3, 4, 5, 1, 2, 3], [5, 4, 3, 2, 1, 5, 4, 3], weights="linear")
    summary = _measured_summary(human_agreement=human)
    assert _check(summary, "human_agreement")["status"] == e.CHECK_FAILED


# --- BUG-evalexp-9: position swap with few / unreadable pairs does NOT say "passed" --


def test_position_probe_with_mostly_unreadable_pairs_is_not_a_pass() -> None:
    """7 of 8 pairs were unreadable; 'passed' was declared with the remaining 1 pair."""
    pairs = [{"first_order": 2, "second_order": 1}] + [
        {"first_order": None, "second_order": None} for _ in range(7)
    ]
    position = judge.summarize_position_probe(pairs)
    assert position is not None and position["measured"] is True
    summary = _measured_summary(position=position)
    check = _check(summary, "position_bias")
    assert check["status"] == e.CHECK_NOT_MEASURED
    assert "7 cift okunamadi" in check["detail"]


def test_position_bias_seen_on_few_pairs_still_fails() -> None:
    pairs = [{"first_order": 1, "second_order": 1} for _ in range(6)]
    summary = _measured_summary(position=judge.summarize_position_probe(pairs))
    assert _check(summary, "position_bias")["status"] == e.CHECK_FAILED


def test_many_readable_unbiased_pairs_pass() -> None:
    pairs = [{"first_order": 2, "second_order": 1} for _ in range(25)]
    summary = _measured_summary(position=judge.summarize_position_probe(pairs))
    assert _check(summary, "position_bias")["status"] == e.CHECK_PASSED


# --- BUG-evalexp-22: two different losses under the same name ----------------


def test_completion_scoped_loss_is_eval_loss() -> None:
    predictions = [
        {"y_true": "a", "y_pred": "a", "loss": 2.0, "loss_scope": "completion"},
        {"y_true": "b", "y_pred": "c", "loss": 4.0, "loss_scope": "completion"},
    ]
    results = e.score_llm(predictions)
    assert results["eval_loss"] == 3.0
    assert results["loss_definition"]["key"] == "eval_loss"
    assert "eval_loss_full_sequence" not in results


def test_full_sequence_loss_never_carries_the_eval_loss_name() -> None:
    """The old runner wrote the prompt-inclusive loss as `eval_loss` (3.92 vs 2.94)."""
    predictions = [
        {"y_true": "a", "y_pred": "a", "loss": 2.0},
        {"y_true": "b", "y_pred": "c", "loss": 4.0},
    ]
    results = e.score_llm(predictions)
    assert "eval_loss" not in results and "perplexity" not in results
    assert results["eval_loss_full_sequence"] == 3.0
    assert "perplexity_full_sequence" in results
    assert "KARSILASTIRILAMAZ" in results["loss_definition"]["text"]
