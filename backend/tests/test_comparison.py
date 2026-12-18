"""Run comparison: a winner is named only if the difference is distinguishable."""

from __future__ import annotations

from typing import Any

from app.services import comparison as cmp


def _results(
    value: float, ci: list[float] | None, *, suite: str = "sv1-a", split: str = "s1"
) -> dict[str, Any]:
    return {
        "evidence": {
            "lines": {
                "f1_macro": {
                    "value": value,
                    "ci": ci,
                    "sample_count": 51,
                    "suite_version": suite,
                    "split_hash": split,
                }
            }
        }
    }


def test_overlapping_intervals_do_not_crown_a_winner() -> None:
    """The phase's acceptance criterion: an overlapping difference is not shown as "winner"."""
    verdict = cmp.compare_metric(
        _results(0.84, [0.78, 0.89]), _results(0.86, [0.80, 0.91]), "f1_macro"
    )
    assert verdict["verdict"] == cmp.INDISTINGUISHABLE
    assert "candidate_better" not in verdict


def test_separated_intervals_name_the_better_run() -> None:
    verdict = cmp.compare_metric(
        _results(0.60, [0.55, 0.65]), _results(0.85, [0.80, 0.90]), "f1_macro"
    )
    assert verdict["verdict"] == cmp.DISTINGUISHABLE
    assert verdict["candidate_better"] is True


def test_lower_is_better_metrics_are_judged_in_the_right_direction() -> None:
    def loss(value: float, ci: list[float]) -> dict[str, Any]:
        results = _results(value, ci)
        results["evidence"]["lines"]["eval_loss"] = results["evidence"]["lines"].pop("f1_macro")
        return results

    verdict = cmp.compare_metric(loss(2.0, [1.9, 2.1]), loss(1.0, [0.9, 1.1]), "eval_loss")
    assert verdict["verdict"] == cmp.DISTINGUISHABLE
    assert verdict["candidate_better"] is True


def test_different_suite_versions_are_not_compared_at_all() -> None:
    """If different things were measured, NO winner is named even if distinguishable."""
    verdict = cmp.compare_metric(
        _results(0.60, [0.55, 0.65], suite="sv1-a"),
        _results(0.90, [0.85, 0.95], suite="sv1-b"),
        "f1_macro",
    )
    assert verdict["verdict"] == cmp.NOT_COMPARABLE
    assert "candidate_better" not in verdict


def test_a_different_split_is_not_comparable_either() -> None:
    verdict = cmp.compare_metric(
        _results(0.60, [0.55, 0.65], split="s1"),
        _results(0.90, [0.85, 0.95], split="s2"),
        "f1_macro",
    )
    assert verdict["verdict"] == cmp.NOT_COMPARABLE


def test_a_metric_without_an_interval_is_named_as_such() -> None:
    verdict = cmp.compare_metric(_results(0.6, None), _results(0.9, [0.85, 0.95]), "f1_macro")
    assert verdict["verdict"] == cmp.NO_INTERVAL


def test_the_promote_gate_and_the_compare_page_share_one_overlap_rule() -> None:
    """Two separate "does it overlap" definitions could give two verdicts on the same results."""
    import inspect

    from app.services import registry

    source = inspect.getsource(registry._significance)
    assert "intervals_overlap(" in source
    assert "left[0] > right[1]" not in source


def test_the_newest_common_suite_version_is_chosen() -> None:
    """Results measured on different sets are not put side by side."""
    version, chosen = cmp.pick_common_evaluations(
        {
            "a": [
                {"eval_run_id": "a2", "suite_version": "sv1-new", "finished_at": "2026-09-02"},
                {"eval_run_id": "a1", "suite_version": "sv1-old", "finished_at": "2026-09-01"},
            ],
            "b": [{"eval_run_id": "b1", "suite_version": "sv1-old", "finished_at": "2026-09-01"}],
        }
    )
    assert version == "sv1-old"
    assert chosen["a"]["eval_run_id"] == "a1"
    assert chosen["b"]["eval_run_id"] == "b1"


def test_without_a_common_version_each_run_keeps_its_latest() -> None:
    version, chosen = cmp.pick_common_evaluations(
        {
            "a": [{"eval_run_id": "a1", "suite_version": "sv1-x", "finished_at": "1"}],
            "b": [{"eval_run_id": "b1", "suite_version": "sv1-y", "finished_at": "1"}],
        }
    )
    assert version is None
    assert chosen["a"]["eval_run_id"] == "a1"


def test_an_unevaluated_run_does_not_erase_the_others_common_version() -> None:
    """Seen in live verification: two runs were on the same set, the third was never
    evaluated, and the screen said "no common set version"."""
    version, chosen = cmp.pick_common_evaluations(
        {
            "a": [{"eval_run_id": "a1", "suite_version": "sv1-x", "finished_at": "1"}],
            "b": [{"eval_run_id": "b1", "suite_version": "sv1-x", "finished_at": "2"}],
            "c": [],
        }
    )
    assert version == "sv1-x"
    assert chosen["c"] is None
