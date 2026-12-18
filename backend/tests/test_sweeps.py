"""Hyperparameter sweep.

Section 18 left this out of scope; the user decided to open it.
The design decision itself is tested: **there is no separate runner.**
Every trial is a normal training job and goes through all rules unchanged,
including preflight, the VRAM gate, the disk threshold, the queue and
retention. Keeping a gate in two places caused the same bug in this project
many times: one is updated, the other forgotten.
"""

from __future__ import annotations

import pytest
from app.core.errors import ValidationError
from app.services import sweeps

# --- Expanding the search space --------------------------------------------


def test_a_grid_is_the_full_cartesian_product() -> None:
    trials = sweeps.expand({"a": [1, 2], "b": ["x", "y", "z"]}, strategy="grid", max_trials=10)
    assert len(trials) == 6
    assert {(t["a"], t["b"]) for t in trials} == {
        (1, "x"),
        (1, "y"),
        (1, "z"),
        (2, "x"),
        (2, "y"),
        (2, "z"),
    }


def test_a_grid_larger_than_the_limit_is_refused_not_trimmed() -> None:
    """Trimming silently means saying we did the requested sweep when we did not.

    If the user described 24 combinations and the limit is 6, picking 6 of
    them and saying "sweep finished" would be wrong.
    """
    with pytest.raises(ValidationError) as error:
        sweeps.expand({"a": [1, 2, 3, 4], "b": [1, 2, 3], "c": [1, 2]}, max_trials=6)
    assert error.value.code == "sweep_grid_too_large"
    assert "24" in str(error.value)


def test_random_sampling_is_seeded_and_repeatable() -> None:
    space = {"a": [1, 2, 3, 4], "b": [1, 2, 3]}
    first = sweeps.expand(space, strategy="random", max_trials=5, seed=7)
    second = sweeps.expand(space, strategy="random", max_trials=5, seed=7)
    assert first == second, "the same seed must give the same trials"
    assert sweeps.expand(space, strategy="random", max_trials=5, seed=8) != first


def test_random_sampling_does_not_repeat_a_combination() -> None:
    trials = sweeps.expand({"a": [1, 2, 3], "b": [1, 2]}, strategy="random", max_trials=6, seed=1)
    assert len({tuple(sorted(t.items())) for t in trials}) == len(trials)


def test_a_numeric_range_is_expanded_evenly() -> None:
    trials = sweeps.expand({"lr": {"min": 0.0, "max": 1.0, "count": 5}}, max_trials=10)
    assert sorted(t["lr"] for t in trials) == [0.0, 0.25, 0.5, 0.75, 1.0]


def test_an_integer_range_stays_integer() -> None:
    """`lora_r: 8.0` would fail template validation."""
    trials = sweeps.expand({"lora_r": {"min": 8, "max": 32, "count": 3}}, max_trials=10)
    values = sorted(t["lora_r"] for t in trials)
    assert all(isinstance(v, int) for v in values), values


def test_a_float_field_with_whole_number_bounds_is_not_rounded() -> None:
    """The UI sends 0 and 1 as integers: `weight_decay` 0-1 used to become 0, 1."""
    space = sweeps.normalize_ranges(
        "llm-sft-lora",
        {
            "weight_decay": {"min": 0, "max": 1, "count": 3},
            "lora_r": {"min": 8.0, "max": 32.0, "count": 3},
            "learning_rate": [1e-4, 2e-4],
        },
    )
    trials = sweeps.expand(space, max_trials=20)
    assert sorted({t["weight_decay"] for t in trials}) == [0.0, 0.5, 1.0]
    lora = sorted({t["lora_r"] for t in trials})
    assert lora == [8, 20, 32] and all(isinstance(v, int) for v in lora)
    assert space["learning_rate"] == [1e-4, 2e-4]


@pytest.mark.parametrize(
    "space",
    [
        {},
        {"a": []},
        {"a": {"min": 5, "max": 1}},
        {"a": {"min": 1, "max": 5, "count": 1}},
        {"a": "liste degil"},
        {"a": list(range(20))},
    ],
)
def test_a_malformed_search_space_is_refused(space: dict) -> None:
    with pytest.raises(ValidationError):
        sweeps.expand(space, max_trials=10)


def test_an_unknown_strategy_is_refused() -> None:
    with pytest.raises(ValidationError) as error:
        sweeps.expand({"a": [1]}, strategy="bayesian", max_trials=5)
    assert error.value.code == "sweep_strategy_unknown"


def test_a_field_the_template_does_not_accept_is_refused_upfront() -> None:
    """Every trial was rejected one by one and the sweep still returned 201.

    The user saw "sweep started" and waited for results that would never come.
    If none of the trials to be generated can run, the sweep must NOT be created.
    """
    with pytest.raises(ValidationError) as error:
        sweeps.assert_fields_exist("text-classification", {"uydurma_alan": [1, 2]})
    assert error.value.code == "sweep_unknown_field"
    assert "learning_rate" in str(error.value), "the accepted fields must be listed"


def test_a_real_field_passes() -> None:
    assert (
        sweeps.assert_fields_exist(
            "text-classification", {"learning_rate": [1e-5], "class_weighting": ["none"]}
        )
        is None
    )


# --- Ranking ---------------------------------------------------------------


def _trial(name: str, value: float | None, status: str = "completed") -> dict:
    return {"job_id": name, "name": name, "status": status, "metric_value": value, "config": {}}


def test_higher_is_better_for_f1() -> None:
    ranked = sweeps.rank_trials(
        [_trial("a", 0.1), _trial("b", 0.5), _trial("c", 0.3)], "eval/f1_macro"
    )
    assert [t["name"] for t in ranked] == ["b", "c", "a"]


def test_lower_is_better_for_loss() -> None:
    ranked = sweeps.rank_trials([_trial("a", 0.1), _trial("b", 0.5), _trial("c", 0.3)], "eval/loss")
    assert [t["name"] for t in ranked] == ["a", "c", "b"]


def test_a_trial_without_a_metric_is_kept_but_unranked() -> None:
    """A 'bad result' and 'no result' are not the same thing.

    Dropping the failed ones from the list hides how many trials the sweep had.
    """
    ranked = sweeps.rank_trials(
        [_trial("a", 0.5), _trial("bos", None, status="failed")], "eval/f1_macro"
    )
    assert len(ranked) == 2
    assert ranked[0]["rank"] == 1
    assert ranked[-1]["rank"] is None
    assert ranked[-1]["name"] == "bos"


# --- Summary ---------------------------------------------------------------


def test_a_narrow_margin_is_flagged() -> None:
    """If the gap between the winner and the runner-up is small, the ranking may be noise."""
    trials = [_trial("a", 0.500), _trial("b", 0.499), _trial("c", 0.100)]
    summary = sweeps.summarize(trials, "eval/f1_macro")
    assert summary["best"]["name"] == "a"
    assert summary["margin"] == pytest.approx(0.001, abs=1e-6)
    assert summary["margin_is_narrow"] is True


def test_a_clear_winner_is_not_flagged() -> None:
    summary = sweeps.summarize([_trial("a", 0.9), _trial("b", 0.2)], "eval/f1_macro")
    assert summary["margin_is_narrow"] is False


def test_the_summary_counts_every_status() -> None:
    summary = sweeps.summarize(
        [_trial("a", 0.5), _trial("b", None, "failed"), _trial("c", None, "queued")],
        "eval/f1_macro",
    )
    assert summary["trial_count"] == 3
    assert summary["scored_count"] == 1
    assert summary["statuses"] == {"completed": 1, "failed": 1, "queued": 1}


def test_a_sweep_with_no_results_has_no_best() -> None:
    summary = sweeps.summarize([_trial("a", None, "queued")], "eval/loss")
    assert summary["best"] is None
    assert "margin" not in summary


# --- Design decision -------------------------------------------------------


def test_a_trial_is_an_ordinary_training_job() -> None:
    """There is NO separate runner: every trial goes through `create_job`.

    That way preflight, the VRAM gate, the disk threshold and the queue stay
    in one place. A second execution path would need the gates applied a
    second time, and one gets updated while the other is forgotten.
    """
    import inspect

    from app.services.training_jobs import create_sweep

    source = inspect.getsource(create_sweep)
    assert "await create_job(session, create, user_id=user_id)" in source
    assert "rejected.append" in source, "a preflight rejection must not be dropped silently"


def test_the_trial_limit_protects_a_single_gpu() -> None:
    """On a single GPU trials run IN SEQUENCE; 50 trials take hours."""
    assert sweeps.MAX_TRIALS == 50
    with pytest.raises(ValidationError):
        sweeps.expand({"a": [1]}, max_trials=sweeps.MAX_TRIALS + 1)


# --- Budget, reproducibility and uncertainty (B4) --------------------------


class _Sweep:
    """Fake sweep record carrying the fields the summary reads."""

    strategy = "random"
    seed = 7
    requested_trials = 12
    queued_trials = 9
    search_space_json = {"learning_rate": [1e-5, 2e-5, 5e-5]}
    rejected_json = [{"config": {"lora_r": 64}, "reason": "VRAM kapasitesi asiliyor"}]


def _budget_trial(name: str, value: float | None, **extra: object) -> dict:
    return {
        "job_id": name,
        "name": name,
        "status": extra.pop("status", "completed"),
        "config": {},
        "metric_value": value,
        "duration_seconds": extra.pop("duration_seconds", 100),
        "error_code": extra.pop("error_code", None),
        **extra,
    }


def test_the_summary_reports_what_the_search_actually_cost() -> None:
    """Without the budget, the sentence "this is the best configuration" is incomplete.

    The winner of a sweep where half failed with OOM is not the winner of the
    search but the winner of THE SURVIVORS.
    """
    trials = [
        _budget_trial("a", 0.90, duration_seconds=120),
        _budget_trial("b", 0.80, duration_seconds=300),
        _budget_trial("c", None, status="failed", error_code="oom", duration_seconds=40),
        _budget_trial("d", None, status="failed", error_code="oom", duration_seconds=35),
    ]
    summary = sweeps.summarize(trials, "eval/f1_macro", sweep=_Sweep())

    assert summary["budget"]["measured_trials"] == 4
    assert summary["budget"]["total_seconds"] == 495
    assert summary["budget"]["max_seconds"] == 300
    assert summary["failures"]["count"] == 2
    assert summary["failures"]["by_code"] == {"oom": 2}
    # A "bad result" and "no result" are not the same thing.
    assert summary["failures"]["unscored_count"] == 2


def test_the_summary_carries_what_is_needed_to_run_it_again() -> None:
    """Without the strategy and seed written down, the same sweep cannot be reproduced.

    With the `random` strategy the seed directly determines which
    combinations were tried.
    """
    summary = sweeps.summarize([_budget_trial("a", 0.9)], "eval/f1_macro", sweep=_Sweep())
    repro = summary["reproduction"]
    assert repro["strategy"] == "random"
    assert repro["seed"] == 7
    assert repro["requested_trials"] == 12
    assert repro["queued_trials"] == 9
    assert repro["search_space"] == {"learning_rate": [1e-5, 2e-5, 5e-5]}
    # Combinations rejected by preflight: the part of the search that did NOT HAPPEN.
    assert repro["rejected_count"] == 3
    assert repro["rejected"][0]["reason"]


def test_a_narrow_margin_is_named_and_the_tied_candidates_are_counted() -> None:
    """With a narrow margin, it must say how many candidates are really indistinguishable.

    If the "winner" is presented alone, these candidates become invisible.
    """
    trials = [
        _budget_trial("a", 0.9000),
        _budget_trial("b", 0.8999),
        _budget_trial("c", 0.8998),
        _budget_trial("d", 0.5000),
    ]
    summary = sweeps.summarize(trials, "eval/f1_macro", sweep=_Sweep())
    assert summary["margin_is_narrow"] is True
    assert summary["indistinguishable_count"] == 1
    assert "the next seed" in summary["margin_note"]


def test_a_decisive_win_is_not_flagged_as_noise() -> None:
    trials = [_budget_trial("a", 0.90), _budget_trial("b", 0.60), _budget_trial("c", 0.55)]
    summary = sweeps.summarize(trials, "eval/f1_macro", sweep=_Sweep())
    assert summary["margin_is_narrow"] is False
    assert "margin_note" not in summary


def test_unmeasured_duration_is_left_empty_not_zeroed() -> None:
    """Writing zero would mean "it took no time at all"."""
    trials = [_budget_trial("a", 0.9, duration_seconds=None)]
    summary = sweeps.summarize(trials, "eval/f1_macro")
    assert summary["budget"]["measured_trials"] == 0
    assert summary["budget"]["total_seconds"] is None
    assert summary["budget"]["mean_seconds"] is None


def test_the_summary_works_without_the_sweep_record() -> None:
    """If no record is given, the reproducibility block is NOT MADE UP; it is absent."""
    summary = sweeps.summarize([_budget_trial("a", 0.9)], "eval/f1_macro")
    assert "reproduction" not in summary
    assert summary["budget"]["measured_trials"] == 1


# --- The value itself, range format and ranking metric -----------------------


@pytest.mark.parametrize(
    ("spec", "code"),
    [
        ({"min": 1e-5, "max": 1e-4, "count": "abc"}, "sweep_range_invalid"),
        ({"min": "x", "max": 1e-4}, "sweep_range_invalid"),
        ({"min": 1e-5, "max": 1e-4, "count": 2.5}, "sweep_range_invalid"),
        ({"min": 1e-5, "max": 1e-4, "count": 11}, "sweep_space_too_wide"),
        ({"min": 1e-5, "max": 1e-4, "steps": 3}, "sweep_space_invalid"),
        ({"min": 0, "max": 1, "scale": "log"}, "sweep_range_invalid"),
        ({"min": 1, "max": 2, "scale": "karesel"}, "sweep_space_invalid"),
    ],
)
def test_a_malformed_range_is_a_validation_error_not_a_crash(spec: dict, code: str) -> None:
    """A non-numeric bound used to return 500 via `float("x")`."""
    with pytest.raises(ValidationError) as error:
        sweeps.expand({"learning_rate": spec}, max_trials=10)
    assert error.value.code == code
    assert error.value.detail["field"] == "learning_rate"


def test_a_log_range_covers_each_order_of_magnitude() -> None:
    """A linear split over 1e-5..1e-3 never tries the middle magnitude (1e-4)."""
    trials = sweeps.expand(
        {"learning_rate": {"min": 1e-5, "max": 1e-3, "count": 3, "scale": "log"}}, max_trials=10
    )
    assert [t["learning_rate"] for t in trials] == [1e-5, 1e-4, 1e-3]


def test_the_same_value_twice_is_refused() -> None:
    with pytest.raises(ValidationError) as error:
        sweeps.expand({"learning_rate": [5e-5, 5e-5]}, max_trials=10)
    assert error.value.code == "sweep_duplicate_values"


@pytest.mark.parametrize(
    ("space", "field"),
    [
        ({"learning_rate": ["hizli"]}, "learning_rate"),
        ({"per_device_batch_size": [0, 8]}, "per_device_batch_size"),
        ({"class_weighting": ["none", "agirlikli"]}, "class_weighting"),
    ],
)
def test_a_value_the_field_does_not_accept_is_named(space: dict, field: str) -> None:
    with pytest.raises(ValidationError) as error:
        sweeps.assert_values_valid("text-classification", space)
    assert error.value.code == "sweep_value_invalid"
    assert error.value.detail["field"] == field


def test_valid_values_pass() -> None:
    sweeps.assert_values_valid(
        "text-classification",
        {"learning_rate": [2e-5, 5e-5], "class_weighting": ["none", "balanced"]},
    )


def test_an_unknown_fixed_setting_is_refused() -> None:
    with pytest.raises(ValidationError) as error:
        sweeps.assert_base_config("text-classification", {"num_epochs": 1, "uydurma": 2})
    assert error.value.code == "sweep_base_config_invalid"
    assert error.value.detail["unknown"] == ["uydurma"]


def test_a_field_that_binds_the_preview_cannot_be_swept() -> None:
    """A single preview approval covers all trials; these fields cannot vary between trials."""
    with pytest.raises(ValidationError) as error:
        sweeps.assert_not_preview_bound("llm-sft-lora", {"packing": [True, False]})
    assert error.value.code == "sweep_preview_bound_field"
    # No rule for a template that does not require a preview.
    sweeps.assert_not_preview_bound("text-classification", {"learning_rate": [1e-5]})


def test_every_trainable_template_has_sweep_metrics() -> None:
    from app.services.training_jobs import NON_TRAINING_TEMPLATES
    from app.templates import all_templates

    trainable = {spec.key for spec in all_templates()} - set(NON_TRAINING_TEMPLATES)
    assert trainable == set(sweeps.SWEEP_METRICS)
    assert all(key.startswith("eval/") for keys in sweeps.SWEEP_METRICS.values() for key in keys)


def test_the_default_metric_is_the_templates_natural_metric() -> None:
    """The default used to be `eval/loss`; the tabular template never produces this metric."""
    from app.services.metric_semantics import _TEMPLATE_PRIMARY

    for template, keys in sweeps.SWEEP_METRICS.items():
        assert sweeps.normalize_metric_key(template, None) == keys[0]
        assert keys[0] == f"eval/{_TEMPLATE_PRIMARY[template][0]}", template


@pytest.mark.parametrize("raw", ["f1_macro", "eval_f1_macro", "eval/f1_macro", " F1_MACRO "])
def test_metric_spellings_are_the_same_metric(raw: str) -> None:
    assert sweeps.normalize_metric_key("text-classification", raw) == "eval/f1_macro"


def test_a_metric_the_template_does_not_report_is_refused() -> None:
    with pytest.raises(ValidationError) as error:
        sweeps.normalize_metric_key("tabular-classification", "eval/loss")
    assert error.value.code == "sweep_metric_unknown"
    assert "eval/logloss" in error.value.detail["available"]


def test_configurable_k_metrics_are_accepted() -> None:
    assert sweeps.normalize_metric_key("cross-encoder-rerank", "ndcg_at_3") == "eval/ndcg_at_3"
    assert sweeps.normalize_metric_key("embedding-finetune", "recall@20") == "eval/recall@20"


def test_the_metric_is_read_in_either_spelling() -> None:
    assert sweeps.metric_value({"eval_loss": 0.5}, "eval/loss") == 0.5
    assert sweeps.metric_value({"eval/loss": 0.4, "eval_loss": 0.5}, "eval/loss") == 0.4
    assert sweeps.metric_value({"eval/loss": True}, "eval/loss") is None


def test_reported_metrics_leave_out_system_numbers() -> None:
    reported = sweeps.reported_metrics(
        [{"eval/f1_macro": 0.8, "eval/runtime": 3.0, "train/loss": 0.2, "eval/note": "x"}]
    )
    assert reported == ["eval/f1_macro"]
