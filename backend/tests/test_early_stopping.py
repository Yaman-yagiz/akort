"""Early stopping: stop spending GPU hours once improvement stops.

On the platform early stopping existed ONLY in the tabular template (the own
mechanism of LightGBM and XGBoost). None of the ten transformer-based templates
had it: even if improvement stopped at step ten, the run went on to the end and
GPU hours were wasted.

`EarlyStoppingCallback` alone is not enough: without `load_best_model_at_end`,
`metric_for_best_model` and save/eval alignment the Trainer errors at the START
of the run. If the condition cannot be met it is not silently skipped - if the
user explicitly turned the field on, they must know it is not working (the
lesson of B9).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from app.templates import all_templates, get_template

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "training"))

from common import early_stop  # noqa: E402

# Templates that do NOT OFFER early stopping, and why.
WITHOUT_EARLY_STOPPING = {
    "tabular-classification": (
        "LightGBM and XGBoost have their own `early_stopping_rounds` mechanism; "
        "a second path would keep the same thing in two places."
    ),
    "evaluation-only": "Does not train; there is no training loop to stop.",
}


# --- Coverage ----------------------------------------------------------------


def test_every_trainer_template_offers_early_stopping() -> None:
    missing = []
    for spec in all_templates():
        if spec.key in WITHOUT_EARLY_STOPPING:
            continue
        if "early_stopping_patience" not in spec.config_schema()["properties"]:
            missing.append(spec.key)
    assert not missing, f"template without early stopping: {missing}"


def test_exemptions_carry_a_reason() -> None:
    keys = {spec.key for spec in all_templates()}
    for key, reason in WITHOUT_EARLY_STOPPING.items():
        assert key in keys, f"exemption for a template that no longer exists: {key}"
        assert len(reason) > 40, f"reason for {key} is too thin"


def test_tabular_keeps_its_native_mechanism() -> None:
    """Keeping the same thing in two places means one of them gets forgotten."""
    schema = get_template("tabular-classification").config_schema()["properties"]
    assert "early_stopping_rounds" in schema
    assert "early_stopping_patience" not in schema


# --- Off state ---------------------------------------------------------------


def test_zero_means_off() -> None:
    assert early_stop.requested_patience({"early_stopping_patience": 0}) == 0
    assert early_stop.callbacks({"early_stopping_patience": 0}) == []
    assert (
        early_stop.training_argument_overrides(
            {"early_stopping_patience": 0}, metric_key="eval_loss"
        )
        == {}
    )


def test_a_missing_field_means_off() -> None:
    """It must silently do nothing in templates that do not carry the field."""
    assert early_stop.requested_patience({}) == 0


def test_a_boolean_is_not_a_patience() -> None:
    """`True` is 1 in Python; reading it as patience would be a silent bug."""
    assert early_stop.requested_patience({"early_stopping_patience": True}) == 0


# --- Preconditions -----------------------------------------------------------


def test_without_a_validation_split_it_is_refused() -> None:
    config = {"early_stopping_patience": 3, "eval_every_n_steps": 10}
    with pytest.raises(early_stop.EarlyStoppingUnavailable) as error:
        early_stop.assert_available(config, has_eval_dataset=False)
    # The user must learn WHAT TO DO.
    assert "validation" in str(error.value)
    assert "`early_stopping_patience` to 0" in str(error.value)


def test_without_periodic_evaluation_it_is_refused() -> None:
    config = {"early_stopping_patience": 3, "eval_every_n_steps": 0}
    with pytest.raises(early_stop.EarlyStoppingUnavailable) as error:
        early_stop.assert_available(config, has_eval_dataset=True)
    assert "eval_every_n_steps" in str(error.value)


def test_when_off_the_preconditions_do_not_apply() -> None:
    """When off, the lack of evaluation is not an error."""
    early_stop.assert_available({"early_stopping_patience": 0}, has_eval_dataset=False)


# --- On state ----------------------------------------------------------------


def test_the_overrides_make_the_trainer_accept_the_callback() -> None:
    config = {"early_stopping_patience": 2, "eval_every_n_steps": 10, "save_every_n_steps": 100}
    overrides = early_stop.training_argument_overrides(config, metric_key="eval_f1_macro")
    assert overrides["load_best_model_at_end"] is True
    assert overrides["metric_for_best_model"] == "eval_f1_macro"
    assert overrides["greater_is_better"] is True


def test_loss_is_lower_is_better() -> None:
    """The direction is derived from the metric; the reverse would silently pick the wrong model."""
    config = {"early_stopping_patience": 2, "eval_every_n_steps": 10}
    assert (
        early_stop.training_argument_overrides(config, metric_key="eval_loss")["greater_is_better"]
        is False
    )
    assert (
        early_stop.training_argument_overrides(config, metric_key="eval_wer")["greater_is_better"]
        is False
    )


def test_save_steps_are_aligned_with_evaluation() -> None:
    """The Trainer needs alignment to be able to load the best model.

    If the user's `save_every_n_steps` is not divisible by the evaluation interval
    the Trainer errors at the START of the run; saving is aligned to evaluation.
    """
    misaligned = {"early_stopping_patience": 2, "eval_every_n_steps": 10, "save_every_n_steps": 25}
    assert early_stop.aligned_save_steps(misaligned) == 10
    aligned = {"early_stopping_patience": 2, "eval_every_n_steps": 10, "save_every_n_steps": 100}
    assert early_stop.aligned_save_steps(aligned) == 100


def test_alignment_only_applies_when_early_stopping_is_on() -> None:
    """When off, the user's value is NOT CHANGED."""
    config = {"early_stopping_patience": 0, "eval_every_n_steps": 10, "save_every_n_steps": 25}
    assert early_stop.aligned_save_steps(config) == 25


def test_the_save_value_comes_from_exactly_one_place() -> None:
    """Passing the same value by two routes produced a conflict.

    It happened live: both the script's `save_steps=` parameter and
    `**training_argument_overrides(...)` passed the same key and the run
    failed with "got multiple values for keyword argument 'save_steps'".
    The override NO LONGER RETURNS `save_steps`.
    """
    overrides = early_stop.training_argument_overrides(
        {"early_stopping_patience": 2, "eval_every_n_steps": 10}, metric_key="eval_loss"
    )
    assert "save_steps" not in overrides
    for script in SCRIPTS:
        source = (REPO / "training" / script / "train.py").read_text(encoding="utf-8")
        # ORPO builds its arguments as a dict; the others as keyword arguments.
        assert "early_stop.aligned_save_steps(config)" in source, script
        assert 'config.get("save_every_n_steps"' not in source.replace(
            "early_stop.aligned_save_steps", ""
        ), f"{script}: unaligned save_steps left over"


# --- Is it wired into the scripts --------------------------------------------


SCRIPTS = (
    "text_classification",
    "token_classification",
    "vision_classification",
    "audio_classification",
    "asr",
    "cross_encoder_rerank",
    "llm_sft_lora",
    "llm_orpo_lora",
    "llm_continued_pretrain",
    "embedding",
)


@pytest.mark.parametrize("script", SCRIPTS)
def test_the_script_wires_all_three_pieces(script: str) -> None:
    """The callback, the argument override and the precondition check are needed TOGETHER.

    Adding only the callback would give the error `EarlyStoppingCallback
    requires load_best_model_at_end = True` at the start of the run.
    """
    source = (REPO / "training" / script / "train.py").read_text(encoding="utf-8")
    assert "early_stop.callbacks(config)" in source, "callback missing"
    assert "early_stop.training_argument_overrides(" in source, "argument override missing"
    assert "early_stop.assert_available(" in source, "precondition check missing"


def test_the_helper_lives_in_one_place() -> None:
    """Copying into ten scripts has produced drift again and again in this project."""
    for script in SCRIPTS:
        source = (REPO / "training" / script / "train.py").read_text(encoding="utf-8")
        assert "EarlyStoppingCallback(" not in source, f"{script}: local copy"


# --- gradient checkpointing must not be reentrant --------------------------------


@pytest.mark.parametrize("script", SCRIPTS)
def test_gradient_checkpointing_is_never_reentrant(script: str) -> None:
    """transformers defaults to reentrant checkpointing. That is why wav2vec2 audio
    classification never learned (loss stuck at ln 4, Arch, RTX 4060, 2026-10-07);
    the same setup learns with non-reentrant. Every script that gives the Trainer
    checkpointing explicitly asks for non-reentrant."""
    source = (REPO / "training" / script / "train.py").read_text(encoding="utf-8")
    if "gradient_checkpointing=" not in source:
        return
    assert "use_reentrant" in source and '"use_reentrant": True' not in source, script
    assert source.count("gradient_checkpointing_kwargs") >= 1, script
