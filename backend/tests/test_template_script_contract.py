"""Template schema <-> training script contract (static, no Docker needed).

`test_config_fields_are_used.py` asks "is every form field READ by the
script". Live tests showed that this is not enough: a field can be read and
still be used wrongly or have no effect. Here the BEHAVIOUR contracts between
the schema and the script are checked automatically:

- `metric_for_best_model` options are a subset of the metrics the script
  REALLY produces (BUG-1: the schema offered `f1_micro`/`pr_auc`, the script
  did not produce them; the job failed with KeyError at the first evaluation).
- The script of every template with `supports_resume=True` REALLY resumes
  from a checkpoint (BUG-16: ORPO/embedding/audio/ASR started from step 1).
- Metric DIRECTION is not guessed on the training side; the single source in
  the backend (`metric_semantics`) is used and verified with the same case
  file (BUG-13: WER was treated as "higher is better").
- `eval_every_n_steps=0` means "no evaluation" (BUG-15).
- Final evaluation metrics are written through one path, under one name (BUG-17/25).
"""

from __future__ import annotations

import ast
import importlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from app.templates import get_template

from .test_config_fields_are_used import SCRIPT_DIRECTORY

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "training"
CASES = json.loads(
    (ROOT / "docs" / "contracts" / "metric_semantics_cases.json").read_text(encoding="utf-8")
)


def _script(key: str) -> Path:
    return TRAINING / SCRIPT_DIRECTORY[key] / "train.py"


def _tree(key: str) -> ast.Module:
    return ast.parse(_script(key).read_text(encoding="utf-8"))


def _module_constant(tree: ast.Module, name: str) -> Any:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    return None


def _calls(tree: ast.AST) -> Iterator[ast.Call]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            yield node


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _returned_dict_keys(function: ast.AST) -> set[str]:
    """Constant keys a function produces via `return {...}` and `result[...] = ...`."""
    keys: set[str] = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Dict):
            keys.update(
                key.value
                for key in node.keys
                if isinstance(key, ast.Constant) and isinstance(key.value, str)
            )
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Subscript)
            and isinstance(node.targets[0].slice, ast.Constant)
            and isinstance(node.targets[0].slice.value, str)
        ):
            keys.add(node.targets[0].slice.value)
    return keys


# --- 1. Are the best-metric options PRODUCED ---------------------------------


def _best_metric_templates() -> list[str]:
    return sorted(
        key
        for key in SCRIPT_DIRECTORY
        if "metric_for_best_model" in get_template(key).config_schema()["properties"]
    )


@pytest.mark.parametrize("key", _best_metric_templates())
def test_every_offered_best_metric_is_produced_by_the_script(key: str) -> None:
    options = get_template(key).config_schema()["properties"]["metric_for_best_model"]["enum"]
    produced = _module_constant(_tree(key), "EVAL_METRICS")
    assert produced, f"{key}: the script does not declare EVAL_METRICS (produced metrics)"
    offered = {str(option).removeprefix("eval_") for option in options}
    missing = sorted(offered - set(produced) - {"loss"})
    assert not missing, (
        f"{key}: the schema offers the {missing} metric but the script does not produce it "
        f"(produced: {sorted(produced)})."
    )


@pytest.mark.parametrize("key", _best_metric_templates())
def test_the_declared_metrics_are_the_ones_the_metric_function_returns(key: str) -> None:
    """EVAL_METRICS is a declaration; it must match the keys the metric function returns."""
    tree = _tree(key)
    produced = set(_module_constant(tree, "EVAL_METRICS") or ())
    returned: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and ("metric" in node.name or node.name == "compute"):
            returned |= _returned_dict_keys(node)
    assert produced <= returned, (
        f"{key}: EVAL_METRICS contains {sorted(produced - returned)} but the metric "
        f"function does not return them (returned: {sorted(returned)})."
    )


@pytest.mark.parametrize("key", _best_metric_templates())
def test_the_best_metric_is_validated_at_start(key: str) -> None:
    """A metric that is never produced is rejected at run START, not at the first evaluation."""
    if key == "tabular-classification":
        pytest.skip(
            "Does not use Trainer; the metric is read directly in the report and the checkpoint."
        )
    names = {_call_name(call) for call in _calls(_tree(key))}
    assert "resolve_metric" in names, f"{key}: early_stop.resolve_metric is not called"


# --- 2. Resume contract ----------------------------------------------------------


@pytest.mark.parametrize(
    "key", sorted(k for k in SCRIPT_DIRECTORY if get_template(k).supports_resume)
)
def test_every_resumable_template_really_resumes(key: str) -> None:
    tree = _tree(key)
    calls = list(_calls(tree))
    assert any(_call_name(call) == "prepare_resume" for call in calls), (
        f"{key}: supports_resume=True but the script does not call common.resume.prepare_resume"
    )
    train_calls = [
        call
        for call in calls
        if _call_name(call) == "train"
        and isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "trainer"
    ]
    assert train_calls, f"{key}: no trainer.train call"
    for call in train_calls:
        keywords = {keyword.arg for keyword in call.keywords}
        assert "resume_from_checkpoint" in keywords, (
            f"{key}: trainer.train(...) is called without resume_from_checkpoint; "
            "a resume job silently starts from step 1"
        )


def test_no_script_silently_falls_back_to_training_from_scratch() -> None:
    """No restart from scratch on an empty download: the only path is `prepare_resume`."""
    offenders = []
    for directory in set(SCRIPT_DIRECTORY.values()):
        source = (TRAINING / directory / "train.py").read_text(encoding="utf-8")
        if 'spec.get("resume_from_checkpoint")' in source or "download_prefix(spec" in source:
            offenders.append(directory)
    assert offenders == []


def test_templates_without_resume_are_declared() -> None:
    """Templates that do not support resume are listed on purpose."""
    assert {k for k in SCRIPT_DIRECTORY if not get_template(k).supports_resume} == {
        "tabular-classification"
    }


# --- 3. Metric direction: single source ------------------------------------------


@pytest.fixture(scope="module")
def training_modules() -> Iterator[dict[str, Any]]:
    """Pure modules of `training/common` (no torch) - imported in the backend environment."""
    sys.path.insert(0, str(TRAINING))
    try:
        for name in [n for n in sys.modules if n == "common" or n.startswith("common.")]:
            sys.modules.pop(name)
        yield {
            "semantics": importlib.import_module("common.metric_semantics"),
            "early_stop": importlib.import_module("common.early_stop"),
        }
    finally:
        sys.path.remove(str(TRAINING))
        for name in [n for n in sys.modules if n == "common" or n.startswith("common.")]:
            sys.modules.pop(name)


@pytest.mark.parametrize(("key", "expected"), sorted(CASES["lower_is_better"].items()))
def test_training_side_direction_matches_the_shared_cases(
    training_modules: dict[str, Any], key: str, expected: bool
) -> None:
    assert training_modules["semantics"].lower_is_better(key) is expected


@pytest.mark.parametrize(("key", "expected"), sorted(CASES["lower_is_better"].items()))
def test_early_stopping_direction_follows_the_shared_rule(
    training_modules: dict[str, Any], key: str, expected: bool
) -> None:
    """`greater_is_better` = not lower_is_better; for WER lower is better (BUG-13)."""
    early_stop = training_modules["early_stop"]
    trainer_name = early_stop.trainer_metric_name(key.split("/")[-1])
    overrides = early_stop.training_argument_overrides(
        {"early_stopping_patience": 2}, metric_key=trainer_name
    )
    assert overrides["greater_is_better"] is (
        not training_modules["semantics"].lower_is_better(trainer_name)
    )


def test_asr_wer_is_minimised_everywhere(training_modules: dict[str, Any]) -> None:
    early_stop = training_modules["early_stop"]
    overrides = early_stop.training_argument_overrides(
        {"early_stopping_patience": 1}, metric_key="eval_wer_normalized"
    )
    assert overrides["greater_is_better"] is False
    # The checkpoint "best" goes the same direction: 0.5, 0.3, 0.4 -> best is 0.3.
    best = None
    for value in (0.5, 0.3, 0.4):
        if early_stop.is_improvement("eval_wer_normalized", value, best):
            best = value
    assert best == 0.3


def test_whisper_labels_drop_the_decoder_start_not_the_bos() -> None:
    """The <|startoftranscript|> at the start of the label is the model's decoder_start_token_id.

    The bos of the Whisper tokenizer is <|endoftext|> (50257; SOT 50258). Since the
    collator compared against bos, SOT was never dropped: the model trained on a
    shifted sequence, the loss fell but generation looped (live, 2026-10-09:
    FLEURS-tr validation WER 0.13 -> 0.52; 6.6 with bf16 LoRA).
    """
    tree = ast.parse((TRAINING / "asr" / "train.py").read_text(encoding="utf-8"))
    collator = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AsrCollator"
    )
    names = {node.attr for node in ast.walk(collator) if isinstance(node, ast.Attribute)} | {
        node.id for node in ast.walk(collator) if isinstance(node, ast.Name)
    }
    assert "bos_token_id" not in names
    assert "decoder_start_token_id" in names
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "AsrCollator"
    ]
    assert calls and all(
        any(k.arg == "decoder_start_token_id" for k in call.keywords) for call in calls
    ), "training must pass the model's decoder_start_token_id to the collator"


FULL_FINETUNE_TEMPLATES = (
    "text-classification",
    "token-classification",
    "vision-classification",
    "audio-classification",
    "cross-encoder-rerank",
    "embedding-finetune",
)


def _passes_full_precision(call: ast.Call) -> bool:
    return any(
        isinstance(keyword.value, ast.Call)
        and getattr(keyword.value.func, "id", None) == "full_precision_kwarg"
        and keyword.arg in (None, "model_kwargs")
        for keyword in call.keywords
    )


@pytest.mark.parametrize("key", FULL_FINETUNE_TEMPLATES)
def test_full_finetune_loads_the_master_weights_in_fp32(key: str) -> None:
    """transformers 5 loads weights in the dtype stored in the file (`dtype="auto"`).

    deberta-v3-base is stored as fp16; with the master copy left in fp16, AdamW
    produced NaN gradients at step 5 (live, 2026-10-09, with bf16 on and off).
    A template that trains all weights loads the model explicitly in fp32.
    """
    loads = [
        call
        for call in _calls(_tree(key))
        if (
            getattr(call.func, "attr", None) == "from_pretrained"
            and getattr(call.func.value, "id", "").startswith("AutoModelFor")
        )
        or getattr(call.func, "attr", None) == "Transformer"
    ]
    assert loads, f"{key}: model loading not found"
    assert all(_passes_full_precision(call) for call in loads), key


def test_encoder_evaluation_loads_the_model_in_fp32() -> None:
    tree = ast.parse((TRAINING / "evaluation" / "evaluate.py").read_text(encoding="utf-8"))
    loads = [
        call
        for call in _calls(tree)
        if getattr(call.func, "attr", None) == "from_pretrained"
        and getattr(call.func.value, "id", None)
        in {"AutoModelForSequenceClassification", "AutoModelForSpeechSeq2Seq"}
    ]
    assert len(loads) == 2
    assert all(_passes_full_precision(call) for call in loads)


def test_no_training_script_guesses_metric_direction() -> None:
    """The direction rule is not copied on the training side either (backend test sibling)."""
    offenders = []
    for path in TRAINING.rglob("*.py"):
        if ".venv" in path.parts or path.name in {"metric_semantics.py", "metrics.py"}:
            continue
        text = path.read_text(encoding="utf-8")
        if '"loss" in self.metric_key' in text or 'endswith(("wer", "cer"))' in text:
            offenders.append(str(path.relative_to(TRAINING)))
        if '"loss" in metric_key' in text:
            offenders.append(str(path.relative_to(TRAINING)))
    assert offenders == []


def test_best_metric_validation_rejects_a_metric_the_script_does_not_produce(
    training_modules: dict[str, Any],
) -> None:
    early_stop = training_modules["early_stop"]
    assert (
        early_stop.resolve_metric(
            {"metric_for_best_model": "f1_macro"}, produced=("f1_macro",), default="f1_macro"
        )
        == "eval_f1_macro"
    )
    assert (
        early_stop.resolve_metric(
            {"metric_for_best_model": "eval_loss"}, produced=("f1_macro",), default="f1_macro"
        )
        == "eval_loss"
    )
    with pytest.raises(early_stop.MetricNotProduced, match="f1_micro"):
        early_stop.resolve_metric(
            {"metric_for_best_model": "f1_micro"}, produced=("f1_macro",), default="f1_macro"
        )


# --- 4. Evaluation schedule ---------------------------------------------------------


def test_zero_eval_interval_means_no_periodic_evaluation(
    training_modules: dict[str, Any],
) -> None:
    """`eval_every_n_steps=0` -> HF `eval_strategy="no"` (previously eval at every log step)."""
    early_stop = training_modules["early_stop"]
    assert early_stop.evaluation_arguments({"eval_every_n_steps": 0}, has_eval_dataset=True) == {
        "eval_strategy": "no"
    }
    assert early_stop.evaluation_arguments({"eval_every_n_steps": 25}, has_eval_dataset=True) == {
        "eval_strategy": "steps",
        "eval_steps": 25,
    }
    assert early_stop.evaluation_arguments({"eval_every_n_steps": 25}, has_eval_dataset=False) == {
        "eval_strategy": "no"
    }


@pytest.mark.parametrize(
    "key", sorted(k for k in SCRIPT_DIRECTORY if k != "tabular-classification")
)
def test_every_trainer_script_uses_the_shared_evaluation_schedule(key: str) -> None:
    source = _script(key).read_text(encoding="utf-8")
    assert "evaluation_arguments(" in source, f"{key}: the shared evaluation schedule is not used"
    assert "eval_steps=int(config.get(" not in source, f"{key}: the `or None` pattern is back"


# --- 5. Final metrics through one path ---------------------------------------------


@pytest.mark.parametrize("key", sorted(SCRIPT_DIRECTORY))
def test_final_evaluation_is_not_reported_twice(key: str) -> None:
    """`trainer.evaluate()` results are already written via `on_log`; not written again by hand."""
    source = _script(key).read_text(encoding="utf-8")
    assert "for key, value in trainer.evaluate().items()" not in source
    assert 'key.replace("eval_", "eval/")' not in source
    # A model already measured at the last step is not measured again (duplicate points per step).
    assert "trainer.evaluate()" not in source, f"{key}: use early_stop.final_evaluation"


def test_metric_names_are_normalised_in_one_place() -> None:
    callbacks = (TRAINING / "common" / "callbacks.py").read_text(encoding="utf-8")
    assert "def platform_metric_name" in callbacks
    assert 'key if "/" in key' not in callbacks, "half-prefixed ORPO keys (BUG-25)"


# --- 6. Schema validation: values the script cannot handle ---------------------------


@pytest.mark.parametrize("bad", [[], [0], [-3], [1, 0]])
@pytest.mark.parametrize("key", ["cross-encoder-rerank", "embedding-finetune"])
def test_eval_k_values_must_be_positive_and_non_empty(key: str, bad: list[int]) -> None:
    from app.core.errors import ValidationError

    with pytest.raises(ValidationError):
        get_template(key).parse_config({"eval_k_values": bad})


def test_constant_scheduler_with_warmup_is_rejected() -> None:
    from app.core.errors import ValidationError

    with pytest.raises(ValidationError) as error:
        get_template("text-classification").parse_config(
            {"lr_scheduler": "constant", "warmup_ratio": 0.1}
        )
    assert "constant_with_warmup" in str(error.value.detail["errors"])
    get_template("text-classification").parse_config(
        {"lr_scheduler": "constant", "warmup_ratio": 0}
    )
    get_template("text-classification").parse_config(
        {"lr_scheduler": "constant_with_warmup", "warmup_ratio": 0.1}
    )


def test_native_categoricals_reach_both_boosting_libraries() -> None:
    """S12: `categorical_encoding="native"` gave the same training as ordinal on XGBoost.

    The schema offers `native` for both algorithms; the script must declare the
    columns as CATEGORICAL in both (LightGBM `categorical_feature`, XGBoost
    `enable_categorical` + `feature_types`).
    """
    source = _script("tabular-classification").read_text(encoding="utf-8")
    assert 'fit_kwargs["categorical_feature"] = categorical_indices' in source
    assert '"enable_categorical": True' in source
    assert '"feature_types"' in source


def test_tabular_early_stopping_follows_the_chosen_metric() -> None:
    """S12: `metric_for_best_model` drives early stopping (not a fixed logloss)."""
    source = _script("tabular-classification").read_text(encoding="utf-8")
    assert "first_metric_only=True" in source
    assert "_LGBM_BUILTIN" in source and "_XGB_BUILTIN" in source


def test_sft_reads_the_registered_dataset_format() -> None:
    """BUG-22: the SFT script reads rows according to the dataset's STORED format."""
    source = _script("llm-sft-lora").read_text(encoding="utf-8")
    assert "resolve_chat_format(spec, config)" in source
    assert 'config.get("dataset_format", "instruction")' not in source
