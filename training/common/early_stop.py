"""Early stopping, evaluation schedule and "best" metric selection.

Early stopping used to exist ONLY in the tabular template (the built-in
`early_stopping_rounds` mechanism of LightGBM and XGBoost). None of the ten
transformer-based templates had it: even if improvement stopped at step ten, the run
went on to the end and GPU hours were wasted.

`EarlyStoppingCallback` works with EVERY Trainer but needs three CONDITIONS:

  1. Evaluation must be on (`eval_strategy != "no"`),
  2. `load_best_model_at_end=True`,
  3. `save_strategy` and `eval_strategy` must be the SAME.

If all three cannot be met, early stopping is NOT skipped SILENTLY: if the user
explicitly turned the field on, they must know it does not work (lesson of B9).

Metric DIRECTION (is lower better) is NOT guessed here: `common.metric_semantics`
is a copy of the single source in the backend (`make sync-metrics`). A substring
rule used to live here ("does it contain loss", "does it end with wer/cer");
`eval_wer_normalized` did not match that rule, so in ASR early stopping counted
improvement as degradation and `load_best_model_at_end` loaded the WORST model
(BUG-training-13).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from common import instruction_guard
from common.metric_semantics import lower_is_better


class EarlyStoppingUnavailable(RuntimeError):
    """Early stopping was requested but its preconditions are not met."""


class MetricNotProduced(RuntimeError):
    """The selected metric is not among the metrics this script produces."""


def requested_patience(config: dict[str, Any]) -> int:
    """Patience requested by the user. 0 = off."""
    value = config.get("early_stopping_patience")
    if not isinstance(value, int) or isinstance(value, bool):
        return 0
    return max(0, value)


def eval_interval(config: dict[str, Any]) -> int:
    """Periodic evaluation interval (steps). 0 = NO periodic evaluation."""
    value = config.get("eval_every_n_steps")
    if value is None:
        return 0
    return max(0, int(value))


def evaluation_arguments(config: dict[str, Any], *, has_eval_dataset: bool) -> dict[str, Any]:
    """Evaluation schedule for `TrainingArguments`.

    `eval_every_n_steps=0` means "no periodic evaluation". HF used to receive
    `eval_strategy="steps", eval_steps=None`; HF set it equal to
    `logging_steps` and evaluated at EVERY log step -
    in ASR, a generative evaluation every 5 steps (BUG-training-15).
    """
    interval = eval_interval(config)
    if has_eval_dataset and interval:
        return {"eval_strategy": "steps", "eval_steps": interval}
    return {"eval_strategy": "no"}


def assert_available(config: dict[str, Any], *, has_eval_dataset: bool) -> None:
    """Check whether the early stopping conditions are met.

    Passing silently when a condition is not met would mean withholding a
    protection the user believes they turned on.
    """
    if not requested_patience(config):
        return
    if not has_eval_dataset:
        raise EarlyStoppingUnavailable(
            "Erken durdurma bir dogrulama bolumu gerektirir; bu veri "
            "setinde validation split yok. Split oranlarini duzeltin ya "
            "da `early_stopping_patience` degerini 0 yapin."
        )
    if not eval_interval(config):
        raise EarlyStoppingUnavailable(
            "Erken durdurma periyodik degerlendirme gerektirir; "
            "`eval_every_n_steps` 0. Bir deger verin ya da "
            "`early_stopping_patience` degerini 0 yapin."
        )


def trainer_metric_name(name: str) -> str:
    """Metric name in the schema -> the Trainer's name after `compute_metrics`.

    `f1_macro` -> `eval_f1_macro`; `eval_loss` is already prefixed.
    """
    name = str(name).strip()
    if name.startswith("eval_"):
        return name
    if name.startswith("eval/"):
        return "eval_" + name[len("eval/") :]
    return f"eval_{name}"


def resolve_metric(
    config: dict[str, Any],
    *,
    produced: Iterable[str],
    default: str,
) -> str:
    """Return the Trainer name of the selected "best" metric; stop if it is NOT PRODUCED.

    `produced`: the metrics the script ACTUALLY produces in evaluation
    (without prefix; `loss` is always produced). The schema used to offer
    `f1_micro`/`pr_auc` while the script produced only `f1_macro`/`accuracy`:
    the job failed at the first evaluation with `KeyError: eval_f1_micro`, and
    with early stopping off the checkpoint metric always stayed empty
    (BUG-training-1). Now the run stops at the start with an error that says
    what happened; consistency between schema and script is also guarded by a
    static test (`backend/tests/test_template_script_contract.py`).
    """
    choice = str(config.get("metric_for_best_model") or default)
    trainer_name = trainer_metric_name(choice)
    bare = trainer_name[len("eval_") :]
    available = {str(name) for name in produced} | {"loss"}
    if bare not in available:
        raise MetricNotProduced(
            f"`metric_for_best_model`='{choice}' bu egitim betigi tarafindan uretilmiyor. "
            f"Uretilen metrikler: {', '.join(sorted(available))}."
        )
    return trainer_name


def training_argument_overrides(config: dict[str, Any], *, metric_key: str) -> dict[str, Any]:
    """Fields to add to `TrainingArguments`. Empty dict when off.

    `metric_key` must be the name the Trainer knows (`eval_`-prefixed or
    `eval_loss`). Direction comes from `metric_semantics`: the SAME rule as the
    backend's checkpoint selection, retention policy and dashboard.
    """
    if not requested_patience(config):
        return {}
    return {
        "load_best_model_at_end": True,
        "metric_for_best_model": metric_key,
        "greater_is_better": not lower_is_better(metric_key),
    }


def is_improvement(metric_key: str, candidate: float, incumbent: float | None) -> bool:
    """Is `candidate` BETTER than `incumbent` (direction from metric_semantics)."""
    if incumbent is None:
        return True
    if lower_is_better(metric_key):
        return candidate < incumbent
    return candidate > incumbent


def aligned_save_steps(config: dict[str, Any], default: int = 100) -> int:
    """`save_steps`: ALIGNED to evaluation when early stopping is on.

    To load the best model, the Trainer needs save and evaluation steps to
    coincide; if they do not, it fails at the start of the run.

    This value is produced in one place. In my first version
    `training_argument_overrides` returned the alignment from inside and it
    CLASHED with the scripts' own `save_steps` parameter:
    "got multiple values for keyword argument 'save_steps'". Passing the same
    value through two paths is exactly the bug class this project hunts.
    """
    save_steps = int(config.get("save_every_n_steps") or default)
    units = []
    if requested_patience(config) and eval_interval(config):
        units.append(eval_interval(config))
    # Instruction-following guard, also in 'stop' mode: every save must be a
    # measurement step so that every saved checkpoint has passed the guard
    # (`common/instruction_guard.py`). The measurement interval may differ from
    # evaluation; saves fall on the common multiple of the two.
    if instruction_guard.requires_aligned_saves(config) and instruction_guard.interval(config):
        units.append(instruction_guard.interval(config))
    if not units:
        return save_steps
    unit = math.lcm(*units)
    return unit if save_steps % unit else save_steps


def best_step(trainer: Any) -> int | None:
    """Step of the checkpoint restored by `load_best_model_at_end`."""
    best = str(getattr(trainer.state, "best_model_checkpoint", None) or "").rstrip("/")
    tail = best.rsplit("checkpoint-", 1)[-1] if "checkpoint-" in best else ""
    return int(tail) if tail.isdigit() else None


def model_swapped(trainer: Any) -> bool:
    """Was a checkpoint other than the LAST step loaded at the end of training."""
    if not getattr(trainer.args, "load_best_model_at_end", False):
        return False
    step = int(trainer.state.global_step or 0)
    best = best_step(trainer)
    return best is not None and best != step


def final_evaluation(trainer: Any, *, restored_step: int | None = None) -> dict[str, Any]:
    """End-of-training evaluation: does not measure the same model a SECOND TIME.

    If periodic evaluation already ran at the last step and the model did not
    change (`load_best_model_at_end` did not load another checkpoint), the
    result is read from the log history. `trainer.evaluate()` used to be
    called in every case: the same metrics at the same step (and timings such
    as `eval/runtime` with different values) were written twice (BUG-training-17).

    If the best checkpoint was restored, what is measured is the SAVED model,
    not the LAST STEP. This result used to be written as a second point at the
    last step, and the chart showed the best checkpoint's value instead of that
    step's real value (0.75 while PR-AUC was 0.79 at step 6). Now it goes out
    as a separate `final_metrics` event: it updates the summary (saved model)
    and adds no point to the time series.

    Metrics are reported through ONE path, `PlatformCallback.on_log`; this
    function only returns the result (e.g. to derive perplexity).

    `restored_step`: the instruction-following guard restored the last good
    checkpoint (`instruction_guard.restore_last_good`). The measured model is
    that step's model; it becomes `final_metrics` the same way as with
    `load_best_model_at_end`.
    """
    state = trainer.state
    step = int(state.global_step or 0)
    if restored_step is not None:
        return _evaluate_saved_model(trainer, best=restored_step, step=step)
    logged = [
        entry
        for entry in state.log_history
        if int(entry.get("step", -1)) == step and any(key.startswith("eval_") for key in entry)
    ]
    swapped = model_swapped(trainer)
    if logged and not swapped:
        return dict(logged[-1])
    if not swapped:
        return dict(trainer.evaluate())
    return _evaluate_saved_model(trainer, best=best_step(trainer), step=step)


def _evaluate_saved_model(trainer: Any, *, best: int | None, step: int) -> dict[str, Any]:
    """Measure the saved model (not the last step): adds no point to the time series."""
    hooks = [
        callback
        for callback in trainer.callback_handler.callbacks
        if hasattr(callback, "begin_final_evaluation")
    ]
    for callback in hooks:
        callback.begin_final_evaluation(best)
    try:
        return dict(trainer.evaluate())
    finally:
        for callback in hooks:
            callback.end_final_evaluation(step)


def report_perplexity(
    reporter: Any, trainer: Any, metrics: dict[str, Any], *, restored_step: int | None = None
) -> None:
    """`eval/perplexity` (= exp(eval_loss)) from the loss of the final evaluation.

    Perplexity is derived from the loss, so it ranks the same as the loss; but
    the sweep and comparison screens show it as a separate metric. Only
    continued pretraining used to report it: in an SFT sweep, choosing
    `eval/perplexity` left no trial rankable ("metric missing").
    """
    loss = metrics.get("eval_loss")
    if not isinstance(loss, int | float):
        return
    import math

    perplexity = float(math.exp(min(20.0, float(loss))))
    step = int(trainer.state.global_step)
    if restored_step is not None or model_swapped(trainer):
        # The loss is from the best (or restored) checkpoint, not the last step's point.
        reporter.final_metrics(
            {"eval/perplexity": perplexity},
            step=step,
            best_step=restored_step if restored_step is not None else best_step(trainer),
        )
    else:
        reporter.metric("eval/perplexity", perplexity, step=step)


def callbacks(config: dict[str, Any]) -> list[Any]:
    """Early stopping callback. Empty list when off."""
    patience = requested_patience(config)
    if not patience:
        return []
    from transformers import EarlyStoppingCallback

    threshold = float(config.get("early_stopping_threshold") or 0.0)
    return [
        EarlyStoppingCallback(
            early_stopping_patience=patience,
            early_stopping_threshold=threshold,
        )
    ]
