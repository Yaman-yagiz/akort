"""Instruction-following guard: instruction probes during training, optional stop.

Live (2026-10-04): Qwen2.5 1.5B trained for 3 epochs on 11k Turkish legal
examples scored 0 of 12 on the instruction probes (base model: 5). Validation
loss improved until the end of training; loss-based early stopping
(`common/early_stop.py`) CANNOT see this loss. The guard runs the SAME set as
the session probe (`common/instruction_probes.py`, a copy of the backend's)
with the current model at evaluation steps.

Modes (`instruction_guard`):
  off      disabled
  measure  measures at every measurement step; writes the
           `eval/instruction_pass_rate` metric and a log line
  stop     measures; stops training if the number of passing probes drops
           MORE than `instruction_guard_max_drop` probes below the baseline

Measurement interval is `instruction_guard_every_n_steps`; if 0, the eval interval.
Live (legal SFT): instruction following collapsed within the first 100 steps.
While the guard was tied to evaluation, a 50-step interval also brought a ~3 min
validation loss measurement each time (training ~2.5x slower); with a separate
interval only a ~40 s probe runs every 50 steps.

Baseline: the model with the adapter disabled (`disable_adapter`), i.e. the
base model itself; a resumed run is compared with the same baseline. For a
model without an adapter it is measured before the first step.

In 'stop' mode, every measurement that passes the guard keeps a copy of the
adapter weights IN MEMORY (LoRA: ~74 MB for a 1.5B model). So the last good
state is not lost even with sparse saves.

On stop, the checkpoint of the degraded step is NOT SAVED and no evaluation
runs at that step: the Trainer updates the "best step" right after evaluation,
even without a save. Save steps are aligned to measurement steps, so every
saved checkpoint has passed the guard. At the end of training, if
`load_best_model_at_end` is off, the last good state is restored
(`restore_last_good`: the in-memory copy, otherwise the last good checkpoint)
and, if that step was not saved, it is saved as a checkpoint
(`persist_restored`). If `load_best_model_at_end` is on, the Trainer loads the
best of the saved ones. If there is no good state at all (drop at the first
measurement) saving is not blocked: a model is kept and a warning is written.

Generation uses temperature 0 and the same token limit as the session probe;
the random number stream is saved and restored (same seed, same run).
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from common import instruction_probes as probes

MODES = ("off", "measure", "stop")
METRIC = "eval/instruction_pass_rate"

AnswerFn = Callable[[Any, Any, list[dict[str, str]]], str]


def mode(config: dict[str, Any]) -> str:
    value = str(config.get("instruction_guard") or "off")
    return value if value in MODES else "off"


def max_drop(config: dict[str, Any]) -> int:
    return max(0, int(config.get("instruction_guard_max_drop", 2) or 0))


def interval(config: dict[str, Any]) -> int:
    """Measurement interval (steps): its own interval, else the eval interval; 0 = none."""
    own = int(config.get("instruction_guard_every_n_steps") or 0)
    return max(0, own or int(config.get("eval_every_n_steps") or 0))


def requires_aligned_saves(config: dict[str, Any]) -> bool:
    """In stop mode every save step must be a measurement step (see the module note)."""
    return mode(config) == "stop"


def adapter_snapshot(model: Any) -> dict[str, Any] | None:
    """CPU copy of the trained adapter weights; None for a model without an adapter."""
    try:
        from peft import PeftModel, get_peft_model_state_dict
    except ImportError:
        return None
    if not isinstance(model, PeftModel):
        return None
    return {
        key: value.detach().to("cpu", copy=True)
        for key, value in get_peft_model_state_dict(model).items()
    }


def adapter_restore(model: Any, snapshot: dict[str, Any]) -> None:
    from peft import set_peft_model_state_dict

    set_peft_model_state_dict(model, snapshot)


def generate_answer(model: Any, tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Temperature 0, `instruction_probes.MAX_TOKENS` tokens: same as the session probe."""
    import torch

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=probes.MAX_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    return str(
        tokenizer.decode(generated[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    ).strip()


class InstructionGuard:
    """Runs the probes, reports the result, decides on stopping (independent of the Trainer)."""

    def __init__(
        self,
        reporter: Any,
        config: dict[str, Any],
        *,
        answer: AnswerFn = generate_answer,
        snapshot: Callable[[Any], dict[str, Any] | None] = adapter_snapshot,
        restore: Callable[[Any, dict[str, Any]], None] = adapter_restore,
    ) -> None:
        self.reporter = reporter
        self.mode = mode(config)
        self.max_drop = max_drop(config)
        self.answer = answer
        self.take_snapshot = snapshot
        self.apply_snapshot = restore
        # Weights from the last measurement that passed the guard ('stop' mode only).
        self.snapshot: dict[str, Any] | None = None
        self.snapshot_step: int | None = None
        self.snapshot_epoch: float = 0.0
        self.baseline: int | None = None
        self.total = len(probes.PROBES)
        self.history: list[tuple[int, int]] = []
        self.last_good_saved_step: int | None = None
        self.stopped_at: int | None = None
        self._passed_steps: set[int] = set()

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def run(self, model: Any, tokenizer: Any) -> list[dict[str, Any]]:
        results = []
        for probe in probes.PROBES:
            try:
                results.append(
                    probes.evaluate(probe, self.answer(model, tokenizer, probe.messages()))
                )
            except Exception as exc:  # the measurement goes on even if one probe fails
                results.append(
                    {
                        "key": probe.key,
                        "category": probe.category,
                        "placement": probe.placement,
                        "error": f"{type(exc).__name__}: {exc}"[:200],
                    }
                )
        return results

    def floor(self) -> int | None:
        """Minimum number of probes that must pass; no decision without a baseline."""
        return None if self.baseline is None else self.baseline - self.max_drop

    def record_baseline(self, results: list[dict[str, Any]], step: int) -> None:
        summary = probes.summarize(results)
        self.baseline = int(summary["passed"])
        self.reporter.metric(METRIC, float(summary["rate"] or 0.0), step=step)
        self.reporter.log(
            f"Instruction-following baseline (base model): {self.baseline}/{self.total}. "
            + (
                "Mode 'stop': training stops if the number of passing probes falls below "
                f"the threshold ({self.floor()})."
                if self.mode == "stop"
                else "Mode 'measure': measured only."
            )
        )

    def judge(self, results: list[dict[str, Any]], step: int) -> bool:
        """Reports the measurement; whether to stop (can be True only in 'stop' mode)."""
        summary = probes.summarize(results)
        passed = int(summary["passed"])
        self.history.append((step, passed))
        self.reporter.metric(METRIC, float(summary["rate"] or 0.0), step=step)
        failed = [row["key"] for row in results if not row.get("passed")]
        base = f" (base {self.baseline}/{self.total})" if self.baseline is not None else ""
        self.reporter.log(
            f"Instruction following, step {step}: {passed}/{self.total}{base}. "
            f"Failed: {', '.join(failed) or '-'}"
        )
        floor = self.floor()
        if floor is None or passed >= floor:
            self._passed_steps.add(step)
            return False
        return self.mode == "stop"

    def saved(self, step: int) -> None:
        if step in self._passed_steps:
            self.last_good_saved_step = step

    def remember(self, model: Any, step: int, epoch: float) -> None:
        """Keeps the state that passed the guard in memory ('stop' mode, after the first step)."""
        if self.mode != "stop" or step <= 0:
            return
        copy = self.take_snapshot(model)
        if copy is not None:
            self.snapshot, self.snapshot_step, self.snapshot_epoch = copy, step, epoch

    def last_good_step(self) -> int | None:
        """Last good step to return to: the in-memory copy, otherwise the last good checkpoint."""
        if self.snapshot_step is not None:
            return self.snapshot_step
        return self.last_good_saved_step


@contextlib.contextmanager
def _measuring(model: Any) -> Any:
    """Measurement in generation mode; training's random number stream and mode are kept."""
    from common import training_backend
    from common.sampling import capture_rng_state, restore_rng_state

    states = capture_rng_state()
    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        with training_backend.generation(model):
            yield
    finally:
        restore_rng_state(states)
        if was_training:
            model.train()


def guard_callback(
    guard: InstructionGuard,
    *,
    interval: int,
    is_cancelled: Callable[[], bool],
    tokenizer: Any | None = None,
) -> Any:
    """Trainer callback. `interval`: measurement interval (steps), see `interval()`.

    `tokenizer`: for scripts that do not pass `processing_class` to the trainer
    (continued pretraining); if not given, the one passed to the callback is used.
    """
    from transformers import TrainerCallback

    fixed_tokenizer = tokenizer

    def _tokenizer(kwargs: dict[str, Any]) -> Any:
        return kwargs.get("processing_class") or kwargs.get("tokenizer") or fixed_tokenizer

    class InstructionGuardCallback(TrainerCallback):  # type: ignore[misc]
        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            model, tokenizer = kwargs.get("model"), _tokenizer(kwargs)
            if model is None or tokenizer is None:
                guard.reporter.warning(
                    "instruction_guard_unavailable", {"reason": "model/tokenizer"}
                )
                guard.mode = "off"
                return
            if not getattr(tokenizer, "chat_template", None):
                # Base model without a chat template (not instruction-tuned): the
                # probe's system prompt / user message split cannot be built.
                guard.reporter.warning("instruction_guard_unavailable", {"reason": "chat_template"})
                guard.mode = "off"
                return
            started = time.time()
            disable = getattr(model, "disable_adapter", None)
            if callable(disable):
                with _measuring(model), disable():
                    results = guard.run(model, tokenizer)
            elif int(state.global_step or 0) == 0:
                with _measuring(model):
                    results = guard.run(model, tokenizer)
            else:
                # Resumed run on a model without an adapter: the baseline can no longer be measured.
                guard.reporter.warning("instruction_guard_no_baseline", {"step": state.global_step})
                return
            guard.record_baseline(results, step=int(state.global_step or 0))
            guard.reporter.log(
                f"Instruction-following measurement took {time.time() - started:.0f} s."
            )

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            step = int(state.global_step)
            final = step >= int(state.max_steps or 0)
            if (
                not guard.enabled
                or is_cancelled()
                or not step
                or not (final or step % interval == 0)
            ):
                return
            model, tokenizer = kwargs.get("model"), _tokenizer(kwargs)
            if model is None or tokenizer is None:
                return
            with _measuring(model):
                results = guard.run(model, tokenizer)
            if not guard.judge(results, step):
                guard.remember(model, step, float(getattr(state, "epoch", 0.0) or 0.0))
                return
            guard.stopped_at = step
            control.should_training_stop = True
            if guard.last_good_step() is None:
                # Keep a model: when the measurement interval differs from the save
                # interval, this step may not be a save step (live: ORPO and CPT
                # stopped at step 10 and no checkpoint was left).
                control.should_save = True
                # Give the checkpoint a metric (so it can be chosen as "best" and a
                # version can be opened from it): evaluation runs before the save.
                if getattr(args, "eval_strategy", "no") not in (None, "no"):
                    control.should_evaluate = True
                guard.reporter.warning(
                    "instruction_guard_no_good_checkpoint",
                    {"step": step, "baseline": guard.baseline, "floor": guard.floor()},
                )
                return
            # The degraded step is neither saved nor evaluated (see the module note).
            control.should_save = False
            control.should_evaluate = False
            guard.reporter.warning(
                "instruction_guard_stopped",
                {
                    "step": step,
                    "passed": guard.history[-1][1],
                    "baseline": guard.baseline,
                    "floor": guard.floor(),
                    "last_good_step": guard.last_good_step(),
                },
            )

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            guard.saved(int(state.global_step))

    return InstructionGuardCallback()


def setup(
    reporter: Any, config: dict[str, Any], *, platform_callback: Any, tokenizer: Any
) -> tuple[InstructionGuard, list[Any]]:
    """The guard and the callback list to add to the trainer (empty if disabled)."""
    guard = InstructionGuard(reporter, config)
    if not guard.enabled or not interval(config):
        return guard, []
    callback = guard_callback(
        guard,
        interval=interval(config),
        is_cancelled=lambda: bool(getattr(platform_callback, "cancelled", False)),
        tokenizer=tokenizer,
    )
    # Without an in-memory copy, `restore_last_good` reads the last good checkpoint
    # locally; the platform callback keeps it when deleting old uploaded copies.
    keepers = getattr(platform_callback, "local_keepers", None)
    if keepers is not None:
        keepers.append(lambda: guard.last_good_saved_step)
    return guard, [callback]


def restore_last_good(trainer: Any, guard: InstructionGuard, checkpoints_dir: Path) -> int | None:
    """In a stopped run, restores the last good state into the model; returns its step.

    First the in-memory copy, otherwise the last good checkpoint. If
    `load_best_model_at_end` is on, the Trainer already loaded the best one (all
    saved ones passed the guard); nothing is done here.
    """
    if guard.stopped_at is None or guard.last_good_step() is None:
        return None
    if getattr(trainer.args, "load_best_model_at_end", False):
        return None
    if guard.snapshot is not None and guard.snapshot_step is not None:
        guard.apply_snapshot(trainer.model, guard.snapshot)
        source = "in-memory copy"
        step = guard.snapshot_step
    else:
        step = int(guard.last_good_saved_step or 0)
        path = checkpoints_dir / f"checkpoint-{step}"
        if not path.is_dir():
            guard.reporter.warning("instruction_guard_restore_missing", {"path": path.name})
            return None
        trainer._load_from_checkpoint(str(path))
        source = "checkpoint"
    guard.reporter.log(
        f"Instruction-following guard: the model at step {guard.stopped_at} fell below the "
        f"threshold; restored the state of step {step} ({source})."
    )
    return step


def persist_restored(
    guard: InstructionGuard,
    callback: Any,
    checkpoints_dir: Path,
    model: Any,
    tokenizer: Any,
    *,
    step: int,
    metric_value: float | None,
) -> bool:
    """If the restored state is from an unsaved step, saves it as a checkpoint.

    The platform opens the version and the session from a checkpoint; a state
    restored from memory must have a checkpoint too. Its metric is the
    end-of-training evaluation of the restored model.
    """
    if step == guard.last_good_saved_step:
        return False
    local = checkpoints_dir / f"checkpoint-{step}"
    local.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(local))
    tokenizer.save_pretrained(str(local))
    callback.report_checkpoint(
        local,
        step=step,
        epoch=guard.snapshot_epoch,
        metric_value=metric_value,
        extra={"restored_by": "instruction_guard", "stopped_at": guard.stopped_at},
    )
    guard.reporter.log(
        f"Instruction-following guard: saved the state of step {step} as a checkpoint."
    )
    return True
