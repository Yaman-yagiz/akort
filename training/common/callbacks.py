"""Platform callback for the HuggingFace Trainer (Section 6.1)."""

from __future__ import annotations

import json
import math
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from common.early_stop import is_improvement
from common.memory_guard import process_memory_peak
from common.reporter import (
    Reporter,
    directory_size,
    upload_tree,
)


def platform_metric_name(key: str) -> str:
    """Trainer log key -> platform metric name. The ONLY rule.

    Evaluation metrics get the `eval/` prefix, training metrics `train/`.
    The old rule was "do not touch a key that contains `/`"; TRL's
    `eval_logits/chosen` and `logits/chosen` keys were thus left unprefixed
    or half-prefixed, and the same metric was written under three names
    (`eval/logits/chosen`, `eval_logits/chosen`, `logits/chosen`) -
    BUG-training-25.
    """
    key = str(key)
    if key.startswith("eval_"):
        return "eval/" + key[len("eval_") :]
    if key.startswith("test_"):
        return "test/" + key[len("test_") :]
    if key.startswith(("eval/", "train/", "test/")):
        return key
    return f"train/{key}"


# If any of these log keys is not finite, training is broken.
NON_FINITE_KEYS = ("loss", "grad_norm", "eval_loss", "train_loss")
# `inf` (not NaN) can be transient in the fp16 scaler's first steps; if it
# lasts this many consecutive log lines it counts as broken. NaN counts at once.
INF_TOLERANCE = 3


class NonFiniteLossError(RuntimeError):
    """Loss or gradient norm is NaN/inf: training stops (the root cause is reported)."""


def non_finite_values(logs: dict[str, Any]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in logs.items()
        if key in NON_FINITE_KEYS
        and isinstance(value, int | float)
        and not isinstance(value, bool)
        and not math.isfinite(float(value))
    }


class PlatformCallback(TrainerCallback):
    """Translates Trainer events into the platform contract.

    - progress + metric at every `logging_steps`
    - checkpoint event and upload to MinIO at every `save_steps`
    - on SIGTERM, `control.should_training_stop = True` (clean exit)
    """

    def __init__(
        self,
        reporter: Reporter,
        *,
        artifact_prefix: str,
        total_steps: int | None = None,
        metric_key: str = "eval_loss",
        throughput_unit: str = "tokens_per_sec",
        tokens_per_step: int | None = None,
        sampler: Any | None = None,
        sample_every_n_steps: int = 0,
    ) -> None:
        self.reporter = reporter
        self.artifact_prefix = artifact_prefix.rstrip("/")
        self.total_steps = total_steps
        self.metric_key = metric_key
        self.throughput_unit = throughput_unit
        self.tokens_per_step = tokens_per_step
        self.sampler = sampler
        self.sample_every_n_steps = sample_every_n_steps
        self._started = time.time()
        self._start_step = 0
        self._last_step_time = time.time()
        self._last_step = 0
        self._throughput: dict[str, Any] = {}
        self._reported: dict[tuple[str, int], float] = {}
        # (step, value): result of the last evaluation. A checkpoint gets ONLY
        # the value measured at its own step (see `on_save`).
        self._last_eval: tuple[int, float] | None = None
        self.cancelled = False
        # Checkpoint steps uploaded to MinIO COMPLETELY: only these may have
        # their local copy deleted (`_prune_local_checkpoints`).
        self._uploaded_steps: set[int] = set()
        # Callers that name other steps whose local copy must be kept (e.g.
        # the last good checkpoint the instruction-following guard restores).
        self.local_keepers: list[Callable[[], int | None]] = []
        self._inf_streak = 0
        self.best_metric: float | None = None
        # Evaluation after the best checkpoint is restored: metrics go to the
        # `final_metrics` event, not to the time series.
        self._final: dict[str, Any] | None = None

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        # The Trainer's OWN count wins; the script's estimate is only a fallback.
        # Scripts rounded steps/epoch down (`len // batch`), the Trainer rounds
        # up: 11,143 rows / 8 -> 1,393 steps. In a live run progress showed
        # 4,179/4,176.
        self.total_steps = int(state.max_steps or 0) or self.total_steps or None
        # Speed and ETA come from the steps THIS process ran: in a resumed run
        # the counter starts from the earlier steps.
        now = time.time()
        self._started = now
        self._start_step = int(state.global_step or 0)
        self._last_step_time = now
        self._last_step = self._start_step
        self.reporter.stage("training")

    def _throughput_for(self, step: int, now: float) -> dict[str, Any]:
        """Speed: run average (primary) and recent window - both CLEARLY labelled.

        There used to be a single number, the instant speed of the last log
        interval: a resumed SFT run reported 0.0376 steps/s while the Trainer
        average was 1.468 (39x). ETA and the resource summary use this number
        (BUG-training-21). `steps_per_sec` is now the average since this
        process started; the recent window is in the `*_recent` keys.
        """
        if step <= self._last_step:
            return self._throughput
        window_steps = step - self._last_step
        window_seconds = max(1e-6, now - self._last_step_time)
        run_steps = step - self._start_step
        run_seconds = max(1e-6, now - self._started)
        average = run_steps / run_seconds
        recent = window_steps / window_seconds
        throughput: dict[str, Any] = {
            "steps_per_sec": round(average, 4),
            "measured_steps": run_steps,
            "measured_seconds": round(run_seconds, 2),
            "steps_per_sec_recent": round(recent, 4),
            "recent_window_steps": window_steps,
        }
        if self.tokens_per_step:
            throughput[self.throughput_unit] = round(self.tokens_per_step * average, 2)
            throughput[f"{self.throughput_unit}_recent"] = round(self.tokens_per_step * recent, 2)
        self._last_step_time = now
        self._last_step = step
        self._throughput = throughput
        return throughput

    def _guard_non_finite(self, logs: dict[str, Any], step: int) -> None:
        """NaN loss/gradient: stops training with the root cause.

        Real bug: the gradient norm was NaN from the first steps; because the
        Trainer skips NaN losses without logging them, the UI showed loss 0.0
        and training would have run 6+ hours with broken weights. A weight that
        becomes NaN never recovers: continuing only wastes time and disk.
        """
        bad = non_finite_values(logs)
        if not bad:
            self._inf_streak = 0
            return
        has_nan = any(math.isnan(value) for value in bad.values())
        self._inf_streak += 1
        if not has_nan and self._inf_streak < INF_TOLERANCE:
            return
        keys = ", ".join(f"{key}={value}" for key, value in sorted(bad.items()))
        message = (
            f"Non-finite value at step {step}: {keys}. Training stopped because the weights "
            "are corrupted. Common causes: examples whose answer is cut off entirely at "
            "max_seq_length (prompt too long), a learning rate that is too high, fp16 overflow."
        )
        self.reporter.error(
            "non_finite_loss", {"message": message, "step": step, "keys": sorted(bad)}
        )
        raise NonFiniteLossError(message)

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        if not logs:
            return
        step = int(state.global_step)
        epoch = float(state.epoch or 0.0)
        self._guard_non_finite(logs, step)
        for key, value in logs.items():
            if not isinstance(value, int | float) or isinstance(value, bool):
                continue
            if not math.isfinite(float(value)):
                continue  # NaN/inf is not written to the time series (nor to JSON)
            name = platform_metric_name(key)
            if self._final is not None and name.startswith("eval/"):
                self._final["metrics"][name] = float(value)
                continue
            # The same value at the same step is not written twice: periodic
            # evaluation + the final `evaluate()` + `epoch` repeated on every
            # log line (BUG-training-17).
            if self._reported.get((name, step)) == float(value):
                continue
            self._reported[(name, step)] = float(value)
            self.reporter.metric(name, float(value), step=step, epoch=epoch)

        now = time.time()
        throughput = self._throughput_for(step, now)
        eta = None
        average = throughput.get("steps_per_sec")
        if self.total_steps and step and isinstance(average, int | float) and average > 0:
            remaining = max(0, self.total_steps - step)
            eta = int(remaining / average)

        self.reporter.progress(
            step=step,
            epoch=epoch,
            total_steps=self.total_steps,
            eta_seconds=eta,
            throughput=throughput,
            memory=process_memory_peak(),
        )
        self.reporter.heartbeat()
        self._check_cancel(control)

    def begin_final_evaluation(self, best_step: int | None) -> None:
        """`early_stop.final_evaluation`: the best checkpoint is being measured again."""
        self._final = {"best_step": best_step, "metrics": {}}

    def end_final_evaluation(self, step: int) -> None:
        final, self._final = self._final, None
        if final and final["metrics"]:
            self.reporter.final_metrics(final["metrics"], step=step, best_step=final["best_step"])

    def _check_cancel(self, control: TrainerControl) -> None:
        if self.reporter.should_stop():
            self.cancelled = True
            control.should_training_stop = True
            control.should_save = True

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        if self._final is not None:
            # Measurement of the saved model; it does not affect checkpoint
            # selection or `_last_eval` (the step value written to checkpoints).
            return
        self.reporter.stage("evaluating")
        if metrics and self.metric_key in metrics:
            value = float(metrics[self.metric_key])
            self._last_eval = (int(getattr(state, "global_step", 0) or 0), value)
            # Direction comes from `metric_semantics` (same rule as the backend):
            # lower is better for WER.
            if is_improvement(self.metric_key, value, self.best_metric):
                self.best_metric = value
        elif metrics:
            self.reporter.warning(
                "checkpoint_metric_missing",
                {"metric_key": self.metric_key, "available": sorted(metrics)[:30]},
            )
        self.reporter.stage("training")

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        step = int(state.global_step)
        local = Path(args.output_dir) / f"checkpoint-{step}"
        if not local.exists():
            return
        # A checkpoint's metric is the value measured at its OWN step. It used
        # to be "the best so far": if evaluation and save steps were not
        # aligned or the metric was not monotonic, a checkpoint carried a
        # score it never reached (the "best" badge and the `keep_best_n`
        # ordering were wrong - BUG-training-6).
        # If no evaluation ran at this step, the value is UNKNOWN.
        own_value = (
            self._last_eval[1]
            if self._last_eval is not None and self._last_eval[0] == step
            else None
        )
        self.report_checkpoint(
            local, step=step, epoch=float(state.epoch or 0.0), metric_value=own_value
        )
        self._prune_local_checkpoints(Path(args.output_dir), state, current=step)

    def _prune_local_checkpoints(
        self, output_dir: Path, state: TrainerState, *, current: int
    ) -> None:
        """Deletes the local copy of old checkpoints already uploaded to MinIO.

        Each checkpoint is uploaded when saved; the local copy used to stay
        until the job finished (`save_total_limit=None`). Live (2026-10-09):
        the BERTurk reranker had 16 x 1.3 GB = 20.7 GB; the disk crossed the
        85% threshold during the run. Resume downloads from MinIO; locally only
        what training itself reads back is kept: the last checkpoint, the best
        one (`load_best_model_at_end`) and those named by `local_keepers`.
        A checkpoint whose upload is incomplete is not deleted.
        """
        keep = {current, *(keeper() for keeper in self.local_keepers)}
        best = str(getattr(state, "best_model_checkpoint", None) or "").rstrip("/")
        if "checkpoint-" in best and best.rsplit("checkpoint-", 1)[-1].isdigit():
            keep.add(int(best.rsplit("checkpoint-", 1)[-1]))
        if getattr(state, "best_global_step", None):
            keep.add(int(state.best_global_step))
        freed = 0
        removed = []
        for path in sorted(output_dir.glob("checkpoint-*")):
            tail = path.name.rsplit("-", 1)[-1]
            if not path.is_dir() or not tail.isdigit():
                continue
            step = int(tail)
            if step in keep or step not in self._uploaded_steps:
                continue
            size = directory_size(path)
            shutil.rmtree(path, ignore_errors=True)
            if not path.exists():
                freed += size
                removed.append(step)
        if removed:
            self.reporter.log(
                f"Deleted the local copy of uploaded checkpoints: steps "
                f"{', '.join(map(str, removed))} ({freed / 1e9:.2f} GB). Their copies are in MinIO."
            )

    def report_checkpoint(
        self,
        local: Path,
        *,
        step: int,
        epoch: float,
        metric_value: float | None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Uploads the checkpoint directory and reports it to the platform.

        Checkpoints saved by the Trainer (`on_save`) and the checkpoint the
        instruction-following guard restores from memory and saves at the end
        of training (`instruction_guard.persist_restored`) take the same path.
        """
        self.reporter.stage("saving")
        prefix = f"{self.artifact_prefix}/checkpoints/step-{step}"
        manifest: dict[str, Any] = {
            "step": step,
            "epoch": epoch,
            "metric_key": self.metric_key,
            "metric_value": metric_value,
            "metric_step": step if metric_value is not None else None,
            "last_eval": (
                {"step": self._last_eval[0], "value": self._last_eval[1]}
                if self._last_eval is not None
                else None
            ),
            "cancel_checkpoint": bool(self.cancelled),
            **(extra or {}),
            "files": sorted(p.name for p in local.iterdir() if p.is_file()),
        }
        (local / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        uploaded, failed = upload_tree(local, prefix)
        if uploaded and not failed:
            self._uploaded_steps.add(step)
        self.reporter.checkpoint(
            step=step,
            path=prefix,
            size_bytes=uploaded or directory_size(local),
            metric_key=self.metric_key,
            metric_value=metric_value,
            epoch=epoch,
            manifest=manifest,
        )
        self.reporter.stage("training")

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        step = int(state.global_step)
        if (
            self.sampler is not None
            and self.sample_every_n_steps
            and step > 0
            and step % self.sample_every_n_steps == 0
        ):
            # Since transformers 4.46 the callback receives `processing_class`
            # instead of `tokenizer`. If only `tokenizer` is read, the sampler
            # SILENTLY never runs: sampling looks enabled in the config but no
            # sample is produced. Both names are tried.
            tokenizer = kwargs.get("processing_class") or kwargs.get("tokenizer")
            model = kwargs.get("model")
            if model is None or tokenizer is None:
                self.reporter.warning(
                    "sample_generation_unavailable",
                    {"has_model": model is not None, "has_tokenizer": tokenizer is not None},
                )
                return
            try:
                self.sampler(step, model, tokenizer)
            except Exception as exc:
                self.reporter.warning("sample_generation_failed", {"error": str(exc)[:300]})
        # The SIGTERM flag is read at every step (cheap): it used to be checked
        # only at log steps and cancellation lagged by 5-7 steps.
        self._check_cancel(control)
        if not self.cancelled and step % 25 == 0 and self.reporter.poll_control():
            self.cancelled = True
            control.should_training_stop = True
            control.should_save = True
        self._evaluate_before_final_save(args, state, control)

    def _evaluate_before_final_save(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl
    ) -> None:
        """On the last step, runs evaluation BEFORE the checkpoint is SAVED.

        The Trainer saves a checkpoint at the last step but does not evaluate
        unless the last step is a multiple of `eval_steps`; the script's
        end-of-training `evaluate()` comes AFTER the save. The last checkpoint
        was therefore saved without a metric and could never be chosen as
        "best"; `load_best_model_at_end` could not compare it either. Live: in
        the legal SFT the last step measured 1.06662 but the badge stayed on
        step 4000 at 1.06682 and the session opened with that checkpoint.
        The same measurement already ran; only its order changes:
        `early_stop.final_evaluation` reads the result from the log history.
        """
        step = int(state.global_step)
        if self.cancelled or step < int(state.max_steps or 0):
            return
        # Only for step-based evaluation: with epoch-based evaluation the Trainer
        # already evaluates at the end of the last epoch (it would be a second run).
        if getattr(args, "eval_strategy", "no") != "steps":
            return
        if self._last_eval is not None and self._last_eval[0] == step:
            return
        control.should_evaluate = True
