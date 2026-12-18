"""The final checkpoint is evaluated, the step count comes from Trainer, saving skips the Hub.

Live (2026-10-03, legal SFT, 4,179 steps):

- The final checkpoint (4179) was saved without metrics; the end-of-training evaluation
  (1.06662) arrived AFTER the save. The "best" badge stayed on step 4000 at 1.06682
  and the user's session opened with that checkpoint.
- Progress showed 4,179/4,176: the script rounds the step count down, Trainer rounds up.
- On every checkpoint save peft looked up the base model's `config.json` on the Hub;
  the request dropped twice and was retried.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "training"))

from common.callbacks import PlatformCallback  # noqa: E402
from common.peft_init import embedding_save_choice, pin_embedding_save  # noqa: E402


class _Reporter:
    def stage(self, _name: str) -> None: ...

    def should_stop(self) -> bool:
        return False

    def poll_control(self) -> bool:
        return False


def _callback(total_steps: int | None = 4176) -> PlatformCallback:
    return PlatformCallback(_Reporter(), artifact_prefix="runs/x", total_steps=total_steps)  # type: ignore[arg-type]


def _state(step: int, max_steps: int) -> SimpleNamespace:
    return SimpleNamespace(global_step=step, max_steps=max_steps, epoch=step / max(1, max_steps))


def _control() -> SimpleNamespace:
    return SimpleNamespace(should_evaluate=False, should_save=False, should_training_stop=False)


# --- Total steps ------------------------------------------------------------------


@pytest.mark.parametrize(("max_steps", "expected"), [(4179, 4179), (0, 4176)])
def test_the_trainers_own_step_count_wins_over_the_scripts_estimate(
    max_steps: int, expected: int
) -> None:
    callback = _callback(total_steps=4176)  # script: 11143 // 8 * 3
    callback.on_train_begin(SimpleNamespace(), _state(0, max_steps), _control())  # type: ignore[arg-type]
    assert callback.total_steps == expected


# --- Evaluation at the final step -------------------------------------------------


def _step_end(
    callback: PlatformCallback, *, step: int, max_steps: int, strategy: str = "steps"
) -> SimpleNamespace:
    control = _control()
    callback.on_step_end(SimpleNamespace(eval_strategy=strategy), _state(step, max_steps), control)  # type: ignore[arg-type]
    return control


def test_the_final_step_is_evaluated_before_its_checkpoint_is_saved() -> None:
    callback = _callback()
    assert _step_end(callback, step=4179, max_steps=4179).should_evaluate is True
    # At intermediate steps the decision is Trainer's (eval_steps) - left untouched here.
    assert _step_end(callback, step=4178, max_steps=4179).should_evaluate is False


def test_no_second_evaluation_when_the_last_step_was_already_measured() -> None:
    callback = _callback()
    callback._last_eval = (4000, 1.0668)
    assert _step_end(callback, step=4000, max_steps=4000).should_evaluate is False


def test_epoch_strategy_and_cancelled_runs_are_left_alone() -> None:
    # With epoch strategy Trainer already evaluates at the end of the last epoch.
    assert _step_end(_callback(), step=60, max_steps=60, strategy="epoch").should_evaluate is False
    assert _step_end(_callback(), step=60, max_steps=60, strategy="no").should_evaluate is False
    cancelled = _callback()
    cancelled.cancelled = True
    assert _step_end(cancelled, step=60, max_steps=60).should_evaluate is False


# --- Offline embedding decision -----------------------------------------------------


class _PeftModel:
    def __init__(self, target_modules: Any, vocab: int = 151936) -> None:
        self.config = SimpleNamespace(vocab_size=vocab)
        self.peft_config = {"default": SimpleNamespace(target_modules=target_modules)}
        self.saved: list[dict[str, Any]] = []

    def save_pretrained(self, path: str, **kwargs: Any) -> None:
        self.saved.append({"path": path, **kwargs})


def test_checkpoint_saves_decide_embedding_layers_without_the_hub() -> None:
    model = pin_embedding_save(_PeftModel(["q_proj", "v_proj", "down_proj"]))
    model.save_pretrained("checkpoint-500", state_dict=None)
    # With "auto" peft would have sent a HEAD request to the Hub.
    assert model.saved[-1]["save_embedding_layers"] is False
    # Left untouched when the caller passes it explicitly.
    model.save_pretrained("final", save_embedding_layers=True)
    assert model.saved[-1]["save_embedding_layers"] is True


def test_targeted_or_resized_embeddings_are_still_saved() -> None:
    assert embedding_save_choice(_PeftModel(["q_proj", "lm_head"]), 151936) is True
    resized = _PeftModel(["q_proj"], vocab=151940)
    assert embedding_save_choice(resized, 151936) is True
    # For a pattern (regex) target peft makes the decision.
    assert embedding_save_choice(_PeftModel(r".*\.(q|v)_proj"), 151936) == "auto"


def test_every_lora_script_goes_through_the_pinned_save() -> None:
    for name in ("llm_sft_lora", "llm_orpo_lora", "llm_continued_pretrain"):
        text = (REPO / "training" / name / "train.py").read_text(encoding="utf-8")
        assert "build_peft_model" in text, name
    assert "pin_embedding_save(" in (REPO / "training" / "asr" / "train.py").read_text("utf-8")
    backend = (REPO / "training" / "common" / "training_backend.py").read_text("utf-8")
    assert "build_peft_model(" in backend  # The Unsloth path goes through the same builder too
