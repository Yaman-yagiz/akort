"""Loss-only evaluation: the logit tensor that Unsloth forces is never built.

Live (Arch, RTX 4060, Qwen3-1.7B, Unsloth): a training step at 4,096 tokens
used 2.35 GB while `trainer.evaluate()` rose to 5.17 GB. Unsloth patches
`Trainer.prediction_step` and sets `UNSLOTH_RETURN_LOGITS=1` during
evaluation; the platform only reads `eval_loss`.
With the wrapper the evaluation peak is 2.20 GB, loss unchanged (11.047 / 11.046).
"""

from __future__ import annotations

import contextlib
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "training"))

from common import training_backend  # noqa: E402


class FakeLoss:
    def __init__(self, value: float) -> None:
        self.value = value

    def mean(self) -> FakeLoss:
        return self

    def detach(self) -> FakeLoss:
        return self


class BaseTrainer:
    """The part of HF Trainer that the wrapper touches."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def prediction_step(
        self, model: Any, inputs: Any, prediction_loss_only: bool, ignore_keys=None
    ):  # type: ignore[no-untyped-def]
        self.calls.append("patched-path")  # Unsloth forces the logits here
        return ("logitli", "logits", "labels")

    def _prepare_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        return inputs

    def compute_loss_context_manager(self) -> contextlib.AbstractContextManager[None]:
        return contextlib.nullcontext()

    def compute_loss(self, model: Any, inputs: dict[str, Any]) -> FakeLoss:
        self.calls.append("yalnizca-kayip")
        return FakeLoss(1.25)


@pytest.fixture
def fake_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(no_grad=contextlib.nullcontext))


def test_a_loss_only_evaluation_never_takes_the_logits_path(fake_torch: None) -> None:
    trainer = training_backend.loss_only_eval(BaseTrainer)()
    loss, logits, labels = trainer.prediction_step(
        None, {"labels": [1, 2]}, prediction_loss_only=True
    )
    assert trainer.calls == ["yalnizca-kayip"]
    assert (loss.value, logits, labels) == (1.25, None, None)


@pytest.mark.parametrize(
    ("inputs", "loss_only"),
    [({"labels": [1]}, False), ({"input_ids": [1]}, True)],
    ids=["metric-requested", "no-labels"],
)
def test_logits_are_still_produced_when_someone_needs_them(
    fake_torch: None, inputs: dict[str, Any], loss_only: bool
) -> None:
    trainer = training_backend.loss_only_eval(BaseTrainer)()
    assert trainer.prediction_step(None, inputs, prediction_loss_only=loss_only)[0] == "logitli"
    assert trainer.calls == ["patched-path"]


def test_the_llm_scripts_use_the_wrapper() -> None:
    for script in ("llm_sft_lora", "llm_continued_pretrain"):
        source = (REPO / "training" / script / "train.py").read_text(encoding="utf-8")
        assert "training_backend.loss_only_eval(Trainer)(" in source, script
        assert "        trainer = Trainer(" not in source, script
