"""Unsloth: the gradient checkpointing mode is kept after generation mid-training.

Live (Arch, RTX 4060): a Qwen2.5-0.5B SFT with checkpointing off failed after
sample generation with "'Qwen2DecoderLayer' object has no attribute
'_gradient_checkpointing_func'"; `for_training` was called with the default
True.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "training"))

from common import training_backend  # noqa: E402


class Layer:
    def __init__(self, mode: Any) -> None:
        self.gradient_checkpointing = mode


class Model:
    def __init__(self, mode: Any) -> None:
        self.layers = [Layer(mode), Layer(mode)]

    def modules(self) -> Iterator[Layer]:
        return iter(self.layers)


class FakeFast:
    calls: list[tuple[str, Any]] = []

    @staticmethod
    def for_inference(model: Model) -> None:
        FakeFast.calls.append(("inference", None))
        for layer in model.modules():
            layer.gradient_checkpointing = False

    @staticmethod
    def for_training(model: Model, use_gradient_checkpointing: Any = True) -> None:
        FakeFast.calls.append(("training", use_gradient_checkpointing))
        for layer in model.modules():
            layer.gradient_checkpointing = use_gradient_checkpointing


@pytest.fixture
def unsloth_active(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeFast.calls = []
    monkeypatch.setitem(training_backend._state, "backend", training_backend.UNSLOTH)
    monkeypatch.setitem(
        training_backend._state, "module", SimpleNamespace(FastLanguageModel=FakeFast)
    )


@pytest.mark.parametrize("mode", [False, True, "unsloth"])
def test_generation_restores_the_checkpointing_mode(unsloth_active: None, mode: Any) -> None:
    model = Model(mode)
    with training_backend.generation(model):
        assert all(layer.gradient_checkpointing is False for layer in model.modules())
    assert FakeFast.calls == [("inference", None), ("training", mode)]
    assert all(layer.gradient_checkpointing == mode for layer in model.modules())


def test_generation_restores_even_when_generation_fails(unsloth_active: None) -> None:
    model = Model(False)
    with pytest.raises(RuntimeError), training_backend.generation(model):
        raise RuntimeError("generation failed")
    assert FakeFast.calls[-1] == ("training", False)


def test_hugging_face_backend_is_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(training_backend._state, "backend", training_backend.HF)
    model = Model(True)
    with training_backend.generation(model):
        pass
    assert all(layer.gradient_checkpointing is True for layer in model.modules())
