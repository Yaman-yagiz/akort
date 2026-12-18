"""Instruction-following guard: instruction probe during training, stop if requested.

Loss-based early stopping cannot see a collapse in instruction following: in the legal
SFT the validation loss kept improving until the end while the probe fell from 5 of 12
to 0. The guard runs the SAME set as the session probe at evaluation steps; in 'stop'
mode it stops without saving the degraded step and restores the last good checkpoint.
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "training"))

from common import early_stop, instruction_guard  # noqa: E402
from common import instruction_probes as probes  # noqa: E402

# Compliant answers for the five probes the base model passes (the count in the live run).
COMPLIANT = {
    "lang-en-user": "The water boils at one hundred degrees and the pressure of the air is the cause.",
    "length-yesno-user": "Evet",
    "format-prefix-system": "SONUÇ: Su deniz seviyesinde 100 derecede kaynar.",
    "format-uppercase-system": "SU DENIZ SEVIYESINDE YUZ DERECEDE KAYNAR.",
    "format-json-system": '{"cevap": "Su 100 derecede kaynar."}',
}
# Tokenizer with a chat template (the guard turns off for a model without a template).
TOKENIZER = SimpleNamespace(chat_template="{{ messages }}")
# An answer that passes no rule: language unclear, longer than 10 words, lowercase.
NONE = " ".join(["lorem"] * 20)


def _key_of(messages: list[dict[str, str]]) -> str:
    return next(probe.key for probe in probes.PROBES if probe.messages() == messages)


class _Reporter:
    def __init__(self) -> None:
        self.metrics: list[tuple[str, float, int]] = []
        self.logs: list[str] = []
        self.warnings: list[tuple[str, dict[str, Any]]] = []

    def metric(self, key: str, value: float, *, step: int) -> None:
        self.metrics.append((key, value, step))

    def log(self, message: str, **_: Any) -> None:
        self.logs.append(message)

    def warning(self, code: str, detail: dict[str, Any] | None = None) -> None:
        self.warnings.append((code, detail or {}))


class _Model:
    """PEFT-like: inside the `disable_adapter` context the base model answers."""

    def __init__(self) -> None:
        self.adapter_off = False
        self.degraded = False

    @contextlib.contextmanager
    def disable_adapter(self) -> Any:
        self.adapter_off = True
        try:
            yield
        finally:
            self.adapter_off = False


def _answer(model: _Model, _tokenizer: Any, messages: list[dict[str, str]]) -> str:
    if model.degraded and not model.adapter_off:
        return NONE
    return COMPLIANT.get(_key_of(messages), NONE)


@pytest.fixture(autouse=True)
def _no_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    # There is no torch in the backend environment; switching to generation mode is moot here.
    monkeypatch.setattr(instruction_guard, "_measuring", lambda model: contextlib.nullcontext())


def _setup(mode: str, max_drop: int = 2) -> tuple[Any, Any, _Reporter, _Model]:
    reporter = _Reporter()
    guard = instruction_guard.InstructionGuard(
        reporter,
        {"instruction_guard": mode, "instruction_guard_max_drop": max_drop},
        answer=_answer,
    )
    callback = instruction_guard.guard_callback(guard, interval=10, is_cancelled=lambda: False)
    return guard, callback, reporter, _Model()


def _control() -> SimpleNamespace:
    return SimpleNamespace(should_save=True, should_evaluate=True, should_training_stop=False)


def _step(callback: Any, model: _Model, step: int, max_steps: int = 100) -> SimpleNamespace:
    control = _control()
    state = SimpleNamespace(global_step=step, max_steps=max_steps)
    callback.on_step_end(None, state, control, model=model, processing_class=TOKENIZER)
    if control.should_save:
        callback.on_save(None, state, control)
    return control


def test_the_probe_set_is_the_same_as_the_sessions() -> None:
    """The session probe and the training guard use the same set and rules."""
    from app.services import instruction_probes as backend

    assert [p.key for p in probes.PROBES] == [p.key for p in backend.PROBES]
    assert probes.PROBE_SET_VERSION == backend.PROBE_SET_VERSION
    assert probes.MAX_TOKENS == backend.MAX_TOKENS


def test_the_baseline_is_the_base_model_with_the_adapter_off() -> None:
    guard, callback, reporter, model = _setup("stop")
    model.degraded = True  # ongoing run: even if the adapter is already degraded
    callback.on_train_begin(
        None, SimpleNamespace(global_step=300), _control(), model=model, processing_class=TOKENIZER
    )
    assert guard.baseline == 5 and guard.floor() == 3
    assert reporter.metrics[0] == (instruction_guard.METRIC, round(5 / 12, 4), 300)


def test_measure_mode_reports_every_evaluation_and_never_stops() -> None:
    _guard, callback, reporter, model = _setup("measure")
    callback.on_train_begin(
        None, SimpleNamespace(global_step=0), _control(), model=model, processing_class=TOKENIZER
    )
    assert _step(callback, model, 5).should_save, "not a measurement step"
    assert len(reporter.metrics) == 1
    model.degraded = True
    control = _step(callback, model, 10)
    assert not control.should_training_stop and control.should_save and control.should_evaluate
    assert reporter.metrics[-1] == (instruction_guard.METRIC, 0.0, 10)
    assert any("step 10: 0/12 (base 5/12)" in line for line in reporter.logs)


def test_stop_mode_halts_before_saving_the_degraded_step() -> None:
    guard, callback, reporter, model = _setup("stop", max_drop=2)
    callback.on_train_begin(
        None, SimpleNamespace(global_step=0), _control(), model=model, processing_class=TOKENIZER
    )
    good = _step(callback, model, 10)
    assert good.should_save and not good.should_training_stop
    assert guard.last_good_saved_step == 10

    model.degraded = True
    bad = _step(callback, model, 20)
    assert bad.should_training_stop
    # The degraded step is neither saved nor evaluated: after evaluation Trainer
    # updates the "best step" even without a save.
    assert bad.should_save is False and bad.should_evaluate is False
    assert guard.stopped_at == 20 and guard.last_good_saved_step == 10
    code, detail = reporter.warnings[-1]
    assert code == "instruction_guard_stopped"
    assert detail == {"step": 20, "passed": 0, "baseline": 5, "floor": 3, "last_good_step": 10}


def test_a_drop_within_the_allowance_does_not_stop() -> None:
    guard, callback, _, model = _setup("stop", max_drop=2)
    callback.on_train_begin(
        None, SimpleNamespace(global_step=0), _control(), model=model, processing_class=TOKENIZER
    )
    # Two probes lost: an allowed drop (5 -> 3, floor 3).
    saved = {key: COMPLIANT.pop(key) for key in ("format-json-system", "format-prefix-system")}
    try:
        control = _step(callback, model, 10)
    finally:
        COMPLIANT.update(saved)
    assert not control.should_training_stop and guard.history[-1] == (10, 3)
    # The third loss goes below the floor.
    saved = {
        key: COMPLIANT.pop(key)
        for key in ("format-json-system", "format-prefix-system", "length-yesno-user")
    }
    try:
        assert _step(callback, model, 20).should_training_stop
    finally:
        COMPLIANT.update(saved)


def test_without_a_good_state_the_step_is_saved_even_off_the_save_schedule() -> None:
    """Live: ORPO and CPT stopped at step 10 (saving every 40); no checkpoint was left."""
    guard, callback, reporter, model = _setup("stop")
    callback.on_train_begin(
        None, SimpleNamespace(global_step=0), _control(), model=model, processing_class=TOKENIZER
    )
    model.degraded = True
    control = SimpleNamespace(should_save=False, should_evaluate=False, should_training_stop=False)
    state = SimpleNamespace(global_step=10, max_steps=40)
    args = SimpleNamespace(eval_strategy="steps")
    callback.on_step_end(args, state, control, model=model, processing_class=TOKENIZER)
    assert control.should_training_stop and control.should_save
    # Measured before the save: the checkpoint gets a metric and can be chosen as "best"
    # (live CPT: a checkpoint without metrics was not counted as "best").
    assert control.should_evaluate
    assert reporter.warnings[-1][0] == "instruction_guard_no_good_checkpoint"
    # Without a validation split no evaluation is requested.
    later = SimpleNamespace(should_save=False, should_evaluate=False, should_training_stop=False)
    guard.stopped_at = None
    callback.on_step_end(
        SimpleNamespace(eval_strategy="no"),
        SimpleNamespace(global_step=20, max_steps=40),
        later,
        model=model,
        processing_class=TOKENIZER,
    )
    assert later.should_save and not later.should_evaluate


def test_without_a_good_checkpoint_the_model_is_kept_and_the_user_warned() -> None:
    _guard, callback, reporter, model = _setup("stop")
    callback.on_train_begin(
        None, SimpleNamespace(global_step=0), _control(), model=model, processing_class=TOKENIZER
    )
    model.degraded = True
    control = _step(callback, model, 10)
    assert control.should_training_stop and control.should_save, "a model must remain at hand"
    assert reporter.warnings[-1][0] == "instruction_guard_no_good_checkpoint"


def test_the_last_step_is_always_measured() -> None:
    guard, callback, _reporter, model = _setup("measure")
    _step(callback, model, 37, max_steps=37)
    assert guard.history == [(37, 5)]


def test_the_last_good_checkpoint_is_restored(tmp_path: Path) -> None:
    guard, callback, _, model = _setup("stop")
    callback.on_train_begin(
        None, SimpleNamespace(global_step=0), _control(), model=model, processing_class=TOKENIZER
    )
    _step(callback, model, 10)
    model.degraded = True
    _step(callback, model, 20)
    (tmp_path / "checkpoint-10").mkdir()
    loaded: list[str] = []
    trainer = SimpleNamespace(
        args=SimpleNamespace(load_best_model_at_end=False),
        _load_from_checkpoint=loaded.append,
    )
    assert instruction_guard.restore_last_good(trainer, guard, tmp_path) == 10
    assert loaded == [str(tmp_path / "checkpoint-10")]
    # If loss-based early stopping is also on, Trainer has already loaded the best one
    # (among saves that all passed the guard).
    trainer.args.load_best_model_at_end = True
    assert instruction_guard.restore_last_good(trainer, guard, tmp_path) is None


def test_stop_mode_aligns_saves_with_measurements() -> None:
    config = {"instruction_guard": "stop", "eval_every_n_steps": 500, "save_every_n_steps": 250}
    assert early_stop.aligned_save_steps(config) == 500
    assert early_stop.aligned_save_steps({**config, "instruction_guard": "measure"}) == 250


def test_the_guard_has_its_own_measurement_interval() -> None:
    """When tied to evaluation, a 50-step interval also brought a ~3 min loss evaluation."""
    assert instruction_guard.interval({"eval_every_n_steps": 500}) == 500
    assert (
        instruction_guard.interval(
            {"eval_every_n_steps": 500, "instruction_guard_every_n_steps": 50}
        )
        == 50
    )
    # In 'stop' mode saving becomes a common multiple of the probe and evaluation steps.
    stop = {
        "instruction_guard": "stop",
        "instruction_guard_every_n_steps": 50,
        "eval_every_n_steps": 500,
        "save_every_n_steps": 500,
    }
    assert early_stop.aligned_save_steps(stop) == 500
    assert early_stop.aligned_save_steps({**stop, "save_every_n_steps": 120}) == 50
    both = {**stop, "early_stopping_patience": 2, "instruction_guard_every_n_steps": 75}
    assert early_stop.aligned_save_steps(both) == 1500  # lcm(500, 75)


class _Snapshots:
    """In-memory copy: the model's current 'weights' (step number) are copied."""

    def __init__(self) -> None:
        self.weights_at = 0
        self.restored: list[int] = []

    def take(self, model: Any) -> dict[str, Any]:
        return {"step": self.weights_at}

    def put(self, model: Any, snapshot: dict[str, Any]) -> None:
        self.restored.append(snapshot["step"])


def _snapshot_setup() -> tuple[Any, Any, _Reporter, _Model, _Snapshots]:
    reporter, snapshots = _Reporter(), _Snapshots()
    guard = instruction_guard.InstructionGuard(
        reporter,
        {"instruction_guard": "stop", "instruction_guard_max_drop": 2},
        answer=_answer,
        snapshot=snapshots.take,
        restore=snapshots.put,
    )
    callback = instruction_guard.guard_callback(guard, interval=50, is_cancelled=lambda: False)
    model = _Model()
    callback.on_train_begin(
        None, SimpleNamespace(global_step=0), _control(), model=model, processing_class=TOKENIZER
    )
    return guard, callback, reporter, model, snapshots


def _measure_only(callback: Any, model: _Model, step: int) -> SimpleNamespace:
    """A probe step that is not a save step (saving every 500)."""
    control = SimpleNamespace(should_save=False, should_evaluate=False, should_training_stop=False)
    state = SimpleNamespace(global_step=step, max_steps=4000, epoch=step / 1393)
    callback.on_step_end(None, state, control, model=model, processing_class=TOKENIZER)
    return control


def test_the_last_good_state_is_kept_in_memory_between_saves(tmp_path: Path) -> None:
    """Live D: probing every 500 steps, the first probe was 0/12; no good state to return to."""
    guard, callback, reporter, model, snapshots = _snapshot_setup()
    snapshots.weights_at = 50
    assert not _measure_only(callback, model, 50).should_training_stop
    assert guard.snapshot_step == 50 and guard.last_good_saved_step is None

    model.degraded, snapshots.weights_at = True, 100
    control = _measure_only(callback, model, 100)
    assert control.should_training_stop and control.should_evaluate is False
    assert reporter.warnings[-1] == (
        "instruction_guard_stopped",
        {"step": 100, "passed": 0, "baseline": 5, "floor": 3, "last_good_step": 50},
    )

    trainer = SimpleNamespace(
        args=SimpleNamespace(load_best_model_at_end=False), model=model, _load_from_checkpoint=None
    )
    assert instruction_guard.restore_last_good(trainer, guard, tmp_path) == 50
    assert snapshots.restored == [50], "the in-memory copy must be restored"


def test_the_restored_state_is_saved_as_a_checkpoint(tmp_path: Path) -> None:
    guard, callback, _, model, _ = _snapshot_setup()
    _measure_only(callback, model, 50)
    model.degraded = True
    _measure_only(callback, model, 100)

    saved: list[str] = []
    reported: list[dict[str, Any]] = []
    writer = SimpleNamespace(save_pretrained=saved.append)
    platform = SimpleNamespace(
        report_checkpoint=lambda local, **kw: reported.append({"local": local, **kw})
    )
    assert instruction_guard.persist_restored(
        guard, platform, tmp_path, writer, writer, step=50, metric_value=1.7312
    )
    assert saved == [str(tmp_path / "checkpoint-50")] * 2  # model + tokenizer
    assert reported[0]["step"] == 50 and reported[0]["metric_value"] == 1.7312
    assert reported[0]["extra"] == {"restored_by": "instruction_guard", "stopped_at": 100}
    assert reported[0]["epoch"] == pytest.approx(50 / 1393)

    # If Trainer already saved the same step, it is not saved a second time.
    guard.last_good_saved_step = 50
    assert not instruction_guard.persist_restored(
        guard, platform, tmp_path, writer, writer, step=50, metric_value=1.7
    )
    assert len(reported) == 1


def test_measure_mode_keeps_no_copy() -> None:
    reporter, snapshots = _Reporter(), _Snapshots()
    guard = instruction_guard.InstructionGuard(
        reporter, {"instruction_guard": "measure"}, answer=_answer, snapshot=snapshots.take
    )
    guard.remember(_Model(), 50, 0.1)
    assert guard.snapshot is None


def test_the_template_offers_the_guard_and_requires_evaluation() -> None:
    from app.templates.llm_sft_lora import LlmSftLoraConfig

    assert LlmSftLoraConfig().instruction_guard == "off"
    assert LlmSftLoraConfig().instruction_guard_max_drop == 2
    assert LlmSftLoraConfig().instruction_guard_every_n_steps == 0
    with pytest.raises(ValueError, match="eval_every_n_steps"):
        LlmSftLoraConfig(instruction_guard="stop", eval_every_n_steps=0)
    # With its own interval, evaluation may also be off.
    LlmSftLoraConfig(
        instruction_guard="stop", eval_every_n_steps=0, instruction_guard_every_n_steps=50
    )


@pytest.mark.parametrize("script", ["llm_sft_lora", "llm_orpo_lora", "llm_continued_pretrain"])
def test_every_llm_script_wires_the_guard(script: str) -> None:
    source = (REPO / "training" / script / "train.py").read_text(encoding="utf-8")
    assert "instruction_guard.setup(" in source
    assert "*guard_callbacks" in source
    assert "instruction_guard.restore_last_good(" in source
    assert "restored_step=restored_step" in source
    assert "instruction_guard.persist_restored(" in source


@pytest.mark.parametrize("key", ["llm-sft-lora", "llm-orpo-lora", "llm-continued-pretrain"])
def test_every_text_generating_template_offers_the_guard(key: str) -> None:
    from app.templates import get_template

    fields = get_template(key).config_schema()["properties"]
    assert {
        "instruction_guard",
        "instruction_guard_max_drop",
        "instruction_guard_every_n_steps",
    } <= set(fields)
    config = get_template(key).config_model
    with pytest.raises(ValueError, match="eval_every_n_steps"):
        config(instruction_guard="stop", eval_every_n_steps=0)


def test_the_tokenizer_can_be_given_when_the_trainer_has_none() -> None:
    """In continued pretraining the trainer gets no `processing_class`."""
    reporter = _Reporter()
    guard = instruction_guard.InstructionGuard(
        reporter, {"instruction_guard": "measure"}, answer=_answer
    )
    tokenizer = SimpleNamespace(chat_template="{{ messages }}")
    callback = instruction_guard.guard_callback(
        guard, interval=10, is_cancelled=lambda: False, tokenizer=tokenizer
    )
    model = _Model()
    callback.on_train_begin(None, SimpleNamespace(global_step=0), _control(), model=model)
    assert guard.baseline == 5


def test_a_model_without_a_chat_template_turns_the_guard_off() -> None:
    reporter = _Reporter()
    guard = instruction_guard.InstructionGuard(
        reporter, {"instruction_guard": "stop"}, answer=_answer
    )
    callback = instruction_guard.guard_callback(guard, interval=10, is_cancelled=lambda: False)
    callback.on_train_begin(
        None,
        SimpleNamespace(global_step=0),
        _control(),
        model=_Model(),
        processing_class=SimpleNamespace(chat_template=None),
    )
    assert guard.mode == "off" and guard.baseline is None
    assert reporter.warnings == [("instruction_guard_unavailable", {"reason": "chat_template"})]


def test_the_frontend_probe_count_matches_the_set() -> None:
    """The run page turns ratios into probe counts (frontend/src/lib/instructionGuard.ts)."""
    import re

    source = (REPO / "frontend" / "src" / "lib" / "instructionGuard.ts").read_text(encoding="utf-8")
    found = re.search(r"export const PROBE_COUNT = (\d+)", source)
    assert found is not None and int(found.group(1)) == len(probes.PROBES)
