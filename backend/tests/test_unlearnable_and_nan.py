"""Samples with a truncated answer and NaN loss: training stops before it is corrupted.

Live bug (2026-10-03, "hukuk veri seti egitim"): the law text was mapped to
`input`; median prompt 2,338 tokens, `max_seq_length` 1024. In 81% of the
samples not a single answer token was left -> loss 0/0 = NaN -> the LoRA weights
were corrupted in the first steps. Because the Trainer skipped NaN losses
without logging them, the UI showed loss 0.0; the NaN metric dropped the event
batch; training would have gone on for 6+ hours with corrupted weights. The
preview only showed the "exceeds the length limit" ratio as information.
"""

from __future__ import annotations

import io
import math
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "training"))

from common import sft  # noqa: E402
from common.callbacks import NonFiniteLossError, PlatformCallback  # noqa: E402
from common.reporter import _json_safe  # noqa: E402


class CharTokenizer:
    """Character-level tokenizer: every character is one token (for tests)."""

    pad_token = "<pad>"
    eos_token = "<eos>"
    bos_token = None
    vocab_size = 256
    padding_side = "right"
    chat_template = "char"
    all_special_ids = [0]

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        chat_template: str | None = None,
        **_: Any,
    ) -> str:
        text = "".join(f"<{m['role']}>{m['content']}|" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [ord(char) % 250 + 1 for char in text]}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(i) for i in ids)


SHORT = {"instruction": "Soru?", "output": "Kisa cevap."}
LONG = {"instruction": "Soru?", "input": "K" * 400, "output": "Cevap burada."}
OPTIONS = {
    "dataset_format": "instruction",
    "max_seq_length": 120,
    "system_prompt": None,
    "train_on_completions_only": True,
    "chat_template": None,
}


# --- Unlearnable sample --------------------------------------------------------


def test_an_answer_cut_away_by_the_length_limit_has_no_label() -> None:
    tok = CharTokenizer()
    short = sft.encode_example(tok, SHORT, **OPTIONS)
    long = sft.encode_example(tok, LONG, **OPTIONS)
    assert sft.is_learnable(short)
    assert len(long["input_ids"]) == 120
    assert not sft.is_learnable(long), "the prompt filled 120 tokens; no tokens left for the answer"
    # Without masking every token enters the loss: the sample is always learnable.
    plain = sft.encode_example(tok, LONG, **{**OPTIONS, "train_on_completions_only": False})
    assert sft.is_learnable(plain)


@pytest.mark.parametrize(
    ("dropped", "total", "fails"), [(0, 10, False), (5, 10, False), (6, 10, True), (0, 0, False)]
)
def test_a_majority_of_unlearnable_examples_stops_training(
    dropped: int, total: int, fails: bool
) -> None:
    message = sft.unlearnable_failure(dropped, total, 1024)
    assert (message is not None) is fails
    if message:
        assert f"{dropped}/{total}" in message and "max_seq_length" in message


# --- NaN guard -------------------------------------------------------------------


class _Reporter:
    def __init__(self) -> None:
        self.metrics: list[tuple[str, float]] = []
        self.errors: list[tuple[str, dict[str, Any]]] = []

    def metric(self, key: str, value: float, *, step: int, epoch: float | None = None) -> None:
        self.metrics.append((key, value))

    def error(self, code: str, detail: dict[str, Any] | None = None) -> None:
        self.errors.append((code, detail or {}))

    def progress(self, **_: Any) -> None: ...

    def stage(self, _name: str) -> None: ...

    def heartbeat(self) -> None: ...

    def warning(self, *_: Any, **__: Any) -> None: ...

    def should_stop(self) -> bool:
        return False

    def log(self, *_: Any, **__: Any) -> None: ...


def _log(callback: PlatformCallback, step: int, logs: dict[str, float]) -> None:
    state = SimpleNamespace(global_step=step, epoch=step / 100, max_steps=100)
    callback.on_log(SimpleNamespace(), state, SimpleNamespace(), logs=logs)  # type: ignore[arg-type]


def test_a_nan_gradient_stops_training_with_the_root_cause() -> None:
    reporter = _Reporter()
    callback = PlatformCallback(reporter, artifact_prefix="runs/x")  # type: ignore[arg-type]
    _log(callback, 5, {"loss": 2.1, "grad_norm": 0.8})
    # The Trainer does not log a NaN loss: loss 0.0, gradient norm NaN.
    with pytest.raises(NonFiniteLossError):
        _log(callback, 10, {"loss": 0.0, "grad_norm": float("nan")})
    code, detail = reporter.errors[-1]
    assert code == "non_finite_loss"
    assert detail["step"] == 10 and detail["keys"] == ["grad_norm"]
    assert "max_seq_length" in detail["message"]
    # NaN is not written to the time series.
    assert all(math.isfinite(value) for _, value in reporter.metrics)


def test_a_short_inf_streak_is_tolerated_but_a_long_one_is_not() -> None:
    """The fp16 scaler can produce a transient `inf` in the first steps."""
    reporter = _Reporter()
    callback = PlatformCallback(reporter, artifact_prefix="runs/x")  # type: ignore[arg-type]
    _log(callback, 5, {"grad_norm": float("inf")})
    _log(callback, 10, {"grad_norm": 1.0})  # the series is reset
    _log(callback, 15, {"grad_norm": float("inf")})
    _log(callback, 20, {"grad_norm": float("inf")})
    with pytest.raises(NonFiniteLossError):
        _log(callback, 25, {"grad_norm": float("inf")})


def test_a_nan_eval_loss_also_stops_training() -> None:
    reporter = _Reporter()
    callback = PlatformCallback(reporter, artifact_prefix="runs/x")  # type: ignore[arg-type]
    with pytest.raises(NonFiniteLossError):
        _log(callback, 50, {"eval_loss": float("nan"), "eval_runtime": 293.0})


# --- Reporter -------------------------------------------------------------------


def test_one_nan_no_longer_drops_the_whole_event_batch() -> None:
    events = [
        {"type": "progress", "step": 5, "throughput": {"steps_per_sec": float("nan")}},
        {"type": "metric", "key": "train/loss", "value": 1.5},
    ]
    safe = _json_safe(events)
    assert safe[0]["throughput"]["steps_per_sec"] is None
    assert safe[1]["value"] == 1.5
    import json

    json.dumps(safe, allow_nan=False)  # now converts to JSON


def test_the_root_cause_is_not_overwritten_by_the_generic_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from common import reporter as reporter_module

    reporter = reporter_module.Reporter.__new__(reporter_module.Reporter)
    reporter._root_error = None
    sent: list[dict[str, Any]] = []
    monkeypatch.setattr(reporter, "emit", sent.append, raising=False)
    monkeypatch.setattr(reporter, "log", lambda *a, **k: None, raising=False)
    reporter.error("non_finite_loss", {"message": "NaN", "x": float("nan")})
    reporter.error("runtime", {"message": "NonFiniteLossError: NaN"})
    assert [event["code"] for event in sent] == ["non_finite_loss"]
    assert sent[0]["detail"]["x"] is None
    # Without the specific error, runtime still applies.
    other = reporter_module.Reporter.__new__(reporter_module.Reporter)
    other._root_error = None
    monkeypatch.setattr(other, "emit", sent.append, raising=False)
    monkeypatch.setattr(other, "log", lambda *a, **k: None, raising=False)
    other.error("runtime", {"message": "x"})
    assert sent[-1]["code"] == "runtime"


def test_the_job_keeps_the_scripts_error_class() -> None:
    from app.models.enums import JobErrorCode
    from app.services import failure_text
    from app.workers.runner import _SPECIFIC_SCRIPT_ERRORS

    assert str(JobErrorCode.NON_FINITE_LOSS) in _SPECIFIC_SCRIPT_ERRORS
    assert str(JobErrorCode.DATA_ERROR) in _SPECIFIC_SCRIPT_ERRORS
    assert "NaN" in failure_text.code_text("non_finite_loss")


# --- Tokenization preview ---------------------------------------------------------


async def test_the_preview_counts_rows_whose_answer_is_cut_away(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services import tokenization

    async def fake_loader(_ref: str) -> CharTokenizer:
        return CharTokenizer()

    monkeypatch.setattr(tokenization, "load_tokenizer", fake_loader)
    rows = [SHORT] * 3 + [LONG] * 7
    preview = await tokenization.build_preview(
        model_ref="char",
        rows=rows,
        dataset_format="instruction",
        max_seq_length=120,
        chat_template_source="base_model",
        custom_chat_template=None,
        system_prompt=None,
        train_on_completions_only=True,
        pad_token=None,
        eos_token=None,
        padding_side="right",
    )
    stats = preview.to_dict()["length_stats"]
    assert stats["no_loss_count"] == 7 and stats["no_loss_ratio"] == 0.7
    warning = next(w for w in preview.to_dict()["warnings"] if w["code"] == "completions_truncated")
    assert warning["detail"] == {"rows": 7, "sampled": 10, "ratio": 0.7, "max_seq_length": 120}


# --- Import: total rows -----------------------------------------------------------


def test_csv_rows_are_counted_with_quoted_line_breaks() -> None:
    from app.services.dataset_import import _count_csv_rows

    data = b'soru,cevap\n"cok\nsatirli",bir\nikinci,iki\n'
    assert _count_csv_rows(data, filename="x.csv") == 2


async def test_kaggle_inspect_reports_the_total_row_count(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services import dataset_import

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        rows = "".join(f"soru {i},cevap {i}\n" for i in range(1234))
        archive.writestr("veri.csv", "soru,cevap\n" + rows)

    async def fake_download(ref: str, token: str | None) -> bytes:
        return buffer.getvalue()

    monkeypatch.setattr(dataset_import, "_kaggle_download", fake_download)
    found = await dataset_import.inspect_kaggle("sahip/veri", filename=None, token=None)
    assert found["total_rows"] == 1234
    assert len(found["rows"]) == dataset_import.PREVIEW_ROW_LIMIT


async def test_hf_inspect_reads_the_split_size(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services import dataset_import

    async def fake_get(_client: Any, path: str, _token: str | None) -> dict[str, Any]:
        if path.startswith("/splits"):
            return {"splits": [{"config": "default", "split": "train"}]}
        if path.startswith("/first-rows"):
            return {"features": [{"name": "soru"}], "rows": [{"row": {"soru": "a"}}]}
        if path.startswith("/size"):
            return {
                "size": {
                    "splits": [
                        {"config": "default", "split": "test", "num_rows": 10},
                        {"config": "default", "split": "train", "num_rows": 13954},
                    ]
                }
            }
        raise AssertionError(path)

    monkeypatch.setattr(dataset_import, "_hf_get", fake_get)
    found = await dataset_import.inspect_huggingface(
        "sahip/veri", config=None, split=None, token=None
    )
    assert found["total_rows"] == 13954
