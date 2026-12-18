"""Measured peak VRAM records and the profile POISONING ITSELF.

The real bug found: the configuration of the audio, ASR and vision templates
has NO `max_seq_length` field. When a run finished and the measured peak was
written to the VRAM profile, `"seq": None` was stored. On the next preflight
the estimator called `int(m.get("seq", seq_len))`; if the key EXISTS, `.get`
does NOT FALL BACK to the default, and `int(None)` is a TypeError.

Result: training a model ONCE with an audio or vision template broke preflight
for that model permanently with 500. whisper-small really ended up in this
state and ASR training could not be started from the API.
"""

from __future__ import annotations

import inspect

import pytest
from app.services.vram import ModelShape, estimate_vram

WHISPER = ModelShape(
    param_count=244_000_000,
    hidden_size=768,
    num_layers=12,
    vocab_size=51865,
    num_attention_heads=12,
    num_key_value_heads=None,
    context_length=448,
)


def _estimate(profile: dict, **overrides):
    kwargs = {
        "shape": WHISPER,
        "quantization": "none",
        "lora_r": 8,
        "target_modules": ["q_proj", "v_proj"],
        "batch_size": 1,
        "seq_len": 448,
        "gradient_checkpointing": True,
        "optim": "adamw_torch",
        "capacity_mb": 8188,
        "profile": profile,
    }
    kwargs.update(overrides)
    return estimate_vram(**kwargs)


BASE_PROFILE = {"overhead_mb": 800, "safety_factor": 1.15, "bytes_per_param": {"none": 2.0}}


def test_a_null_seq_measurement_does_not_crash_the_estimator() -> None:
    """The bug itself: the real state of the whisper-small profile."""
    profile = {
        **BASE_PROFILE,
        "measured_peaks": [
            {"seq": 448, "batch": 4, "peak_mb": 4800, "quantization": "none"},
            {"seq": None, "batch": 1, "peak_mb": 1042, "quantization": "none"},
        ],
    }
    result = _estimate(profile)
    assert result.total_mb > 0


def test_a_null_batch_measurement_does_not_crash_either() -> None:
    """The twin field of the same defect; one must not be fixed and the other forgotten."""
    profile = {
        **BASE_PROFILE,
        "measured_peaks": [{"seq": 448, "batch": None, "peak_mb": 1042, "quantization": "none"}],
    }
    assert _estimate(profile).total_mb > 0


def test_a_measurement_missing_the_key_entirely_is_fine() -> None:
    """After the fix the writer does NOT write the field at all; the reader must handle that."""
    profile = {
        **BASE_PROFILE,
        "measured_peaks": [{"peak_mb": 1042, "quantization": "none", "run_id": "x"}],
    }
    assert _estimate(profile).total_mb > 0


def test_calibration_still_uses_a_usable_measurement() -> None:
    """Robustness must NOT DISABLE the measurement: calibration must work."""
    calibrated = _estimate(
        {
            **BASE_PROFILE,
            "measured_peaks": [{"seq": 448, "batch": 1, "peak_mb": 4800, "quantization": "none"}],
        }
    )
    plain = _estimate({**BASE_PROFILE, "measured_peaks": []})
    assert calibrated.method == "calibrated"
    assert calibrated.total_mb != plain.total_mb


def test_the_nearest_measurement_wins() -> None:
    """A broken record must not prevent a valid one from being picked."""
    profile = {
        **BASE_PROFILE,
        "measured_peaks": [
            {"seq": None, "batch": None, "peak_mb": 9999, "quantization": "none"},
            {"seq": 448, "batch": 1, "peak_mb": 4800, "quantization": "none"},
        ],
    }
    result = _estimate(profile)
    assert result.method == "calibrated"
    assert (result.calibrated_from or {}).get("peak_mb") == 4800


def test_the_writer_never_stores_a_null_dimension() -> None:
    """The writing end of the contract.

    Making the reader robust is not enough: the writer MUST NOT STORE an
    unmeasured dimension as `None`, otherwise the profile becomes a bit more
    meaningless with every run.
    """
    from app.workers import runner

    source = inspect.getsource(runner._write_back_vram_profile)
    assert '"seq": config.get("max_seq_length")' not in source
    assert "isinstance(value, int)" in source


@pytest.mark.parametrize("quantization", ["none", "4bit-nf4", "8bit"])
def test_every_quantization_path_survives_a_poisoned_profile(quantization: str) -> None:
    """The crash only happened when quantization MATCHED; all are tried."""
    profile = {
        "overhead_mb": 800,
        "safety_factor": 1.15,
        "bytes_per_param": {"none": 2.0, "4bit-nf4": 0.55, "8bit": 1.05},
        "measured_peaks": [
            {"seq": None, "batch": 1, "peak_mb": 1042, "quantization": q}
            for q in ("none", "4bit-nf4", "8bit")
        ],
    }
    assert _estimate(profile, quantization=quantization).total_mb > 0


# --- The writer's deduplication logic -------------------------------------


def _write_entry(config: dict, peak_mb: int, existing: list[dict]) -> list[dict]:
    """Imitates the pure core of `_write_back_vram_profile`.

    The real function depends on the DB; here only the signature/deduplication
    logic is tested - that is exactly where the KeyError came from.
    """
    entry: dict = {"quantization": config.get("quantization", "none"), "peak_mb": peak_mb}
    for field, key in (("max_seq_length", "seq"), ("per_device_batch_size", "batch")):
        value = config.get(field)
        if isinstance(value, int) and not isinstance(value, bool):
            entry[key] = value
    signature = (entry["quantization"], entry.get("seq"), entry.get("batch"))
    kept = [
        m for m in existing if (m.get("quantization"), m.get("seq"), m.get("batch")) != signature
    ]
    return [*kept, entry]


def test_an_entry_without_seq_does_not_raise_on_deduplication() -> None:
    """The ASR configuration has no `max_seq_length`.

    The first fix removed the field from the record but deduplication still
    read `entry["seq"]` -> KeyError. The error brought down the whole run
    task: although training finished successfully the job never became
    `completed`, the orphan sweeper caught it 90 seconds later and the user
    was told "Worker heartbeat'i kesildi".
    """
    result = _write_entry({"quantization": "none", "per_device_batch_size": 1}, 1042, [])
    assert result == [{"quantization": "none", "peak_mb": 1042, "batch": 1}]
    assert "seq" not in result[0]


def test_the_same_shape_replaces_the_older_measurement() -> None:
    existing = [{"quantization": "none", "seq": 512, "batch": 2, "peak_mb": 1000}]
    result = _write_entry(
        {"quantization": "none", "max_seq_length": 512, "per_device_batch_size": 2},
        2000,
        existing,
    )
    assert len(result) == 1
    assert result[0]["peak_mb"] == 2000


def test_a_different_shape_is_kept_alongside() -> None:
    existing = [{"quantization": "none", "seq": 512, "batch": 2, "peak_mb": 1000}]
    result = _write_entry(
        {"quantization": "none", "max_seq_length": 256, "per_device_batch_size": 2},
        2000,
        existing,
    )
    assert len(result) == 2


def test_two_dimensionless_runs_of_the_same_model_collapse() -> None:
    """Audio runs carry no size; each run must not add a new row."""
    first = _write_entry({"quantization": "none", "per_device_batch_size": 1}, 1000, [])
    second = _write_entry({"quantization": "none", "per_device_batch_size": 1}, 1300, first)
    assert len(second) == 1
    assert second[0]["peak_mb"] == 1300
