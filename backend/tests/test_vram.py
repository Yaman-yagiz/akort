"""VRAM preflight estimate tests (Section 8)."""

from __future__ import annotations

import pytest
from app.services.vram import (
    ModelShape,
    build_suggestions,
    downscale_config,
    estimate_vram,
)

QWEN_1_5B = ModelShape(1_540_000_000, 1536, 28, 151936, 12)
MISTRAL_7B = ModelShape(7_250_000_000, 4096, 32, 32768, 32)
LLAMA_1B = ModelShape(1_240_000_000, 2048, 16, 128256, 32)

ATTENTION_MLP = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def estimate(shape: ModelShape, **kwargs) -> object:
    params = {
        "quantization": "4bit-nf4",
        "lora_r": 16,
        "target_modules": ATTENTION_MLP,
        "batch_size": 1,
        "seq_len": 1024,
        "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit",
        "capacity_mb": 8188,
    }
    params.update(kwargs)
    return estimate_vram(shape=shape, **params)  # type: ignore[arg-type]


def test_small_qlora_is_green() -> None:
    """0.5-1.5B QLoRA seq 1024 -> comfortable (Section 2.1 table)."""
    result = estimate(QWEN_1_5B)
    assert result.zone == "green"
    assert result.fits


def test_7b_16bit_lora_does_not_fit() -> None:
    """7B LoRA (16-bit) -> does not run (Section 2.1)."""
    result = estimate(MISTRAL_7B, quantization="none")
    assert result.zone == "red"
    assert not result.fits


def test_1b_full_finetune_does_not_fit() -> None:
    """1B full fine-tune -> does not run because of the optimizer state."""
    result = estimate(LLAMA_1B, quantization="none", optim="adamw_torch", full_finetune=True)
    assert result.zone == "red"


def test_calibration_uses_measured_peak() -> None:
    """The measured peak VRAM calibrates the estimate (Section 8.2)."""
    profile = {
        "measured_peaks": [{"quantization": "4bit-nf4", "seq": 512, "batch": 1, "peak_mb": 7600}]
    }
    calibrated = estimate(MISTRAL_7B, seq_len=512, profile=profile)
    analytic = estimate(MISTRAL_7B, seq_len=512)
    assert calibrated.method == "calibrated"
    assert calibrated.total_mb == pytest.approx(7600, rel=0.02)
    assert calibrated.total_mb > analytic.total_mb
    assert calibrated.zone == "yellow"


def test_longer_sequence_increases_estimate() -> None:
    short = estimate(QWEN_1_5B, seq_len=512)
    long = estimate(QWEN_1_5B, seq_len=2048)
    assert long.total_mb > short.total_mb


def test_gradient_checkpointing_reduces_activations() -> None:
    with_ckpt = estimate(QWEN_1_5B, gradient_checkpointing=True)
    without = estimate(QWEN_1_5B, gradient_checkpointing=False)
    assert without.breakdown.activations_mb > with_ckpt.breakdown.activations_mb


def test_red_zone_produces_concrete_suggestions() -> None:
    result = estimate(MISTRAL_7B, quantization="none", batch_size=4, seq_len=2048)
    codes = {s["code"] for s in result.suggestions}
    assert "use_4bit" in codes
    assert "reduce_batch" in codes
    assert "reduce_seq_len" in codes


def test_green_zone_has_no_suggestions() -> None:
    result = estimate(QWEN_1_5B)
    assert result.suggestions == []


def test_suggestions_fallback_to_smaller_model() -> None:
    result = estimate(MISTRAL_7B, seq_len=256)
    result.zone = "red"
    suggestions = build_suggestions(
        result,
        quantization="4bit-nf4",
        batch_size=1,
        seq_len=256,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        lora_r=16,
    )
    assert suggestions[0]["code"] == "smaller_model"


def test_downscale_halves_batch_and_doubles_accumulation() -> None:
    """Section 8.3 step 1: the effective batch stays constant."""
    config = {
        "per_device_batch_size": 4,
        "gradient_accumulation_steps": 4,
        "max_seq_length": 1024,
    }
    updated, note = downscale_config(config)  # type: ignore[misc]
    assert updated["per_device_batch_size"] == 2
    assert updated["gradient_accumulation_steps"] == 8
    assert updated["per_device_batch_size"] * updated["gradient_accumulation_steps"] == 16
    assert "per_device_batch_size" in note


def test_downscale_reduces_sequence_when_batch_is_one() -> None:
    """Section 8.3 step 2: if batch is already 1, max_seq_length drops by 25%."""
    config = {
        "per_device_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "max_seq_length": 1024,
    }
    updated, note = downscale_config(config)  # type: ignore[misc]
    assert updated["max_seq_length"] == 768
    assert updated["per_device_batch_size"] == 1
    assert "max_seq_length" in note


def test_downscale_returns_none_at_floor() -> None:
    config = {
        "per_device_batch_size": 1,
        "gradient_accumulation_steps": 32,
        "max_seq_length": 128,
    }
    assert downscale_config(config) is None


def test_an_oom_while_loading_retries_with_4bit_weights() -> None:
    """Spark, 2026-10-14: 7B bf16 failed loading under a 12 GB ceiling; shorter seq did not help."""
    config = {
        "per_device_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "max_seq_length": 1024,
        "quantization": "none",
    }
    updated, note = downscale_config(config, during_load=True)  # type: ignore[misc]
    assert updated["quantization"] == "4bit-nf4"
    assert updated["max_seq_length"] == 1024 and updated["per_device_batch_size"] == 1
    assert "4bit-nf4" in note
    # Already quantized, quantization unsupported, or no quantization in the template: no retry.
    assert downscale_config({**config, "quantization": "4bit-nf4"}, during_load=True) is None
    assert downscale_config(config, during_load=True, kbit_supported=False) is None
    no_quant = {k: v for k, v in config.items() if k != "quantization"}
    assert downscale_config(no_quant, during_load=True) is None
    # An OOM during training follows the old ladder.
    assert downscale_config(config)[0]["max_seq_length"] == 768  # type: ignore[index]


def test_a_lower_measurement_never_lowers_the_estimate() -> None:
    """A run's peak depends on the data; a run that finished on short data must not
    pull down the full-length estimate (Arch, RTX 4060: 2048 x 2 finished at 4.7 GB
    with short data, at full length it does not fit an 8 GB card)."""
    analytic = estimate(MISTRAL_7B, seq_len=512)
    low = {
        "measured_peaks": [{"quantization": "4bit-nf4", "seq": 512, "batch": 1, "peak_mb": 3000}]
    }
    calibrated = estimate(MISTRAL_7B, seq_len=512, profile=low)
    assert calibrated.total_mb == pytest.approx(analytic.total_mb)
    assert calibrated.calibrated_from is not None
    assert calibrated.calibrated_from["ratio"] == 1.0
    assert calibrated.calibrated_from["measured_ratio"] < 1.0
