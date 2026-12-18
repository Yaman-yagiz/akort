"""Unsloth-specific VRAM and host RAM estimate (measured points).

Unsloth checkpointing (`use_gradient_checkpointing="unsloth"`) moves layer
boundaries to host RAM and computes the loss in chunks. The Hugging Face path
formula (36 x hidden per layer, full logits) came out 4-16 times too high for
Unsloth: while an 8 GB card trained Qwen3-1.7B at 16K tokens, preflight
rejected 3K. In long context the real limit is host RAM.

Measurements: Arch, RTX 4060 8 GB, 2026-10-08. Raw training step (forward +
backward + paged AdamW 8-bit), batch 1, full-length sequence, LoRA r16
attention + MLP, each context length in a separate process. The CUDA context
(~0.5-0.6 GB, visible in NVML, not counted by torch) is added separately. Host
RAM: the container's cgroup (anonymous + pinned memory), with
`MALLOC_MMAP_THRESHOLD_` (the job container's setting).
"""

from __future__ import annotations

import dataclasses

import pytest
from app.services.vram import (
    UNSLOTH_HOST_BASE_MB,
    ModelShape,
    estimate_vram,
    unsloth_host_seq_limit,
    unsloth_offload_mb,
)

QWEN25_05B = ModelShape(494_032_768, 896, 24, 151_936, 14, 2, 32_768, tied_embeddings=True)
GEMMA3_1B = ModelShape(999_885_952, 1152, 26, 262_144, 4, 1, 32_768, tied_embeddings=True)
QWEN3_17B = ModelShape(2_031_739_904, 2048, 28, 151_936, 16, 8, 40_960, tied_embeddings=True)
QWEN25_3B = ModelShape(3_085_938_688, 2048, 36, 151_936, 16, 2, 32_768, tied_embeddings=True)
PHI35_MINI = ModelShape(3_821_079_552, 3072, 32, 32_064, 32, 32, 131_072, tied_embeddings=False)
QWEN3_4B = ModelShape(4_022_468_096, 2560, 36, 151_936, 32, 8, 262_144, tied_embeddings=True)
QWEN3_8B = ModelShape(8_190_735_360, 4096, 36, 151_936, 32, 8, 40_960, tied_embeddings=False)

ATTENTION_MLP = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
CAPACITY_MB = 7_696
CUDA_CONTEXT_MB = 600


def _estimate(shape: ModelShape, seq: int, **overrides: object):  # type: ignore[no-untyped-def]
    kwargs: dict[str, object] = {
        "shape": shape,
        "quantization": "4bit-nf4",
        "lora_r": 16,
        "target_modules": ATTENTION_MLP,
        "batch_size": 1,
        "seq_len": seq,
        "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit",
        "capacity_mb": CAPACITY_MB,
        "backend": "unsloth",
    }
    kwargs.update(overrides)
    return estimate_vram(**kwargs)  # type: ignore[arg-type]


# With Unsloth's pre-quantized repo, lora_dropout 0 (fused kernels).
# (name, shape, seq, measured reserved MB)
TRAIN_STEP_MEASURED = [
    ("gemma3-1b-1024", GEMMA3_1B, 1024, 1540),
    ("gemma3-1b-2048", GEMMA3_1B, 2048, 1590),
    ("gemma3-1b-4096", GEMMA3_1B, 4096, 2922),
    ("qwen3-1.7b-4096", QWEN3_17B, 4096, 2286),
    ("qwen3-1.7b-8192", QWEN3_17B, 8192, 2386),
    ("qwen3-1.7b-16384", QWEN3_17B, 16384, 3066),
    ("qwen2.5-3b-4096", QWEN25_3B, 4096, 3170),
    ("qwen2.5-3b-8192", QWEN25_3B, 8192, 3690),
    ("qwen2.5-3b-16384", QWEN25_3B, 16384, 4710),
    ("phi3.5-mini-4096", PHI35_MINI, 4096, 3160),
    ("phi3.5-mini-8192", PHI35_MINI, 8192, 3520),
    ("qwen3-4b-4096", QWEN3_4B, 4096, 4512),
    ("qwen3-4b-8192", QWEN3_4B, 8192, 5052),
    ("qwen3-4b-12288", QWEN3_4B, 12288, 5612),
]


@pytest.mark.parametrize(
    ("shape", "seq", "reserved_mb"),
    [case[1:] for case in TRAIN_STEP_MEASURED],
    ids=[case[0] for case in TRAIN_STEP_MEASURED],
)
def test_the_unsloth_estimate_covers_the_measured_step(
    shape: ModelShape, seq: int, reserved_mb: int
) -> None:
    estimate = _estimate(shape, seq, lora_dropout=0.0)
    held = reserved_mb + CUDA_CONTEXT_MB
    assert estimate.total_mb >= held, (estimate.total_mb, held)
    # An upper bound, but not so high that it needlessly rejects the job.
    assert estimate.total_mb <= held * 1.8, (estimate.total_mb, held)
    assert estimate.zone != "red"


# The platform's path: the model's full name (bf16 checkpoint, 4-bit on load),
# `max_memory_allocated` of the training step. (name, shape, seq, lora_dropout, MB)
EXACT_LOAD_MEASURED = [
    ("qwen2.5-0.5b-4096-d0", QWEN25_05B, 4096, 0.0, 1196),
    ("qwen2.5-0.5b-16384-d0", QWEN25_05B, 16384, 0.0, 1503),
    ("qwen2.5-0.5b-4096-d05", QWEN25_05B, 4096, 0.05, 1187),
    ("qwen2.5-0.5b-16384-d05", QWEN25_05B, 16384, 0.05, 2688),
    ("qwen3-1.7b-4096-d0", QWEN3_17B, 4096, 0.0, 2215),
    ("qwen3-1.7b-16384-d0", QWEN3_17B, 16384, 0.0, 2996),
    ("qwen3-1.7b-4096-d05", QWEN3_17B, 4096, 0.05, 2417),
    ("qwen3-1.7b-16384-d05", QWEN3_17B, 16384, 0.05, 5160),
    ("qwen3-4b-2048-d05", QWEN3_4B, 2048, 0.05, 3649),
    ("qwen3-4b-4096-d05", QWEN3_4B, 4096, 0.05, 4332),
    ("qwen3-4b-6144-d05", QWEN3_4B, 6144, 0.05, 5015),
]


@pytest.mark.parametrize(
    ("shape", "seq", "dropout", "allocated_mb"),
    [case[1:] for case in EXACT_LOAD_MEASURED],
    ids=[case[0] for case in EXACT_LOAD_MEASURED],
)
def test_the_estimate_covers_the_platform_load_path(
    shape: ModelShape, seq: int, dropout: float, allocated_mb: int
) -> None:
    estimate = _estimate(shape, seq, lora_dropout=dropout)
    # Allocator share (~5%) and the CUDA context.
    held = allocated_mb * 1.05 + CUDA_CONTEXT_MB
    assert estimate.total_mb >= held, (estimate.total_mb, held)
    assert estimate.total_mb <= held * 1.6, (estimate.total_mb, held)


# 10 steps through the platform (NVML, desktop share subtracted; CUDA context included).
# (name, shape, seq, lora_dropout, MB)
PLATFORM_GPU_MEASURED = [
    ("qwen3-1.7b-1024-d05", QWEN3_17B, 1024, 0.05, 2681),
    ("qwen3-1.7b-8192-d05", QWEN3_17B, 8192, 0.05, 3491),
]


@pytest.mark.parametrize(
    ("shape", "seq", "dropout", "job_mb"),
    [case[1:] for case in PLATFORM_GPU_MEASURED],
    ids=[case[0] for case in PLATFORM_GPU_MEASURED],
)
def test_the_estimate_covers_what_the_platform_job_held(
    shape: ModelShape, seq: int, dropout: float, job_mb: int
) -> None:
    estimate = _estimate(shape, seq, lora_dropout=dropout)
    assert job_mb <= estimate.total_mb <= job_mb * 1.8, (estimate.total_mb, job_mb)


def test_dropout_turns_off_the_fused_kernels() -> None:
    # Qwen3-1.7B 16K: measured 3.0 GB with dropout 0, 5.2 GB with 0.05.
    fused = _estimate(QWEN3_17B, 16384, lora_dropout=0.0)
    unfused = _estimate(QWEN3_17B, 16384, lora_dropout=0.05)
    unknown = _estimate(QWEN3_17B, 16384)
    assert unfused.breakdown.activations_mb > 2 * fused.breakdown.activations_mb
    assert unknown.total_mb == unfused.total_mb


def test_a_tight_unsloth_estimate_suggests_zero_dropout_first() -> None:
    estimate = _estimate(QWEN3_4B, 8192, lora_dropout=0.05)
    assert estimate.zone != "green"
    assert estimate.suggestions[0]["code"] == "unsloth_zero_dropout"
    assert estimate.suggestions[0]["field"] == "lora_dropout"
    assert estimate.suggestions[0]["value"] == 0.0
    fused = _estimate(QWEN3_4B, 8192, lora_dropout=0.0)
    assert "unsloth_zero_dropout" not in {s["code"] for s in fused.suggestions}
    assert fused.zone == "green"


def test_the_hugging_face_formula_no_longer_rejects_what_unsloth_trains() -> None:
    hf = _estimate(QWEN3_17B, 16384, backend="hf")
    unsloth = _estimate(QWEN3_17B, 16384, lora_dropout=0.0)
    assert hf.zone == "red"
    assert unsloth.zone != "red"
    assert unsloth.total_mb < hf.total_mb / 4
    # With dropout 0.05 the card held 5.2 GB; the estimate is cautious (8.3 GB) and
    # the first suggestion is setting dropout to 0.
    unfused = _estimate(QWEN3_17B, 16384, lora_dropout=0.05)
    assert unfused.suggestions[0]["code"] == "unsloth_zero_dropout"


@pytest.mark.parametrize("seq", [512, 1024, 4096])
def test_qwen3_8b_still_does_not_fit_an_eight_gigabyte_card(seq: int) -> None:
    # Measured: Unsloth hits "CUDA out of memory" even at 512 tokens (7.0 GB held).
    assert _estimate(QWEN3_8B, seq).zone == "red"


def test_an_unknown_tie_counts_the_output_layer_separately() -> None:
    tied = _estimate(QWEN3_17B, 4096)
    unknown = _estimate(dataclasses.replace(QWEN3_17B, tied_embeddings=None), 4096)
    assert unknown.breakdown.model_weights_mb > tied.breakdown.model_weights_mb


def test_the_embedding_stays_in_bf16() -> None:
    # Qwen3-1.7B: body 4-bit, embedding (152K x 2048, shared) bf16.
    weights = _estimate(QWEN3_17B, 1024).breakdown.model_weights_mb
    body = (QWEN3_17B.param_count - 151_936 * 2048) * 0.55 / 2**20
    embedding = 151_936 * 2048 * 2 / 2**20
    assert weights == pytest.approx(body + embedding)


def test_without_checkpointing_the_layers_stay_on_the_card() -> None:
    on = _estimate(QWEN3_17B, 4096)
    off = _estimate(QWEN3_17B, 4096, gradient_checkpointing=False)
    assert off.breakdown.activations_mb > 4 * on.breakdown.activations_mb
    # Nothing is moved to the host: only the process itself.
    assert off.host_ram_mb == UNSLOTH_HOST_BASE_MB


# The container's anonymous + pinned memory after two training steps (MB).
HOST_MEASURED = [
    ("qwen2.5-0.5b-4096", QWEN25_05B, 4096, 1950),
    ("qwen2.5-0.5b-16384", QWEN25_05B, 16384, 2527),
    ("qwen3-1.7b-4096", QWEN3_17B, 4096, 2220),
    ("qwen3-1.7b-8192", QWEN3_17B, 8192, 2666),
    ("qwen3-1.7b-16384", QWEN3_17B, 16384, 3563),
    ("qwen3-4b-2048", QWEN3_4B, 2048, 2350),
    ("qwen3-4b-4096", QWEN3_4B, 4096, 2941),
    ("qwen3-4b-6144", QWEN3_4B, 6144, 2938),
]


@pytest.mark.parametrize(
    ("shape", "seq", "measured_mb"),
    [case[1:] for case in HOST_MEASURED],
    ids=[case[0] for case in HOST_MEASURED],
)
def test_the_host_ram_estimate_covers_the_measurement(
    shape: ModelShape, seq: int, measured_mb: int
) -> None:
    host = _estimate(shape, seq).host_ram_mb
    assert host is not None
    assert measured_mb <= host <= measured_mb * 1.3, (host, measured_mb)


# 10-step jobs through the platform (cgroup anonymous + pinned peak, MB). Jobs
# below the estimate completed; those whose estimate was above the limit
# (preflight said `host_ram_tight`) were stopped because host RAM ran out.
PLATFORM_HOST_MEASURED = [
    ("qwen3-1.7b-1024", QWEN3_17B, 1024, 2266),
    ("qwen3-1.7b-8192", QWEN3_17B, 8192, 3063),
]
# (name, shape, seq, the job's limit in MB); the job was stopped at this limit.
PLATFORM_HOST_KILLED = [
    ("qwen3-1.7b-16384", QWEN3_17B, 16384, 4935 - 1536),
    ("qwen2.5-0.5b-16384", QWEN25_05B, 16384, 4470 - 1536),
    ("qwen3-4b-4096", QWEN3_4B, 4096, 4212 - 1536),
    ("qwen3-4b-8192", QWEN3_4B, 8192, 4396 - 1536),
]


@pytest.mark.parametrize(
    ("shape", "seq", "measured_mb"),
    [case[1:] for case in PLATFORM_HOST_MEASURED],
    ids=[case[0] for case in PLATFORM_HOST_MEASURED],
)
def test_the_host_ram_estimate_covers_the_platform_job(
    shape: ModelShape, seq: int, measured_mb: int
) -> None:
    host = _estimate(shape, seq).host_ram_mb
    assert host is not None
    assert measured_mb <= host <= measured_mb * 1.15, (host, measured_mb)


@pytest.mark.parametrize(
    ("shape", "seq", "limit_mb"),
    [case[1:] for case in PLATFORM_HOST_KILLED],
    ids=[case[0] for case in PLATFORM_HOST_KILLED],
)
def test_every_job_stopped_for_host_ram_was_predicted(
    shape: ModelShape, seq: int, limit_mb: int
) -> None:
    host = _estimate(shape, seq).host_ram_mb
    assert host is not None and host > limit_mb, (host, limit_mb)


def test_the_pinned_buffers_are_rounded_up_to_a_power_of_two() -> None:
    # Qwen3-4B: 4,096 and 6,144 tokens hold the same 32 MB buffer (measured).
    assert unsloth_offload_mb(QWEN3_4B, tokens=4096) == 36 * 32
    assert unsloth_offload_mb(QWEN3_4B, tokens=6144) == 36 * 32
    # 16,384 x 2048 x 2 bytes is exactly 64 MB: no rounding.
    assert unsloth_offload_mb(QWEN3_17B, tokens=16384) == 28 * 64


def test_host_ram_grows_with_the_offloaded_layer_boundaries() -> None:
    short, long = _estimate(QWEN3_17B, 4096), _estimate(QWEN3_17B, 16384)
    assert short.host_ram_mb is not None and long.host_ram_mb is not None
    assert long.host_ram_mb - short.host_ram_mb == 28 * (64 - 16)
    assert long.to_dict()["host_ram_mb"] == round(long.host_ram_mb)


def test_hugging_face_has_no_host_ram_estimate() -> None:
    assert _estimate(QWEN3_17B, 1024, backend="hf").host_ram_mb is None
    assert _estimate(QWEN3_17B, 1024, backend="hf").to_dict()["host_ram_mb"] is None


def test_on_unified_memory_the_offload_is_part_of_the_same_pool() -> None:
    discrete = _estimate(QWEN3_17B, 16384)
    unified = _estimate(QWEN3_17B, 16384, unified_memory=True)
    offload = unsloth_offload_mb(QWEN3_17B, tokens=16384)
    assert unified.breakdown.activations_mb == pytest.approx(
        discrete.breakdown.activations_mb + offload
    )


def test_on_unified_memory_the_hugging_face_process_is_part_of_the_same_pool() -> None:
    """Spark: the measured peak includes the job's host process; the estimate must too."""
    from app.services.vram import HF_LLM_HOST_BASE_MB

    hf = {"backend": "hf", "quantization": "none", "hf_host_ram": True}
    discrete = _estimate(QWEN3_17B, 1024, **hf)
    unified = _estimate(QWEN3_17B, 1024, unified_memory=True, **hf)
    assert unified.breakdown.overhead_mb == pytest.approx(
        discrete.breakdown.overhead_mb + HF_LLM_HOST_BASE_MB
    )
    assert unified.host_ram_mb == discrete.host_ram_mb == HF_LLM_HOST_BASE_MB
    # Jobs whose host RAM is not estimated separately (classification etc.) do not change.
    plain = {"backend": "hf", "quantization": "none"}
    assert _estimate(QWEN3_17B, 1024, unified_memory=True, **plain).total_mb == pytest.approx(
        _estimate(QWEN3_17B, 1024, **plain).total_mb
    )


def test_the_host_seq_limit_fits_the_budget() -> None:
    budget = 4_000
    seq = unsloth_host_seq_limit(QWEN3_17B, budget_mb=budget, batch_size=1)
    assert seq % 256 == 0
    assert _estimate(QWEN3_17B, seq).host_ram_mb <= budget  # type: ignore[operator]
    assert _estimate(QWEN3_17B, seq + 256).host_ram_mb > budget  # type: ignore[operator]
    assert unsloth_host_seq_limit(QWEN3_17B, budget_mb=2_000, batch_size=1) == 0


# --- Host RAM calibration (the run's cgroup peak) -------------------------------


def _measured(seq: int, host_peak_mb: int | None, **extra: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "quantization": "4bit-nf4",
        "seq": seq,
        "batch": 1,
        # VRAM measurement below the estimate: the VRAM ratio stays at 1.
        "peak_mb": 100,
        "backend": "unsloth",
        "device": "cuda",
        **extra,
    }
    if host_peak_mb is not None:
        entry["host_ram_peak_mb"] = host_peak_mb
    return entry


def _formula(seq: int) -> float:
    return UNSLOTH_HOST_BASE_MB + unsloth_offload_mb(QWEN3_17B, tokens=seq)


def test_a_host_peak_above_the_formula_raises_the_host_estimate() -> None:
    peak = round(_formula(4096) * 1.25)
    estimate = _estimate(QWEN3_17B, 8192, profile={"measured_peaks": [_measured(4096, peak)]})
    calibrated = estimate.host_ram_calibrated_from
    assert calibrated is not None
    assert calibrated["ratio"] == pytest.approx(1.25, abs=1e-3)
    assert estimate.host_ram_mb == pytest.approx(_formula(8192) * calibrated["ratio"])
    assert estimate.host_ram_ratio == calibrated["ratio"]
    assert estimate.to_dict()["host_ram_calibrated_from"]["seq"] == 4096


def test_a_host_peak_below_the_formula_does_not_lower_it() -> None:
    """A run that finished with short samples must not pull down the full-length estimate."""
    peak = round(_formula(4096) * 0.7)
    estimate = _estimate(QWEN3_17B, 4096, profile={"measured_peaks": [_measured(4096, peak)]})
    assert estimate.host_ram_mb == pytest.approx(_formula(4096))
    assert estimate.host_ram_calibrated_from["measured_ratio"] < 1  # type: ignore[index]
    assert estimate.host_ram_ratio == 1.0


def test_the_host_calibration_is_capped() -> None:
    peak = round(_formula(4096) * 3)
    estimate = _estimate(QWEN3_17B, 4096, profile={"measured_peaks": [_measured(4096, peak)]})
    assert estimate.host_ram_ratio == 1.6


def test_only_unsloth_measurements_with_a_host_peak_calibrate_it() -> None:
    peak = round(_formula(4096) * 1.4)
    others = [
        _measured(4096, None),  # old record: no host peak
        _measured(4096, peak, backend="hf"),
        _measured(4096, peak, device="mps"),
    ]
    estimate = _estimate(QWEN3_17B, 4096, profile={"measured_peaks": others})
    assert estimate.host_ram_calibrated_from is None
    assert estimate.host_ram_mb == pytest.approx(_formula(4096))
