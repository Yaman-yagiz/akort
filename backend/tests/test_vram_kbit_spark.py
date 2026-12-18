"""4/8-bit estimate against Spark measurements: it does not fall far below the peak.

Measurement (Spark, 2026-10-14, limit matrix `benchmarks/limits.py`): Qwen2.5
LoRA, HF backend, packed full length, gradient checkpointing on; the peak is
the training process's own report (torch allocator peak + RSS). With the old
formula, on long 4-bit sequences the estimate was 1.26-1.52 times below the
peak, and 1.49 times on 8-bit. When several jobs run side by side the memory
ledger trusts the estimate; a job's CUDA ceiling is 1.3 times the reservation.
The estimate must stay within this margin.
"""

from __future__ import annotations

import pytest
from app.services.vram import ModelShape, activation_shape, estimate_vram

QWEN = {
    "7B": ModelShape(
        param_count=7_615_616_512,
        hidden_size=3584,
        num_layers=28,
        vocab_size=152_064,
        num_attention_heads=28,
        num_key_value_heads=4,
        context_length=32768,
        tied_embeddings=False,
    ),
    "14B": ModelShape(
        param_count=14_770_033_664,
        hidden_size=5120,
        num_layers=48,
        vocab_size=152_064,
        num_attention_heads=40,
        num_key_value_heads=8,
        context_length=32768,
        tied_embeddings=False,
    ),
    "32B": ModelShape(
        param_count=32_763_876_352,
        hidden_size=5120,
        num_layers=64,
        vocab_size=152_064,
        num_attention_heads=40,
        num_key_value_heads=8,
        context_length=32768,
        tied_embeddings=False,
    ),
}
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# (model, quantization, sequence, batch, measured peak MB)
MEASURED = [
    ("7B", "8bit", 4096, 1, 27066),
    ("7B", "4bit-nf4", 4096, 1, 15388),
    ("7B", "4bit-nf4", 16384, 1, 28442),
    ("7B", "4bit-nf4", 32768, 1, 43774),
    ("14B", "4bit-nf4", 32768, 1, 74131),
    ("32B", "4bit-nf4", 4096, 4, 63934),
    ("32B", "4bit-nf4", 16384, 1, 63932),
    ("32B", "4bit-nf4", 32768, 1, 97548),
]


def _estimate(size: str, quantization: str, seq: int, batch: int) -> float:
    resolved = {"max_seq_length": seq, "per_device_batch_size": batch, "packing": True}
    return estimate_vram(
        shape=QWEN[size],
        quantization=quantization,
        lora_r=16,
        target_modules=TARGETS,
        batch_size=batch,
        seq_len=seq,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        capacity_mb=100_000,
        profile={},
        backend="hf",
        device="cuda",
        activation=activation_shape("llm-sft", resolved, seq_len=seq, causal_lm=True),
        unified_memory=True,
        chunked_logits=True,
        hf_host_ram=True,
    ).total_mb


@pytest.mark.parametrize(("size", "quantization", "seq", "batch", "measured_mb"), MEASURED)
def test_the_kbit_estimate_stays_within_the_job_cap_headroom(
    size: str, quantization: str, seq: int, batch: int, measured_mb: int
) -> None:
    estimate = _estimate(size, quantization, seq, batch)
    # Peak within estimate x 1.1 (reservation) x 1.3 (CUDA ceiling) and the estimate is not absurd.
    assert measured_mb <= estimate * 1.25, (size, quantization, seq, estimate)
    assert estimate <= measured_mb * 1.15, (size, quantization, seq, estimate)


def test_kbit_activations_grow_faster_with_sequence_than_bf16() -> None:
    """The residual stream is fp32: on 4-bit memory grows faster than bf16 as the sequence grows."""
    kbit_growth = _estimate("7B", "4bit-nf4", 32768, 1) - _estimate("7B", "4bit-nf4", 4096, 1)
    bf16_growth = _estimate("7B", "none", 32768, 1) - _estimate("7B", "none", 4096, 1)
    assert kbit_growth > bf16_growth * 1.3


def test_8bit_is_not_estimated_below_bf16_weights() -> None:
    """With 8-bit loading bf16 pieces pile up in the allocator: the peak is not below bf16."""
    assert _estimate("7B", "8bit", 4096, 1) >= _estimate("7B", "none", 4096, 1)
