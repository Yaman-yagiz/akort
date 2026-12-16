"""4/8-bit tahmini Spark olcumleriyle: tepenin cok altinda kalmaz.

Olcum (Spark, 2026-10-14, sinir matrisi `benchmarks/limits.py`): Qwen2.5 LoRA,
HF arka ucu, paketli tam uzunluk, gradient checkpointing acik; tepe egitim
surecinin kendi bildirimi (torch ayiricisinin tepesi + RSS). Eski formulle
4-bit uzun dizide tahmin tepenin 1,26-1,52 kati altindaydi, 8-bit'te 1,49 kati.
Birden fazla is yan yana kosarken bellek defteri tahmine guvenir; isin CUDA
tavani ayirmanin 1,3 katidir. Tahmin bu payin icinde kalmali.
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

# (model, nicemleme, dizi, batch, olculen tepe MB)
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
    # Tepe, tahmin x 1,1 (ayirma) x 1,3 (CUDA tavani) icinde ve tahmin absurd degil.
    assert measured_mb <= estimate * 1.25, (size, quantization, seq, estimate)
    assert estimate <= measured_mb * 1.15, (size, quantization, seq, estimate)


def test_kbit_activations_grow_faster_with_sequence_than_bf16() -> None:
    """Artik akis fp32: 4-bit'te dizi uzadikca bellek bf16'dan hizli buyur."""
    kbit_growth = _estimate("7B", "4bit-nf4", 32768, 1) - _estimate("7B", "4bit-nf4", 4096, 1)
    bf16_growth = _estimate("7B", "none", 32768, 1) - _estimate("7B", "none", 4096, 1)
    assert kbit_growth > bf16_growth * 1.3


def test_8bit_is_not_estimated_below_bf16_weights() -> None:
    """8-bit yuklemede bf16 parcalar ayiricida birikir: tepe bf16'dan az degil."""
    assert _estimate("7B", "8bit", 4096, 1) >= _estimate("7B", "none", 4096, 1)
