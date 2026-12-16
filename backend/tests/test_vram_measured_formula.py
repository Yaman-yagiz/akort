"""Bellek tahmini olcumlerle tutarli: gercegin altinda kalmaz, absurd ustunde de degil.

Olcum (Arch, 8 GB NVIDIA, 2026-10-07): Qwen2.5-0.5B-Instruct, bf16, LoRA r4
(q,k,v,o), AdamW, 512 token, rastgele girdi, bir egitim adimi;
torch.cuda.max_memory_allocated. Eski formul bu noktalarin hepsinde gercegin
yarisindan azini soyluyordu; on kontrol 6,1 GB dedigi isi kuyruga aldi ve is
OOM ile dustu.
"""

from __future__ import annotations

import pytest
from app.services.vram import (
    BASE_OVERHEAD_MB,
    ModelShape,
    activation_shape,
    estimate_vram,
    logit_bytes,
)

QWEN_05B = ModelShape(
    param_count=494_000_000,
    hidden_size=896,
    num_layers=24,
    vocab_size=151_936,
    num_attention_heads=14,
    num_key_value_heads=2,
)

# (gradient_checkpointing, batch, olculen tepe MB)
MEASURED = [
    (False, 1, 2549),
    (False, 2, 4177),
    (True, 1, 1874),
    (True, 2, 2802),
    (True, 4, 4630),
]


@pytest.mark.parametrize(("checkpointing", "batch", "measured_mb"), MEASURED)
def test_the_estimate_covers_the_measured_peak(
    checkpointing: bool, batch: int, measured_mb: int
) -> None:
    estimate = estimate_vram(
        shape=QWEN_05B,
        quantization="none",
        lora_r=4,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        batch_size=batch,
        seq_len=512,
        gradient_checkpointing=checkpointing,
        optim="adamw_torch",
        capacity_mb=7_696,
    )
    assert estimate.total_mb >= measured_mb, (estimate.total_mb, measured_mb)
    # Olcum CUDA baglamini (~300-500 MB) icermez; tahmin onun icin sabit pay
    # (BASE_OVERHEAD_MB) ekler. Ust sinir bu payi ayri tutar.
    assert estimate.total_mb <= measured_mb * 1.6 + BASE_OVERHEAD_MB, (
        estimate.total_mb,
        measured_mb,
    )


def test_the_per_token_slope_matches_the_measurement() -> None:
    """Batch'e gore artis (MB/token): CUDA baglami ve sabit paylar dusulmus hali."""

    def total(checkpointing: bool, batch: int) -> float:
        return estimate_vram(
            shape=QWEN_05B,
            quantization="none",
            lora_r=4,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            batch_size=batch,
            seq_len=512,
            gradient_checkpointing=checkpointing,
            optim="adamw_torch",
            capacity_mb=7_696,
        ).breakdown.activations_mb

    measured_no_ckpt = (4177 - 2549) / 512
    measured_ckpt = (4630 - 1874) / (3 * 512)
    assert (total(False, 2) - total(False, 1)) / 512 == pytest.approx(measured_no_ckpt, rel=0.15)
    assert (total(True, 2) - total(True, 1)) / 512 == pytest.approx(measured_ckpt, rel=0.15)


def test_logits_cost_twelve_bytes_in_half_and_full_precision() -> None:
    assert logit_bytes(2.0) == 12.0
    assert logit_bytes(4.0) == 12.0


# --- Encoder ve medya sablonlari -------------------------------------------
#
# Olcum (Arch, 8 GB NVIDIA, 2026-10-07): egitim imajlarinda, betiklerle ayni
# kurulum. Tam ince ayar fp32 agirlik + bf16 autocast + AdamW; ASR'de 4-bit
# NF4 + LoRA r16 (dikkat) + paged AdamW 8-bit + checkpointing. Rastgele girdi,
# ikinci egitim adimi, torch.cuda.max_memory_allocated. Eskiden goruntu ve
# seste `max_seq_length` (yok, 512'ye dusuyordu) ve dil modeli katsayisi
# kullaniliyordu: ViT-base'in varsayilan ayari (batch 16, gercekte 2,4 GB)
# 8 GB kartta "8,4 GB" diye reddediliyordu; wav2vec2'de ise ham dalganin
# evrisim katmanlari hic sayilmiyordu (tahmin gercegin altinda).

VIT_BASE = ModelShape(param_count=86_600_000, hidden_size=768, num_layers=12, context_length=197)
CONVNEXT_TINY = ModelShape(param_count=28_600_000, hidden_size=768, num_layers=12)
WAV2VEC2_BASE = ModelShape(param_count=95_000_000, hidden_size=768, num_layers=12)
BERT_BASE = ModelShape(param_count=110_000_000, hidden_size=768, num_layers=12)
WHISPER_SMALL = ModelShape(
    param_count=244_000_000, hidden_size=768, num_layers=12, vocab_size=51_865
)
# DeBERTa'nin ayrik dikkati SDPA'siz (eager): kafa x seq^2 matrisleri tutulur.
DEBERTA_BASE = ModelShape(
    param_count=184_000_000,
    hidden_size=768,
    num_layers=12,
    num_attention_heads=12,
    eager_attention=True,
)
E5_SMALL = ModelShape(param_count=118_000_000, hidden_size=384, num_layers=12)

# (ad, gorev, yapilandirma, sekil, batch, checkpointing, olculen tepe MB)
ENCODER_MEASURED = [
    ("vit-b16", "image-classification", {"image_size": 224}, VIT_BASE, 16, False, 2364),
    ("vit-b32", "image-classification", {"image_size": 224}, VIT_BASE, 32, False, 3520),
    ("convnext-b16", "image-classification", {"image_size": 224}, CONVNEXT_TINY, 16, False, 1360),
    ("convnext-b32", "image-classification", {"image_size": 224}, CONVNEXT_TINY, 32, False, 2315),
    (
        "wav2vec2-5s-b2",
        "audio-classification",
        {"max_duration_seconds": 5},
        WAV2VEC2_BASE,
        2,
        True,
        1837,
    ),
    (
        "wav2vec2-10s-b4",
        "audio-classification",
        {"max_duration_seconds": 10},
        WAV2VEC2_BASE,
        4,
        True,
        2488,
    ),
    (
        "wav2vec2-10s-b8",
        "audio-classification",
        {"max_duration_seconds": 10},
        WAV2VEC2_BASE,
        8,
        True,
        3478,
    ),
    (
        "wav2vec2-20s-b8",
        "audio-classification",
        {"max_duration_seconds": 20},
        WAV2VEC2_BASE,
        8,
        True,
        5489,
    ),
    ("bert-256-b16", "text-classification", {"max_seq_length": 256}, BERT_BASE, 16, False, 3081),
    ("bert-256-b32", "text-classification", {"max_seq_length": 256}, BERT_BASE, 32, False, 4655),
    ("bert-512-b16", "text-classification", {"max_seq_length": 512}, BERT_BASE, 16, False, 4669),
    (
        "deberta-256-b4",
        "text-classification",
        {"max_seq_length": 256},
        DEBERTA_BASE,
        4,
        False,
        3602,
    ),
    (
        "deberta-256-b8",
        "text-classification",
        {"max_seq_length": 256},
        DEBERTA_BASE,
        8,
        False,
        4514,
    ),
    (
        "deberta-256-b16",
        "text-classification",
        {"max_seq_length": 256},
        DEBERTA_BASE,
        16,
        False,
        6618,
    ),
    # Gomme: MNRL, ornek basina uc metin (anchor, positive, negative).
    ("e5-mnrl-b8", "embedding", {"max_seq_length": 256}, E5_SMALL, 8, False, 2637),
    ("e5-mnrl-b16", "embedding", {"max_seq_length": 256}, E5_SMALL, 16, False, 3811),
    ("e5-mnrl-b32", "embedding", {"max_seq_length": 256}, E5_SMALL, 32, False, 6129),
    # Cosine kaybi: ornek bir cift (iki metin).
    (
        "e5-cosine-b16",
        "embedding",
        {"max_seq_length": 256, "loss": "cosine"},
        E5_SMALL,
        16,
        False,
        3023,
    ),
    (
        "e5-cosine-b32",
        "embedding",
        {"max_seq_length": 256, "loss": "cosine"},
        E5_SMALL,
        32,
        False,
        4575,
    ),
]

# (etiket uzunlugu, batch, olculen tepe MB) - whisper-small, 4-bit LoRA.
WHISPER_MEASURED = [(448, 1, 681), (448, 4, 1589), (64, 1, 474), (64, 4, 862)]


def _encoder_estimate(task: str, config: dict, shape: ModelShape, batch: int, gc: bool) -> float:
    seq = int(config.get("max_seq_length", 512))
    return estimate_vram(
        shape=shape,
        quantization="none",
        lora_r=16,
        target_modules=[],
        batch_size=batch,
        seq_len=seq,
        gradient_checkpointing=gc,
        optim="adamw_torch",
        capacity_mb=7_696,
        full_finetune=True,
        vocab_logits=False,
        activation=activation_shape(task, config, seq_len=seq, causal_lm=False),
    ).total_mb


@pytest.mark.parametrize(
    ("task", "config", "shape", "batch", "checkpointing", "measured_mb"),
    [case[1:] for case in ENCODER_MEASURED],
    ids=[case[0] for case in ENCODER_MEASURED],
)
def test_the_encoder_estimate_covers_the_measured_peak(
    task: str, config: dict, shape: ModelShape, batch: int, checkpointing: bool, measured_mb: int
) -> None:
    estimate = _encoder_estimate(task, config, shape, batch, checkpointing)
    assert estimate >= measured_mb, (estimate, measured_mb)
    assert estimate <= measured_mb * 1.6 + BASE_OVERHEAD_MB, (estimate, measured_mb)


@pytest.mark.parametrize(("labels", "batch", "measured_mb"), WHISPER_MEASURED)
def test_the_asr_estimate_covers_the_measured_peak(
    labels: int, batch: int, measured_mb: int
) -> None:
    estimate = estimate_vram(
        shape=WHISPER_SMALL,
        quantization="4bit-nf4",
        lora_r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        batch_size=batch,
        seq_len=512,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        capacity_mb=7_696,
        vocab_logits=True,
        activation=activation_shape(
            "asr", {"max_label_length": labels}, seq_len=512, causal_lm=False
        ),
    ).total_mb
    assert estimate >= measured_mb, (estimate, measured_mb)
    assert estimate <= measured_mb * 1.6 + BASE_OVERHEAD_MB, (estimate, measured_mb)


def test_the_default_vision_config_fits_an_eight_gigabyte_card() -> None:
    """ViT-base, batch 16, 224 piksel: olculen 2,4 GB; eskiden reddediliyordu."""
    assert (
        _encoder_estimate("image-classification", {"image_size": 224}, VIT_BASE, 16, False) < 7_696
    )


def test_activation_positions_follow_the_template_input() -> None:
    vision = activation_shape(
        "image-classification", {"image_size": 224}, seq_len=512, causal_lm=False
    )
    assert (vision.positions, vision.logit_positions) == (197, 0)
    larger = activation_shape(
        "image-classification", {"image_size": 384}, seq_len=512, causal_lm=False
    )
    assert larger.positions == 24 * 24 + 1
    audio = activation_shape(
        "audio-classification", {"max_duration_seconds": 10}, seq_len=512, causal_lm=False
    )
    assert audio.positions == 500 and audio.extra_mb > 0
    asr = activation_shape("asr", {"max_label_length": 448}, seq_len=512, causal_lm=False)
    # Kodlayici her ornegi 30 sn'ye doldurur; logit yalnizca etiketlerde.
    assert (asr.positions, asr.logit_positions) == (1500 + 448, 448)
    text = activation_shape("text-classification", {}, seq_len=256, causal_lm=False)
    assert (text.positions, text.logit_positions) == (256, 0)
    llm = activation_shape("llm-sft", {}, seq_len=1024, causal_lm=True)
    assert (llm.positions, llm.logit_positions) == (1024, 1024)
    assert llm.hidden_per_layer > text.hidden_per_layer


def test_an_embedding_example_is_several_encoded_texts() -> None:
    triplet = activation_shape("embedding", {}, seq_len=256, causal_lm=False)
    pairs = activation_shape("embedding", {"loss": "cosine"}, seq_len=256, causal_lm=False)
    assert (triplet.positions, triplet.sequences) == (256, 3)
    assert pairs.sequences == 2


# --- Hugging Face 4-bit QLoRA yolu --------------------------------------------
#
# Olcum: egitim imajinda betikle ayni kurulum (4-bit NF4, cift nicemleme,
# `prepare_model_for_kbit_training`, LoRA r16 attention+mlp, checkpointing,
# paged AdamW 8-bit), tam uzunlukta girdi. Gomme matrisi fp32'ye cevrildigi
# icin eski tahmin Qwen2.5 1.5B'de gercegin altindaydi (4.204 MB toplam,
# 4.049 MB yalnizca tahsis).
QWEN_15B = ModelShape(
    param_count=1_540_000_000,
    hidden_size=1536,
    num_layers=28,
    vocab_size=151_936,
    num_attention_heads=12,
    num_key_value_heads=2,
)
ATTENTION_MLP = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# (ad, sekil, seq, batch, olculen tepe MB)
QLORA_MEASURED = [
    ("qwen05-1024-b1", QWEN_05B, 1024, 1, 2895),
    ("qwen05-1024-b2", QWEN_05B, 1024, 2, 4766),
    ("qwen05-2048-b1", QWEN_05B, 2048, 1, 4769),
    ("qwen15-1024-b1", QWEN_15B, 1024, 1, 4049),
    ("qwen15-1024-b2", QWEN_15B, 1024, 2, 6007),
]


@pytest.mark.parametrize(
    ("shape", "seq", "batch", "measured_mb"),
    [case[1:] for case in QLORA_MEASURED],
    ids=[case[0] for case in QLORA_MEASURED],
)
def test_the_hf_qlora_estimate_covers_the_measured_peak(
    shape: ModelShape, seq: int, batch: int, measured_mb: int
) -> None:
    estimate = estimate_vram(
        shape=shape,
        quantization="4bit-nf4",
        lora_r=16,
        target_modules=ATTENTION_MLP,
        batch_size=batch,
        seq_len=seq,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        capacity_mb=7_696,
    ).total_mb
    assert estimate >= measured_mb, (estimate, measured_mb)
    assert estimate <= measured_mb * 1.6 + BASE_OVERHEAD_MB, (estimate, measured_mb)


MISTRAL_7B = ModelShape(
    param_count=7_250_000_000,
    hidden_size=4096,
    num_layers=32,
    vocab_size=32_768,
    num_attention_heads=32,
    num_key_value_heads=8,
)

# Platform uzerinden gercek egitim (HF arka ucu, 10 adim, ornekler tam
# uzunlukta): kosunun kartta tuttugu tepe (NVML), masaustu payi dusulmus.
# CUDA baglamini ve ayiricinin payini da icerir; tahmin bunun altinda
# kalmamali. (ad, sekil, seq, olculen MB) - batch 1.
JOB_MEASURED_HF = [
    ("qwen05-1024", QWEN_05B, 1024, 3910),
    ("qwen05-2048", QWEN_05B, 2048, 6068),
    ("qwen15-1024", QWEN_15B, 1024, 5248),
    ("mistral7b-512", MISTRAL_7B, 512, 6414),
]


@pytest.mark.parametrize(
    ("shape", "seq", "job_mb"),
    [case[1:] for case in JOB_MEASURED_HF],
    ids=[case[0] for case in JOB_MEASURED_HF],
)
def test_the_hf_qlora_estimate_covers_what_the_job_held_on_the_card(
    shape: ModelShape, seq: int, job_mb: int
) -> None:
    estimate = estimate_vram(
        shape=shape,
        quantization="4bit-nf4",
        lora_r=16,
        target_modules=ATTENTION_MLP,
        batch_size=1,
        seq_len=seq,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        capacity_mb=7_696,
    ).total_mb
    assert estimate >= job_mb, (estimate, job_mb)
