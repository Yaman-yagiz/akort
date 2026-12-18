"""VRAM preflight check (Section 8).

A rough analytic estimate; it is not expected to be perfect. `BaseModel.vram_profile_json`
holds real values measured for that model, and when a run completes the measured peak
VRAM is written back there so the estimate calibrates over time.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from app.services.hardware import fallback_profile

Zone = Literal["green", "yellow", "red"]

# Bytes per parameter per quantization (weights).
BYTES_PER_PARAM = {"4bit-nf4": 0.55, "8bit": 1.05, "none": 2.0}
# Devices that compute in bf16; on others training is fp32.
CUDA_DEVICES = frozenset({"cuda", "rocm"})


def _device_class(device: str) -> str:
    return "cuda" if device in CUDA_DEVICES else device


# Optimizer state: bytes per LoRA parameter.
BYTES_PER_OPTIMIZER_STATE = {
    "paged_adamw_8bit": 2.0,  # 2 moments x 1 byte
    "adamw_8bit": 2.0,
    "adamw_torch": 8.0,  # 2 moments x fp32
    "adafactor": 4.0,
}

# CUDA context, cuBLAS workspace, fragmentation.
BASE_OVERHEAD_MB = 800
# Activation kept per layer, as a multiple of the hidden size (measured, see
# _activation_mb). Decoder language model (SwiGLU MLP, bf16 weights).
ACTIVATION_HIDDEN_PER_LAYER = 36.0
# Encoder (BERT, ViT, wav2vec2, Whisper): MLP hidden is 4x (GELU), fp32 weights
# + bf16 autocast. Measured (Arch, 8 GB NVIDIA, 2026-10-07, full fine-tuning,
# SDPA): BERT-base 21.8 x hidden, ViT-base 20.8 x hidden. The decoder
# coefficient (36) inflated the estimate 1.7x for these templates and rejected
# ViT-base's default setting (really 2.4 GB) on an 8 GB card.
ENCODER_ACTIVATION_HIDDEN_PER_LAYER = 22.0
# Image: patch edge (pixels). ViT-B/16 at 224 pixels has 14 x 14 patches + [CLS].
# For convolutional models like ConvNeXt the same number also matches the
# measurement (equivalent to 17 x hidden on the same input).
IMAGE_PATCH_PIXELS = 16
# Audio: the wav2vec2/HuBERT feature encoder produces one frame per 320 samples
# at 16 kHz (50 frames per second).
AUDIO_FRAMES_PER_SECOND = 50
# Activation of the convolution layers over the raw waveform (MB / audio second).
# Measured: wav2vec2-base, checkpointing on, 25 MB per second in total; the
# transformer layers' share (~2.5 MB) was subtracted. Peak memory depends only
# on the total audio duration in the batch and is linear (10-160 s).
AUDIO_FEATURE_ENCODER_MB_PER_SECOND = 23.0
# The Whisper encoder pads every sample to 30 seconds: 3000 mel frames,
# convolution stride 2 -> 1500 positions. The decoder is as long as the labels.
WHISPER_ENCODER_POSITIONS = 1500
# In embedding training one sample is several texts and each is encoded
# separately: anchor + positive + (if any) negative. Whether the data has a
# negative is not known at preflight; the worst case is three. Measured
# (multilingual-e5-small, 256 tokens): 145 MB per sample with three texts, 97 MB
# with two; the old estimate counting a single sequence said 4.8 GB at batch 32,
# the run used 7.5 GB.
EMBEDDING_TEXTS_PER_EXAMPLE = 3
EMBEDDING_TEXTS_BY_LOSS = {"cosine": 2}
# Families that hold the attention matrix explicitly (no SDPA). DeBERTa's
# disentangled attention does not support SDPA: the score, softmax, dropout and
# relative position (c2p, p2c) matrices hold heads x seq^2 x ~18 bytes per
# layer. Measured (DeBERTa-v3-base, 256 tokens): 263 MB per sample, 98 MB for
# BERT-base of the same size. Without this term the estimate was 6.0 GB, the run 7.3 GB.
EAGER_ATTENTION_FAMILIES = frozenset({"deberta", "deberta-v2"})
EAGER_ATTENTION_BYTES = 18.0
# At 4/8-bit the embedding matrix is not quantized. On the Hugging Face path
# `prepare_model_for_kbit_training` converts it (together with the norm layers)
# to fp32 (4 bytes) and autocast keeps a bf16 copy for the matmul (2 bytes). In
# a large-vocabulary model this is a significant part of the weights. Measured
# (Arch, RTX 4060, HF 4-bit, full length): the slope over batch matches the
# formula, the fixed part was ~300 MB short for Qwen2.5 0.5B and ~400 MB for
# 1.5B (bf16 copy 272 and 467 MB); for 1.5B the estimate was 5,087 MB, the run
# used 5,248 MB on the card. A single matrix is counted (embedding and output
# layer are shared); in a large-vocabulary model that does not share them the
# output layer is missing, and the first run's measurement raises the estimate.
# Unsloth keeps the embedding in bf16.
EMBEDDING_KBIT_BYTES = 6.0
# On the 4/8-bit Hugging Face path the residual stream (layer boundaries) is fp32:
# `prepare_model_for_kbit_training` converts norm layers to fp32; because Qwen's
# RMSNorm multiplies the result by an fp32 weight, the layer output is upcast to fp32.
# The boundaries kept by gradient checkpointing are 4 bytes, not 2. Measured (Spark,
# 2026-10-14, LoRA, packed full length): on the same sequence 4-bit activation is
# ~1.4x that of bf16 (7B 16k 18.2 vs 13.1 GB; 7B 32k 33.6 vs 25.2; 14B 32k 58.7 vs
# 39.3) and the difference is linear in sequence length. Without this term the
# estimate stayed 1.26-1.52x below the peak (32B 4-bit 32k: 66.1 vs 97.5 GB); the
# memory ledger relies on it when several jobs run side by side.
KBIT_RESIDUAL_BYTES = 4.0
# At 8-bit (LLM.int8), bf16 shards come to the GPU while weights load and are
# quantized; the freed blocks stay in the torch allocator and the peak equals the
# bf16 weights. Measured (Spark, Qwen2.5-7B LoRA, 4,096 tokens): torch allocator
# peak 23.8 GB at 8-bit, 17.8 GB at bf16; the estimate counting 1.05 bytes said
# 18.2 GB, the peak was 27.0 GB. The estimate counts the weights as bf16.
KBIT8_LOAD_BYTES_PER_PARAM = 2.0

# --- Unsloth (4-bit QLoRA, `use_gradient_checkpointing="unsloth"`) ---------
# Measured (Arch, RTX 4060, 2026-10-08, batch 1, full-length sequence, each
# context length in a separate process): Unsloth offloads layer boundaries to
# host RAM; only the intermediate tensors of the layer recomputed in backprop
# stay on the GPU. GPU cost per token is proportional to the layer width (layer
# parameters / hidden ~ attention + MLP intermediate sizes). The Hugging Face
# path formula (36 x hidden x layers + full logits) came out 4-16x too high for
# Unsloth: while an 8 GB card trained 1.7B at 16K tokens, preflight rejected 3K.
#
# With `lora_dropout` 0, Unsloth uses fused LoRA kernels: per token
# Qwen2.5-3B 132 kB (formula 135), Qwen3-4B 137 kB (142), Phi-3.5-mini
# 117 kB (133), Qwen3-1.7B 65-88 kB (108), Qwen2.5-0.5B 26 kB (60).
UNSLOTH_TOKEN_BYTES_PER_LAYER_WIDTH = 3.6
# Dropout > 0 (platform default 0.05) turns the kernels off and the per-token
# cost grows 2.5-3.6x: Qwen2.5-0.5B 128 kB (7.7x the width), Qwen3-1.7B
# 234 kB (7.8), Qwen3-4B 350 kB (8.9). If dropout is unknown, this
# coefficient is used.
UNSLOTH_DROPOUT_TOKEN_BYTES_PER_LAYER_WIDTH = 9.0
# The fused loss (fused CE) produces logits chunk by chunk; the chunk size is
# chosen by free memory. Upper bound: a 1,024-token chunk, fp32.
UNSLOTH_LOGIT_CHUNK_TOKENS = 1024
UNSLOTH_LOGIT_BYTES = 4.0
# Unsloth keeps the embedding and output layer in bf16 (does not quantize them).
UNSLOTH_EMBEDDING_BYTES = 2.0
# Host RAM: the process itself and the copy of the layer boundaries. Measured
# (cgroup anonymous + pinned memory, Qwen2.5-0.5B, Qwen3-1.7B, Qwen3-4B; with the
# job container's `MALLOC_MMAP_THRESHOLD_`): process 1.7 GB (model independent;
# torch, Unsloth, compiled kernels) + 62 MB pinned + layer boundaries. The
# boundaries sit in one pinned buffer per layer (batch x seq x hidden, bf16) and
# the PyTorch pinned allocator rounds each buffer up to the next power of 2:
# for Qwen3-4B at 4,096 tokens a 20 MB buffer takes 32 MB (1,152 MB over 36
# layers). In a platform job (data, monitoring, evaluation) the process is ~160
# MB larger: Qwen3-1.7B measured 2,266 MB at 1,024 tokens, 3,063 MB at 8,192.
# Base 2.3 GB.
UNSLOTH_HOST_BASE_MB = 2300.0
# Host RAM of language model LoRA on the Hugging Face path: the process (torch,
# CUDA context, tokenizer, data in memory) and evaluation/sampling. Weights are
# loaded directly to the GPU; the peak does not change noticeably with model
# size. Measured (2026-10-13, RTX 4060, Qwen2.5-1.5B bf16 LoRA, cgroup anon +
# shmem): 40 steps 1,914 MB, full run (evaluation + sampling) 2,344 MB. When the
# automatic job limit (free memory - 1.5 GB) dropped below this on a desktop,
# the job was OOMKilled after 4.5 minutes; preflight did not say so.
HF_LLM_HOST_BASE_MB = 2400.0
UNSLOTH_HOST_OFFLOAD_BYTES = 2.0


# On the Hugging Face path SFT and continued pretraining use a chunked loss
# (training/common/chunked_loss.py): lm_head is computed only on labeled tokens,
# in chunks of 256 with gradient checkpointing per chunk. The peak logit memory
# is one chunk's fp32 logits, its log-softmax and its gradient.
# Measured (2026-10-13, RTX 4060, Qwen2.5-1.5B bf16 LoRA, Turkish Dolly): the
# job's share dropped from 5,452 MB to 4,340 MB.
CHUNKED_LOSS_TEMPLATES = frozenset({"llm-sft-lora", "llm-continued-pretrain"})
CHUNKED_LOGIT_TOKENS = 256
CHUNKED_LOGIT_BYTES = 12.0


def logit_bytes(dtype_bytes: float) -> float:
    """Training cost per element of the logit tensor (bytes).

    Logits and their gradient are in the model dtype (2 x dtype); the loss is
    computed in fp32: for a half-precision model an fp32 copy (4) and
    log-softmax (4), for an fp32 model only log-softmax (4).
    """
    return 2 * dtype_bytes + (8.0 if dtype_bytes < 4 else 4.0)


SAFETY_FACTOR = 1.15
YELLOW_THRESHOLD = 0.85


@dataclass(slots=True)
class VramBreakdown:
    model_weights_mb: float = 0.0
    lora_params_mb: float = 0.0
    gradients_mb: float = 0.0
    optimizer_state_mb: float = 0.0
    activations_mb: float = 0.0
    overhead_mb: float = float(BASE_OVERHEAD_MB)

    def subtotal(self) -> float:
        return (
            self.model_weights_mb
            + self.lora_params_mb
            + self.gradients_mb
            + self.optimizer_state_mb
            + self.activations_mb
            + self.overhead_mb
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "model_weights_mb": round(self.model_weights_mb, 1),
            "lora_params_mb": round(self.lora_params_mb, 1),
            "gradients_mb": round(self.gradients_mb, 1),
            "optimizer_state_mb": round(self.optimizer_state_mb, 1),
            "activations_mb": round(self.activations_mb, 1),
            "overhead_mb": round(self.overhead_mb, 1),
        }


@dataclass(slots=True)
class VramEstimate:
    total_mb: float
    capacity_mb: int
    zone: Zone
    breakdown: VramBreakdown
    utilization: float
    suggestions: list[dict[str, Any]] = field(default_factory=list)
    calibrated_from: dict[str, Any] | None = None
    method: str = "analytic"
    # Training backend the estimate belongs to (hf | unsloth).
    backend: str = "hf"
    # Host RAM need of the job (MB); computed only for Unsloth (layer
    # boundaries are offloaded to the host). None = no estimate.
    host_ram_mb: float | None = None
    # Measurement that raised the host RAM estimate (the run's cgroup peak) and its ratio.
    host_ram_calibrated_from: dict[str, Any] | None = None

    @property
    def fits(self) -> bool:
        return self.zone != "red"

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_mb": round(self.total_mb),
            "capacity_mb": self.capacity_mb,
            "zone": self.zone,
            "utilization": round(self.utilization, 4),
            "fits": self.fits,
            "breakdown": self.breakdown.to_dict(),
            "suggestions": self.suggestions,
            "calibrated_from": self.calibrated_from,
            "method": self.method,
            "backend": self.backend,
            "host_ram_mb": None if self.host_ram_mb is None else round(self.host_ram_mb),
            "host_ram_calibrated_from": self.host_ram_calibrated_from,
        }

    @property
    def host_ram_ratio(self) -> float:
        """Measured ratio applied to the host RAM formula (1 without calibration)."""
        return float((self.host_ram_calibrated_from or {}).get("ratio") or 1.0)


@dataclass(frozen=True, slots=True)
class ActivationShape:
    """Dimensions that determine one sample's activation (by the template's input).

    For a language model all three equal the sequence length. For images the
    position count is the patches, for audio the audio frames, for Whisper the
    encoder's fixed 1500 positions plus the labels; logits exist only on the
    decoder's labels.
    """

    positions: int
    """Number of positions passing through the layers (tokens, patches, audio frames)."""
    logit_positions: int
    """Number of positions producing vocabulary-sized logits (0 = none)."""
    hidden_per_layer: float = ACTIVATION_HIDDEN_PER_LAYER
    extra_mb: float = 0.0
    """Activation outside the layers (audio convolution encoder), MB."""
    sequences: int = 1
    """Sequences encoded separately per sample (embeddings: anchor, positive, negative)."""


def activation_shape(
    task_type: str,
    config: Mapping[str, Any],
    *,
    seq_len: int,
    causal_lm: bool,
) -> ActivationShape:
    """Per-sample activation dimensions from the template's input.

    `max_seq_length` used to be used for every template; image and audio
    templates have no such field and it fell back to 512 (ViT-224: 197
    patches). The worst case is assumed: every sample has the maximum duration
    and label length (the collator pads the batch to the longest sample).
    """
    if causal_lm:
        return ActivationShape(positions=seq_len, logit_positions=seq_len)
    encoder = ENCODER_ACTIVATION_HIDDEN_PER_LAYER
    if task_type == "image-classification":
        side = max(1, int(config.get("image_size") or 224) // IMAGE_PATCH_PIXELS)
        return ActivationShape(
            positions=side * side + 1, logit_positions=0, hidden_per_layer=encoder
        )
    if task_type == "audio-classification":
        seconds = float(config.get("max_duration_seconds") or 10.0)
        return ActivationShape(
            positions=math.ceil(seconds * AUDIO_FRAMES_PER_SECOND),
            logit_positions=0,
            hidden_per_layer=encoder,
            extra_mb=seconds * AUDIO_FEATURE_ENCODER_MB_PER_SECOND,
        )
    if task_type == "asr":
        labels = int(config.get("max_label_length") or 448)
        return ActivationShape(
            positions=WHISPER_ENCODER_POSITIONS + labels,
            logit_positions=labels,
            hidden_per_layer=encoder,
        )
    if task_type == "embedding":
        texts = EMBEDDING_TEXTS_BY_LOSS.get(
            str(config.get("loss") or ""), EMBEDDING_TEXTS_PER_EXAMPLE
        )
        return ActivationShape(
            positions=seq_len, logit_positions=0, hidden_per_layer=encoder, sequences=texts
        )
    # Text encoders: classification, entity recognition, embedding, reranking.
    return ActivationShape(positions=seq_len, logit_positions=0, hidden_per_layer=encoder)


@dataclass(slots=True)
class ModelShape:
    param_count: int
    hidden_size: int
    num_layers: int
    vocab_size: int = 32000
    num_attention_heads: int = 32
    num_key_value_heads: int | None = None
    """Number of KV heads in grouped-query attention. None means MHA is assumed.

    Critical for the KV cache size: in models using GQA the cache is smaller
    in proportion to the head count (e.g. Llama 3 8B: 32 heads, 8 KV heads).
    """

    context_length: int = 0
    """Largest context the model supports; 0 means unknown."""

    eager_attention: bool = False
    """The attention matrix is held explicitly (no SDPA, `EAGER_ATTENTION_FAMILIES`)."""

    tied_embeddings: bool | None = None
    """Whether the embedding and output layer share one matrix. None: unknown, counted apart."""

    def embedding_params(self) -> int:
        """Parameter count of embedding + output layer (a single matrix if shared)."""
        matrices = 1 if self.tied_embeddings else 2
        return min(self.param_count, self.vocab_size * self.hidden_size * matrices)


def _lora_parameter_count(shape: ModelShape, lora_r: int, target_modules: list[str]) -> int:
    """LoRA parameter count ~ 2 * r * (d_in + d_out) * layers * module count.

    Simplification: in attention projections d_in = d_out = hidden_size; in MLP
    projections the intermediate size is ~ 2.7 * hidden (typical for the SwiGLU
    family).
    """

    hidden = shape.hidden_size
    intermediate = int(hidden * 2.7)
    per_layer = 0
    attention_like = {"q_proj", "k_proj", "v_proj", "o_proj", "query", "key", "value", "dense"}
    mlp_like = {"gate_proj", "up_proj", "down_proj", "fc1", "fc2"}

    modules = target_modules or ["q_proj", "v_proj"]
    if modules == ["all-linear"]:
        modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    for module in modules:
        if module in attention_like:
            per_layer += lora_r * (hidden + hidden)
        elif module in mlp_like:
            per_layer += lora_r * (hidden + intermediate)
        else:
            per_layer += lora_r * (hidden + hidden)
    return per_layer * shape.num_layers


def _activation_mb(
    shape: ModelShape,
    *,
    batch_size: int,
    seq_len: int,
    gradient_checkpointing: bool,
    dtype_bytes: float = 2.0,
    vocab_logits: bool = True,
    activation: ActivationShape | None = None,
    chunked_logits: bool = False,
    residual_bytes: float | None = None,
) -> float:
    """Activation memory estimate.

    `chunked_logits`: the loss is chunked (`CHUNKED_LOSS_TEMPLATES`); the logit
    tensor is one chunk instead of the whole sequence.

    `residual_bytes`: if the element size of the layer boundaries (residual
    stream) is larger than the model dtype (fp32 on the 4/8-bit HF path,
    `KBIT_RESIDUAL_BYTES`), the difference is added.

    The coefficients were MEASURED (Arch, 8 GB NVIDIA, 2026-10-07; Qwen2.5-0.5B
    bf16 LoRA r4, 512 tokens, torch.cuda.max_memory_allocated). The old
    coefficients (10 x hidden per layer, dtype x 1.5 per logit) were ~1/4 of
    reality; preflight queued a job it estimated at 6.1 GB, and the job asked
    for ~14 GB and died with OOM.

    - Checkpointing OFF: every layer keeps its intermediate tensors, ~36 x
      hidden per layer (Qwen's MLP is 5.4x hidden; SwiGLU gate, up and down
      projections, fp32 norm copies). Measured 3.18 MB/token.
    - Checkpointing ON: layer boundaries (L x hidden) + the SINGLE layer
      recomputed in backprop (36 x hidden). Measured 1.80 MB/token.
    - Logits: logits + their gradient in the model dtype (2 x dtype), a copy
      cast to fp32 for the loss, and log-softmax (no cast copy for an fp32
      model). 12 bytes/element in bf16; measured 11.6.

    `vocab_logits`: whether the model produces logits of vocabulary size
    (language model / speech recognition). On an encoder with a classification
    head the logit tensor is as large as the class count; adding a vocab x
    token term inflates the estimate.

    `activation`: position counts and coefficient by the template's input
    (`activation_shape`). If not given, a language model is assumed:
    positions = logit positions = `seq_len`.
    """
    if activation is None:
        activation = ActivationShape(
            positions=seq_len, logit_positions=seq_len if vocab_logits else 0
        )
    per_layer = activation.hidden_per_layer
    if gradient_checkpointing:
        hidden_units = shape.num_layers + per_layer
    else:
        hidden_units = shape.num_layers * per_layer
    sequences = batch_size * activation.sequences
    positions = sequences * activation.positions
    activation_bytes = positions * shape.hidden_size * dtype_bytes * hidden_units
    if residual_bytes is not None and residual_bytes > dtype_bytes:
        activation_bytes += (
            positions * shape.hidden_size * shape.num_layers * (residual_bytes - dtype_bytes)
        )
    if shape.eager_attention:
        # With checkpointing on, only the recomputed layer's tensors are kept.
        attention_layers = 1 if gradient_checkpointing else shape.num_layers
        activation_bytes += (
            sequences
            * shape.num_attention_heads
            * activation.positions**2
            * EAGER_ATTENTION_BYTES
            * attention_layers
        )
    # Logit tensor: can dominate if the vocab is large (Qwen: 152k).
    logit_positions = batch_size * activation.logit_positions
    if chunked_logits and logit_positions:
        logits_bytes = (
            min(logit_positions, CHUNKED_LOGIT_TOKENS) * shape.vocab_size * CHUNKED_LOGIT_BYTES
        )
    else:
        logits_bytes = logit_positions * shape.vocab_size * logit_bytes(dtype_bytes)
    return (activation_bytes + logits_bytes) / (1024 * 1024) + batch_size * activation.extra_mb


def _unsloth_layer_width(shape: ModelShape) -> float:
    """Layer parameters / hidden: total width of a layer's intermediate tensors."""
    body = max(0, shape.param_count - shape.embedding_params())
    return body / max(1, shape.num_layers) / max(1, shape.hidden_size)


def _unsloth_activation_mb(
    shape: ModelShape,
    *,
    batch_size: int,
    seq_len: int,
    gradient_checkpointing: bool,
    activation: ActivationShape | None,
    lora_dropout: float | None,
) -> float:
    """Activation on the GPU with Unsloth (MB); see `UNSLOTH_TOKEN_BYTES_PER_LAYER_WIDTH`.

    With checkpointing off the layers stay on the GPU: the Hugging Face formula,
    without logits. In both cases the logits are one chunk of the fused loss.
    """
    positions = activation.positions if activation is not None else seq_len
    tokens = batch_size * positions
    if gradient_checkpointing:
        fused = lora_dropout is not None and lora_dropout == 0
        per_width = (
            UNSLOTH_TOKEN_BYTES_PER_LAYER_WIDTH
            if fused
            else UNSLOTH_DROPOUT_TOKEN_BYTES_PER_LAYER_WIDTH
        )
        layers = tokens * per_width * _unsloth_layer_width(shape)
        layers_mb = layers / (1024 * 1024)
    else:
        layers_mb = _activation_mb(
            shape,
            batch_size=batch_size,
            seq_len=seq_len,
            gradient_checkpointing=False,
            vocab_logits=False,
            activation=ActivationShape(positions=positions, logit_positions=0),
        )
    logits = min(tokens, UNSLOTH_LOGIT_CHUNK_TOKENS) * shape.vocab_size * UNSLOTH_LOGIT_BYTES
    return layers_mb + logits / (1024 * 1024)


def unsloth_offload_mb(shape: ModelShape, *, tokens: int) -> float:
    """Layer boundaries Unsloth checkpointing offloads to host RAM (MB).

    One pinned buffer per layer; the allocator rounds the size up to a power of 2.
    """
    buffer = max(1, tokens * shape.hidden_size * int(UNSLOTH_HOST_OFFLOAD_BYTES))
    return shape.num_layers * (1 << (buffer - 1).bit_length()) / (1024 * 1024)


UNSLOTH_HOST_SEQ_STEP = 256
UNSLOTH_HOST_SEQ_MAX = 1 << 17


def unsloth_host_ram_mb(shape: ModelShape, *, tokens: int, gradient_checkpointing: bool) -> float:
    """Host RAM formula for an Unsloth job (MB): fixed share plus offloaded layer boundaries."""
    offload = unsloth_offload_mb(shape, tokens=tokens) if gradient_checkpointing else 0.0
    return UNSLOTH_HOST_BASE_MB + offload


def unsloth_host_seq_limit(shape: ModelShape, *, budget_mb: float, batch_size: int) -> int:
    """Longest sequence that fits the host RAM budget (multiple of 256); 0 = none fits."""
    room = budget_mb - UNSLOTH_HOST_BASE_MB
    best = 0
    seq = UNSLOTH_HOST_SEQ_STEP
    while seq <= UNSLOTH_HOST_SEQ_MAX:
        if unsloth_offload_mb(shape, tokens=seq * max(1, batch_size)) > room:
            break
        best = seq
        seq += UNSLOTH_HOST_SEQ_STEP
    return best


# In full fine-tuning weights and gradients are kept in fp32: the encoder scripts
# load the model in fp32, mixed precision (if any) is only in computation.
FULL_FINETUNE_WEIGHT_BYTES = 4.0
FULL_FINETUNE_GRADIENT_BYTES = 4.0


def _peak_int(value: Any, fallback: int) -> int:
    """Safely reads a number from a measured peak record.

    The configuration of audio, ASR and vision templates HAS NO `max_seq_length`
    FIELD; so the record written to the profile at the end of a run carries
    `"seq": null`. `dict.get(k, default)` does NOT FALL BACK to the default when
    the key EXISTS, it returns `None` - and `int(None)` is a TypeError.

    This made a single audio/vision run permanently break preflight for that
    model with 500. No value is made up: an unmeasured field is filled with the
    caller's request.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return fallback
    return int(value)


# Penalty added to the distance of a measurement record with a missing dimension.
# The missing field is filled with the caller's value; without a penalty the
# distance comes out ZERO and the broken record looks like a "perfect match" and
# beats the valid measurement.
MISSING_DIMENSION_PENALTY = 1_000_000


def _peak_distance(peak: dict[str, Any], seq_len: int, batch_size: int) -> int:
    """Distance between the requested (seq, batch) and a measured record.

    Records with a missing dimension are pushed to the END: a half record is
    not used while a full record exists.
    """
    penalty = sum(
        MISSING_DIMENSION_PENALTY
        for key, fallback in (("seq", seq_len), ("batch", batch_size))
        if _peak_int(peak.get(key), fallback) is not peak.get(key)
    )
    return (
        abs(_peak_int(peak.get("seq"), seq_len) - seq_len)
        + abs(_peak_int(peak.get("batch"), batch_size) - batch_size) * 100
        + penalty
    )


def estimate_vram(
    *,
    shape: ModelShape,
    quantization: str,
    lora_r: int,
    target_modules: list[str],
    batch_size: int,
    seq_len: int,
    gradient_checkpointing: bool,
    optim: str,
    capacity_mb: int | None = None,
    profile: dict[str, Any] | None = None,
    full_finetune: bool = False,
    vocab_logits: bool = True,
    backend: str = "hf",
    device: str = "cuda",
    activation: ActivationShape | None = None,
    unified_memory: bool = False,
    lora_dropout: float | None = None,
    chunked_logits: bool = False,
    hf_host_ram: bool = False,
) -> VramEstimate:
    # The capacity comes from the caller (measured node or active profile, M6).
    # If not given, NOT the setting value but a fallback profile explicitly
    # marked as an "assumption" is used: GPU_VRAM_TOTAL_MB cannot be a second source here.
    capacity = capacity_mb or fallback_profile().usable_memory_mb
    profile = profile or {}
    bytes_per_param = dict(BYTES_PER_PARAM)
    bytes_per_param.update(profile.get("bytes_per_param") or {})
    overhead = float(profile.get("overhead_mb", BASE_OVERHEAD_MB))
    safety = float(profile.get("safety_factor", SAFETY_FACTOR))

    breakdown = VramBreakdown(overhead_mb=overhead)
    # Outside CUDA (Apple Silicon, CPU) training loads the model in fp32
    # (training/common/device.model_dtype): weights, LoRA, gradients and
    # activations are 4 bytes, not 2. The estimate on a Mac used to come out at half.
    compute_bytes = 2.0 if device in CUDA_DEVICES else 4.0
    if full_finetune:
        # No quantization; weights are kept as an fp32 master copy.
        weight_bytes = FULL_FINETUNE_WEIGHT_BYTES
    elif quantization == "none" and device not in CUDA_DEVICES:
        weight_bytes = compute_bytes
    else:
        weight_bytes = bytes_per_param.get(quantization, BYTES_PER_PARAM["none"])
    kbit_hf = (
        quantization in {"4bit-nf4", "8bit"}
        and backend == "hf"
        and not full_finetune
        and device in CUDA_DEVICES
    )
    if kbit_hf and quantization == "8bit":
        weight_bytes = max(weight_bytes, KBIT8_LOAD_BYTES_PER_PARAM)
    # The Unsloth formula applies only to language model LoRA (the only job
    # Unsloth supports).
    unsloth = backend == "unsloth" and vocab_logits and not full_finetune
    breakdown.model_weights_mb = shape.param_count * weight_bytes / (1024 * 1024)
    if unsloth:
        embedding = shape.embedding_params()
        breakdown.model_weights_mb = (
            (shape.param_count - embedding) * weight_bytes
            + embedding * max(weight_bytes, UNSLOTH_EMBEDDING_BYTES)
        ) / (1024 * 1024)
    elif quantization in {"4bit-nf4", "8bit"} and backend == "hf" and not full_finetune:
        embedding = min(shape.param_count, shape.vocab_size * shape.hidden_size)
        breakdown.model_weights_mb += (
            embedding * max(0.0, EMBEDDING_KBIT_BYTES - weight_bytes) / (1024 * 1024)
        )

    if full_finetune:
        trainable = shape.param_count
        breakdown.lora_params_mb = 0.0
        gradient_bytes = FULL_FINETUNE_GRADIENT_BYTES
    else:
        trainable = _lora_parameter_count(shape, lora_r, target_modules)
        breakdown.lora_params_mb = trainable * compute_bytes / (1024 * 1024)
        gradient_bytes = compute_bytes

    breakdown.gradients_mb = trainable * gradient_bytes / (1024 * 1024)
    optimizer_bytes = BYTES_PER_OPTIMIZER_STATE.get(optim, 8.0)
    breakdown.optimizer_state_mb = trainable * optimizer_bytes / (1024 * 1024)
    host_ram_mb: float | None = None
    if unsloth:
        breakdown.activations_mb = _unsloth_activation_mb(
            shape,
            batch_size=batch_size,
            seq_len=seq_len,
            gradient_checkpointing=gradient_checkpointing,
            activation=activation,
            lora_dropout=lora_dropout,
        )
        tokens = batch_size * (activation.positions if activation is not None else seq_len)
        host_ram_mb = unsloth_host_ram_mb(
            shape, tokens=tokens, gradient_checkpointing=gradient_checkpointing
        )
        if unified_memory:
            # On unified memory the layer boundaries offloaded to the host are in the same pool.
            breakdown.activations_mb += host_ram_mb - UNSLOTH_HOST_BASE_MB
    else:
        breakdown.activations_mb = _activation_mb(
            shape,
            batch_size=batch_size,
            seq_len=seq_len,
            gradient_checkpointing=gradient_checkpointing,
            dtype_bytes=compute_bytes,
            vocab_logits=vocab_logits,
            activation=activation,
            chunked_logits=chunked_logits and vocab_logits and not full_finetune,
            residual_bytes=KBIT_RESIDUAL_BYTES if kbit_hf else None,
        )
        if hf_host_ram:
            host_ram_mb = HF_LLM_HOST_BASE_MB
            if unified_memory:
                # On unified memory the training process (CUDA context, Python, data)
                # is in the same pool; the measured peak (increase in device usage)
                # includes it too and calibrates the estimate. Live (2026-10-14, Spark,
                # Qwen2.5-1.5B bf16 LoRA): estimate 5,117 MB, measured peak
                # 7,427 MB, the job's host peak 3,100 MB.
                breakdown.overhead_mb += HF_LLM_HOST_BASE_MB

    total = breakdown.subtotal() * safety
    method = "analytic"
    calibrated_from: dict[str, Any] | None = None

    # Calibration with measured values: scaling by the closest (seq, batch)
    # measurement for the same quantization.
    measured = profile.get("measured_peaks") or []
    # By backend: an Unsloth measurement must not shrink the Hugging Face
    # estimate (the HF run would OOM); old measurements carry no backend and are HF.
    # By device too: an fp32 measurement on a Mac does not calibrate the bf16
    # estimate on CUDA (and vice versa). Old measurements without a device count
    # as CUDA (the catalog measurements were taken on an RTX 4060).
    # By loss method too: an old full-logit measurement (record without the field)
    # does not calibrate the chunked-loss estimate; the logit term differs 5-15x.
    loss = "chunked_nll" if chunked_logits and vocab_logits and not full_finetune else "nll"
    candidates = [
        m
        for m in measured
        if m.get("quantization") == quantization
        and str(m.get("backend") or "hf") == backend
        and _device_class(str(m.get("device") or "cuda")) == _device_class(device)
        and (backend != "hf" or str(m.get("loss") or "nll") == loss)
    ]
    if candidates:
        reference = min(candidates, key=lambda m: _peak_distance(m, seq_len, batch_size))
        reference_estimate = estimate_vram(
            shape=shape,
            quantization=quantization,
            lora_r=lora_r,
            target_modules=target_modules,
            batch_size=_peak_int(reference.get("batch"), batch_size),
            seq_len=_peak_int(reference.get("seq"), seq_len),
            gradient_checkpointing=gradient_checkpointing,
            optim=optim,
            capacity_mb=capacity,
            profile={**profile, "measured_peaks": []},
            # The reference estimate must use the SAME formula; otherwise the ratio is
            # formed between the LoRA formula and a full fine-tuning measurement.
            full_finetune=full_finetune,
            vocab_logits=vocab_logits,
            backend=backend,
            device=device,
            activation=activation,
            unified_memory=unified_memory,
            lora_dropout=lora_dropout,
            chunked_logits=chunked_logits,
            hf_host_ram=hf_host_ram,
        )
        if reference_estimate.total_mb > 0:
            raw_ratio = float(reference["peak_mb"]) / reference_estimate.total_mb
            # The measurement ONLY RAISES the estimate (at most 1.6x). The formula was
            # built by measuring the worst case (every sample at maximum length); the
            # run's peak depends on the data. If a run finished with samples shorter
            # than `max_seq_length`, pulling down the full-length estimate for the same
            # setting sends the next job with long data into OOM (Arch, RTX 4060: a
            # run set to 2048 x 2 finished at 4.7 GB with short data; the same setting
            # at full length does not fit an 8 GB card). The ratio used to be able to
            # drop as low as 0.6.
            ratio = max(1.0, min(1.6, raw_ratio))
            total *= ratio
            method = "calibrated"
            calibrated_from = {
                **reference,
                "ratio": round(ratio, 3),
                "measured_ratio": round(raw_ratio, 3),
            }

    host_calibrated_from: dict[str, Any] | None = None
    host_measured = [m for m in candidates if _peak_int(m.get("host_ram_peak_mb"), 0) > 0]
    if host_ram_mb is not None and host_measured:
        # Same rule: the measurement ONLY RAISES the host RAM estimate (at most
        # 1.6x). Samples are taken 5 s apart; a short spike may not make it into
        # the measurement, but a peak above the estimate is real.
        host_ref = min(host_measured, key=lambda m: _peak_distance(m, seq_len, batch_size))
        ref_tokens = _peak_int(host_ref.get("batch"), batch_size) * _peak_int(
            host_ref.get("seq"), seq_len
        )
        ref_host_mb = (
            unsloth_host_ram_mb(
                shape, tokens=ref_tokens, gradient_checkpointing=gradient_checkpointing
            )
            if unsloth
            else HF_LLM_HOST_BASE_MB
        )
        raw_host_ratio = _peak_int(host_ref.get("host_ram_peak_mb"), 0) / ref_host_mb
        host_ratio = max(1.0, min(1.6, raw_host_ratio))
        host_ram_mb *= host_ratio
        host_calibrated_from = {
            **host_ref,
            "ratio": round(host_ratio, 3),
            "measured_ratio": round(raw_host_ratio, 3),
        }

    utilization = total / capacity if capacity else 1.0
    if utilization > 1.0:
        zone: Zone = "red"
    elif utilization >= YELLOW_THRESHOLD:
        zone = "yellow"
    else:
        zone = "green"

    estimate = VramEstimate(
        total_mb=total,
        capacity_mb=capacity,
        zone=zone,
        breakdown=breakdown,
        utilization=utilization,
        calibrated_from=calibrated_from,
        method=method,
        backend=backend,
        host_ram_mb=host_ram_mb,
        host_ram_calibrated_from=host_calibrated_from,
    )
    estimate.suggestions = build_suggestions(
        estimate,
        quantization=quantization,
        batch_size=batch_size,
        seq_len=seq_len,
        gradient_checkpointing=gradient_checkpointing,
        optim=optim,
        lora_r=lora_r,
        lora_dropout=lora_dropout,
    )
    return estimate


def build_suggestions(
    estimate: VramEstimate,
    *,
    quantization: str,
    batch_size: int,
    seq_len: int,
    gradient_checkpointing: bool,
    optim: str,
    lora_r: int,
    lora_dropout: float | None = None,
) -> list[dict[str, Any]]:
    """Produces CONCRETE suggestions when capacity is exceeded (Section 8.1)."""
    if estimate.zone == "green":
        return []

    suggestions: list[dict[str, Any]] = []
    if estimate.backend == "unsloth" and gradient_checkpointing and lora_dropout != 0:
        # Biggest effect: fused LoRA kernels are enabled, per-token activation
        # drops 2.5-3.6x (see UNSLOTH_DROPOUT_...).
        suggestions.append(
            {
                "code": "unsloth_zero_dropout",
                "message": "Set lora_dropout to 0 (Unsloth's fused LoRA kernels).",
                "field": "lora_dropout",
                "value": 0.0,
            }
        )
    if quantization != "4bit-nf4":
        suggestions.append(
            {
                "code": "use_4bit",
                "message": "Switch to 4-bit NF4 quantization.",
                "field": "quantization",
                "value": "4bit-nf4",
            }
        )
    if not gradient_checkpointing:
        suggestions.append(
            {
                "code": "enable_grad_checkpointing",
                "message": "Turn on gradient_checkpointing.",
                "field": "gradient_checkpointing",
                "value": True,
            }
        )
    if batch_size > 1:
        suggestions.append(
            {
                "code": "reduce_batch",
                "message": (
                    f"Set per_device_batch_size from {batch_size} to 1 and raise "
                    f"gradient_accumulation_steps {batch_size}-fold "
                    "(the effective batch stays the same)."
                ),
                "field": "per_device_batch_size",
                "value": 1,
            }
        )
    if seq_len > 512:
        target = 512 if seq_len > 1024 else max(256, int(seq_len * 0.75))
        suggestions.append(
            {
                "code": "reduce_seq_len",
                "message": f"Lower max_seq_length to {target}.",
                "field": "max_seq_length",
                "value": target,
            }
        )
    if optim not in {"paged_adamw_8bit", "adamw_8bit"}:
        suggestions.append(
            {
                "code": "use_paged_optimizer",
                "message": "Use optim='paged_adamw_8bit'.",
                "field": "optim",
                "value": "paged_adamw_8bit",
            }
        )
    if lora_r > 16:
        suggestions.append(
            {
                "code": "reduce_lora_r",
                "message": f"Set lora_r from {lora_r} to 16.",
                "field": "lora_r",
                "value": 16,
            }
        )
    if not suggestions:
        suggestions.append(
            {
                "code": "smaller_model",
                "message": (
                    "This configuration is too much for this GPU. Choose a smaller base "
                    "model (for example the 1.5B class)."
                ),
                "field": "base_model",
                "value": None,
            }
        )
    return suggestions


def downscale_config(
    config: dict[str, Any], *, during_load: bool = False, kbit_supported: bool = True
) -> tuple[dict[str, Any], str] | None:
    """Automatic downgrade after OOM (Section 8.3).

    1) batch is halved, grad accumulation is doubled (effective batch constant)
    2) if batch is already 1, max_seq_length drops by 25%

    If memory ran out WHILE LOADING the model (`during_load`), batch and
    sequence length do not shrink the load: the only remedy is loading the
    weights in 4-bit. Live (Spark, 2026-10-14, CUDA ceiling 12 GB): 7B bf16
    failed with "Tried to allocate 14.19 GiB", the retry with max_seq_length
    1024 -> 768 failed with the same error. Without quantization, or if
    already quantized, no retry is created.
    """

    updated = dict(config)
    if during_load:
        if not kbit_supported or str(updated.get("quantization") or "none") != "none":
            return None
        if "quantization" not in updated:
            return None
        updated["quantization"] = "4bit-nf4"
        return updated, (
            "quantization none -> 4bit-nf4 (memory ran out while loading the model; batch "
            "size and sequence length do not shrink the load)"
        )
    batch = int(updated.get("per_device_batch_size", 1))
    accumulation = int(updated.get("gradient_accumulation_steps", 1))

    if batch > 1:
        new_batch = max(1, batch // 2)
        new_accumulation = min(64, accumulation * (batch // new_batch))
        updated["per_device_batch_size"] = new_batch
        updated["gradient_accumulation_steps"] = new_accumulation
        note = (
            f"per_device_batch_size {batch} -> {new_batch}, "
            f"gradient_accumulation_steps {accumulation} -> {new_accumulation}"
        )
        return updated, note

    seq_len = int(updated.get("max_seq_length", 0))
    if seq_len >= 256:
        new_seq = max(128, int(seq_len * 0.75) // 8 * 8)
        if new_seq < seq_len:
            updated["max_seq_length"] = new_seq
            return updated, f"max_seq_length {seq_len} -> {new_seq}"
    return None


# --- Preflight calibration -----------------------------------------------

# The relative difference between estimate and measurement beyond which the
# "estimate held" verdict no longer applies. 20% is not arbitrary: below this
# error the suggestion engine (see `build_suggestions`) gives the same suggestion.
CALIBRATION_TOLERANCE = 0.20


def _host_ram_report(estimate: dict[str, Any], peak_mb: int | None) -> dict[str, Any] | None:
    """Host RAM estimate (Unsloth only) vs the job's measured cgroup peak.

    None if both are missing. The deviation is computed only if both numbers exist.
    """
    estimated = estimate.get("host_ram_mb")
    if not isinstance(estimated, int | float):
        estimated = None
    if estimated is None and not peak_mb:
        return None
    block: dict[str, Any] = {
        "estimated_mb": None if estimated is None else round(float(estimated)),
        "measured_peak_mb": peak_mb or None,
        "calibrated_from": estimate.get("host_ram_calibrated_from"),
    }
    if estimated and peak_mb:
        block["error_ratio"] = round((peak_mb - float(estimated)) / float(estimated), 4)
        block["error_mb"] = round(peak_mb - float(estimated))
    return block


def calibration_report(
    *,
    estimate: dict[str, Any] | None,
    peak_vram_mb: int | None,
    config: dict[str, Any] | None,
    capacity_mb: int | None = None,
    peak_host_ram_mb: int | None = None,
) -> dict[str, Any]:
    """Estimated VRAM and the MEASURED peak in the same report.

    The platform produced the estimate before the run (`vram_estimate_json`),
    measured the peak during the run (`peak_vram_mb`) and wrote the
    measurement back to the base model profile to calibrate the next estimate.
    The loop worked but was a CLOSED box: the user could not see anywhere
    whether the estimate held.

    What needs to be visible: if the measurement came in below the estimate, a
    bigger batch can be tried in the next run; if it exceeded the estimate, the
    green zone is misleading and the OOM risk was shown lower than it really is.

    The CONDITIONS the estimate was made for (seq / batch / quantization) are
    in the same report too. Without these three, the deviation of two runs
    cannot be compared - different deviations at different seq lengths are
    normal.
    """
    config = config or {}
    estimate = estimate or {}
    estimated_mb = estimate.get("total_mb")
    conditions = {
        "quantization": config.get("quantization", "none"),
        "optim": config.get("optim"),
        "gradient_checkpointing": config.get("gradient_checkpointing"),
    }
    # An unmeasured dimension is NOT MADE UP; it is left out of the record (same
    # rule as runner._write_back_vram_profile).
    for config_field, key in (
        ("max_seq_length", "seq_len"),
        ("per_device_batch_size", "batch_size"),
    ):
        value = config.get(config_field)
        if isinstance(value, int) and not isinstance(value, bool):
            conditions[key] = value

    report: dict[str, Any] = {
        "estimated_mb": round(float(estimated_mb))
        if isinstance(estimated_mb, int | float)
        else None,
        "measured_peak_mb": peak_vram_mb,
        "capacity_mb": capacity_mb or estimate.get("capacity_mb"),
        "method": estimate.get("method"),
        "calibrated_from": estimate.get("calibrated_from"),
        "predicted_zone": estimate.get("zone"),
        "conditions": conditions,
        "breakdown": estimate.get("breakdown"),
        "host_ram": _host_ram_report(estimate, peak_host_ram_mb),
    }

    if report["estimated_mb"] is None or not peak_vram_mb:
        # If either number is missing the deviation is NOT COMPUTED. Writing zero
        # would mean "the estimate held exactly".
        report["measured"] = False
        report["reason"] = (
            "No estimate; the job may have been created before this field existed."
            if report["estimated_mb"] is None
            else "Peak VRAM could not be measured; this host may not report GPU memory."
        )
        return report

    estimated = float(report["estimated_mb"])
    measured = float(peak_vram_mb)
    error = (measured - estimated) / estimated
    report["measured"] = True
    report["error_ratio"] = round(error, 4)
    report["error_mb"] = round(measured - estimated)
    report["within_tolerance"] = abs(error) <= CALIBRATION_TOLERANCE
    report["direction"] = "under" if error > 0 else ("over" if error < 0 else "exact")

    capacity = report["capacity_mb"]
    if isinstance(capacity, int | float) and capacity:
        report["measured_utilization"] = round(measured / float(capacity), 4)
        report["measured_zone"] = (
            "red"
            if measured > capacity
            else ("yellow" if measured / capacity >= YELLOW_THRESHOLD else "green")
        )
        # A zone shift matters more than the deviation itself: if a configuration
        # shown as green ran in yellow, the assurance given to the user was
        # wrong.
        report["zone_shifted"] = report["measured_zone"] != report.get("predicted_zone")

    if report["within_tolerance"]:
        report["note"] = "The estimate matches the measured peak."
    elif report["direction"] == "under":
        report["note"] = (
            "The estimate was LOWER than measured: the zone shown for this configuration "
            "was more optimistic than reality. Take this deviation into account "
            "before raising the batch under the same conditions."
        )
    else:
        report["note"] = (
            "The estimate was HIGHER than measured: the hardware was shown as fuller "
            "than it was; a larger batch can be tried under the same conditions."
        )
    return report
