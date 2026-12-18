"""Hardware capacity calculator.

Answers "Which model can I train, which one can I run on this hardware?".
It does two separate calculations:

- **Training**: weights + LoRA + gradients + optimizer state + activations.
- **Inference**: weights + KV cache + workspace.

The calculation is roughly analytical and is labelled as such. If MEASURED values
exist in `BaseModel.vram_profile_json`, the estimate is calibrated with them (see `vram.py`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from app.services.hardware import ComputeBackend, HardwareProfile
from app.services.quantization import (
    get_export_quantization,
    get_training_quantization,
)
from app.services.vram import ModelShape, VramEstimate, estimate_vram

Zone = Literal["green", "yellow", "red"]

YELLOW_THRESHOLD = 0.85
INFERENCE_OVERHEAD_MB = 420
"""Runtime + framework overhead (inference)."""


@dataclass(slots=True)
class Blocker:
    code: str
    message: str
    severity: Literal["error", "warning", "info"] = "error"
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "severity": self.severity,
            "detail": self.detail,
        }


@dataclass(slots=True)
class TrainingFeasibility:
    feasible: bool
    zone: Zone
    estimate_mb: float
    usable_memory_mb: int
    utilization: float
    method: str
    breakdown: dict[str, float]
    blockers: list[Blocker] = field(default_factory=list)
    suggestions: list[dict[str, Any]] = field(default_factory=list)
    recommended_config: dict[str, Any] | None = None
    """Automatically found configuration that REALLY fits on this hardware."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "zone": self.zone,
            "estimate_mb": round(self.estimate_mb),
            "usable_memory_mb": self.usable_memory_mb,
            "utilization": round(self.utilization, 4),
            "method": self.method,
            "breakdown": self.breakdown,
            "blockers": [b.to_dict() for b in self.blockers],
            "suggestions": self.suggestions,
            "recommended_config": self.recommended_config,
        }


@dataclass(slots=True)
class InferenceFeasibility:
    feasible: bool
    zone: Zone
    weights_mb: float
    kv_cache_mb: float
    overhead_mb: float
    total_mb: float
    usable_memory_mb: int
    utilization: float
    context_length: int
    max_context_tokens: int
    """Largest context window that can be opened with the remaining memory."""

    estimated_tokens_per_sec: float | None
    blockers: list[Blocker] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "zone": self.zone,
            "weights_mb": round(self.weights_mb),
            "kv_cache_mb": round(self.kv_cache_mb),
            "overhead_mb": round(self.overhead_mb),
            "total_mb": round(self.total_mb),
            "usable_memory_mb": self.usable_memory_mb,
            "utilization": round(self.utilization, 4),
            "context_length": self.context_length,
            "max_context_tokens": self.max_context_tokens,
            "estimated_tokens_per_sec": (
                round(self.estimated_tokens_per_sec, 1) if self.estimated_tokens_per_sec else None
            ),
            "blockers": [b.to_dict() for b in self.blockers],
        }


def _zone(utilization: float) -> Zone:
    if utilization > 1.0:
        return "red"
    if utilization >= YELLOW_THRESHOLD:
        return "yellow"
    return "green"


def check_quantization_support(profile: HardwareProfile, quantization: str) -> list[Blocker]:
    """Does the quantization REALLY work on this hardware?"""
    spec = get_training_quantization(quantization)
    if spec is None:
        return [
            Blocker(
                code="unknown_quantization",
                message=f"Unknown quantization: {quantization}",
                detail={"quantization": quantization},
            )
        ]

    blockers: list[Blocker] = []
    if profile.backend not in spec.backends:
        if spec.family == "bitsandbytes" and profile.backend == ComputeBackend.MPS:
            blockers.append(
                Blocker(
                    code="bitsandbytes_unavailable",
                    message=(
                        "bitsandbytes depends on CUDA; training with 4-bit/8-bit "
                        "quantization is not possible on Apple Silicon. Use LoRA without "
                        "quantization (the model loads in fp32)."
                    ),
                    detail={"quantization": quantization, "backend": str(profile.backend)},
                )
            )
        else:
            blockers.append(
                Blocker(
                    code="quantization_backend_mismatch",
                    message=(f"'{spec.name}' is not supported on the {profile.backend} backend."),
                    detail={
                        "quantization": quantization,
                        "backend": str(profile.backend),
                        "supported_backends": sorted(str(b) for b in spec.backends),
                    },
                )
            )

    if spec.requires_prequantized:
        blockers.append(
            Blocker(
                code="requires_prequantized_base",
                severity="warning",
                message=(
                    f"For '{spec.name}' the base model must ALREADY be in this format; "
                    "it is not quantized during training."
                ),
                detail={"quantization": quantization},
            )
        )
    return blockers


def kv_cache_mb(
    shape: ModelShape,
    *,
    context_tokens: int,
    batch_size: int = 1,
    bytes_per_element: float = 2.0,
) -> float:
    """KV cache size.

    2 (K and V) x layers x kv_head x head_dim x tokens x batch x bytes.
    With grouped-query attention `num_key_value_heads` is used; if this value
    is unknown it is assumed equal to the number of attention heads (MHA).
    """
    head_dim = shape.hidden_size // max(1, shape.num_attention_heads)
    kv_heads = shape.num_key_value_heads or shape.num_attention_heads
    total_bytes = (
        2 * shape.num_layers * kv_heads * head_dim * context_tokens * batch_size * bytes_per_element
    )
    return total_bytes / (1024 * 1024)


def evaluate_training(
    *,
    profile: HardwareProfile,
    shape: ModelShape,
    quantization: str,
    lora_r: int,
    target_modules: list[str],
    batch_size: int,
    seq_len: int,
    gradient_checkpointing: bool,
    optim: str,
    vram_profile: dict[str, Any] | None = None,
    full_finetune: bool = False,
) -> TrainingFeasibility:
    """Does this training configuration work on the given hardware?"""
    blockers = check_quantization_support(profile, quantization)
    capabilities = profile.capabilities

    if not capabilities.paged_optimizers and optim.startswith("paged_"):
        blockers.append(
            Blocker(
                code="paged_optimizer_unavailable",
                message=("Paged optimizers only work on CUDA; use `adamw_torch`."),
            )
        )
    if full_finetune and profile.hardware_class.value == "cpu-only":
        blockers.append(
            Blocker(
                code="cpu_full_finetune",
                severity="warning",
                message="Full fine-tuning on a CPU cannot finish in practice.",
            )
        )

    spec = get_training_quantization(quantization)
    profile_data = dict(vram_profile or {})
    if spec is not None:
        bytes_per_param = dict(profile_data.get("bytes_per_param") or {})
        bytes_per_param.setdefault(quantization, spec.bytes_per_param)
        profile_data["bytes_per_param"] = bytes_per_param

    estimate: VramEstimate = estimate_vram(
        shape=shape,
        quantization=quantization,
        lora_r=lora_r,
        target_modules=target_modules,
        batch_size=batch_size,
        seq_len=seq_len,
        gradient_checkpointing=gradient_checkpointing,
        optim=optim,
        capacity_mb=profile.usable_memory_mb,
        profile=profile_data,
        full_finetune=full_finetune,
        device=str(profile.backend),
        # Capacity is for LLM LoRA SFT: on the HF path the loss is piecewise.
        chunked_logits=not full_finetune,
    )

    utilization = estimate.total_mb / max(1, profile.usable_memory_mb)
    zone = _zone(utilization)
    has_error = any(b.severity == "error" for b in blockers)

    return TrainingFeasibility(
        feasible=zone != "red" and not has_error,
        zone="red" if has_error else zone,
        estimate_mb=estimate.total_mb,
        usable_memory_mb=profile.usable_memory_mb,
        utilization=utilization,
        method=estimate.method,
        breakdown=estimate.breakdown.to_dict(),
        blockers=blockers,
        suggestions=estimate.suggestions,
    )


def decode_efficiency(profile: HardwareProfile) -> float:
    """Fraction of bandwidth that decode reaches with a single request (measured).

    Measurement (platform session, vLLM, bf16, single request, 2026-10-13/15):
    - RTX 4060 (GDDR6, 272 GB/s): Qwen2.5-1.5B 75 tokens/s -> ~0.85.
    - DGX Spark (LPDDR5X unified, 273 GB/s): 1.5B 54 tokens/s -> ~0.61;
      7B 12 tokens/s -> ~0.67.
    Previously 0.75 was applied to every CUDA device: optimistic on Spark,
    pessimistic on a discrete card.
    """
    if profile.backend != ComputeBackend.CUDA:
        return 0.60
    return 0.65 if profile.unified_memory else 0.80


def evaluate_inference(
    *,
    profile: HardwareProfile,
    shape: ModelShape,
    quantization: str,
    context_tokens: int,
    batch_size: int = 1,
    concurrent_sequences: int = 1,
) -> InferenceFeasibility:
    """Can this model be run on the given hardware (inference)?"""
    blockers: list[Blocker] = []

    export_spec = get_export_quantization(quantization)
    training_spec = get_training_quantization(quantization)
    if export_spec is not None:
        bytes_per_param = export_spec.bytes_per_param
    elif training_spec is not None:
        bytes_per_param = training_spec.bytes_per_param
    else:
        bytes_per_param = 2.0
        blockers.append(
            Blocker(
                code="unknown_quantization",
                severity="warning",
                message=f"Unknown quantization '{quantization}'; bf16 assumed.",
                # The same code is an error in training and a warning here; `variant`
                # makes the UI choose the sentence saying bf16 was assumed.
                detail={"quantization": quantization, "variant": "assumed_bf16"},
            )
        )

    if quantization.startswith("mlx") and profile.backend != ComputeBackend.MPS:
        blockers.append(
            Blocker(
                code="mlx_requires_apple",
                message="The MLX format only works on Apple Silicon.",
            )
        )
    if quantization.startswith("fp8") and profile.compute_capability:
        try:
            if float(profile.compute_capability) < 8.9:
                blockers.append(
                    Blocker(
                        code="fp8_unsupported",
                        message="FP8 needs an Ada (8.9) or newer GPU.",
                        detail={
                            "compute_capability": profile.compute_capability,
                            "required_capability": "8.9",
                        },
                    )
                )
        except ValueError:
            pass

    weights = shape.param_count * bytes_per_param / (1024 * 1024)
    # The KV cache is usually kept in fp16, independent of the weight quantization.
    cache = kv_cache_mb(
        shape,
        context_tokens=context_tokens,
        batch_size=batch_size * concurrent_sequences,
    )
    overhead = INFERENCE_OVERHEAD_MB
    total = weights + cache + overhead

    usable = profile.usable_memory_mb
    utilization = total / max(1, usable)
    zone = _zone(utilization)

    # The largest context that can be opened with the remaining memory.
    remaining_mb = max(0.0, usable - weights - overhead)
    per_token_mb = (
        kv_cache_mb(shape, context_tokens=1, batch_size=batch_size * concurrent_sequences) or 1e-9
    )
    max_context = int(remaining_mb / per_token_mb) if per_token_mb > 0 else 0
    max_context = max(0, min(max_context, shape.context_length or max_context))

    # Decode speed depends on memory bandwidth (memory-bound regime).
    # If the bandwidth is unknown NO ESTIMATE IS PRODUCED; the UI shows "not measured".
    tokens_per_sec: float | None = None
    if profile.memory_bandwidth_gbps and weights > 0:
        # Bandwidth is in decimal GB/s; weights in MiB. It used to be divided
        # by GiB (~7% optimistic).
        weights_gb = weights * 1024 * 1024 / 1e9
        tokens_per_sec = profile.memory_bandwidth_gbps * decode_efficiency(profile) / weights_gb
    elif weights > 0:
        blockers.append(
            Blocker(
                code="bandwidth_unknown",
                severity="info",
                message=(
                    "The memory bandwidth of this hardware is unknown; no tokens/s "
                    "estimate was produced. Run the host agent (measurement is on by "
                    "default): make agent"
                ),
            )
        )

    has_error = any(b.severity == "error" for b in blockers)
    return InferenceFeasibility(
        feasible=zone != "red" and not has_error,
        zone="red" if has_error else zone,
        weights_mb=weights,
        kv_cache_mb=cache,
        overhead_mb=overhead,
        total_mb=total,
        usable_memory_mb=usable,
        utilization=utilization,
        context_length=context_tokens,
        max_context_tokens=max_context,
        estimated_tokens_per_sec=tokens_per_sec,
        blockers=blockers,
    )


# --- Automatic configuration search -----------------------------------------

# The LEAST aggressive option is tried first: quantization is not free, it
# costs quality. The list used to be reversed and quantization was in the OUTER
# loop; that meant the first option that fit was always 4-bit. It went unnoticed
# on the 8 GB reference machine because there is no other option there anyway.
# On a machine with large memory (DGX Spark 128 GB) the result was absurd: 4-bit
# was recommended while using 7.9% of 96 GB.
SEARCH_QUANTIZATIONS_CUDA = ["none-bf16", "8bit", "4bit-nf4"]
SEARCH_QUANTIZATIONS_OTHER = ["none-bf16"]
SEARCH_SEQ_LENGTHS = [2048, 1024, 512, 256]
SEARCH_BATCH_SIZES = [4, 2, 1]
SEARCH_LORA_R = [32, 16, 8]


def find_feasible_training_config(
    *,
    profile: HardwareProfile,
    shape: ModelShape,
    target_modules: list[str],
    vram_profile: dict[str, Any] | None = None,
    min_seq_length: int = 256,
) -> dict[str, Any] | None:
    """Searches for the BEST configuration that fits on this hardware.

    The search order decides which trade-off is made first:

      1. context length (long -> short)
      2. quantization    (less aggressive -> more aggressive)
      3. lora_r, batch   (large -> small)

    Why the context is OUTERMOST: a short context breaks the task, while
    quantization only lowers quality somewhat. First the longest reachable
    context is fixed, then the BEST quantization that FITS at that context is chosen.

    Quantization used to be in the outer loop with 4-bit at the head of the list;
    that meant needless quality loss on machines with plenty of memory.
    """
    quantizations = (
        SEARCH_QUANTIZATIONS_CUDA
        if profile.backend == ComputeBackend.CUDA
        else SEARCH_QUANTIZATIONS_OTHER
    )
    optim = "paged_adamw_8bit" if profile.capabilities.paged_optimizers else "adamw_torch"

    def _search(accept_yellow: bool) -> dict[str, Any] | None:
        for seq_len in SEARCH_SEQ_LENGTHS:
            if seq_len < min_seq_length:
                continue
            for quantization in quantizations:
                for lora_r in SEARCH_LORA_R:
                    for batch_size in SEARCH_BATCH_SIZES:
                        result = evaluate_training(
                            profile=profile,
                            shape=shape,
                            quantization=quantization,
                            lora_r=lora_r,
                            target_modules=target_modules,
                            batch_size=batch_size,
                            seq_len=seq_len,
                            gradient_checkpointing=True,
                            optim=optim,
                            vram_profile=vram_profile,
                        )
                        acceptable = result.zone == "green" or (
                            accept_yellow and result.zone == "yellow"
                        )
                        if result.feasible and acceptable:
                            accumulation = max(1, 16 // batch_size)
                            return {
                                "quantization": quantization,
                                "max_seq_length": seq_len,
                                "per_device_batch_size": batch_size,
                                "gradient_accumulation_steps": accumulation,
                                "lora_r": lora_r,
                                "lora_alpha": lora_r * 2,
                                "gradient_checkpointing": True,
                                "optim": optim,
                                "bf16": profile.capabilities.bf16,
                                "estimated_vram_mb": round(result.estimate_mb),
                                "utilization": round(result.utilization, 3),
                                "zone": result.zone,
                                "tight": result.zone == "yellow",
                            }
        return None

    # First a comfortable (green) configuration is searched for; if none is found
    # the borderline (yellow) configuration is returned marked `tight=True` — per
    # Section 8.1 the user may continue in the yellow zone after a warning.
    return _search(accept_yellow=False) or _search(accept_yellow=True)


def summarize_quantization_options(
    *,
    profile: HardwareProfile,
    shape: ModelShape,
    lora_r: int,
    target_modules: list[str],
    seq_len: int,
    batch_size: int,
    vram_profile: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Summarises the status on this hardware for each training quantization."""
    from app.services.quantization import TRAINING_QUANTIZATIONS

    optim = "paged_adamw_8bit" if profile.capabilities.paged_optimizers else "adamw_torch"
    rows: list[dict[str, Any]] = []
    for spec in TRAINING_QUANTIZATIONS:
        supported = profile.backend in spec.backends
        result = evaluate_training(
            profile=profile,
            shape=shape,
            quantization=spec.key,
            lora_r=lora_r,
            target_modules=target_modules,
            batch_size=batch_size,
            seq_len=seq_len,
            gradient_checkpointing=True,
            optim=optim,
            vram_profile=vram_profile,
        )
        rows.append(
            {
                **spec.to_dict(),
                "supported_on_hardware": supported,
                "feasible": result.feasible,
                "zone": result.zone,
                "estimate_mb": round(result.estimate_mb),
                "blockers": [b.to_dict() for b in result.blockers],
            }
        )
    return rows
