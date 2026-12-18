"""Quantization catalogs.

There are TWO SEPARATE CATALOGS and the split is a technical reality:

1. **Training quantization** (`TRAINING_QUANTIZATIONS`)
   How the base model is loaded during training. The only path that really
   works on a single consumer GPU is bitsandbytes (NF4 / FP4 / INT8). Formats
   such as GPTQ, AWQ, HQQ cannot be produced DURING training; only a checkpoint
   quantized BEFOREHAND can be loaded with LoRA attached on top
   (`requires_prequantized=True`).

2. **Export / inference quantization** (`EXPORT_QUANTIZATIONS`)
   The format the output is packaged in after training ends. The list here is
   much wider: all GGUF variants, GPTQ, AWQ, FP8, torchao.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from app.services.hardware import ComputeBackend


class QuantizationFamily(StrEnum):
    NONE = "none"
    BITSANDBYTES = "bitsandbytes"
    GPTQ = "gptq"
    AWQ = "awq"
    HQQ = "hqq"
    TORCHAO = "torchao"
    EETQ = "eetq"
    FP8 = "fp8"
    GGUF = "gguf"
    MLX = "mlx"


@dataclass(frozen=True, slots=True)
class TrainingQuantization:
    """How the base model is loaded during training."""

    key: str
    name: str
    family: QuantizationFamily
    bits: float
    bytes_per_param: float
    """Bytes per weight (including the quantization overhead)."""

    backends: frozenset[ComputeBackend]
    requires_prequantized: bool = False
    """If True, the base model must already be in this format."""

    quality_loss: str = "dusuk"
    speed_note: str = ""
    description: str = ""
    recommended_for_8gb: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "family": str(self.family),
            "bits": self.bits,
            "bytes_per_param": self.bytes_per_param,
            "backends": sorted(str(b) for b in self.backends),
            "requires_prequantized": self.requires_prequantized,
            "quality_loss": self.quality_loss,
            "speed_note": self.speed_note,
            "description": self.description,
            "recommended_for_8gb": self.recommended_for_8gb,
        }


CUDA_ONLY = frozenset({ComputeBackend.CUDA})
CUDA_ROCM = frozenset({ComputeBackend.CUDA, ComputeBackend.ROCM})
ALL_BACKENDS = frozenset(
    {ComputeBackend.CUDA, ComputeBackend.MPS, ComputeBackend.ROCM, ComputeBackend.CPU}
)


TRAINING_QUANTIZATIONS: list[TrainingQuantization] = [
    TrainingQuantization(
        key="4bit-nf4",
        name="4-bit NF4 (bitsandbytes)",
        family=QuantizationFamily.BITSANDBYTES,
        bits=4,
        bytes_per_param=0.55,
        backends=CUDA_ONLY,
        quality_loss="dusuk",
        speed_note="Standard for QLoRA; ~0.5 bytes/parameter with double quant.",
        description=(
            "Normal Float 4: the information-theoretically optimal 4-bit type for "
            "normally distributed weights. The first choice on 8 GB of VRAM."
        ),
        recommended_for_8gb=True,
    ),
    TrainingQuantization(
        key="4bit-fp4",
        name="4-bit FP4 (bitsandbytes)",
        family=QuantizationFamily.BITSANDBYTES,
        bits=4,
        bytes_per_param=0.55,
        backends=CUDA_ONLY,
        quality_loss="dusuk-orta",
        speed_note="Same memory as NF4, usually slightly lower quality.",
        description=(
            "Classic 4-bit floating point. Rarely preferred when NF4 is available; "
            "offered for comparison and compatibility."
        ),
    ),
    TrainingQuantization(
        key="8bit",
        name="8-bit LLM.int8() (bitsandbytes)",
        family=QuantizationFamily.BITSANDBYTES,
        bits=8,
        bytes_per_param=1.05,
        backends=CUDA_ONLY,
        quality_loss="cok dusuk",
        speed_note="Slower than 4-bit, less quality loss.",
        description=(
            "8-bit matrix multiplication with outlier separation. For when quality "
            "matters and memory allows."
        ),
        recommended_for_8gb=True,
    ),
    TrainingQuantization(
        key="gptq-4bit",
        name="GPTQ 4-bit (pre-quantized)",
        family=QuantizationFamily.GPTQ,
        bits=4,
        bytes_per_param=0.60,
        backends=CUDA_ONLY,
        requires_prequantized=True,
        quality_loss="dusuk",
        speed_note="Faster than bnb at inference; a LoRA adapter is added in training.",
        description=(
            "The base model must ALREADY be in GPTQ format (e.g. `TheBloke/...-GPTQ`). "
            "Nothing is quantized during training; only LoRA is attached."
        ),
    ),
    TrainingQuantization(
        key="awq-4bit",
        name="AWQ 4-bit (pre-quantized)",
        family=QuantizationFamily.AWQ,
        bits=4,
        bytes_per_param=0.60,
        backends=CUDA_ONLY,
        requires_prequantized=True,
        quality_loss="dusuk",
        speed_note="Fast at inference; training support is limited.",
        description=("Activation-aware weight quantization. The base model must be in AWQ format."),
    ),
    TrainingQuantization(
        key="hqq-4bit",
        name="HQQ 4-bit",
        family=QuantizationFamily.HQQ,
        bits=4,
        bytes_per_param=0.58,
        backends=CUDA_ONLY,
        quality_loss="dusuk-orta",
        speed_note="Needs no calibration data, quantizes quickly.",
        description=(
            "Half-Quadratic Quantization: quantizes on the fly without a calibration "
            "set. Supports LoRA through PEFT."
        ),
    ),
    TrainingQuantization(
        key="torchao-int8",
        name="torchao int8 weight-only",
        family=QuantizationFamily.TORCHAO,
        bits=8,
        bytes_per_param=1.05,
        backends=CUDA_ROCM,
        quality_loss="cok dusuk",
        speed_note="Built into PyTorch; works well with torch.compile.",
        description="PyTorch's own quantization stack. Experimental.",
    ),
    TrainingQuantization(
        key="none-bf16",
        name="No quantization — bfloat16",
        family=QuantizationFamily.NONE,
        bits=16,
        bytes_per_param=2.0,
        backends=ALL_BACKENDS,
        quality_loss="yok",
        speed_note="Highest quality and speed, highest memory.",
        description=(
            "Full bf16 weights. The ONLY path for LoRA on Apple Silicon (bitsandbytes needs CUDA)."
        ),
    ),
    TrainingQuantization(
        key="none-fp16",
        name="No quantization — float16",
        family=QuantizationFamily.NONE,
        bits=16,
        bytes_per_param=2.0,
        backends=frozenset({ComputeBackend.CUDA, ComputeBackend.MPS, ComputeBackend.ROCM}),
        quality_loss="yok",
        speed_note="For older cards without bf16 support.",
        description="Used instead of bf16 on pre-Ampere cards.",
    ),
    TrainingQuantization(
        key="none-fp32",
        name="No quantization — float32",
        family=QuantizationFamily.NONE,
        bits=32,
        bytes_per_param=4.0,
        backends=ALL_BACKENDS,
        quality_loss="yok",
        speed_note="Only for CPU and debugging.",
        description="Full precision. Not used for GPU training in practice.",
    ),
]

TRAINING_INDEX = {q.key: q for q in TRAINING_QUANTIZATIONS}

# Backward compatibility: the "none" key in old configs.
TRAINING_ALIASES = {"none": "none-bf16"}


def get_training_quantization(key: str) -> TrainingQuantization | None:
    return TRAINING_INDEX.get(TRAINING_ALIASES.get(key, key))


def training_quantizations_for(backend: ComputeBackend) -> list[TrainingQuantization]:
    return [q for q in TRAINING_QUANTIZATIONS if backend in q.backends]


# --- Export / inference ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExportQuantization:
    """Format of the export output."""

    key: str
    name: str
    family: QuantizationFamily
    bits_per_weight: float
    """Effective bits per weight in GGUF (approximate)."""

    quality: str
    """kayipsiz | cok-yuksek | yuksek | orta | dusuk | cok-dusuk"""

    recommended: bool = False
    description: str = ""
    targets: tuple[str, ...] = field(default=("gguf",))

    @property
    def bytes_per_param(self) -> float:
        return self.bits_per_weight / 8

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "family": str(self.family),
            "bits_per_weight": self.bits_per_weight,
            "bytes_per_param": round(self.bytes_per_param, 4),
            "quality": self.quality,
            "recommended": self.recommended,
            "description": self.description,
            "targets": list(self.targets),
        }


def _gguf(
    key: str, bpw: float, quality: str, description: str, recommended: bool = False
) -> ExportQuantization:
    return ExportQuantization(
        key=key,
        name=f"GGUF {key}",
        family=QuantizationFamily.GGUF,
        bits_per_weight=bpw,
        quality=quality,
        recommended=recommended,
        description=description,
    )


# Quantization types supported by llama.cpp.
# bits_per_weight values are based on measurements published by llama.cpp.
GGUF_QUANTIZATIONS: list[ExportQuantization] = [
    _gguf("F32", 32.0, "kayipsiz", "Full precision. Only as an intermediate format."),
    _gguf(
        "F16",
        16.0,
        "kayipsiz",
        "Half precision. The conversion's intermediate step and reference.",
        True,
    ),
    _gguf("BF16", 16.0, "kayipsiz", "bfloat16; keeps the training dtype exactly."),
    _gguf("Q8_0", 8.5, "cok-yuksek", "Nearly lossless. When quality comes first.", True),
    _gguf("Q6_K", 6.56, "cok-yuksek", "Quality very close to Q8, 25% smaller.", True),
    _gguf("Q5_K_M", 5.67, "yuksek", "The upper option with a good quality/size balance.", True),
    _gguf("Q5_K_S", 5.52, "yuksek", "Slightly smaller than Q5_K_M."),
    _gguf("Q5_1", 6.0, "yuksek", "Older 5-bit; prefer a K-quant."),
    _gguf("Q5_0", 5.5, "yuksek", "Older 5-bit."),
    _gguf("Q4_K_M", 4.83, "yuksek", "The most common choice: quality/size balance.", True),
    _gguf("Q4_K_S", 4.58, "orta", "Smaller than Q4_K_M, slightly lower quality."),
    _gguf("Q4_1", 5.0, "orta", "Older 4-bit."),
    _gguf("Q4_0", 4.5, "orta", "Older 4-bit; prefer a K-quant."),
    _gguf("Q3_K_L", 4.27, "orta", "3-bit large; for tight memory."),
    _gguf("Q3_K_M", 3.91, "orta", "3-bit medium."),
    _gguf("Q3_K_S", 3.50, "dusuk", "3-bit small; noticeable quality loss."),
    _gguf("Q2_K", 3.35, "dusuk", "2-bit; only sensible for very large models."),
    _gguf("IQ4_NL", 4.50, "yuksek", "Importance-aware 4-bit, non-linear."),
    _gguf("IQ4_XS", 4.25, "yuksek", "Smaller than IQ4_NL; good quality/size."),
    _gguf("IQ3_M", 3.66, "orta", "Importance-aware 3-bit medium."),
    _gguf("IQ3_S", 3.44, "orta", "Importance-aware 3-bit small."),
    _gguf("IQ3_XS", 3.30, "dusuk", "Importance-aware 3-bit extra small."),
    _gguf("IQ3_XXS", 3.06, "dusuk", "Very aggressive 3-bit."),
    _gguf("IQ2_M", 2.70, "dusuk", "Importance-aware 2-bit medium."),
    _gguf("IQ2_S", 2.50, "cok-dusuk", "Importance-aware 2-bit small."),
    _gguf("IQ2_XS", 2.31, "cok-dusuk", "Very aggressive 2-bit."),
    _gguf("IQ2_XXS", 2.06, "cok-dusuk", "Extremely aggressive 2-bit."),
    _gguf("IQ1_M", 1.75, "cok-dusuk", "1-bit; experimental only."),
    _gguf("IQ1_S", 1.56, "cok-dusuk", "1-bit; experimental only."),
    _gguf("TQ1_0", 1.69, "cok-dusuk", "Ternary quantization (experimental)."),
    _gguf("TQ2_0", 2.06, "cok-dusuk", "Ternary quantization (experimental)."),
]

OTHER_EXPORT_QUANTIZATIONS: list[ExportQuantization] = [
    ExportQuantization(
        key="gptq-4bit-128g",
        name="GPTQ 4-bit (group 128)",
        family=QuantizationFamily.GPTQ,
        bits_per_weight=4.25,
        quality="yuksek",
        recommended=True,
        description=(
            "4-bit quantization with calibration data. Fast inference with vLLM and "
            "TGI. Needs a calibration set."
        ),
        targets=("gptq",),
    ),
    ExportQuantization(
        key="gptq-8bit-128g",
        name="GPTQ 8-bit (group 128)",
        family=QuantizationFamily.GPTQ,
        bits_per_weight=8.25,
        quality="cok-yuksek",
        description="8-bit GPTQ; negligible quality loss.",
        targets=("gptq",),
    ),
    ExportQuantization(
        key="awq-4bit",
        name="AWQ 4-bit",
        family=QuantizationFamily.AWQ,
        bits_per_weight=4.25,
        quality="yuksek",
        recommended=True,
        description=(
            "Activation-aware quantization. Similar speed to GPTQ in vLLM, better "
            "quality on some models."
        ),
        targets=("awq",),
    ),
    ExportQuantization(
        key="fp8-e4m3",
        name="FP8 (E4M3)",
        family=QuantizationFamily.FP8,
        bits_per_weight=8.0,
        quality="cok-yuksek",
        description=(
            "Native FP8 on Ada/Hopper hardware. Fast with vLLM; consumer Ada cards "
            "support it but the tooling is immature."
        ),
        targets=("fp8",),
    ),
    ExportQuantization(
        key="torchao-int8",
        name="torchao int8 weight-only",
        family=QuantizationFamily.TORCHAO,
        bits_per_weight=8.0,
        quality="cok-yuksek",
        description="Built-in PyTorch quantization; carried in safetensors.",
        targets=("torchao",),
    ),
    ExportQuantization(
        key="torchao-int4",
        name="torchao int4 weight-only",
        family=QuantizationFamily.TORCHAO,
        bits_per_weight=4.25,
        quality="orta",
        description="Built-in PyTorch 4-bit; experimental.",
        targets=("torchao",),
    ),
    ExportQuantization(
        key="mlx-4bit",
        name="MLX 4-bit",
        family=QuantizationFamily.MLX,
        bits_per_weight=4.5,
        quality="yuksek",
        recommended=True,
        description=(
            "MLX format for Apple Silicon. Fast local inference on unified memory; macOS only."
        ),
        targets=("mlx",),
    ),
    ExportQuantization(
        key="mlx-8bit",
        name="MLX 8-bit",
        family=QuantizationFamily.MLX,
        bits_per_weight=8.5,
        quality="cok-yuksek",
        description="8-bit MLX format for Apple Silicon.",
        targets=("mlx",),
    ),
    ExportQuantization(
        key="none-bf16",
        name="No quantization — bfloat16",
        family=QuantizationFamily.NONE,
        bits_per_weight=16.0,
        quality="kayipsiz",
        description="Merged safetensors; full precision.",
        targets=("merged-safetensors", "vllm-ready"),
    ),
    ExportQuantization(
        key="none-fp16",
        name="No quantization — float16",
        family=QuantizationFamily.NONE,
        bits_per_weight=16.0,
        quality="kayipsiz",
        description="Merged safetensors, fp16.",
        targets=("merged-safetensors", "vllm-ready"),
    ),
]

EXPORT_QUANTIZATIONS: list[ExportQuantization] = [
    *GGUF_QUANTIZATIONS,
    *OTHER_EXPORT_QUANTIZATIONS,
]
EXPORT_INDEX = {q.key: q for q in EXPORT_QUANTIZATIONS}

GGUF_KEYS = [q.key for q in GGUF_QUANTIZATIONS]
RECOMMENDED_GGUF_KEYS = [q.key for q in GGUF_QUANTIZATIONS if q.recommended]


def get_export_quantization(key: str) -> ExportQuantization | None:
    return EXPORT_INDEX.get(key)


def export_quantizations_for_target(target: str) -> list[ExportQuantization]:
    return [q for q in EXPORT_QUANTIZATIONS if target in q.targets]
