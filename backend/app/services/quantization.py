"""Quantization kataloglari.

IKI AYRI KATALOG vardir ve bu ayrim teknik bir gercekliktir:

1. **Egitim quantization'i** (`TRAINING_QUANTIZATIONS`)
   Taban modelin egitim sirasinda nasil yuklenecegi. Tek tuketici GPU'da
   gercekten calisan tek yol bitsandbytes'tir (NF4 / FP4 / INT8). GPTQ, AWQ,
   HQQ gibi formatlar egitim SIRASINDA uretilemez; yalnizca ONCEDEN quantize
   edilmis bir checkpoint yuklenip uzerine LoRA takilabilir
   (`requires_prequantized=True`).

2. **Export / inference quantization'i** (`EXPORT_QUANTIZATIONS`)
   Egitim bittikten sonra ciktinin hangi formatta paketlenecegi. Burada liste
   cok daha genistir: GGUF'un tum varyantlari, GPTQ, AWQ, FP8, torchao.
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
    """Egitim sirasinda taban modelin yuklenme bicimi."""

    key: str
    name: str
    family: QuantizationFamily
    bits: float
    bytes_per_param: float
    """Agirlik basina bayt (quantization ek yuku dahil)."""

    backends: frozenset[ComputeBackend]
    requires_prequantized: bool = False
    """True ise taban model zaten bu formatta olmalidir."""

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
        speed_note="QLoRA icin standart; double quant ile ~0.5 bayt/parametre.",
        description=(
            "Normal Float 4: normal dagilimli agirliklar icin bilgi-teorik olarak "
            "optimal 4-bit tip. 8 GB VRAM'de birincil secim."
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
        speed_note="NF4 ile ayni bellek, genelde biraz daha dusuk kalite.",
        description=(
            "Klasik 4-bit kayan nokta. NF4 mevcutken nadiren tercih edilir; "
            "karsilastirma ve uyumluluk icin sunulur."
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
        speed_note="4-bit'ten yavas, kalite kaybi daha az.",
        description=(
            "Aykiri deger ayrimli 8-bit matris carpimi. Kalitenin kritik oldugu "
            "ve bellegin yettigi durumlarda."
        ),
        recommended_for_8gb=True,
    ),
    TrainingQuantization(
        key="gptq-4bit",
        name="GPTQ 4-bit (on-quantize edilmis)",
        family=QuantizationFamily.GPTQ,
        bits=4,
        bytes_per_param=0.60,
        backends=CUDA_ONLY,
        requires_prequantized=True,
        quality_loss="dusuk",
        speed_note="Inference'ta bnb'den hizli; egitimde LoRA adaptoru eklenir.",
        description=(
            "Taban model ZATEN GPTQ formatinda olmalidir (or. `TheBloke/...-GPTQ`). "
            "Egitim sirasinda quantize etme yapilmaz; yalnizca LoRA takilir."
        ),
    ),
    TrainingQuantization(
        key="awq-4bit",
        name="AWQ 4-bit (on-quantize edilmis)",
        family=QuantizationFamily.AWQ,
        bits=4,
        bytes_per_param=0.60,
        backends=CUDA_ONLY,
        requires_prequantized=True,
        quality_loss="dusuk",
        speed_note="Inference'ta hizli; egitim destegi sinirlidir.",
        description=(
            "Aktivasyon-farkindali agirlik quantization'i. Taban model AWQ formatinda olmalidir."
        ),
    ),
    TrainingQuantization(
        key="hqq-4bit",
        name="HQQ 4-bit",
        family=QuantizationFamily.HQQ,
        bits=4,
        bytes_per_param=0.58,
        backends=CUDA_ONLY,
        quality_loss="dusuk-orta",
        speed_note="Kalibrasyon verisi gerektirmez, hizli quantize eder.",
        description=(
            "Half-Quadratic Quantization: kalibrasyon seti olmadan anlik "
            "quantize eder. PEFT ile LoRA destegi vardir."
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
        speed_note="PyTorch yerlesik; torch.compile ile iyi calisir.",
        description="PyTorch'un kendi quantization yigini. Deneysel.",
    ),
    TrainingQuantization(
        key="none-bf16",
        name="Quantization yok — bfloat16",
        family=QuantizationFamily.NONE,
        bits=16,
        bytes_per_param=2.0,
        backends=ALL_BACKENDS,
        quality_loss="yok",
        speed_note="En yuksek kalite ve hiz, en yuksek bellek.",
        description=(
            "Tam bf16 agirliklar. Apple Silicon'da LoRA icin TEK yol budur "
            "(bitsandbytes CUDA'ya baglidir)."
        ),
    ),
    TrainingQuantization(
        key="none-fp16",
        name="Quantization yok — float16",
        family=QuantizationFamily.NONE,
        bits=16,
        bytes_per_param=2.0,
        backends=frozenset({ComputeBackend.CUDA, ComputeBackend.MPS, ComputeBackend.ROCM}),
        quality_loss="yok",
        speed_note="bf16 desteklemeyen eski kartlar icin.",
        description="Ampere oncesi kartlarda bf16 yerine kullanilir.",
    ),
    TrainingQuantization(
        key="none-fp32",
        name="Quantization yok — float32",
        family=QuantizationFamily.NONE,
        bits=32,
        bytes_per_param=4.0,
        backends=ALL_BACKENDS,
        quality_loss="yok",
        speed_note="Yalnizca CPU ve hata ayiklama icin.",
        description="Tam hassasiyet. Pratikte GPU egitiminde kullanilmaz.",
    ),
]

TRAINING_INDEX = {q.key: q for q in TRAINING_QUANTIZATIONS}

# Geriye donuk uyumluluk: eski config'lerdeki "none" anahtari.
TRAINING_ALIASES = {"none": "none-bf16"}


def get_training_quantization(key: str) -> TrainingQuantization | None:
    return TRAINING_INDEX.get(TRAINING_ALIASES.get(key, key))


def training_quantizations_for(backend: ComputeBackend) -> list[TrainingQuantization]:
    return [q for q in TRAINING_QUANTIZATIONS if backend in q.backends]


# --- Export / inference ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExportQuantization:
    """Export ciktisinin formati."""

    key: str
    name: str
    family: QuantizationFamily
    bits_per_weight: float
    """GGUF'ta efektif bit/agirlik (kabaca)."""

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


# llama.cpp'nin destekledigi quantization turleri.
# bits_per_weight degerleri llama.cpp'nin yayinladigi olcumlere dayanir.
GGUF_QUANTIZATIONS: list[ExportQuantization] = [
    _gguf("F32", 32.0, "kayipsiz", "Tam hassasiyet. Yalnizca ara format olarak."),
    _gguf("F16", 16.0, "kayipsiz", "Yarim hassasiyet. Donusumun ara adimi ve referans.", True),
    _gguf("BF16", 16.0, "kayipsiz", "bfloat16; egitim dtype'ini birebir korur."),
    _gguf("Q8_0", 8.5, "cok-yuksek", "Neredeyse kayipsiz. Kalite oncelikliyse.", True),
    _gguf("Q6_K", 6.56, "cok-yuksek", "Q8'e cok yakin kalite, %25 daha kucuk.", True),
    _gguf("Q5_K_M", 5.67, "yuksek", "Kalite/boyut dengesi iyi olan ust secenek.", True),
    _gguf("Q5_K_S", 5.52, "yuksek", "Q5_K_M'den biraz kucuk."),
    _gguf("Q5_1", 6.0, "yuksek", "Eski nesil 5-bit; K-quant tercih edilir."),
    _gguf("Q5_0", 5.5, "yuksek", "Eski nesil 5-bit."),
    _gguf("Q4_K_M", 4.83, "yuksek", "En yaygin secim: kalite/boyut dengesi.", True),
    _gguf("Q4_K_S", 4.58, "orta", "Q4_K_M'den kucuk, biraz daha dusuk kalite."),
    _gguf("Q4_1", 5.0, "orta", "Eski nesil 4-bit."),
    _gguf("Q4_0", 4.5, "orta", "Eski nesil 4-bit; K-quant tercih edilir."),
    _gguf("Q3_K_L", 4.27, "orta", "3-bit large; bellegin kisitli oldugu durumlar."),
    _gguf("Q3_K_M", 3.91, "orta", "3-bit medium."),
    _gguf("Q3_K_S", 3.50, "dusuk", "3-bit small; kalite kaybi belirgin."),
    _gguf("Q2_K", 3.35, "dusuk", "2-bit; yalnizca cok buyuk modeller icin anlamli."),
    _gguf("IQ4_NL", 4.50, "yuksek", "Importance-aware 4-bit, non-linear."),
    _gguf("IQ4_XS", 4.25, "yuksek", "IQ4_NL'den kucuk; iyi kalite/boyut."),
    _gguf("IQ3_M", 3.66, "orta", "Importance-aware 3-bit medium."),
    _gguf("IQ3_S", 3.44, "orta", "Importance-aware 3-bit small."),
    _gguf("IQ3_XS", 3.30, "dusuk", "Importance-aware 3-bit extra small."),
    _gguf("IQ3_XXS", 3.06, "dusuk", "Cok agresif 3-bit."),
    _gguf("IQ2_M", 2.70, "dusuk", "Importance-aware 2-bit medium."),
    _gguf("IQ2_S", 2.50, "cok-dusuk", "Importance-aware 2-bit small."),
    _gguf("IQ2_XS", 2.31, "cok-dusuk", "Cok agresif 2-bit."),
    _gguf("IQ2_XXS", 2.06, "cok-dusuk", "Asiri agresif 2-bit."),
    _gguf("IQ1_M", 1.75, "cok-dusuk", "1-bit; yalnizca deneysel."),
    _gguf("IQ1_S", 1.56, "cok-dusuk", "1-bit; yalnizca deneysel."),
    _gguf("TQ1_0", 1.69, "cok-dusuk", "Ternary quantization (deneysel)."),
    _gguf("TQ2_0", 2.06, "cok-dusuk", "Ternary quantization (deneysel)."),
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
            "Kalibrasyon verisiyle 4-bit quantization. vLLM ve TGI ile hizli "
            "inference. Kalibrasyon seti gerektirir."
        ),
        targets=("gptq",),
    ),
    ExportQuantization(
        key="gptq-8bit-128g",
        name="GPTQ 8-bit (group 128)",
        family=QuantizationFamily.GPTQ,
        bits_per_weight=8.25,
        quality="cok-yuksek",
        description="8-bit GPTQ; kalite kaybi ihmal edilebilir.",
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
            "Aktivasyon-farkindali quantization. vLLM'de GPTQ'ya benzer hiz, "
            "bazi modellerde daha iyi kalite."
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
            "Ada/Hopper donaniminda yerel FP8. vLLM ile hizli; tuketici "
            "Ada kartlari destekler ancak arac zinciri olgunlasmadi."
        ),
        targets=("fp8",),
    ),
    ExportQuantization(
        key="torchao-int8",
        name="torchao int8 weight-only",
        family=QuantizationFamily.TORCHAO,
        bits_per_weight=8.0,
        quality="cok-yuksek",
        description="PyTorch yerlesik quantization; safetensors ile tasinir.",
        targets=("torchao",),
    ),
    ExportQuantization(
        key="torchao-int4",
        name="torchao int4 weight-only",
        family=QuantizationFamily.TORCHAO,
        bits_per_weight=4.25,
        quality="orta",
        description="PyTorch yerlesik 4-bit; deneysel.",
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
            "Apple Silicon icin MLX formati. Birlesik bellekte hizli yerel "
            "inference; yalnizca macOS."
        ),
        targets=("mlx",),
    ),
    ExportQuantization(
        key="mlx-8bit",
        name="MLX 8-bit",
        family=QuantizationFamily.MLX,
        bits_per_weight=8.5,
        quality="cok-yuksek",
        description="Apple Silicon icin 8-bit MLX formati.",
        targets=("mlx",),
    ),
    ExportQuantization(
        key="none-bf16",
        name="Quantization yok — bfloat16",
        family=QuantizationFamily.NONE,
        bits_per_weight=16.0,
        quality="kayipsiz",
        description="Birlestirilmis safetensors; tam hassasiyet.",
        targets=("merged-safetensors", "vllm-ready"),
    ),
    ExportQuantization(
        key="none-fp16",
        name="Quantization yok — float16",
        family=QuantizationFamily.NONE,
        bits_per_weight=16.0,
        quality="kayipsiz",
        description="Birlestirilmis safetensors, fp16.",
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
