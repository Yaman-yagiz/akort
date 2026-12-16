"""Donanim kapasite hesaplayicisi.

"Bu donanimda hangi modeli egitebilirim, hangisini calistirabilirim?"
sorusunu yanitlar. Iki ayri hesap yapar:

- **Egitim**: agirliklar + LoRA + gradyan + optimizer durumu + aktivasyon.
- **Inference**: agirliklar + KV cache + calisma alani.

Hesap kaba analitiktir ve boyle etiketlenir. `BaseModel.vram_profile_json`
icindeki OLCULMUS degerler varsa tahmin onlarla kalibre edilir (bkz. `vram.py`).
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
"""Calisma zamani + framework ek yuku (inference)."""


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
    """Bu donanimda GERCEKTEN siğan, otomatik bulunmus konfigurasyon."""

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
    """Kalan bellekle acilabilecek en buyuk baglam penceresi."""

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
    """Quantization bu donanimda GERCEKTEN calisir mi?"""
    spec = get_training_quantization(quantization)
    if spec is None:
        return [
            Blocker(
                code="unknown_quantization",
                message=f"Bilinmeyen quantization: {quantization}",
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
                        "bitsandbytes CUDA'ya baglidir; Apple Silicon'da 4-bit/8-bit "
                        "quantization ile egitim yapilamaz. bf16 LoRA kullanin."
                    ),
                    detail={"quantization": quantization, "backend": str(profile.backend)},
                )
            )
        else:
            blockers.append(
                Blocker(
                    code="quantization_backend_mismatch",
                    message=(f"'{spec.name}' {profile.backend} arka ucunda desteklenmiyor."),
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
                    f"'{spec.name}' icin taban model ZATEN bu formatta olmalidir; "
                    "egitim sirasinda quantize etme yapilmaz."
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
    """KV cache boyutu.

    2 (K ve V) x katman x kv_head x head_dim x token x batch x bayt.
    Grouped-query attention'da `num_key_value_heads` kullanilir; bu deger
    bilinmiyorsa dikkat kafasi sayisina esit varsayilir (MHA).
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
    """Verilen donanimda bu egitim konfigurasyonu calisir mi?"""
    blockers = check_quantization_support(profile, quantization)
    capabilities = profile.capabilities

    if not capabilities.paged_optimizers and optim.startswith("paged_"):
        blockers.append(
            Blocker(
                code="paged_optimizer_unavailable",
                message=(
                    "Sayfalanmis optimizer'lar yalnizca CUDA'da calisir; `adamw_torch` kullanin."
                ),
            )
        )
    if full_finetune and profile.hardware_class.value == "cpu-only":
        blockers.append(
            Blocker(
                code="cpu_full_finetune",
                severity="warning",
                message="CPU'da tam ince ayar pratikte tamamlanamaz.",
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
        # Kapasite LLM LoRA SFT icindir: HF yolunda kayip parcalidir.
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
    """Tek istekte decode'un ulastigi bant genisligi orani (olculdu).

    Olcum (platform oturumu, vLLM, bf16, tek istek, 2026-10-13/15):
    - RTX 4060 (GDDR6, 272 GB/s): Qwen2.5-1.5B 75 token/s -> ~0,85.
    - DGX Spark (LPDDR5X birlesik, 273 GB/s): 1,5B 54 token/s -> ~0,61;
      7B 12 token/s -> ~0,67.
    Eskiden her CUDA cihazina 0,75 uygulaniyordu: Spark'ta iyimser, ayrik
    kartta kotumser.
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
    """Verilen donanimda bu model calistirilabilir mi (inference)?"""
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
                message=f"Bilinmeyen quantization '{quantization}'; bf16 varsayildi.",
                # Ayni kod egitimde hata, burada uyaridir; `variant` arayuze
                # bf16 varsayildigini soyleyen cumleyi sectirir.
                detail={"quantization": quantization, "variant": "assumed_bf16"},
            )
        )

    if quantization.startswith("mlx") and profile.backend != ComputeBackend.MPS:
        blockers.append(
            Blocker(
                code="mlx_requires_apple",
                message="MLF formati yalnizca Apple Silicon uzerinde calisir.",
            )
        )
    if quantization.startswith("fp8") and profile.compute_capability:
        try:
            if float(profile.compute_capability) < 8.9:
                blockers.append(
                    Blocker(
                        code="fp8_unsupported",
                        message="FP8 icin Ada (8.9) veya daha yeni bir GPU gerekir.",
                        detail={
                            "compute_capability": profile.compute_capability,
                            "required_capability": "8.9",
                        },
                    )
                )
        except ValueError:
            pass

    weights = shape.param_count * bytes_per_param / (1024 * 1024)
    # KV cache genelde fp16 tutulur, agirlik quantization'indan bagimsizdir.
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

    # Kalan bellekle acilabilecek en buyuk baglam.
    remaining_mb = max(0.0, usable - weights - overhead)
    per_token_mb = (
        kv_cache_mb(shape, context_tokens=1, batch_size=batch_size * concurrent_sequences) or 1e-9
    )
    max_context = int(remaining_mb / per_token_mb) if per_token_mb > 0 else 0
    max_context = max(0, min(max_context, shape.context_length or max_context))

    # Decode hizi bellek bant genisligine baglidir (bellek-sinirli rejim).
    # Bant genisligi bilinmiyorsa TAHMIN URETILMEZ; UI "olculmedi" gosterir.
    tokens_per_sec: float | None = None
    if profile.memory_bandwidth_gbps and weights > 0:
        # Bant genisligi ondalik GB/s'dir; agirlik MiB. Eskiden GiB'ye
        # bolunuyordu (~%7 iyimser).
        weights_gb = weights * 1024 * 1024 / 1e9
        tokens_per_sec = profile.memory_bandwidth_gbps * decode_efficiency(profile) / weights_gb
    elif weights > 0:
        blockers.append(
            Blocker(
                code="bandwidth_unknown",
                severity="info",
                message=(
                    "Bu donanim icin bellek bant genisligi bilinmiyor; token/sn "
                    "tahmini uretilmedi. Host ajanini calistirin (olcum varsayilan "
                    "acik): make agent"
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


# --- Otomatik konfigurasyon arama -------------------------------------------

# EN AZ agresif olan once denenir: quantization bedava degildir, kalite
# kaybi getirir. Liste eskiden tersti ve quantization DIS dongudeydi; bu,
# siğan ilk secenegin her zaman 4-bit olmasi demekti. 8 GB'lik referans
# makinede fark edilmiyordu cunku orada zaten baska secenek yok. Buyuk
# bellekli bir makinede (DGX Spark 128 GB) sonuc sacmaydi: 96 GB'in
# %7.9'u kullanilarak 4-bit oneriliyordu.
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
    """Bu donanimda siğan EN IYI konfigurasyonu arar.

    Arama sirasi, hangi odunun once verilecegini belirler:

      1. baglam uzunlugu (uzun -> kisa)
      2. quantization    (az agresif -> cok agresif)
      3. lora_r, batch   (buyuk -> kucuk)

    Baglam DISTA olmasinin sebebi: kisa baglam gorevi bozar, quantization
    ise yalnizca kaliteyi bir miktar dusurur. Once ulasilabilir en uzun
    baglam sabitlenir, sonra o baglamda SIGAN EN IYI quantization secilir.

    Eskiden quantization dis dongudeydi ve listenin basinda 4-bit vardi;
    bu, bol bellekli makinelerde bedava kalite kaybi demekti.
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

    # Once rahat (yesil) bir konfigurasyon aranir; bulunamazsa sinirdaki
    # (sari) konfigurasyon `tight=True` isaretiyle dondurulur — Bolum 8.1'e
    # gore sari bolgede kullanici uyarilarak devam edebilir.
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
    """Her egitim quantization'i icin bu donanimdaki durumu ozetler."""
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
