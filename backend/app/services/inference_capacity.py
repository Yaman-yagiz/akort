"""Cikarim oturumlarinin bellek kapasitesi.

vLLM oturumlari bellegin bir PAYINI ayirir ve toplam pay denetlenir
(`services/inference.py`); payin modele yetip yetmedigi burada tahmin edilir
(`estimate_vllm_session`). transformers motoru (Apple Silicon, `local-process`)
pay ayirmaz: her oturum ayri bir surec ve modelin tam bir kopyasidir. Bu
yuzden Mac'te oturum sayisi hic denetlenmiyordu. Canli (2026-10-04): uc 1,5B
oturum, Docker ve diger uygulamalar birlikte takas alanini 19,5 GB'in
18,5 GB'ina dayadi; uretim istek basina 7 sn'den dakikalara yavasladi.

Kabul kurali: yeni oturumun TAHMINI ihtiyaci + henuz yuklenmemis oturumlarin
tahmini + pay (isletim sistemi, Docker, uygulamalar) olculen bos bellegi
asamaz. Bos bellek GPU worker'in nabzinda (15 sn) olculur. Olcum yoksa ya
da bayatsa denetim yapilmaz - bilinmeyen bir sey iddia edilmez - ve kapasite
ozeti bunu "olculmedi" diye soyler.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ConflictError, ValidationError
from app.db.base import utcnow
from app.models.inference import InferenceSession
from app.models.infra import ComputeNode
from app.models.model import BaseModelCatalog
from app.services.capacity import kv_cache_mb
from app.services.vram import ModelShape

MIB = 1024 * 1024
# Agirliklarin uzerine: CUDA/MPS calisma alani, KV onbellegi, tokenizer ve
# Python sureci. Tahmindir; olculen bos bellekle birlikte kullanilir.
WEIGHT_OVERHEAD = 1.3
RUNTIME_MB = 768
# Isletim sistemi, Docker ve kullanicinin uygulamalari icin birakilan pay.
HOST_RESERVE_MIN_MB = 4096
HOST_RESERVE_RATIO = 0.1
# Bundan eski olcumle karar verilmez (nabiz 15 sn'de bir).
MEASUREMENT_MAX_AGE_SECONDS = 120

# Host'ta surec olarak kosan ve bellek payi ayirmayan motorlar.
HOST_ENGINES = frozenset({"transformers", "pooling"})

# Bellegi henuz OLCULEN degere yansimamis oturumlar: kuyrukta ya da yukleniyor.
PENDING = frozenset({"queued", "starting"})
RESIDENT = frozenset({"queued", "starting", "ready", "stopping"})


def bytes_per_parameter(dtype: str | None) -> int:
    return 4 if (dtype or "auto") == "float32" else 2


def estimate_session_mb(source: dict[str, Any], config: dict[str, Any]) -> int | None:
    """Pay ayirmayan (host) oturumun tahmini bellegi (MB); tahmin edilemiyorsa None.

    transformers: parametre x dtype. GGUF (Mac'te llama.cpp): dosya boyutu + KV.
    """
    if source.get("weights_format") == "gguf":
        estimate = estimate_llamacpp_session(source, config, total_mb=None)
        return estimate.needed_mb if estimate is not None else None
    params = source.get("param_count")
    if not isinstance(params, int | float) or params <= 0:
        return None
    weights = params * bytes_per_parameter(config.get("dtype")) / MIB
    return int(weights * WEIGHT_OVERHEAD + RUNTIME_MB)


# --- vLLM oturumu: istenen pay modele yetiyor mu --------------------------------------
#
# vLLM `gpu_memory_utilization x toplam bellek` butcesinden once agirliklari ve
# calisma alanini (CUDA baglami, torch.compile/CUDA grafikleri, profil tepesi)
# ayirir; kalan KV onbellegidir. KV en az bir istegin `max_model_len` tokenini
# tasimazsa motor acilmaz ("No available memory for the cache blocks"). Pay
# denetlenmiyordu: canli (2026-10-08, RTX 4060 8 GB) Qwen2.5-1.5B 0,4 payla
# ~70 sn yuklenip dustu (agirlik 2,98 GiB, KV'ye -0,87 GiB kaldi).
#
# Kalibrasyon (vLLM 0.28, RTX 4060, oturum gunlukleri): agirlik ve KV disi
# kullanim Qwen2.5-0.5B'de 0,74 GiB (agirlik 0,93 GiB), 1,5B'de 1,1-1,2 GiB
# (agirlik 2,98 GiB); yaklasik 576 MB + agirligin %20'si. LoRA adapter'i
# (r=16) ~40 MB ekler. Tahmin hatasi icin toplamin ustune %10.
VLLM_RUNTIME_MB = 576
VLLM_WEIGHT_OVERHEAD = 0.2
VLLM_ESTIMATE_MARGIN = 1.1
# Formdaki kaydiricinin adimi; gereken pay bu adima yukari yuvarlanir.
FRACTION_STEP = 0.05


@dataclass(frozen=True)
class VllmEstimate:
    weights_mb: int
    kv_cache_mb: int
    runtime_mb: int
    needed_mb: int
    total_mb: int
    # KV onbelleginin hesaplandigi baglam (tek dizi, `max_model_len`).
    context_tokens: int = 0

    @property
    def fraction(self) -> float:
        """Gereken en kucuk pay, `FRACTION_STEP` adimina yukari yuvarlanmis."""
        steps = math.ceil(self.needed_mb / self.total_mb / FRACTION_STEP - 1e-9)
        return round(steps * FRACTION_STEP, 2)


# --- llama.cpp oturumu (GGUF, yerel modeller) ----------------------------------------
#
# llama.cpp bellegi oran olarak almaz; ihtiyac kadar ayirir: GGUF dosyasi oldugu
# gibi (nicemlenmis agirligin bayt/parametresi sabit degildir, dosya boyutu
# kesindir), f16 KV onbellegi ve calisma alani (CUDA/Metal baglami + hesap
# tamponu; logit tamponu `ubatch x sozluk x 4 bayt`). Her dizi `max_model_len`
# token tasiyabilsin diye toplam baglam `max_model_len x max_num_seqs`
# (services/inference.llamacpp_args). Payin hesabi vLLM'inkiyle ayni payi kullanir.
LLAMACPP_RUNTIME_MB = 768
LLAMACPP_UBATCH = 512


def estimate_llamacpp_session(
    source: dict[str, Any], config: dict[str, Any], *, total_mb: int | None
) -> VllmEstimate | None:
    """GGUF oturumunun bellegi (tahmin); dosya boyutu bilinmiyorsa None.

    Mimari (katman, kafa, KV kafa) eksikse KV hesaplanmaz, yalnizca agirlik ve
    calisma alani sayilir. Dogrusal dikkat katmanlari olan karma modellerde
    (Qwen3.5) KV her katmana yazildigindan tahmin yukari yonde sapar.
    """
    weights_bytes = source.get("weights_bytes")
    if not isinstance(weights_bytes, int) or isinstance(weights_bytes, bool) or weights_bytes <= 0:
        return None
    weights = weights_bytes / MIB
    context = int(config.get("max_model_len") or 0) * max(1, int(config.get("max_num_seqs") or 1))
    kv = 0.0
    layers = source.get("num_layers")
    heads = source.get("num_attention_heads")
    hidden = source.get("hidden_size")
    kv_heads = source.get("num_key_value_heads")
    if (
        isinstance(layers, int)
        and isinstance(heads, int)
        and isinstance(hidden, int)
        and min(layers, heads, hidden) > 0
    ):
        shape = ModelShape(
            param_count=int(source.get("param_count") or 1),
            hidden_size=hidden,
            num_layers=layers,
            num_attention_heads=heads,
            num_key_value_heads=kv_heads if isinstance(kv_heads, int) else None,
        )
        kv = kv_cache_mb(shape, context_tokens=context, bytes_per_element=2)
    vocab = source.get("vocab_size")
    logits = LLAMACPP_UBATCH * int(vocab) * 4 / MIB if isinstance(vocab, int) else 0.0
    runtime = LLAMACPP_RUNTIME_MB + logits
    needed = (weights + kv + runtime) * VLLM_ESTIMATE_MARGIN
    return VllmEstimate(
        weights_mb=int(round(weights)),
        kv_cache_mb=int(round(kv)),
        runtime_mb=int(round(runtime)),
        needed_mb=int(math.ceil(needed)),
        total_mb=int(total_mb) if total_mb and total_mb > 0 else int(math.ceil(needed)),
        context_tokens=context,
    )


def estimate_vllm_session(
    base: BaseModelCatalog | None, config: dict[str, Any], *, total_mb: int | None
) -> VllmEstimate | None:
    """vLLM oturumunun acilabilmesi icin gereken bellek (tahmin).

    Mimari (katman, kafa, KV kafa) ya da kartin toplam bellegi bilinmiyorsa
    None: bilinmeyen bir sey iddia edilmez, pay denetlenmez. Onceden nicemli
    (yalnizca cikarim, or. NVFP4) modellerin agirligi `param_count x dtype`
    degildir; cagiran onlari buraya getirmez.
    """
    if base is None or not total_mb or total_mb <= 0:
        return None
    if not (base.param_count and base.num_layers and base.hidden_size and base.num_attention_heads):
        return None
    dtype_bytes = bytes_per_parameter(config.get("dtype"))
    weights = base.param_count * dtype_bytes / MIB
    kv_bytes = 1 if str(config.get("kv_cache_dtype") or "auto").startswith("fp8") else dtype_bytes
    shape = ModelShape(
        param_count=base.param_count,
        hidden_size=base.hidden_size,
        num_layers=base.num_layers,
        num_attention_heads=base.num_attention_heads,
        num_key_value_heads=base.num_key_value_heads,
    )
    kv = kv_cache_mb(
        shape,
        context_tokens=int(config.get("max_model_len") or 0),
        bytes_per_element=kv_bytes,
    )
    runtime = VLLM_RUNTIME_MB + weights * VLLM_WEIGHT_OVERHEAD
    needed = (weights + kv + runtime) * VLLM_ESTIMATE_MARGIN
    return VllmEstimate(
        weights_mb=int(round(weights)),
        kv_cache_mb=int(round(kv)),
        runtime_mb=int(round(runtime)),
        needed_mb=int(math.ceil(needed)),
        total_mb=int(total_mb),
        context_tokens=int(config.get("max_model_len") or 0),
    )


def assert_vllm_fraction(
    estimate: VllmEstimate, *, requested: float, explicit: bool, cap: float, label: str
) -> float:
    """Oturumun payi: yetiyorsa istenen, yetmiyorsa gereken (verilmediyse).

    Model tavan payina bile sigmiyorsa (8 GB'ta bf16 3B gibi) ya da pay elle
    verilmis ve yetmiyorsa 422; oturum kuyruga girip dakikalarca yuklenip
    dusmez. Pay elle verilmediyse (hazir ayar, ya da ayarda alan yok) gereken
    paya yukseltilir.
    """
    required = estimate.fraction
    if required > cap + 1e-9:
        raise ValidationError(
            f"'{label}' bu GPU'da oturumda sunulamaz: tahmini {estimate.needed_mb} MB gerekiyor "
            f"(agirlik {estimate.weights_mb} MB), oturumlara ayrilabilen en fazla "
            f"{int(cap * estimate.total_mb)} MB (%{round(cap * 100)}). Daha kucuk bir model "
            "secin ya da modeli GGUF olarak disa aktarip baska bir aracla calistirin.",
            code="inference_model_too_large",
            detail={
                "model": label,
                "needed_mb": estimate.needed_mb,
                "weights_mb": estimate.weights_mb,
                "cap_mb": int(cap * estimate.total_mb),
                "cap_percent": round(cap * 100),
                "total_mb": estimate.total_mb,
            },
        )
    if requested >= required - 1e-9:
        return requested
    if explicit:
        raise ValidationError(
            f"Bellek payi %{round(requested * 100)} bu model icin yetmiyor: '{label}' icin "
            f"tahmini {estimate.needed_mb} MB (agirlik {estimate.weights_mb} MB, KV onbellegi "
            f"{estimate.kv_cache_mb} MB, calisma alani {estimate.runtime_mb} MB) gerekiyor; "
            f"payi en az %{round(required * 100)} yapin.",
            code="inference_fraction_too_small",
            detail={
                "model": label,
                "requested_percent": round(requested * 100),
                "required_percent": round(required * 100),
                "required": required,
                "needed_mb": estimate.needed_mb,
                "weights_mb": estimate.weights_mb,
                "kv_cache_mb": estimate.kv_cache_mb,
                "runtime_mb": estimate.runtime_mb,
            },
        )
    return required


@dataclass(frozen=True)
class HostMemory:
    hostname: str
    total_mb: int
    available_mb: int
    swap_used_mb: int | None
    measured_at: datetime

    @property
    def reserve_mb(self) -> int:
        return max(HOST_RESERVE_MIN_MB, int(self.total_mb * HOST_RESERVE_RATIO))


async def host_memory(session: AsyncSession) -> HostMemory | None:
    """Son nabzi taze olan ve bos bellegini bildiren dugum (Mac host worker'i)."""
    nodes = (
        await session.execute(
            select(ComputeNode)
            .where(ComputeNode.last_heartbeat_at.is_not(None))
            .order_by(ComputeNode.last_heartbeat_at.desc())
        )
    ).scalars()
    now = utcnow()
    for node in nodes:
        meta = node.meta_json or {}
        available = meta.get("memory_available_mb")
        if not isinstance(available, int) or node.last_heartbeat_at is None:
            continue
        if (now - node.last_heartbeat_at).total_seconds() > MEASUREMENT_MAX_AGE_SECONDS:
            continue
        swap = meta.get("swap_used_mb")
        return HostMemory(
            hostname=node.hostname,
            total_mb=int(node.ram_total_mb or node.vram_total_mb or 0),
            available_mb=available,
            swap_used_mb=swap if isinstance(swap, int) else None,
            measured_at=node.last_heartbeat_at,
        )
    return None


async def _transformers_sessions(
    session: AsyncSession, statuses: frozenset[str]
) -> list[InferenceSession]:
    return list(
        (
            await session.execute(
                select(InferenceSession).where(
                    # Pay ayirmayan, host'ta surec olarak kosan motorlar.
                    InferenceSession.engine.in_(HOST_ENGINES),
                    InferenceSession.provider_kind == "local-process",
                    InferenceSession.status.in_(statuses),
                )
            )
        ).scalars()
    )


async def reserved_by_sessions_mb(
    session: AsyncSession, *, total_mb: int, device_index: int | None = None
) -> tuple[int, int]:
    """Su an bellek tutan oturumlarin payi (MB) ve oturum sayisi.

    vLLM oturumu bellek payini (`memory_fraction`) ayirir: pay x toplam bellek.
    Pay ayirmayan host motorlari (transformers, pooling; Mac) tahminle sayilir
    (`estimate_session_mb`). Egitim on kontrolu bunu kapasiteden duser; eskiden
    acik oturumlar yokmus gibi hesaplaniyordu (docs/security.md).

    `device_index`: yalnizca o karttaki oturumlar; `total_mb` o kartin bellegi.
    """
    from app.services.inference import RESIDENT, resident_fraction

    fraction = await resident_fraction(session, statuses=RESIDENT, device_index=device_index)
    reserved = fraction * max(0, total_mb)
    counted = select(func.count(InferenceSession.id)).where(InferenceSession.status.in_(RESIDENT))
    if device_index is not None:
        counted = counted.where(func.coalesce(InferenceSession.device_index, 0) == device_index)
    count = int((await session.execute(counted)).scalar_one() or 0)
    for record in await _transformers_sessions(session, RESIDENT):
        reserved += estimate_session_mb(record.source_json or {}, record.config_json or {}) or 0
    return int(round(reserved)), count


async def assert_host_capacity(
    session: AsyncSession, *, source: dict[str, Any], config: dict[str, Any]
) -> None:
    """Yeni transformers oturumu bellege sigmiyorsa 409 (nedeni ve sayilariyla)."""
    needed = estimate_session_mb(source, config)
    memory = await host_memory(session)
    if needed is None or memory is None:
        return
    pending = sum(
        estimate_session_mb(row.source_json or {}, row.config_json or {}) or 0
        for row in await _transformers_sessions(session, PENDING)
    )
    free_after = memory.available_mb - pending - memory.reserve_mb
    if needed > free_after:
        raise ConflictError(
            f"Bu oturum bellege sigmiyor: tahmini {needed} MB gerekiyor, olculen bos bellek "
            f"{memory.available_mb} MB (yuklenmekte olan oturumlar {pending} MB, sistem payi "
            f"{memory.reserve_mb} MB). Acik bir oturumu durdurun ya da daha kucuk bir model secin.",
            code="inference_memory_insufficient",
            detail={
                "needed_mb": needed,
                "available_mb": memory.available_mb,
                "pending_mb": pending,
                "reserve_mb": memory.reserve_mb,
            },
        )


async def capacity(session: AsyncSession, *, engine: str | None) -> dict[str, Any]:
    """Oturumlar sayfasinin kapasite ozeti: olculen ve tahmin edilen ayri."""
    from app.services import inference

    rows = list(
        (
            await session.execute(
                select(InferenceSession).where(InferenceSession.status.in_(RESIDENT))
            )
        ).scalars()
    )
    counts = {status: sum(1 for row in rows if row.status == status) for status in RESIDENT}
    sessions = [
        {
            "id": str(row.id),
            "name": row.name,
            "status": row.status,
            "engine": row.engine,
            "estimate_mb": (
                estimate_session_mb(row.source_json or {}, row.config_json or {})
                if row.engine in HOST_ENGINES
                else None
            ),
            "memory_fraction": row.memory_fraction,
        }
        for row in rows
    ]
    unified = await inference.unified_memory(session)
    memory = await host_memory(session) if engine == "transformers" else None
    return {
        "engine": engine,
        "unified_memory": unified,
        "counts": counts,
        "sessions": sessions,
        "estimated_mb": sum(item["estimate_mb"] or 0 for item in sessions),
        "reserved_fraction": round(sum(row.memory_fraction for row in rows), 4),
        "fraction_cap": inference.session_fraction_cap(unified_memory=unified),
        "host": (
            {
                "hostname": memory.hostname,
                "total_mb": memory.total_mb,
                "available_mb": memory.available_mb,
                "swap_used_mb": memory.swap_used_mb,
                "reserve_mb": memory.reserve_mb,
                "measured_at": memory.measured_at.isoformat(),
            }
            if memory
            else None
        ),
    }
