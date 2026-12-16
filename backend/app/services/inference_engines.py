"""Cikarim oturumunun motoru: vLLM ya da TensorRT-LLM (NVIDIA, local-docker).

Iki motor da OpenAI uyumlu bir sunucu acar ve bellegin bir payini tutar;
sohbet, kapasite olcumu, degerlendirme ve vekil ikisinde aynidir.

- vLLM her NVIDIA kurulumunda vardir ve LoRA adapter'ini calisirken uygular.
- TensorRT-LLM istege baglidir (`make build-inference-trtllm`; imaj dugumde
  yoksa secenek gorunmez). Tam model sunar: taban model, tam agirlikli
  checkpoint ya da birlestirilmis disa aktarim.

`auto` motoru olcumle secer: ayni model ayni agirlikla iki motorda da kapasite
olcumunden gectiyse, ikisinin de olculdugu en yuksek es zamanlilikta TensorRT-LLM
en az `TRTLLM_MIN_GAIN` kadar daha cok token urettiyse o, degilse vLLM. Olcum
yoksa vLLM. Esik olcum gurultusu icindir: canli (2026-10-13, Qwen2.5-0.5B,
8 istek) iki motor 1.355 ve 1.335 token/s, fark %1,5. Kiyaslama (2026-10-13, RTX 4060,
Qwen2.5-1.5B birlestirilmis, 8 istek): vLLM 493, TensorRT-LLM 464 token/s
(docs/benchmarks.tr.md). Blackwell'de (DGX Spark) sonuc farkli olabilir;
karar o makinedeki olcumle verilir.
"""

from __future__ import annotations

import dataclasses
import math
import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import ValidationError
from app.models.inference import InferenceBenchmark, InferenceSession
from app.schemas.inference import SessionConfig

if TYPE_CHECKING:
    from app.services.inference_capacity import VllmEstimate

VLLM = "vllm"
TRTLLM = "tensorrt-llm"
# GGUF (yerel modeller, GitHub #4): llama.cpp `llama-server`. NVIDIA'da imaj,
# Mac'te host'taki ikili. Bellek payini oran olarak almaz; ihtiyac kadar ayirir
# (agirlik + KV), oturumun payi o ihtiyactan hesaplanir.
LLAMACPP = "llama.cpp"
AUTO = "auto"
GENERATION_ENGINES = frozenset({VLLM, TRTLLM})

# Dugumun bildirdigi hazir cikarim imajlari (`ComputeNode.meta_json`).
NODE_META_IMAGES = "inference_images"
# Host worker'in (Mac, local-process) buldugu `llama-server` ikilisi; yoksa None.
NODE_META_LLAMA_SERVER = "llama_server"

# TensorRT-LLM'de karsiligi olmayan vLLM ayarlari ve varsayilanlari. Biri
# degistirilmisse TensorRT-LLM secilmez: ayar sessizce yok sayilmaz.
TRTLLM_UNSUPPORTED: dict[str, Any] = {
    "attention_backend": None,
    "moe_backend": None,
    "speculative_mtp_tokens": None,
    "load_format": "auto",
    "tool_call_parser": None,
    "enable_auto_tool_choice": False,
    "async_scheduling": False,
    "enforce_eager": False,
    "language_model_only": False,
}

# TensorRT-LLM'in secilmesi icin vLLM'den en az bu kadar hizli olmasi gerekir.
# vLLM varsayilandir (LoRA'yi da sunar); gurultu kadar fark motoru degistirmez.
TRTLLM_MIN_GAIN = 0.05

# Karar nedenleri (arayuz `inference.engineReasons.<kod>`).
REASON_REQUESTED = "requested"
REASON_ONLY_ENGINE = "only_engine"
REASON_ADAPTER = "adapter_weights"
REASON_SETTINGS = "vllm_settings"
REASON_MEASURED = "measured"
REASON_NOT_MEASURED = "not_measured"
# GGUF agirligi yalnizca llama.cpp ile sunulur (yerel modeller).
REASON_GGUF = "gguf_weights"


def kv_cache_budget_mb(estimate: VllmEstimate, fraction: float) -> float | None:
    """Payin agirlik ve calisma alanindan arta kalani (MB): KV onbellegine kalan.

    Tahmin payi (`VLLM_ESTIMATE_MARGIN`) burada da dusulur. Pay agirliga
    yetmiyorsa None (kabul zaten reddeder).
    """
    from app.services.inference_capacity import VLLM_ESTIMATE_MARGIN

    budget = fraction * estimate.total_mb / VLLM_ESTIMATE_MARGIN
    budget -= estimate.weights_mb + estimate.runtime_mb
    return budget if budget > 0 else None


def kv_cache_tokens(estimate: VllmEstimate, fraction: float) -> int | None:
    """Payin agirlik ve calisma alanindan arta kalaninin tasidigi KV token sayisi.

    vLLM payi bir oran olarak alir (`--gpu-memory-utilization`); TensorRT-LLM
    KV onbellegini bos bellegin orani ya da token sayisiyla sinirlar. Oturum
    payini asmasin diye token tavani verilir.
    """
    if estimate.kv_cache_mb <= 0 or estimate.context_tokens <= 0:
        return None
    budget = kv_cache_budget_mb(estimate, fraction)
    if budget is None:
        return None
    per_token = estimate.kv_cache_mb / estimate.context_tokens
    return int(budget / per_token)


# Birlesik bellekte KV ihtiyac kadar ayrilir: es zamanli dizi x baglam, onek
# onbellegi icin iki kat. Canli (2026-10-14, Spark): pay kadar ayrilan KV
# 0.5B'lik bir modelde ~48 GB tutuyordu; ihtiyac ~0,4 GB.
UNIFIED_KV_HEADROOM = 2.0


def kv_cache_need_mb(estimate: VllmEstimate, config: SessionConfig) -> float | None:
    """Ayarin tasiyabilecegi en buyuk KV (MB): `max_num_seqs` dizi tam boyda, iki kat."""
    if estimate.kv_cache_mb <= 0 or estimate.context_tokens <= 0:
        return None
    per_token = estimate.kv_cache_mb / estimate.context_tokens
    return per_token * config.max_num_seqs * config.max_model_len * UNIFIED_KV_HEADROOM


def unified_memory_plan(
    estimate: VllmEstimate, fraction: float, config: SessionConfig, *, explicit: bool
) -> tuple[float | None, float]:
    """Birlesik bellekte (KV MB, oturumun tutacagi pay).

    Ayrik GPU'da motorun payini doldurmasi olagandir (bellek kartindir).
    Birlesik bellekte ayni bellek egitimle ve isletim sistemiyle paylasilir:
    KV ihtiyac kadar ayrilir ve oturum yalnizca gerekeni tutar, boylece
    oturum acikken baslayan isin CUDA tavani gereksiz dusmez. Pay elle
    verildiyse (`explicit`) KV o payi doldurur: kullanicinin istegi.
    """
    from app.services.inference_capacity import FRACTION_STEP, VLLM_ESTIMATE_MARGIN

    budget = kv_cache_budget_mb(estimate, fraction)
    if budget is None:
        return None, fraction
    if explicit:
        return budget, fraction
    need = kv_cache_need_mb(estimate, config)
    kv_mb = min(budget, need) if need is not None else budget
    total = (estimate.weights_mb + estimate.runtime_mb + kv_mb) * VLLM_ESTIMATE_MARGIN
    steps = math.ceil(total / estimate.total_mb / FRACTION_STEP - 1e-9)
    reserved = round(max(1, steps) * FRACTION_STEP, 2)
    return kv_mb, min(fraction, reserved)


# TensorRT-LLM agirliklari once CPU bellegine yukler (safetensors tamami), sonra
# GPU'ya tasir. Canli (2026-10-13, RTX 4060, Qwen2.5-1.5B): agirliklardan once
# ana surec ~1,0 GB, MPI iscisi ~1,6 GB; 4.126 MB sinirla isci 2,88 GB'lik
# dosyayi yuklerken OOMKilled oldu.
TRTLLM_HOST_BASE_MB = 2700


def trtllm_host_mb(source: dict[str, Any], config: SessionConfig) -> int | None:
    """TensorRT-LLM oturumunun yuklenirken istedigi host RAM (MB); bilinmiyorsa None."""
    from app.services.inference_capacity import MIB, bytes_per_parameter

    params = source.get("param_count")
    if not isinstance(params, int | float) or isinstance(params, bool) or params <= 0:
        return None
    weights = params * bytes_per_parameter(config.dtype) / MIB
    return int(TRTLLM_HOST_BASE_MB + weights)


def engine_image(engine: str) -> str:
    if engine == TRTLLM:
        return settings.inference_trtllm_image
    if engine == LLAMACPP:
        return settings.inference_llamacpp_image
    return settings.inference_vllm_image


def present_engines(images: list[str] | None) -> list[str]:
    """Dugumun bildirdigi imajlara gore kullanilabilen uretim motorlari."""
    engines = [VLLM]
    present = set(images or [])
    if settings.inference_trtllm_image in present:
        engines.append(TRTLLM)
    if settings.inference_llamacpp_image in present:
        engines.append(LLAMACPP)
    return engines


async def available_engines(session: AsyncSession) -> list[str]:
    """Bu kurulumda metin ureten oturumun acilabilecegi motorlar."""
    from app.services import inference, nodes

    engine = inference.engine_for(settings.compute_provider)
    if engine is None:
        return []
    node = await nodes.current_node(session)
    meta = getattr(node, "meta_json", None) or {}
    if engine != VLLM:
        # Mac: transformers her zaman; GGUF icin host'ta llama-server bulunduysa.
        return [engine, LLAMACPP] if meta.get(NODE_META_LLAMA_SERVER) else [engine]
    images = meta.get(NODE_META_IMAGES)
    return present_engines(images if isinstance(images, list) else None)


def unsupported_settings(config: SessionConfig) -> list[str]:
    """TensorRT-LLM'de uygulanamayan, varsayilanindan degistirilmis ayarlar."""
    return [
        name for name, default in TRTLLM_UNSUPPORTED.items() if getattr(config, name) != default
    ]


def serves_full_model(source: dict[str, Any]) -> bool:
    """Kaynak tam model mi (TensorRT-LLM yalnizca bunu sunar)."""
    if source.get("pooling_mode"):
        return False
    if source.get("kind") == "base_model":
        return True
    return source.get("weights") in {"merged", "full"}


@dataclasses.dataclass(frozen=True, slots=True)
class EngineDecision:
    engine: str
    requested: str
    reason: str
    # Motor basina olculen en iyi verim: {"vllm": {"tok_s", "concurrency"}, ...}
    measured: dict[str, dict[str, Any]] = dataclasses.field(default_factory=dict)
    compared_at: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "engine": self.engine,
            "reason": self.reason,
            "measured": self.measured,
            "compared_at": self.compared_at,
        }


def _level_throughput(results: dict[str, Any]) -> dict[int, float]:
    """Olcumun seviye basina toplam cikti verimi (yalnizca basarili istekli seviyeler)."""
    found: dict[int, float] = {}
    for level in (results or {}).get("levels") or []:
        try:
            concurrency = int(level["concurrency"])
            rate = float(level.get("output_tok_s_total") or 0.0)
        except (KeyError, TypeError, ValueError):
            continue
        if int(level.get("succeeded") or 0) > 0 and rate > 0:
            found[concurrency] = max(found.get(concurrency, 0.0), rate)
    return found


async def measured_throughput(
    session: AsyncSession,
    *,
    base_model_id: uuid.UUID | None,
    model_version_id: uuid.UUID | None,
    weights: str | None,
) -> dict[str, dict[int, float]]:
    """Ayni modelin (ve ayni agirligin) motor basina, seviye basina en iyi verimi."""
    stmt = (
        select(
            InferenceSession.engine, InferenceSession.source_json, InferenceBenchmark.results_json
        )
        .join(InferenceSession, InferenceSession.id == InferenceBenchmark.session_id)
        .where(
            InferenceBenchmark.status == "completed",
            InferenceSession.engine.in_(GENERATION_ENGINES),
        )
    )
    if model_version_id is not None:
        stmt = stmt.where(InferenceSession.model_version_id == model_version_id)
    elif base_model_id is not None:
        stmt = stmt.where(
            InferenceSession.base_model_id == base_model_id,
            InferenceSession.model_version_id.is_(None),
        )
    else:
        return {}
    by_engine: dict[str, dict[int, float]] = {}
    for engine, source, results in (await session.execute(stmt)).all():
        if model_version_id is not None and (source or {}).get("weights") != weights:
            continue
        levels = by_engine.setdefault(str(engine), {})
        for concurrency, rate in _level_throughput(results).items():
            levels[concurrency] = max(levels.get(concurrency, 0.0), rate)
    return {engine: levels for engine, levels in by_engine.items() if levels}


def compare(measured: dict[str, dict[int, float]]) -> tuple[str, int | None]:
    """Iki motorun da olculdugu en yuksek es zamanlilikta karar; olcum yoksa vLLM.

    TensorRT-LLM yalnizca `TRTLLM_MIN_GAIN` kadar hizliysa secilir.
    """
    common = set(measured.get(VLLM, {})) & set(measured.get(TRTLLM, {}))
    if not common:
        return VLLM, None
    level = max(common)
    faster = measured[TRTLLM][level] >= measured[VLLM][level] * (1 + TRTLLM_MIN_GAIN)
    return (TRTLLM if faster else VLLM), level


def _summary(measured: dict[str, dict[int, float]]) -> dict[str, dict[str, Any]]:
    """Karar kaydina yazilan ozet: motor basina en yuksek seviyedeki verim."""
    out: dict[str, dict[str, Any]] = {}
    for engine, levels in measured.items():
        top = max(levels)
        out[engine] = {"concurrency": top, "tok_s": round(levels[top], 1)}
    return out


async def choose(
    session: AsyncSession,
    *,
    requested: str,
    source: dict[str, Any],
    config: SessionConfig,
    base_model_id: uuid.UUID | None,
    model_version_id: uuid.UUID | None,
) -> EngineDecision:
    """Metin ureten oturumun motoru. Uygulanamayan acik secim 422."""
    available = await available_engines(session)
    if requested == VLLM:
        return EngineDecision(VLLM, requested, REASON_REQUESTED)
    if requested == TRTLLM:
        if TRTLLM not in available:
            raise ValidationError(
                "TensorRT-LLM bu kurulumda yok: imaji GPU dugumunde derleyin "
                "(make build-inference-trtllm) ya da vLLM secin.",
                code="inference_engine_unavailable",
                detail={"engine": TRTLLM, "available": available},
            )
        if not serves_full_model(source):
            raise ValidationError(
                "TensorRT-LLM tam model sunar; bu versiyon taban + LoRA adapter'i ile "
                "aciliyor. Versiyonun birlestirilmis disa aktarimini alin ya da vLLM secin.",
                code="inference_engine_needs_full_model",
            )
        unsupported = unsupported_settings(config)
        if unsupported:
            raise ValidationError(
                "Bu ayarlarin TensorRT-LLM'de karsiligi yok: "
                f"{', '.join(unsupported)}. Varsayilana alin ya da vLLM secin.",
                code="inference_engine_setting_unsupported",
                detail={"fields": unsupported},
            )
        return EngineDecision(TRTLLM, requested, REASON_REQUESTED)

    if TRTLLM not in available:
        return EngineDecision(VLLM, AUTO, REASON_ONLY_ENGINE)
    if not serves_full_model(source):
        return EngineDecision(VLLM, AUTO, REASON_ADAPTER)
    if unsupported_settings(config):
        return EngineDecision(VLLM, AUTO, REASON_SETTINGS)
    measured = await measured_throughput(
        session,
        base_model_id=base_model_id,
        model_version_id=model_version_id,
        weights=source.get("weights"),
    )
    winner, level = compare(measured)
    if level is None:
        return EngineDecision(VLLM, AUTO, REASON_NOT_MEASURED, _summary(measured))
    summary = {
        engine: {"concurrency": level, "tok_s": round(measured[engine][level], 1)}
        for engine in (VLLM, TRTLLM)
    }
    return EngineDecision(winner, AUTO, REASON_MEASURED, summary, level)
