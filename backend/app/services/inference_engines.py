"""Engine of an inference session: vLLM or TensorRT-LLM (NVIDIA, local-docker).

Both engines open an OpenAI-compatible server and hold a share of memory; chat,
capacity measurement, evaluation and the proxy work the same on both.

- vLLM exists on every NVIDIA install and applies a LoRA adapter at runtime.
- TensorRT-LLM is optional (`make build-inference-trtllm`; if the image is not on
  the node the option is hidden). It serves full models: a base model, a
  full-weight checkpoint or a merged export.

`auto` picks the engine by measurement: if the same model with the same weights
passed a capacity measurement on both engines, and at the highest concurrency
measured on both TensorRT-LLM produced at least `TRTLLM_MIN_GAIN` more tokens, it
is picked; otherwise vLLM. Without a measurement, vLLM. The threshold is for
measurement noise: live (2026-10-13, Qwen2.5-0.5B, 8 requests) the two engines did
1,355 and 1,335 tokens/s, a 1.5% gap. Benchmark (2026-10-13, RTX 4060,
Qwen2.5-1.5B merged, 8 requests): vLLM 493, TensorRT-LLM 464 tokens/s
(docs/benchmarks.tr.md). On Blackwell (DGX Spark) the result may differ;
the decision is made by measurement on that machine.
"""

from __future__ import annotations

import dataclasses
import math
import uuid
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from sqlalchemy import Row, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import ValidationError
from app.models.inference import InferenceBenchmark, InferenceSession
from app.schemas.inference import SessionConfig

if TYPE_CHECKING:
    from app.services.inference_capacity import VllmEstimate

VLLM = "vllm"
TRTLLM = "tensorrt-llm"
# GGUF (local models, GitHub #4): llama.cpp `llama-server`. An image on NVIDIA,
# the host binary on a Mac. It does not take the memory share as a fraction; it
# reserves what it needs (weights + KV), and the session's share is computed from that.
LLAMACPP = "llama.cpp"
AUTO = "auto"
GENERATION_ENGINES = frozenset({VLLM, TRTLLM})

# Ready-made inference images reported by the node (`ComputeNode.meta_json`).
NODE_META_IMAGES = "inference_images"
# `llama-server` binary found by the host worker (Mac, local-process); otherwise None.
NODE_META_LLAMA_SERVER = "llama_server"

# vLLM settings with no TensorRT-LLM equivalent, and their defaults. If one was
# changed, TensorRT-LLM is not picked: a setting is not silently ignored.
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

# Generation engines that can load a family of the new generation (the catalog's
# `family`, the config's `model_type`). Families not listed load on both, as before.
# These entered the catalog inference-only (services/hf_import,
# `INFERENCE_ONLY_LANGUAGE_MODELS`). The model registry of the pinned vLLM
# (VLLM_BASE_IMAGE in the Makefile, v0.28.0) has Gemma 4
# (`Gemma4ForConditionalGeneration`, `Gemma4UnifiedForConditionalGeneration`) and
# Muse Glimmer (`MuseGlimmerForConditionalGeneration`, loaded as its language model),
# but not Qwen4, which came later. TensorRT-LLM was not run with any of them. llama.cpp
# opens all four from GGUF.
FAMILY_GENERATION_ENGINES: dict[str, frozenset[str]] = {
    "gemma4": frozenset({VLLM}),
    "gemma4_unified": frozenset({VLLM}),
    "muse_glimmer": frozenset({VLLM}),
    "qwen4_moe": frozenset(),
}


def assert_engine_loads(engine: str, source: dict[str, Any]) -> None:
    """422 when the session's generation engine cannot load the model's architecture.

    Without this check the session started, the engine failed while loading the model
    and the user saw only a failed session. The way out is llama.cpp: convert the model
    to GGUF, add the file to the catalog as a local model and open that.
    """
    family = str(source.get("family") or "")
    engines = FAMILY_GENERATION_ENGINES.get(family)
    if engines is None or engine in engines:
        return
    names = {VLLM: "vLLM", TRTLLM: "TensorRT-LLM"}
    supported = ", ".join(names[name] for name in sorted(engines))
    raise ValidationError(
        f"{names.get(engine, engine)} in this release cannot load the '{family}' "
        "architecture"
        + (f"; choose {supported}" if supported else "")
        + ". To serve it with llama.cpp, convert it to GGUF (Exports, GGUF from a base "
        "model), add the GGUF to the catalog as a local model and open that.",
        code="inference_engine_architecture",
        detail={"engine": engine, "family": family, "engines": sorted(engines)},
    )


# TensorRT-LLM must be at least this much faster than vLLM to be picked.
# vLLM is the default (it also serves LoRA); a gap within noise does not switch engines.
TRTLLM_MIN_GAIN = 0.05

# Decision reasons (UI `inference.engineReasons.<code>`).
REASON_REQUESTED = "requested"
REASON_ONLY_ENGINE = "only_engine"
REASON_ADAPTER = "adapter_weights"
REASON_SETTINGS = "vllm_settings"
REASON_MEASURED = "measured"
REASON_NOT_MEASURED = "not_measured"
# GGUF weights are served only with llama.cpp (local models).
REASON_GGUF = "gguf_weights"


def kv_cache_budget_mb(estimate: VllmEstimate, fraction: float) -> float | None:
    """What is left of the share after weights and workspace (MB): what remains for KV.

    The estimation margin (`VLLM_ESTIMATE_MARGIN`) is subtracted here too. None if
    the share is not enough for the weights (admission rejects it anyway).
    """
    from app.services.inference_capacity import VLLM_ESTIMATE_MARGIN

    budget = fraction * estimate.total_mb / VLLM_ESTIMATE_MARGIN
    budget -= estimate.weights_mb + estimate.runtime_mb
    return budget if budget > 0 else None


def kv_cache_tokens(estimate: VllmEstimate, fraction: float) -> int | None:
    """KV token count that fits in what is left of the share after weights and workspace.

    vLLM takes the share as a fraction (`--gpu-memory-utilization`); TensorRT-LLM
    limits the KV cache by a fraction of free memory or a token count. A token cap
    is given so the session does not exceed its share.
    """
    if estimate.kv_cache_mb <= 0 or estimate.context_tokens <= 0:
        return None
    budget = kv_cache_budget_mb(estimate, fraction)
    if budget is None:
        return None
    per_token = estimate.kv_cache_mb / estimate.context_tokens
    return int(budget / per_token)


# On unified memory KV is reserved only as needed: concurrent sequences x context,
# doubled for the prefix cache. Live (2026-10-14, Spark): KV reserved to fill the
# share held ~48 GB for a 0.5B model; the need was ~0.4 GB.
UNIFIED_KV_HEADROOM = 2.0


def kv_cache_need_mb(estimate: VllmEstimate, config: SessionConfig) -> float | None:
    """Largest KV (MB) the settings can carry: `max_num_seqs` full-length sequences, doubled."""
    if estimate.kv_cache_mb <= 0 or estimate.context_tokens <= 0:
        return None
    per_token = estimate.kv_cache_mb / estimate.context_tokens
    return per_token * config.max_num_seqs * config.max_model_len * UNIFIED_KV_HEADROOM


def unified_memory_plan(
    estimate: VllmEstimate, fraction: float, config: SessionConfig, *, explicit: bool
) -> tuple[float | None, float]:
    """On unified memory (KV MB, share the session will hold).

    On a discrete GPU it is normal for the engine to fill its share (the memory is
    the card's). On unified memory the same memory is shared with training and the
    operating system: KV is reserved only as needed and the session holds only what
    it needs, so the CUDA cap of a job started while the session is open does not
    drop needlessly. If the share was given manually (`explicit`) KV fills that
    share: it is what the user asked for.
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


# TensorRT-LLM first loads the weights into CPU memory (all safetensors), then
# moves them to the GPU. Live (2026-10-13, RTX 4060, Qwen2.5-1.5B): before the
# weights the main process took ~1.0 GB and the MPI worker ~1.6 GB; with a 4,126 MB
# limit the worker was OOMKilled while loading the 2.88 GB file.
TRTLLM_HOST_BASE_MB = 2700


def trtllm_host_mb(source: dict[str, Any], config: SessionConfig) -> int | None:
    """Host RAM (MB) a TensorRT-LLM session asks for while loading; None if unknown."""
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
    """Generation engines usable given the images the node reports."""
    engines = [VLLM]
    present = set(images or [])
    if settings.inference_trtllm_image in present:
        engines.append(TRTLLM)
    if settings.inference_llamacpp_image in present:
        engines.append(LLAMACPP)
    return engines


async def available_engines(session: AsyncSession) -> list[str]:
    """Engines on which a text-generating session can be opened in this install."""
    from app.services import inference, nodes

    engine = inference.engine_for(settings.compute_provider)
    if engine is None:
        return []
    node = await nodes.current_node(session)
    meta = getattr(node, "meta_json", None) or {}
    if engine != VLLM:
        # Mac: transformers always; for GGUF, if llama-server was found on the host.
        return [engine, LLAMACPP] if meta.get(NODE_META_LLAMA_SERVER) else [engine]
    images = meta.get(NODE_META_IMAGES)
    return present_engines(images if isinstance(images, list) else None)


def unsupported_settings(config: SessionConfig) -> list[str]:
    """Settings changed from their defaults that TensorRT-LLM cannot apply."""
    return [
        name for name, default in TRTLLM_UNSUPPORTED.items() if getattr(config, name) != default
    ]


def serves_full_model(source: dict[str, Any]) -> bool:
    """Is the source a full model (TensorRT-LLM serves only this)."""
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
    # Best measured throughput per engine: {"vllm": {"tok_s", "concurrency"}, ...}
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
    """Total output throughput per level of a measurement (only levels with successful requests)."""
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
    """Best throughput per engine and per level for the same model (and the same weights)."""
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
    rows: Sequence[Row[str, dict[str, Any], dict[str, Any]]] = (await session.execute(stmt)).all()
    by_engine: dict[str, dict[int, float]] = {}
    for engine, source, results in rows:
        if model_version_id is not None and (source or {}).get("weights") != weights:
            continue
        levels = by_engine.setdefault(str(engine), {})
        for concurrency, rate in _level_throughput(results).items():
            levels[concurrency] = max(levels.get(concurrency, 0.0), rate)
    return {engine: levels for engine, levels in by_engine.items() if levels}


def compare(measured: dict[str, dict[int, float]]) -> tuple[str, int | None]:
    """Decision at the highest concurrency measured on both engines; vLLM if not measured.

    TensorRT-LLM is picked only if it is `TRTLLM_MIN_GAIN` faster.
    """
    common = set(measured.get(VLLM, {})) & set(measured.get(TRTLLM, {}))
    if not common:
        return VLLM, None
    level = max(common)
    faster = measured[TRTLLM][level] >= measured[VLLM][level] * (1 + TRTLLM_MIN_GAIN)
    return (TRTLLM if faster else VLLM), level


def _summary(measured: dict[str, dict[int, float]]) -> dict[str, dict[str, Any]]:
    """Summary written to the decision record: throughput at the highest level per engine."""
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
    """Engine of a text-generating session. An explicit choice that cannot apply is 422."""
    available = await available_engines(session)
    if requested == VLLM:
        return EngineDecision(VLLM, requested, REASON_REQUESTED)
    if requested == TRTLLM:
        if TRTLLM not in available:
            raise ValidationError(
                "TensorRT-LLM is not available in this installation: build the image on the GPU "
                "node (make build-inference-trtllm) or choose vLLM.",
                code="inference_engine_unavailable",
                detail={"engine": TRTLLM, "available": available},
            )
        if not serves_full_model(source):
            raise ValidationError(
                "TensorRT-LLM serves full models; this version opens as a base model + LoRA "
                "adapter. Run a merged export of the version or choose vLLM.",
                code="inference_engine_needs_full_model",
            )
        unsupported = unsupported_settings(config)
        if unsupported:
            raise ValidationError(
                "These settings have no TensorRT-LLM equivalent: "
                f"{', '.join(unsupported)}. Reset them to the default or choose vLLM.",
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
