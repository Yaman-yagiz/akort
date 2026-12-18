"""Memory capacity of inference sessions.

vLLM sessions reserve a SHARE of memory and the total share is checked
(`services/inference.py`); whether the share is enough for the model is estimated
here (`estimate_vllm_session`). The transformers engine (Apple Silicon,
`local-process`) reserves no share: each session is a separate process and a full
copy of the model. So on a Mac the number of sessions was never checked. Live
(2026-10-04): three 1.5B sessions, Docker and other apps together pushed swap to
18.5 GB of 19.5 GB; generation slowed from 7 s per request to minutes.

Admission rule: the new session's ESTIMATED need + the estimate of sessions not
yet loaded + a margin (operating system, Docker, apps) cannot exceed the measured
free memory. Free memory is measured in the GPU worker's heartbeat (15 s). If there
is no measurement or it is stale, no check is made - nothing unknown is claimed -
and the capacity summary says "not measured".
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
# On top of the weights: CUDA/MPS workspace, KV cache, tokenizer and the
# Python process. An estimate; used together with measured free memory.
WEIGHT_OVERHEAD = 1.3
RUNTIME_MB = 768
# Margin left for the operating system, Docker and the user's apps.
HOST_RESERVE_MIN_MB = 4096
HOST_RESERVE_RATIO = 0.1
# No decision is made with a measurement older than this (heartbeat every 15 s).
MEASUREMENT_MAX_AGE_SECONDS = 120

# Engines that run as a process on the host and reserve no memory share.
HOST_ENGINES = frozenset({"transformers", "pooling"})

# Sessions whose memory is not yet reflected in the MEASURED value: queued or loading.
PENDING = frozenset({"queued", "starting"})
RESIDENT = frozenset({"queued", "starting", "ready", "stopping"})


def bytes_per_parameter(dtype: str | None) -> int:
    return 4 if (dtype or "auto") == "float32" else 2


def estimate_session_mb(source: dict[str, Any], config: dict[str, Any]) -> int | None:
    """Estimated memory (MB) of a host session that reserves no share; None if unknown.

    transformers: parameters x dtype. GGUF (llama.cpp on a Mac): file size + KV.
    """
    if source.get("weights_format") == "gguf":
        estimate = estimate_llamacpp_session(source, config, total_mb=None)
        return estimate.needed_mb if estimate is not None else None
    params = source.get("param_count")
    if not isinstance(params, int | float) or params <= 0:
        return None
    weights = params * bytes_per_parameter(config.get("dtype")) / MIB
    return int(weights * WEIGHT_OVERHEAD + RUNTIME_MB)


# --- vLLM session: is the requested share enough for the model ------------------------
#
# vLLM first reserves the weights and the workspace (CUDA context, torch.compile/
# CUDA graphs, profiling peak) from the `gpu_memory_utilization x total memory`
# budget; the rest is the KV cache. If the KV cannot hold `max_model_len` tokens
# of at least one request the engine does not start ("No available memory for the
# cache blocks"). The share was not checked: live (2026-10-08, RTX 4060 8 GB)
# Qwen2.5-1.5B with a 0.4 share loaded for ~70 s and crashed (weights 2.98 GiB,
# -0.87 GiB left for KV).
#
# Calibration (vLLM 0.28, RTX 4060, session logs): usage other than weights and KV
# is 0.74 GiB for Qwen2.5-0.5B (weights 0.93 GiB), 1.1-1.2 GiB for 1.5B
# (weights 2.98 GiB); about 576 MB + 20% of the weights. A LoRA adapter
# (r=16) adds ~40 MB. 10% on top of the total for estimation error.
VLLM_RUNTIME_MB = 576
VLLM_WEIGHT_OVERHEAD = 0.2
VLLM_ESTIMATE_MARGIN = 1.1
# Step of the form slider; the required share is rounded up to this step.
FRACTION_STEP = 0.05


@dataclass(frozen=True)
class VllmEstimate:
    weights_mb: int
    kv_cache_mb: int
    runtime_mb: int
    needed_mb: int
    total_mb: int
    # Context the KV cache is computed for (single sequence, `max_model_len`).
    context_tokens: int = 0

    @property
    def fraction(self) -> float:
        """Smallest required share, rounded up to the `FRACTION_STEP` step."""
        steps = math.ceil(self.needed_mb / self.total_mb / FRACTION_STEP - 1e-9)
        return round(steps * FRACTION_STEP, 2)


# --- llama.cpp session (GGUF, local models) ------------------------------------------
#
# llama.cpp does not take memory as a fraction; it reserves what it needs: the GGUF
# file as is (bytes/parameter of quantized weights is not fixed, the file size is
# exact), the f16 KV cache and the workspace (CUDA/Metal context + compute buffer;
# logit buffer `ubatch x vocab x 4 bytes`). So that each sequence can carry
# `max_model_len` tokens, the total context is `max_model_len x max_num_seqs`
# (services/inference.llamacpp_args). The share uses the same margin as vLLM's.
LLAMACPP_RUNTIME_MB = 768
LLAMACPP_UBATCH = 512


def estimate_llamacpp_session(
    source: dict[str, Any], config: dict[str, Any], *, total_mb: int | None
) -> VllmEstimate | None:
    """Memory of a GGUF session (estimate); None if the file size is unknown.

    If the architecture (layers, heads, KV heads) is missing, KV is not computed;
    only weights and workspace are counted. In hybrid models with linear attention
    layers (Qwen3.5) KV is written for every layer, so the estimate errs upward.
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
        weights_mb=round(weights),
        kv_cache_mb=round(kv),
        runtime_mb=round(runtime),
        needed_mb=math.ceil(needed),
        total_mb=int(total_mb) if total_mb and total_mb > 0 else math.ceil(needed),
        context_tokens=context,
    )


def estimate_vllm_session(
    base: BaseModelCatalog | None, config: dict[str, Any], *, total_mb: int | None
) -> VllmEstimate | None:
    """Memory needed to open a vLLM session (estimate).

    None if the architecture (layers, heads, KV heads) or the card's total memory is
    unknown: nothing unknown is claimed, the share is not checked. The weight size
    of pre-quantized (inference-only, e.g. NVFP4) models is not
    `param_count x dtype`; the caller does not bring them here.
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
        weights_mb=round(weights),
        kv_cache_mb=round(kv),
        runtime_mb=round(runtime),
        needed_mb=math.ceil(needed),
        total_mb=int(total_mb),
        context_tokens=int(config.get("max_model_len") or 0),
    )


def assert_vllm_fraction(
    estimate: VllmEstimate, *, requested: float, explicit: bool, cap: float, label: str
) -> float:
    """The session's share: the requested one if enough, else the required one (if not given).

    422 if the model does not fit even at the cap share (like bf16 3B on 8 GB) or the
    share was given manually and is not enough; the session does not queue, load for
    minutes and crash. If the share was not given manually (preset, or no field in
    the settings) it is raised to the required share.
    """
    required = estimate.fraction
    if required > cap + 1e-9:
        raise ValidationError(
            f"'{label}' cannot be served in a session on this GPU: an estimated "
            f"{estimate.needed_mb} MB is needed (weights {estimate.weights_mb} MB); sessions can "
            f"be given at most {int(cap * estimate.total_mb)} MB ({round(cap * 100)}%). Choose a "
            "smaller model, or export the model as GGUF and run it with another tool.",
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
            f"A memory share of {round(requested * 100)}% is not enough for this model: "
            f"'{label}' needs an estimated {estimate.needed_mb} MB (weights "
            f"{estimate.weights_mb} MB, KV cache {estimate.kv_cache_mb} MB, workspace "
            f"{estimate.runtime_mb} MB); set the share to at least {round(required * 100)}%.",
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
    """Node whose last heartbeat is fresh and reports its free memory (Mac host worker)."""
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
                    # Engines that reserve no share and run as a process on the host.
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
    """Share (MB) of sessions that hold memory right now, and the session count.

    A vLLM session reserves its memory share (`memory_fraction`): share x total
    memory. Host engines that reserve no share (transformers, pooling; Mac) are
    counted by estimate (`estimate_session_mb`). The training pre-check subtracts this
    from capacity; it used to compute as if open sessions did not exist
    (docs/security.md).

    `device_index`: only sessions on that card; `total_mb` is that card's memory.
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
    return round(reserved), count


async def assert_host_capacity(
    session: AsyncSession, *, source: dict[str, Any], config: dict[str, Any]
) -> None:
    """409 (with reason and numbers) if a new transformers session does not fit in memory."""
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
            f"This session does not fit in memory: an estimated {needed} MB is needed, measured "
            f"free memory is {memory.available_mb} MB (sessions loading {pending} MB, system "
            f"reserve {memory.reserve_mb} MB). Stop an open session or choose a smaller model.",
            code="inference_memory_insufficient",
            detail={
                "needed_mb": needed,
                "available_mb": memory.available_mb,
                "pending_mb": pending,
                "reserve_mb": memory.reserve_mb,
            },
        )


async def capacity(session: AsyncSession, *, engine: str | None) -> dict[str, Any]:
    """Capacity summary for the sessions page: measured and estimated kept apart."""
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
