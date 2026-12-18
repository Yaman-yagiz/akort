"""Updating the compute node record from provider info.

Why a separate module: the node is updated on two separate paths - when
training starts (`runner._ensure_node`) and in the heartbeat task
(`tasks.node_heartbeat`). Both copied the fields by hand and both
SKIPPED the `backend`, `unified_memory`, `platform` fields. The result:
on an Apple Silicon machine the node stayed `backend='cuda'` (the column
default) and the availability of bitsandbytes was judged wrongly.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import desc, select, true
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.compute.base import NodeInfo
from app.models.infra import ComputeNode
from app.models.training import GpuTelemetry


def apply_node_info(node: ComputeNode, info: NodeInfo) -> ComputeNode:
    """Writes everything the provider reports to the node."""
    node.gpu_model = info.gpu_model
    node.gpu_count = info.gpu_count
    node.vram_total_mb = info.vram_total_mb
    node.cpu_cores = info.cpu_cores
    node.ram_total_mb = info.ram_total_mb
    node.driver_version = info.driver_version
    node.cuda_version = info.cuda_version

    meta = info.meta or {}
    # If the provider does not report it, the current value is kept: the `local-docker`
    # and `mock` backends do not report it and the CUDA assumption is right for them.
    backend = str(meta.get("backend") or "").strip().lower()
    if backend:
        node.backend = backend
    if "unified_memory" in meta:
        node.unified_memory = bool(meta["unified_memory"])
    platform = meta.get("platform")
    if platform:
        node.platform = str(platform)[:160]
    # Capabilities read by services that make decisions (training backend choice):
    # compute capability and ready-made Unsloth images. An unreported key is
    # kept; a reported one (empty list included) is replaced by the new value.
    persisted = {key: meta[key] for key in NODE_META_KEYS if key in meta}
    if persisted:
        node.meta_json = {**(node.meta_json or {}), **persisted}
    return node


# Provider info written to `ComputeNode.meta_json`.
NODE_META_KEYS = (
    "compute_capability",
    "unsloth_images",
    "inference_images",
    "memory_source",
    # Current free memory and swap usage of the host (refreshed on heartbeat).
    "memory_available_mb",
    "swap_used_mb",
    # Inventory and live measurement of the cards (services/gpu_devices).
    "devices",
    # llama-server on the host (Mac, local-process): a GGUF session is offered only when
    # this is reported (services/inference_engines.NODE_META_LLAMA_SERVER).
    "llama_server",
)


# bitsandbytes depends on CUDA kernels. This info is needed on THREE separate
# paths: capacity calculation, training preflight and evaluation. The first two
# kept their own copy, the third DID NOT CHECK AT ALL - on Apple Silicon
# evaluation with the default configuration (`4bit-nf4`) failed every time
# with `PackageNotFoundError`. This is the single source.
BITSANDBYTES_QUANTIZATIONS = frozenset({"4bit-nf4", "4bit-fp4", "8bit"})

# Backends where bitsandbytes' compiled kernels exist.
BITSANDBYTES_BACKENDS = frozenset({"cuda", "rocm"})


def needs_bitsandbytes(config: dict[str, Any]) -> list[str]:
    """Fields in the configuration that require bitsandbytes."""
    fields: list[str] = []
    if str(config.get("quantization") or "") in BITSANDBYTES_QUANTIZATIONS:
        fields.append("quantization")
    optimizer = str(config.get("optim") or "")
    if optimizer.startswith("paged_") or "8bit" in optimizer:
        fields.append("optim")
    return fields


def supports_bitsandbytes(node: Any | None) -> bool:
    """If the node is unknown it is NOT BLOCKED: a job is not rejected on a guess."""
    if node is None:
        return True
    return str(getattr(node, "backend", "") or "") in BITSANDBYTES_BACKENDS


async def current_node(session: AsyncSession) -> Any | None:
    """The node that ACTUALLY takes jobs in this install. None otherwise; no guess is made."""
    from sqlalchemy import desc, select

    from app.core.config import settings
    from app.models.infra import ComputeNode, ComputeProviderRecord

    return (
        await session.execute(
            select(ComputeNode)
            .join(ComputeProviderRecord, ComputeProviderRecord.id == ComputeNode.provider_id)
            .where(ComputeProviderRecord.kind == settings.compute_provider)
            .where(ComputeNode.last_heartbeat_at.is_not(None))
            .order_by(desc(ComputeNode.last_heartbeat_at))
            .limit(1)
        )
    ).scalar_one_or_none()


async def latest_telemetry_by_node(
    session: AsyncSession, node_ids: list[uuid.UUID], *, since: datetime | None = None
) -> dict[uuid.UUID, GpuTelemetry]:
    """Latest telemetry sample of each node, in a SINGLE query.

    LATERAL instead of a separate query per node (N+1): the `(node_id, ts)` index
    reads a single row backwards for each node. (DISTINCT ON would scan ALL of the
    node's samples here.) If `since` is given, older samples are not counted.
    """
    if not node_ids:
        return {}
    inner = select(GpuTelemetry).where(GpuTelemetry.node_id == ComputeNode.id)
    if since is not None:
        inner = inner.where(GpuTelemetry.ts >= since)
    latest = inner.order_by(desc(GpuTelemetry.ts)).limit(1).lateral()
    sample = aliased(GpuTelemetry, latest)
    rows = (
        await session.execute(
            select(sample)
            .select_from(ComputeNode)
            .join(latest, true())
            .where(ComputeNode.id.in_(node_ids))
        )
    ).scalars()
    return {row.node_id: row for row in rows}
