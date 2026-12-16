"""Hesaplama dugumu kaydinin saglayici bilgisinden guncellenmesi.

Neden ayri bir modul: dugum iki ayri yoldan guncelleniyor - egitim
baslarken (`runner._ensure_node`) ve nabiz gorevinde
(`tasks.node_heartbeat`). Ikisi de alanlari elle kopyaliyordu ve ikisi de
`backend`, `unified_memory`, `platform` alanlarini ATLIYORDU. Sonucu:
Apple Silicon bir makinede dugum `backend='cuda'` olarak kaliyor (sutunun
varsayilani) ve bitsandbytes'in kullanilabilirligi yanlis degerlendiriliyor.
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
    """Saglayicinin bildirdigi her seyi dugume yazar."""
    node.gpu_model = info.gpu_model
    node.gpu_count = info.gpu_count
    node.vram_total_mb = info.vram_total_mb
    node.cpu_cores = info.cpu_cores
    node.ram_total_mb = info.ram_total_mb
    node.driver_version = info.driver_version
    node.cuda_version = info.cuda_version

    meta = info.meta or {}
    # Saglayici bildirmiyorsa mevcut deger korunur: `local-docker` ve
    # `mock` arka ucu bildirmez ve CUDA varsayimi onlar icin dogrudur.
    backend = str(meta.get("backend") or "").strip().lower()
    if backend:
        node.backend = backend
    if "unified_memory" in meta:
        node.unified_memory = bool(meta["unified_memory"])
    platform = meta.get("platform")
    if platform:
        node.platform = str(platform)[:160]
    # Karar veren servislerin okudugu yetenekler (egitim arka ucu secimi):
    # hesaplama yetenegi ve hazir Unsloth imajlari. Bildirilmeyen anahtar
    # korunur; bildirilen (bos liste dahil) yenisiyle degisir.
    persisted = {key: meta[key] for key in NODE_META_KEYS if key in meta}
    if persisted:
        node.meta_json = {**(node.meta_json or {}), **persisted}
    return node


# `ComputeNode.meta_json`a yazilan saglayici bilgisi.
NODE_META_KEYS = (
    "compute_capability",
    "unsloth_images",
    "inference_images",
    "memory_source",
    # Host'un o anki bos bellegi ve takas kullanimi (nabizda tazelenir).
    "memory_available_mb",
    "swap_used_mb",
    # Kartlarin envanteri ve anlik olcumu (services/gpu_devices).
    "devices",
    # Host'taki llama-server (Mac, local-process): GGUF oturumu yalnizca bu
    # bildirilince sunulur (services/inference_engines.NODE_META_LLAMA_SERVER).
    "llama_server",
)


# bitsandbytes CUDA cekirdeklerine baglidir. Bu bilgi UC ayri yolda
# gerekiyor: kapasite hesabi, egitim on-ucusu ve degerlendirme. Ilk ikisi
# kendi kopyasini tutuyordu, ucuncusu HIC BAKMIYORDU - Apple Silicon'da
# degerlendirme varsayilan konfigurasyonla (`4bit-nf4`) her seferinde
# `PackageNotFoundError` ile dusuyordu. Tek kaynak burasi.
BITSANDBYTES_QUANTIZATIONS = frozenset({"4bit-nf4", "4bit-fp4", "8bit"})

# bitsandbytes'in derlenmis cekirdeklerinin bulundugu arka uclar.
BITSANDBYTES_BACKENDS = frozenset({"cuda", "rocm"})


def needs_bitsandbytes(config: dict[str, Any]) -> list[str]:
    """Konfigurasyonda bitsandbytes gerektiren alanlar."""
    fields: list[str] = []
    if str(config.get("quantization") or "") in BITSANDBYTES_QUANTIZATIONS:
        fields.append("quantization")
    optimizer = str(config.get("optim") or "")
    if optimizer.startswith("paged_") or "8bit" in optimizer:
        fields.append("optim")
    return fields


def supports_bitsandbytes(node: Any | None) -> bool:
    """Dugum bilinmiyorsa ENGELLENMEZ: tahminle is reddedilmez."""
    if node is None:
        return True
    return str(getattr(node, "backend", "") or "") in BITSANDBYTES_BACKENDS


async def current_node(session: AsyncSession) -> Any | None:
    """Bu kurulumda GERCEKTEN is alan dugum. Yoksa None; tahmin uretilmez."""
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
    """Her dugumun en son telemetri ornegi, TEK sorguda.

    Dugum basina ayri sorgu (N+1) yerine LATERAL: `(node_id, ts)` indeksi
    her dugum icin geriye dogru tek satir okur. (DISTINCT ON burada dugumun
    TUM orneklerini tarardi.) `since` verilirse daha eski ornek sayilmaz.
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
