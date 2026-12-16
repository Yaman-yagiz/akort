"""Dugumdeki GPU kartlari: envanter, kart secimi ve yerlesim.

Neden
-----
Is konteyneri makinedeki butun kartlari aliyordu ve egitim betigi modeli 0.
karta sabitliyordu (`device_map={"": 0}`). Telemetri, bellek defteri ve on
kontrol de tek kart varsayiyordu. Iki kartli makinede ikinci kart hic
kullanilmiyor, ayni anda kosan iki is ayni karta binip OOM ile dusuyordu.

Nasil
-----
- Envanter: nabiz (15 sn) NVML'in gordugu her karti
  `ComputeNode.meta_json["devices"]`a yazar: dizin, UUID, ad, bellek ve o anki
  kullanim.
- Secim: egitim ve cikarim oturumu "Otomatik" (None) ya da bir kart numarasi
  ister. Degerlendirme, disa aktarim ve RAG otomatik yerlesir.
- Yerlesim: bellek defteri (services/admission) her kart icin ayri butce tutar;
  otomatik is, sigdigi kartlardan en cok bos yeri olana gider. Defter kapaliyken
  (tek yuva) oturumlarin en az yer tuttugu kart secilir.
- Konteyner yalnizca kendi kartini gorur (`DeviceRequest(device_ids=[uuid])`).
  Icerde kart her zaman `cuda:0`dir; egitim betikleri degismez.

Tek kartli makinede (Arch RTX 4060) ve birlesik bellekte (DGX Spark GB10) tek
kart vardir; davranis oncekiyle aynidir, yalnizca konteyner karti adiyla alir.

Kapsam disi: tek isi iki karta bolmek (DDP/FSDP egitim, vLLM tensor paralel).
Bunlar iki kartli bir makinede dogrulanmadan sunulmaz (docs/security.md).
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ValidationError

# Nabzin `meta_json`a yazdigi anahtar (services/nodes.NODE_META_KEYS).
META_KEY = "devices"


@dataclass(slots=True)
class GpuDevice:
    index: int
    name: str
    memory_total_mb: int | None
    unified_memory: bool = False
    uuid: str | None = None
    compute_capability: str | None = None
    # Son nabizdaki anlik olcum; olculemeyen alan None kalir.
    memory_used_mb: int | None = None
    utilization_percent: float | None = None
    temperature_c: float | None = None
    power_watts: float | None = None

    @property
    def label(self) -> str:
        return f"GPU {self.index} · {self.name}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_meta(cls, item: dict[str, Any]) -> GpuDevice | None:
        index = item.get("index")
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            return None
        total = item.get("memory_total_mb")
        return cls(
            index=index,
            name=str(item.get("name") or f"GPU {index}"),
            memory_total_mb=int(total) if isinstance(total, int | float) and total > 0 else None,
            unified_memory=bool(item.get("unified_memory")),
            uuid=str(item["uuid"]) if item.get("uuid") else None,
            compute_capability=item.get("compute_capability"),
            memory_used_mb=_number(item.get("memory_used_mb"), int),
            utilization_percent=_number(item.get("utilization_percent"), float),
            temperature_c=_number(item.get("temperature_c"), float),
            power_watts=_number(item.get("power_watts"), float),
        )


def _number(value: Any, kind: type) -> Any:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return kind(value)


def inventory(devices: list[Any]) -> list[dict[str, Any]]:
    """NVML cihazlarindan (`nvml_telemetry.NvmlDevice`) nabzin yazdigi liste."""
    return [
        {
            "index": d.index,
            "uuid": d.uuid,
            "name": d.name,
            "memory_total_mb": d.memory_total_mb,
            "memory_used_mb": d.memory_used_mb,
            "unified_memory": d.unified_memory,
            "compute_capability": d.compute_capability,
            "utilization_percent": d.utilization_percent,
            "temperature_c": d.temperature_c,
            "power_watts": d.power_watts,
        }
        for d in devices
    ]


def model_name(devices: list[Any]) -> str:
    """Dugumun kart adi: ayni kartlar tek ad, farkli kartlar "A + B"."""
    names = list(dict.fromkeys(str(d.name) for d in devices))
    return " + ".join(names)[:160]


def node_devices(node: Any | None) -> list[GpuDevice]:
    """Dugumun kartlari, dizin sirasiyla. GPU'suz ya da bilinmeyen dugumde bos.

    Envanteri yazilmamis eski kayit (nabiz bu surumden once) tek kart sayilir:
    dugumun kendi degerleriyle 0. kart. Kart sayisi birden fazla olsa da diger
    kartlarin bellegi bilinmez, uydurulmaz; ilk nabizda envanter gelir.
    """
    if node is None:
        return []
    raw = (getattr(node, "meta_json", None) or {}).get(META_KEY)
    if isinstance(raw, list):
        found = [d for d in (GpuDevice.from_meta(i) for i in raw if isinstance(i, dict)) if d]
        if found:
            return sorted(found, key=lambda d: d.index)
    if int(getattr(node, "gpu_count", 0) or 0) <= 0:
        return []
    total = getattr(node, "accelerator_memory_mb", None) or getattr(node, "vram_total_mb", 0)
    return [
        GpuDevice(
            index=0,
            name=str(getattr(node, "gpu_model", None) or "GPU 0"),
            memory_total_mb=int(total) if total else None,
            unified_memory=bool(getattr(node, "unified_memory", False)),
        )
    ]


def is_multi_gpu(node: Any | None) -> bool:
    return len(node_devices(node)) > 1


def find(node: Any | None, index: int | None) -> GpuDevice | None:
    if index is None:
        return None
    return next((d for d in node_devices(node) if d.index == index), None)


def validate_request(node: Any | None, index: int | None) -> GpuDevice | None:
    """Istenen kart bu makinede var mi. None (Otomatik) her zaman gecerlidir."""
    if index is None:
        return None
    devices = node_devices(node)
    match = next((d for d in devices if d.index == index), None)
    if match is not None:
        return match
    if not devices:
        message = (
            "Bu makinenin GPU kartlari henuz bilinmiyor (GPU worker nabzi gelmedi); "
            "kart secimini 'Otomatik' birakin."
        )
    else:
        names = ", ".join(d.label for d in devices)
        message = f"GPU {index} bu makinede yok. Kartlar: {names}."
    raise ValidationError(
        message,
        code="gpu_device_unknown",
        detail={
            "field": "device_index",
            "requested": index,
            "available": [d.index for d in devices],
        },
    )


def choose(candidates: list[tuple[int, float]], needed: float) -> int | None:
    """Sigdigi kartlardan en cok bos yeri olani; esitlikte kucuk dizin.

    `candidates`: (kart dizini, bos yer). Hicbiri sigmiyorsa None.
    """
    fitting = [(index, free) for index, free in candidates if needed <= free + 1e-9]
    if not fitting:
        return None
    return min(fitting, key=lambda item: (-item[1], item[0]))[0]


async def session_fractions(
    session: AsyncSession,
    *,
    statuses: frozenset[str],
    exclude: uuid.UUID | None = None,
) -> dict[int, float]:
    """Kart basina oturumlarin tuttugu bellek payi.

    Kart bilgisi olmayan oturum (bu surumden onceki kayit, tek kartli makine)
    0. kartta sayilir: o zaman konteyner butun kartlari aliyordu ve vLLM ilk
    karti kullaniyordu.
    """
    from app.models.inference import InferenceSession

    device = func.coalesce(InferenceSession.device_index, 0)
    stmt = (
        select(device, func.coalesce(func.sum(InferenceSession.memory_fraction), 0.0))
        .where(InferenceSession.status.in_(statuses))
        .group_by(device)
    )
    if exclude is not None:
        stmt = stmt.where(InferenceSession.id != exclude)
    return {int(index): float(total or 0.0) for index, total in (await session.execute(stmt)).all()}


async def place_without_ledger(
    session: AsyncSession, node: Any | None, requested: int | None
) -> int | None:
    """Bellek defteri kapaliyken (tek yuva) kart secimi.

    Ayni anda tek is kosar; otomatik is, acik oturumlarin en az yer tuttugu
    karta gider. Kart bilinmiyorsa None (konteyner butun kartlari alir; eski
    davranis).
    """
    from app.services.inference import RESIDENT

    devices = node_devices(node)
    if requested is not None:
        validate_request(node, requested)
        return requested
    if not devices:
        return None
    if len(devices) == 1:
        return devices[0].index
    used = await session_fractions(session, statuses=RESIDENT)
    return choose([(d.index, 1.0 - used.get(d.index, 0.0)) for d in devices], 0.0)
