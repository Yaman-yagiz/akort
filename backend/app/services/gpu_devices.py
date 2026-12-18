"""GPU cards on the node: inventory, card selection and placement.

Why
---
The job container took all the cards on the machine and the training script
pinned the model to card 0 (`device_map={"": 0}`). Telemetry, the memory ledger
and the preflight also assumed a single card. On a two-card machine the second
card was never used, and two jobs running at once landed on the same card and
failed with OOM.

How
---
- Inventory: the heartbeat (15 s) writes every card NVML sees to
  `ComputeNode.meta_json["devices"]`: index, UUID, name, memory and current
  usage.
- Selection: training and inference sessions ask for "Automatic" (None) or a card
  number. Evaluation, export and RAG are placed automatically.
- Placement: the memory ledger (services/admission) keeps a separate budget per
  card; an automatic job goes to the card with the most free space among those it
  fits on. When the ledger is off (single slot) the card with the least space taken
  by sessions is chosen.
- The container sees only its own card (`DeviceRequest(device_ids=[uuid])`).
  Inside, the card is always `cuda:0`; the training scripts do not change.

A single-card machine (Arch RTX 4060) and unified memory (DGX Spark GB10) have one
card; the behaviour is the same as before, only the container takes the card by
name.

Out of scope: splitting one job across two cards (DDP/FSDP training, vLLM tensor
parallel). These are not offered before being validated on a two-card machine
(docs/security.md).
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ValidationError

# The key the heartbeat writes into `meta_json` (services/nodes.NODE_META_KEYS).
META_KEY = "devices"


@dataclass(slots=True)
class GpuDevice:
    index: int
    name: str
    memory_total_mb: int | None
    unified_memory: bool = False
    uuid: str | None = None
    compute_capability: str | None = None
    # Instant measurement from the last heartbeat; a field that cannot be measured stays None.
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
    """The list the heartbeat writes, from NVML devices (`nvml_telemetry.NvmlDevice`)."""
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
    """The node's card name: identical cards give one name, different cards "A + B"."""
    names = list(dict.fromkeys(str(d.name) for d in devices))
    return " + ".join(names)[:160]


def node_devices(node: Any | None) -> list[GpuDevice]:
    """The node's cards in index order. Empty on a GPU-less or unknown node.

    An old record without an inventory (heartbeat from before this version) counts
    as a single card: card 0 with the node's own values. Even if there is more than
    one card, the other cards' memory is unknown and is not made up; the inventory
    arrives with the first heartbeat.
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
    """Whether the requested card exists on this machine. None (Automatic) is always valid."""
    if index is None:
        return None
    devices = node_devices(node)
    match = next((d for d in devices if d.index == index), None)
    if match is not None:
        return match
    if not devices:
        message = (
            "The GPU cards of this machine are not known yet (no GPU worker heartbeat "
            "has arrived); leave the card choice on 'Automatic'."
        )
    else:
        names = ", ".join(d.label for d in devices)
        message = f"GPU {index} is not on this machine. Cards: {names}."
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
    """The card with the most free space among those it fits on; lower index on a tie.

    `candidates`: (card index, free space). None if none of them fits.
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
    """Memory share held by sessions, per card.

    A session without card info (a record from before this version, a single-card
    machine) counts on card 0: back then the container took all the cards and vLLM
    used the first card.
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
    """Card selection while the memory ledger is off (single slot).

    Only one job runs at a time; an automatic job goes to the card where open
    sessions take the least space. None if the card is unknown (the container
    takes all the cards; the old behaviour).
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
