"""Olcume dayali egitim suresi tahmini (R23).

Tek kaynak: AYNI sablon + AYNI taban model + AYNI donanimda tamamlanmis
(mock olmayan) gecmis kosularin OLCULEN adim/sn degeri. Analitik bir
"FLOP / teorik hiz" hesabi yapilmaz; o sayi bu platformun ilkesine gore
uydurmadir.

Gecmis yoksa sayi uretilmez: `measured=False` ve bir neden kodu doner.
Arayuz bunu "olculmedi - ilk kosu olcecek" diye yazar.

Belirsizlik saklanmaz:
- `n`: kac kosudan olculdu,
- `seconds_low` / `seconds_high`: en hizli ve en yavas kosunun karsiligi,
- `config_matched`: gecmis kosular ayni seq/batch/quantization ile mi
  olculdu. Degilse efektif batch'e gore olceklenir ve bu yanitta yazar.
"""

from __future__ import annotations

import statistics
import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.enums import JobStatus
from app.models.infra import ComputeNode
from app.models.training import TrainingJob, TrainingRun

# Cok eski kosular bugunku yazilim/surucuyu temsil etmeyebilir.
HISTORY_LIMIT = 20

# Adim hizini belirleyen ayarlar. Bunlar ayniysa olcum dogrudan kullanilir.
_SPEED_KEYS = (
    "max_seq_length",
    "per_device_batch_size",
    "gradient_accumulation_steps",
    "quantization",
    "gradient_checkpointing",
)


@dataclass(frozen=True, slots=True)
class RunSample:
    steps_per_second: float
    config: dict[str, Any]
    duration_seconds: int | None
    total_steps: int | None


def _effective_batch(config: dict[str, Any]) -> int:
    batch = max(1, int(config.get("per_device_batch_size") or 1))
    accumulation = max(1, int(config.get("gradient_accumulation_steps") or 1))
    return batch * accumulation


def _signature(config: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(config.get(key) for key in _SPEED_KEYS)


def _not_measured(reason: str) -> dict[str, Any]:
    return {"measured": False, "reason": reason, "n": 0}


def summarize(
    samples: list[RunSample], *, total_steps: int, config: dict[str, Any]
) -> dict[str, Any]:
    """Olculen kosulardan bu is icin sure araligi (saf fonksiyon)."""
    usable = [sample for sample in samples if sample.steps_per_second > 0]
    if not usable:
        return _not_measured("no_history")

    wanted = _signature(config)
    matched = [sample for sample in usable if _signature(sample.config) == wanted]
    basis = matched or usable
    current_batch = _effective_batch(config)

    rates: list[float] = []
    for sample in basis:
        if matched:
            rates.append(sample.steps_per_second)
        else:
            # Ornek/sn sabit varsayilir: efektif batch buyurse adim yavaslar.
            rates.append(sample.steps_per_second * _effective_batch(sample.config) / current_batch)

    # Hazirlik (model yukleme, tokenizasyon) ve degerlendirme gecisleri de
    # olculur: toplam sure - adimlarin olculen suresi.
    overheads = [
        max(0.0, float(sample.duration_seconds) - sample.total_steps / sample.steps_per_second)
        for sample in basis
        if sample.duration_seconds and sample.total_steps
    ]
    overhead = statistics.median(overheads) if overheads else 0.0

    median_rate = statistics.median(rates)
    train_p50 = total_steps / median_rate
    return {
        "measured": True,
        "n": len(basis),
        "config_matched": bool(matched),
        "steps_per_second": round(median_rate, 4),
        "train_seconds_p50": round(train_p50),
        "overhead_seconds": round(overhead),
        "seconds_p50": round(train_p50 + overhead),
        "seconds_low": round(total_steps / max(rates) + overhead),
        "seconds_high": round(total_steps / min(rates) + overhead),
        "total_steps": total_steps,
    }


async def estimate_duration(
    session: AsyncSession,
    *,
    template_key: str,
    base_model_id: uuid.UUID | None,
    total_steps: int | None,
    config: dict[str, Any],
    node: Any | None,
) -> dict[str, Any]:
    """Bu kurulum icin olcume dayali sure tahmini ya da olculmedi nedeni."""
    if not total_steps:
        return _not_measured("no_steps")
    if node is None:
        # Hangi donanimda kosulacagi bilinmiyorsa "ayni donanim" kurulamaz.
        return _not_measured("unknown_hardware")

    stmt = (
        select(
            TrainingRun.throughput_json,
            TrainingRun.duration_seconds,
            TrainingRun.total_steps,
            TrainingJob.config_json,
        )
        .join(TrainingJob, TrainingJob.id == TrainingRun.job_id)
        .outerjoin(ComputeNode, ComputeNode.id == TrainingJob.node_id)
        .where(
            TrainingJob.template_key == template_key,
            TrainingJob.status == JobStatus.COMPLETED,
            TrainingJob.is_mock.is_(False),
            TrainingRun.is_mock.is_(False),
        )
        .order_by(TrainingRun.created_at.desc())
        .limit(HISTORY_LIMIT)
    )
    if base_model_id is not None:
        stmt = stmt.where(TrainingJob.base_model_id == base_model_id)
    else:
        stmt = stmt.where(TrainingJob.base_model_id.is_(None))
    gpu_model = getattr(node, "gpu_model", None)
    if gpu_model:
        stmt = stmt.where(ComputeNode.gpu_model == gpu_model)
    else:
        stmt = stmt.where(TrainingJob.node_id == getattr(node, "id", None))

    samples: list[RunSample] = []
    for throughput, duration, run_steps, job_config in (await session.execute(stmt)).all():
        rate = (throughput or {}).get("steps_per_sec") if isinstance(throughput, dict) else None
        if not isinstance(rate, int | float) or rate <= 0:
            continue
        samples.append(
            RunSample(
                steps_per_second=float(rate),
                config=dict(job_config or {}),
                duration_seconds=int(duration) if duration else None,
                total_steps=int(run_steps) if run_steps else None,
            )
        )

    result = summarize(samples, total_steps=int(total_steps), config=config)
    result["basis"] = {
        "template_key": template_key,
        "base_model_id": str(base_model_id) if base_model_id else None,
        "gpu_model": gpu_model,
    }
    return result
