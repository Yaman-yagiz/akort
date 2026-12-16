"""Talimat koruma karisimi: SFT'de alan verisine genel talimat ornekleri.

Canli (2026-10-04): 11.143 Turkce hukuk ornegiyle 3 epoch egitilen Qwen2.5 1.5B
dil ve bicim talimatlarina hic uymaz oldu ("Answer in English." sistem
isteminde de mesajda da). Taban model mesajdaki talimata uyuyordu. Model
hep ayni kalibi (Turkce hukuk sorusu -> Turkce cevap) o kadar guclu ogrendi
ki talimat izleme geriledi (felaket boyutunda unutma).

Bilinen care: alan verisine cesitli talimatli genel ornekler karistirmak.
Karisim satirlari kendi formatini ve sistem istemini korur (training/common/
sft.py: `row_options`).

Bu modul runner, yapilandirma onizlemesi ve on-ucus icin TEK kaynaktir:
ucu ayri yazilsaydi onizleme baska, gercek kosu baska seyi gosterirdi.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.dataset import Dataset, DatasetFile, DatasetVersion
from app.models.enums import DatasetFileRole, DatasetVersionStatus
from app.schemas.training import PreflightIssue

# Calisma alaninda karisim dosyalarinin dizini (`/workspace/data/mix/`).
MIX_DIR = "mix"
MIX_FORMATS = frozenset({"instruction", "messages", "sharegpt"})
VERSION_FIELD = "instruction_mix_dataset_version_id"
RATIO_FIELD = "instruction_mix_ratio"
# Karisimsiz bu kadar epoch ve satirdan sonra talimat izleme kaybi riski uyarilir.
FORGETTING_RISK_EPOCHS = 3.0
FORGETTING_RISK_ROWS = 5000


def mix_count(domain_rows: int, ratio: float, available: int) -> int:
    """Egitim betigindeki `common.sft.mix_count` ile AYNI kural."""
    if domain_rows <= 0 or ratio <= 0 or available <= 0:
        return 0
    wanted = round(domain_rows * ratio / (1 - ratio))
    return max(0, min(wanted, available))


def configured_version_id(config: dict[str, Any]) -> uuid.UUID | None:
    raw = config.get(VERSION_FIELD)
    if not raw:
        return None
    try:
        return uuid.UUID(str(raw))
    except ValueError:
        return None


async def version_files(session: AsyncSession, version_id: uuid.UUID) -> list[DatasetFile]:
    """Runner ile ayni sira: manifest `index`i bu siraya gore yazilir."""
    return list(
        (
            await session.execute(
                select(DatasetFile)
                .where(DatasetFile.dataset_version_id == version_id)
                .order_by(DatasetFile.created_at, DatasetFile.id)
            )
        ).scalars()
    )


def _train_rows(version: DatasetVersion) -> int:
    counts = ((version.stats_json or {}).get("split") or {}).get("counts") or {}
    train = counts.get("train")
    return int(train) if isinstance(train, int) and train > 0 else int(version.row_count or 0)


async def mix_meta(session: AsyncSession, config: dict[str, Any]) -> dict[str, Any] | None:
    """`/workspace/config.json`un `instruction_mix` blogu; secilmemisse None."""
    version_id = configured_version_id(config)
    if version_id is None:
        return None
    version = await session.get(DatasetVersion, version_id)
    if version is None:
        return None
    dataset = await session.get(Dataset, version.dataset_id)
    if dataset is None:
        return None
    files = [
        {
            "filename": row.filename,
            "role": row.role,
            "rows": row.row_count,
            "sha256": row.sha256,
        }
        for row in await version_files(session, version.id)
        if row.role != str(DatasetFileRole.ASSET)
    ]
    return {
        "dir": MIX_DIR,
        "dataset_version_id": str(version.id),
        "dataset_name": dataset.name,
        "format": dataset.dataset_format,
        "ratio": float(config.get(RATIO_FIELD) or 0.15),
        "content_hash": version.content_hash,
        "split_hash": version.split_hash,
        "train_rows": _train_rows(version),
        "files": files,
        "split_manifest": "_splits.jsonl",
    }


def mixed_rows(domain_train_rows: int, meta: dict[str, Any] | None) -> int:
    """Adim tahmini icin karisimdan gelecek satir sayisi."""
    if not meta:
        return 0
    return mix_count(domain_train_rows, float(meta["ratio"]), int(meta.get("train_rows") or 0))


async def preflight_issues(
    session: AsyncSession,
    *,
    project_id: uuid.UUID,
    config: dict[str, Any],
    main_version_id: uuid.UUID | None,
    domain_train_rows: int,
) -> list[PreflightIssue]:
    """Karisim secildiyse gecerli mi; secilmediyse unutma riski var mi."""
    issues: list[PreflightIssue] = []
    raw = config.get(VERSION_FIELD)
    if not raw:
        epochs = float(config.get("num_epochs") or 0)
        # Talimat izleme korumasi 'stop' kipinde unutmayi kosu sirasinda olcup
        # durdurur (training/common/instruction_guard.py); uyari gereksizdir.
        guarded = config.get("instruction_guard") == "stop"
        if (
            not guarded
            and epochs >= FORGETTING_RISK_EPOCHS
            and domain_train_rows >= FORGETTING_RISK_ROWS
        ):
            issues.append(
                PreflightIssue(
                    code="instruction_forgetting_risk",
                    severity="warning",
                    message=(
                        f"{domain_train_rows} ornekle {epochs:g} epoch, talimat koruma karisimi "
                        "olmadan: model dil ve bicim talimatlarina uymayi kaybedebilir. Korumak "
                        "istediginiz talimatlari iceren, alanin dilinde bir veri setini %10-20 "
                        "karistirin ya da epoch sayisini azaltin; etkiyi talimat sinamasiyla olcun."
                    ),
                    field=VERSION_FIELD,
                    detail={"epochs": epochs, "train_rows": domain_train_rows},
                )
            )
        return issues

    def error(code: str, message: str, **detail: Any) -> PreflightIssue:
        return PreflightIssue(
            code=code, severity="error", message=message, field=VERSION_FIELD, detail=detail
        )

    version_id = configured_version_id(config)
    version = await session.get(DatasetVersion, version_id) if version_id else None
    if version is None:
        issues.append(error("instruction_mix_not_found", "Talimat koruma veri seti bulunamadi."))
        return issues
    dataset = await session.get(Dataset, version.dataset_id)
    if dataset is None or dataset.project_id != project_id:
        issues.append(
            error(
                "instruction_mix_other_project",
                "Talimat koruma veri seti bu projenin degil.",
            )
        )
        return issues
    if version_id == main_version_id:
        issues.append(
            error(
                "instruction_mix_same_dataset",
                "Talimat koruma veri seti, egitim veri setinin kendisi olamaz.",
            )
        )
    if version.status != str(DatasetVersionStatus.READY):
        issues.append(
            error(
                "instruction_mix_not_ready",
                f"Talimat koruma veri seti '{version.status}' durumunda; dogrulanmis olmali.",
                status=str(version.status),
            )
        )
    if dataset.dataset_format not in MIX_FORMATS:
        issues.append(
            error(
                "instruction_mix_format",
                f"Talimat koruma veri seti '{dataset.dataset_format}' formatinda; "
                "instruction, messages ya da sharegpt olmali.",
                dataset_format=str(dataset.dataset_format),
            )
        )
    ratio = float(config.get(RATIO_FIELD) or 0.15)
    available = _train_rows(version)
    wanted = mix_count(domain_train_rows, ratio, 10**9)
    if wanted and available < wanted:
        issues.append(
            PreflightIssue(
                code="instruction_mix_small",
                severity="warning",
                message=(
                    f"%{ratio * 100:.0f} pay icin {wanted} genel ornek gerekiyor, veri setinde "
                    f"{available} var; hepsi karistirilir, pay hedefin altinda kalir."
                ),
                field=RATIO_FIELD,
                detail={"requested": wanted, "available": available},
            )
        )
    return issues


async def jobs_using(session: AsyncSession, version_ids: list[uuid.UUID]) -> list[Any]:
    """Bu versiyonlari talimat koruma karisimi olarak kullanan egitim isleri."""
    from app.models.training import TrainingJob

    if not version_ids:
        return []
    wanted = [str(v) for v in version_ids]
    return list(
        (
            await session.execute(
                select(TrainingJob)
                .where(TrainingJob.config_json[VERSION_FIELD].as_string().in_(wanted))
                .limit(20)
            )
        ).scalars()
    )
