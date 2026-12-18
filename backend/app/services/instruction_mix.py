"""Instruction-preservation mix: general instruction samples added to domain data in SFT.

Live (2026-10-04): Qwen2.5 1.5B trained for 3 epochs on 11,143 Turkish legal samples
stopped following language and format instructions at all ("Answer in English." in
the system prompt and in the message alike). The base model followed the instruction
in the message. The model learned the same pattern (Turkish legal question ->
Turkish answer) so strongly that instruction following regressed (catastrophic
forgetting).

Known remedy: mix varied general samples with instructions into the domain data.
Mix rows keep their own format and system prompt (training/common/
sft.py: `row_options`).

This module is the SINGLE source for the runner, the config preview and the preflight:
had the three been written separately, the preview would show one thing and the real
run another.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.dataset import Dataset, DatasetFile, DatasetVersion
from app.models.enums import DatasetFileRole, DatasetVersionStatus
from app.schemas.training import PreflightIssue

# Directory of the mix files in the workspace (`/workspace/data/mix/`).
MIX_DIR = "mix"
MIX_FORMATS = frozenset({"instruction", "messages", "sharegpt"})
VERSION_FIELD = "instruction_mix_dataset_version_id"
RATIO_FIELD = "instruction_mix_ratio"
# With no mix, past this many epochs and rows, warn of a risk to instruction following.
FORGETTING_RISK_EPOCHS = 3.0
FORGETTING_RISK_ROWS = 5000


def mix_count(domain_rows: int, ratio: float, available: int) -> int:
    """The SAME rule as `common.sft.mix_count` in the training script."""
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
    """Same order as the runner: the manifest `index` is written in this order."""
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
    """The `instruction_mix` block of `/workspace/config.json`; None if not selected."""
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
    """Number of rows the mix will add, for the step estimate."""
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
    """If a mix was chosen, is it valid; if not, is there a risk of forgetting."""
    issues: list[PreflightIssue] = []
    raw = config.get(VERSION_FIELD)
    if not raw:
        epochs = float(config.get("num_epochs") or 0)
        # The instruction-following guard in 'stop' mode measures forgetting during
        # the run and stops it (training/common/instruction_guard.py); no warning needed.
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
                        f"{epochs:g} epochs over {domain_train_rows} examples without an "
                        "instruction-retention mix: the model may stop following language and "
                        "format instructions. Mix in 10-20% of a dataset in the domain's language "
                        "that contains the instructions you want to keep, or use fewer epochs; "
                        "measure the effect with the instruction probe."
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
        issues.append(
            error("instruction_mix_not_found", "The instruction-retention dataset was not found.")
        )
        return issues
    dataset = await session.get(Dataset, version.dataset_id)
    if dataset is None or dataset.project_id != project_id:
        issues.append(
            error(
                "instruction_mix_other_project",
                "The instruction-retention dataset belongs to another project.",
            )
        )
        return issues
    if version_id == main_version_id:
        issues.append(
            error(
                "instruction_mix_same_dataset",
                "The instruction-retention dataset cannot be the training dataset itself.",
            )
        )
    if version.status != str(DatasetVersionStatus.READY):
        issues.append(
            error(
                "instruction_mix_not_ready",
                f"The instruction-retention dataset is '{version.status}'; it must be validated.",
                status=str(version.status),
            )
        )
    if dataset.dataset_format not in MIX_FORMATS:
        issues.append(
            error(
                "instruction_mix_format",
                f"The instruction-retention dataset is in '{dataset.dataset_format}' format; "
                "it must be instruction, messages or sharegpt.",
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
                    f"A {ratio * 100:.0f}% share needs {wanted} general examples and the dataset "
                    f"has {available}; all of them are mixed in and the share stays below the "
                    "target."
                ),
                field=RATIO_FIELD,
                detail={"requested": wanted, "available": available},
            )
        )
    return issues


async def jobs_using(session: AsyncSession, version_ids: list[uuid.UUID]) -> list[Any]:
    """Training jobs that use these versions as an instruction-preservation mix."""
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
