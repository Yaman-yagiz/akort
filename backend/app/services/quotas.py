"""Project quotas: GPU-hours (calendar month) and storage.

Why this module exists
----------------------
The disk threshold was for the WHOLE machine: when one project filled the disk
everyone's jobs stopped, but who filled it was not said. On a shared
enterprise machine a single large sweep by one team can eat the others'
week.

The quota is enforced WHEN A JOB IS CREATED - cutting off a job that has
already queued and started running would waste the GPU hours spent.

Measurement
-----------
- **GPU-hours**: GPU time of the project's runs in this calendar month (UTC).
  The per-run rule is in ONE place (`resources.GPU_HOURS_DEFINITION`) and
  matches the dashboard total: a finished run counts its measured time, a
  running one since its start, an orphaned one until its last heartbeat, a demo
  run 0. Orphaned runs used to not be counted at all.
- **Storage**: undeleted checkpoints, run artifacts, export outputs and
  dataset files (archived datasets included: archiving does not delete the
  data). The byte count comes from the record (measured at write time);
  MinIO's deferred-deletion area is not included - that is the concern of the
  machine-level disk threshold. The unit is GiB (1024^3 bytes); field names
  stay `_gb` for backward compatibility.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ConflictError
from app.models.dataset import Dataset, DatasetVersion
from app.models.identity import Project
from app.models.outputs import Artifact, Checkpoint, ExportJob
from app.models.training import TrainingJob, TrainingRun
from app.services.resources import (
    ACTIVE_RUN_STATUSES,
    GPU_HOURS_DEFINITION,
    gpu_seconds_expression,
)

# Base 1024: this is a GiB. It used to be named GB and messages said "GB";
# it differs by 7.4% from base-1000 GB.
GIB = 1024**3
GB = GIB  # backward compatibility
STORAGE_UNIT = "GiB"
PERIOD_TIMEZONE = "UTC"


def _month_start(now: datetime) -> datetime:
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


async def usage(session: AsyncSession, project_id: uuid.UUID) -> dict[str, Any]:
    now = datetime.now(UTC)
    start = _month_start(now)
    row = (
        await session.execute(
            select(
                func.coalesce(func.sum(gpu_seconds_expression(now)), 0.0),
                func.count(TrainingRun.id).filter(
                    TrainingRun.duration_seconds.is_(None),
                    TrainingJob.status.in_(sorted(ACTIVE_RUN_STATUSES)),
                    TrainingRun.is_mock.is_(False),
                ),
            )
            .select_from(TrainingRun)
            .join(TrainingJob, TrainingJob.id == TrainingRun.job_id)
            .where(TrainingRun.project_id == project_id, TrainingRun.created_at >= start)
        )
    ).one()
    seconds = float(row[0] or 0.0)
    running = int(row[1] or 0)

    checkpoint_bytes = int(
        (
            await session.execute(
                select(func.coalesce(func.sum(Checkpoint.size_bytes), 0))
                .join(TrainingRun, TrainingRun.id == Checkpoint.run_id)
                .where(TrainingRun.project_id == project_id, Checkpoint.deleted_at.is_(None))
            )
        ).scalar_one()
    )
    artifact_bytes = int(
        (
            await session.execute(
                select(func.coalesce(func.sum(Artifact.size_bytes), 0))
                .join(TrainingRun, TrainingRun.id == Artifact.run_id)
                .where(TrainingRun.project_id == project_id)
            )
        ).scalar_one()
    )
    # Export outputs (merged, GGUF...) and dataset files take up disk space
    # too. They used to not be counted: even if a project uploaded GBs of data
    # and produced exports, its quota looked empty.
    export_bytes = int(
        (
            await session.execute(
                select(func.coalesce(func.sum(Artifact.size_bytes), 0))
                .join(ExportJob, ExportJob.id == Artifact.export_job_id)
                .where(ExportJob.project_id == project_id, Artifact.bucket != "external")
            )
        ).scalar_one()
    )
    dataset_bytes = int(
        (
            await session.execute(
                select(func.coalesce(func.sum(DatasetVersion.size_bytes), 0))
                .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
                .where(Dataset.project_id == project_id)
            )
        ).scalar_one()
    )
    total = checkpoint_bytes + artifact_bytes + export_bytes + dataset_bytes
    return {
        "period_start": start.isoformat(),
        "period_timezone": PERIOD_TIMEZONE,
        "gpu_hours": round(seconds / 3600, 4),
        "gpu_hours_definition": GPU_HOURS_DEFINITION,
        "running_runs_counted": running,
        "storage_bytes": total,
        "storage_gb": round(total / GIB, 4),
        "storage_unit": STORAGE_UNIT,
        "storage_breakdown": {
            "checkpoint_bytes": checkpoint_bytes,
            "artifact_bytes": artifact_bytes,
            "export_bytes": export_bytes,
            "dataset_bytes": dataset_bytes,
        },
    }


async def report(session: AsyncSession, project: Project) -> dict[str, Any]:
    used = await usage(session, project.id)
    return {
        **used,
        "limits": {
            "gpu_hours_month": project.quota_gpu_hours_month,
            "storage_gb": project.quota_storage_gb,
        },
        "exceeded": _exceeded(project, used),
    }


def _exceeded(project: Project, used: dict[str, Any]) -> list[str]:
    out = []
    if (
        project.quota_gpu_hours_month is not None
        and used["gpu_hours"] >= project.quota_gpu_hours_month
    ):
        out.append("gpu_hours_month")
    if project.quota_storage_gb is not None and used["storage_gb"] >= project.quota_storage_gb:
        out.append("storage_gb")
    return out


async def assert_within(session: AsyncSession, project_id: uuid.UUID) -> None:
    """If a quota is exceeded the new job is NOT CREATED; which quota and by how much is written."""
    project = (await session.execute(select(Project).where(Project.id == project_id))).scalar_one()
    if project.quota_gpu_hours_month is None and project.quota_storage_gb is None:
        return
    used = await usage(session, project_id)
    exceeded = _exceeded(project, used)
    if not exceeded:
        return
    parts = []
    if "gpu_hours_month" in exceeded:
        parts.append(
            f"bu ay {used['gpu_hours']:.2f} GPU-saat kullanildi, kota "
            f"{project.quota_gpu_hours_month:g}"
        )
    if "storage_gb" in exceeded:
        parts.append(
            f"depolama {used['storage_gb']:.2f} {STORAGE_UNIT}, kota "
            f"{project.quota_storage_gb:g} {STORAGE_UNIT} (eski checkpoint'leri silin)"
        )
    raise ConflictError(
        "Proje kotasi asildi: " + "; ".join(parts) + ".",
        code="quota_exceeded",
        detail={"exceeded": exceeded, "usage": used},
    )
