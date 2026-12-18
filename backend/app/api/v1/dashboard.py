"""Dashboard data (Section 14.4)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import timedelta
from typing import Any, TypeVar

from fastapi import APIRouter, Query
from sqlalchemy import Row, desc, func, select
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.orm import defer
from sqlalchemy.sql import Select

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    get_project_for_user,
    visible_project_ids,
)
from app.core.config import settings
from app.db.base import utcnow
from app.models.dataset import Dataset, DatasetVersion
from app.models.enterprise import ApprovalRequest
from app.models.enums import DatasetVersionStatus, ExportStatus, JobStatus
from app.models.evaluation import EvaluationRun
from app.models.infra import ComputeNode, ComputeProviderRecord
from app.models.model import FineTunedModel, ModelVersion
from app.models.outputs import Checkpoint, ExportJob
from app.models.training import TrainingJob, TrainingRun
from app.services import approvals as approval_service
from app.services.disk import disk_status
from app.services.metric_semantics import is_better, primary_metric
from app.services.nodes import latest_telemetry_by_node
from app.services.queue import QUEUE_GPU, queue_length
from app.services.resources import GPU_HOURS_DEFINITION, gpu_seconds_expression

# Any SELECT, whatever its columns. SQLAlchemy 2.1 makes `Select` generic over each
# column type (PEP 646), so `Select[Any]` would mean a single column.
_SelectT = TypeVar("_SelectT", bound=Select[*tuple[Any, ...]])

router = APIRouter(prefix="/dashboard", tags=["dashboard"])

# Look-back window for "needs attention" on the dashboard.
ATTENTION_WINDOW = timedelta(days=7)


class _Scope:
    """Narrow queries to the selected (or visible) projects."""

    def __init__(self, project_id: uuid.UUID | None, visible: list[uuid.UUID] | None) -> None:
        self.project_id = project_id
        self.visible = visible

    def __call__(self, stmt: _SelectT, column: Any) -> _SelectT:
        """The return type is kept the SAME as the input (TypeVar). If `Any` were
        returned, the row type would be lost after `select(TrainingRun)` and
        accesses such as `run.job_id` would silently pass unchecked.
        """
        if self.project_id is not None:
            return stmt.where(column == self.project_id)
        if self.visible is not None:
            return stmt.where(column.in_(self.visible))
        return stmt


async def _scope_for(session: DbSession, user: CurrentUser, project_id: uuid.UUID | None) -> _Scope:
    # If a project was chosen, access is checked; if not, it is limited to the
    # projects the user can see. Neither used to exist: any user could see
    # other projects' counts and run names.
    if project_id is not None:
        await get_project_for_user(session, project_id, user)
        return _Scope(project_id, None)
    return _Scope(None, await visible_project_ids(session, user))


async def _count(session: DbSession, stmt: Select[Any]) -> int:
    return int((await session.execute(stmt)).scalar_one() or 0)


@router.get(
    "/pulse",
    summary="Menu badges and system pulse (lightweight)",
    dependencies=[Allow("authenticated")],
)
async def pulse(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID | None = Query(default=None),
) -> dict[str, Any]:
    """A SINGLE, light request for the menu that stays open on every page.

    The sidebar used to fetch the full infrastructure summary (nodes, telemetry,
    host agent, queue list) every 10 seconds; yet the menu had no count of running
    jobs or pending approvals at all. Only counts are returned here.
    """
    scoped = await _scope_for(session, user, project_id)
    running = await _count(
        session,
        scoped(
            select(func.count(TrainingJob.id)).where(
                TrainingJob.status.in_([JobStatus.PREPARING, JobStatus.RUNNING])
            ),
            TrainingJob.project_id,
        ),
    )
    queued = await _count(
        session,
        scoped(
            select(func.count(TrainingJob.id)).where(TrainingJob.status == JobStatus.QUEUED),
            TrainingJob.project_id,
        ),
    )
    pending_approvals = await _count(
        session,
        scoped(
            select(func.count(ApprovalRequest.id)).where(
                ApprovalRequest.status == approval_service.PENDING
            ),
            ApprovalRequest.project_id,
        ),
    )
    # Machine-level queue: the same source (database) as the list on the
    # Infrastructure page, training + export. No project scope; the queue is shared.
    queue_total = await _count(
        session, select(func.count(TrainingJob.id)).where(TrainingJob.status == JobStatus.QUEUED)
    ) + await _count(
        session, select(func.count(ExportJob.id)).where(ExportJob.status == ExportStatus.QUEUED)
    )
    # Latest sample = the newest of the nodes' latest samples. Sorting the whole
    # table by `ts` (every 20 s in every tab) meant a ~70 ms full scan with 1M
    # samples; the per-node `(node_id, ts)` index reads a single row.
    nodes = {node.id: node for node in (await session.execute(select(ComputeNode))).scalars()}
    latest = max(
        (await latest_telemetry_by_node(session, list(nodes))).values(),
        key=lambda sample: sample.ts,
        default=None,
    )
    sampled_node = nodes.get(latest.node_id) if latest is not None else None
    disk = await disk_status(session)
    return {
        "running_jobs": running,
        "queued_jobs": queued,
        "pending_approvals": pending_approvals,
        "queue_length": queue_total,
        "disk": {
            "used_percent": round(disk.used_percent, 2),
            "threshold_percent": disk.threshold_percent,
            "over_threshold": disk.over_threshold,
        },
        # None if not measured: the UI produces no estimate. With `ts` the UI does not
        # show an old measurement (the last sample left after a job ended) as "now".
        "vram": (
            {
                "used_mb": latest.vram_used_mb,
                "total_mb": latest.vram_total_mb,
                "ts": latest.ts,
                # With unified memory the value is the system's memory usage.
                "unified_memory": bool(getattr(sampled_node, "unified_memory", False)),
            }
            if latest is not None
            else None
        ),
    }


@router.get("", summary="Dashboard summary", dependencies=[Allow("authenticated")])
async def dashboard(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID | None = Query(default=None),
) -> dict[str, Any]:
    scoped = await _scope_for(session, user, project_id)

    dataset_count = int(
        (
            await session.execute(
                scoped(
                    select(func.count(Dataset.id)).where(Dataset.archived_at.is_(None)),
                    Dataset.project_id,
                )
            )
        ).scalar_one()
    )
    model_count = int(
        (
            await session.execute(
                scoped(
                    select(func.count(FineTunedModel.id)).where(
                        FineTunedModel.archived_at.is_(None)
                    ),
                    FineTunedModel.project_id,
                )
            )
        ).scalar_one()
    )
    run_count = int(
        (
            await session.execute(
                scoped(select(func.count(TrainingRun.id)), TrainingRun.project_id)
            )
        ).scalar_one()
    )
    # The version's project comes from the model; this count used to not be scoped
    # to the project ("Promoted versions: 3" in an empty project).
    promoted_count = int(
        (
            await session.execute(
                scoped(
                    select(func.count(ModelVersion.id))
                    .join(FineTunedModel, FineTunedModel.id == ModelVersion.fine_tuned_model_id)
                    .where(ModelVersion.status == "promoted"),
                    FineTunedModel.project_id,
                )
            )
        ).scalar_one()
    )

    active_jobs = list(
        (
            await session.execute(
                scoped(
                    select(TrainingJob)
                    .where(
                        TrainingJob.status.in_(
                            [JobStatus.QUEUED, JobStatus.PREPARING, JobStatus.RUNNING]
                        )
                    )
                    .order_by(TrainingJob.queued_at),
                    TrainingJob.project_id,
                )
            )
        ).scalars()
    )
    # The last run of every active job in ONE query (it used to be one query per job).
    active_runs: dict[uuid.UUID, TrainingRun] = {}
    if active_jobs:
        active_runs = {
            run.job_id: run
            for run in (
                await session.execute(
                    select(TrainingRun)
                    .options(defer(TrainingRun.repro_json), defer(TrainingRun.final_metrics_json))
                    .where(TrainingRun.job_id.in_([job.id for job in active_jobs]))
                    .ext(distinct_on(TrainingRun.job_id))
                    .order_by(TrainingRun.job_id, desc(TrainingRun.created_at))
                )
            ).scalars()
        }
    active_payload = []
    for job in active_jobs:
        run = active_runs.get(job.id)
        active_payload.append(
            {
                "job_id": str(job.id),
                "run_id": str(run.id) if run else None,
                "name": job.name,
                "status": job.status,
                "stage": job.stage,
                "is_mock": job.is_mock,
                "current_step": run.current_step if run else 0,
                "total_steps": run.total_steps if run else None,
                "eta_seconds": run.eta_seconds if run else None,
                "peak_vram_mb": run.peak_vram_mb if run else None,
            }
        )

    # One query: a separate job query used to be sent for each run (N+1).
    recent_rows = (
        await session.execute(
            scoped(
                select(TrainingRun, TrainingJob)
                .options(defer(TrainingRun.repro_json), defer(TrainingJob.vram_estimate_json))
                .outerjoin(TrainingJob, TrainingJob.id == TrainingRun.job_id)
                .order_by(desc(TrainingRun.created_at))
                .limit(10),
                TrainingRun.project_id,
            )
        )
    ).all()
    recent_payload = []
    for run, run_job in recent_rows:
        if run is None:
            continue
        recent_payload.append(
            {
                "run_id": str(run.id),
                "job_id": str(run.job_id),
                "name": run_job.name if run_job else "-",
                "status": run_job.status if run_job else "-",
                "template_key": run_job.template_key if run_job else None,
                "is_mock": run.is_mock,
                "duration_seconds": run.duration_seconds,
                "final_metrics": run.final_metrics_json,
                "primary_metric": primary_metric(
                    run.final_metrics_json,
                    template_key=run_job.template_key if run_job else None,
                    preferred=(run_job.config_json or {}).get("metric_for_best_model")
                    if run_job
                    else None,
                ),
                "created_at": run.created_at,
            }
        )

    # Total GPU hours: the SAME per-run definition as the quota
    # (`resources.GPU_HOURS_DEFINITION`). It used to be a raw sum of durations,
    # including demo runs and excluding orphaned runs.
    total_seconds = int(
        (
            await session.execute(
                scoped(
                    select(func.coalesce(func.sum(gpu_seconds_expression(utcnow())), 0))
                    .select_from(TrainingRun)
                    .join(TrainingJob, TrainingJob.id == TrainingRun.job_id),
                    TrainingRun.project_id,
                )
            )
        ).scalar_one()
        or 0
    )

    # Best results: last 30 days, by primary metric PER TEMPLATE.
    # The "best" used to be chosen separately for every key; numbers that are not
    # quality, such as `learning_rate` and `epoch`, were also listed as "best
    # metric", and metrics of different tasks were mixed together.
    # Only the needed columns: the window can contain thousands of runs and a run +
    # job object (repro_json, config_json ...) used to be loaded for each one.
    since = utcnow() - timedelta(days=30)
    best_metrics: dict[str, Any] = {}
    best_rows: Sequence[Row[uuid.UUID, dict[str, Any], uuid.UUID, str, str, str | None]] = (
        await session.execute(
            scoped(
                select(
                    TrainingRun.id,
                    TrainingRun.final_metrics_json,
                    TrainingJob.id,
                    TrainingJob.template_key,
                    TrainingJob.name,
                    TrainingJob.config_json["metric_for_best_model"].as_string(),
                )
                .join(TrainingJob, TrainingJob.id == TrainingRun.job_id)
                .where(TrainingRun.created_at >= since, TrainingRun.is_mock.is_(False)),
                TrainingRun.project_id,
            )
        )
    ).all()
    for run_id, final_metrics, job_id, template_key, job_name, preferred in best_rows:
        primary = primary_metric(final_metrics, template_key=template_key, preferred=preferred)
        if primary is None:
            continue
        current = best_metrics.get(template_key)
        if current is None or (
            current["key"] == primary["key"]
            and is_better(primary["key"], primary["value"], current["value"])
        ):
            best_metrics[template_key] = {
                **primary,
                "run_id": str(run_id),
                "job_id": str(job_id),
                "name": job_name,
            }

    lifecycle = await _lifecycle(session, scoped)
    attention = await _attention(session, scoped)

    disk = await disk_status(session)
    export_count = int(
        (
            await session.execute(scoped(select(func.count(ExportJob.id)), ExportJob.project_id))
        ).scalar_one()
    )

    # The node that REALLY takes jobs on this install: bound to the active provider,
    # the last to send a heartbeat. If the dashboard showed only the target GPU from
    # .env, it would say "NVIDIA GeForce RTX 4060" on a MacBook.
    detected_node = (
        await session.execute(
            select(ComputeNode)
            .join(ComputeProviderRecord, ComputeProviderRecord.id == ComputeNode.provider_id)
            .where(ComputeProviderRecord.kind == settings.compute_provider)
            .where(ComputeNode.last_heartbeat_at.is_not(None))
            .order_by(desc(ComputeNode.last_heartbeat_at))
            .limit(1)
        )
    ).scalar_one_or_none()

    # The SAME node and the SAME capacity rule as preflight.
    from app.services import nodes
    from app.services.training_jobs import _node_capacity_mb

    capacity_mb, capacity_source = await _node_capacity_mb(await nodes.current_node(session))

    return {
        "counts": {
            "datasets": dataset_count,
            "models": model_count,
            "runs": run_count,
            "promoted_versions": promoted_count,
            "exports": export_count,
        },
        "active_runs": active_payload,
        "recent_runs": recent_payload,
        "queue_length": await queue_length(QUEUE_GPU),
        "total_gpu_seconds": total_seconds,
        "total_gpu_hours": round(total_seconds / 3600, 2),
        "gpu_hours_definition": GPU_HOURS_DEFINITION,
        "gpu_hours_period": "all_time",
        "best_metrics": best_metrics,
        "lifecycle": lifecycle,
        "attention": attention,
        "disk": disk.to_dict(),
        "gpu": {
            # The configured values are the PLANNING BUDGET: preflight and the
            # capacity calculation use them and they describe the target
            # machine. The machine being worked on may be a different one.
            "name": settings.gpu_name,
            "vram_total_mb": settings.gpu_vram_total_mb,
            "provider": settings.compute_provider,
            # The node actually reported on this machine. Stays None if absent;
            # no estimate is produced.
            "detected_name": detected_node.gpu_model if detected_node else None,
            "detected_vram_total_mb": (detected_node.vram_total_mb if detected_node else None),
            "detected_hostname": detected_node.hostname if detected_node else None,
            # The capacity preflight REALLY compares against and its source: the
            # measured node, otherwise the active hardware profile (single source,
            # BUG-DEPLOY-6). `vram_total_mb` is only the configured value; the dashboard
            # used to show it as the "planning budget" (8 GiB on a 36 GB machine).
            "capacity_mb": capacity_mb,
            "capacity_source": capacity_source,
        },
    }


async def _lifecycle(session: DbSession, scoped: _Scope) -> dict[str, int]:
    """REAL counts for the steps of the first-model path.

    The roadmap on the dashboard is computed from these; there is no fake progress.
    For the "Dataset" step the existence of a dataset is not enough: training
    starts only with a READY (validated) version.
    """
    ready_datasets = await _count(
        session,
        scoped(
            select(func.count(func.distinct(Dataset.id)))
            .join(DatasetVersion, DatasetVersion.dataset_id == Dataset.id)
            .where(
                Dataset.archived_at.is_(None),
                DatasetVersion.status == DatasetVersionStatus.READY,
            ),
            Dataset.project_id,
        ),
    )
    completed_runs = await _count(
        session,
        scoped(
            select(func.count(TrainingJob.id)).where(TrainingJob.status == JobStatus.COMPLETED),
            TrainingJob.project_id,
        ),
    )
    evaluations = await _count(
        session,
        scoped(
            select(func.count(EvaluationRun.id)).where(EvaluationRun.status == "completed"),
            EvaluationRun.project_id,
        ),
    )
    model_versions = await _count(
        session,
        scoped(
            select(func.count(ModelVersion.id))
            .join(FineTunedModel, FineTunedModel.id == ModelVersion.fine_tuned_model_id)
            .where(ModelVersion.archived_at.is_(None)),
            FineTunedModel.project_id,
        ),
    )
    completed_exports = await _count(
        session,
        scoped(
            select(func.count(ExportJob.id)).where(ExportJob.status == ExportStatus.COMPLETED),
            ExportJob.project_id,
        ),
    )
    return {
        "ready_datasets": ready_datasets,
        "completed_runs": completed_runs,
        "completed_evaluations": evaluations,
        "model_versions": model_versions,
        "completed_exports": completed_exports,
    }


async def _attention(session: DbSession, scoped: _Scope) -> dict[str, Any]:
    """Actionable items: failed runs, pending approvals, orphaned jobs and the
    (unprotected) checkpoints that take the most disk space."""
    since = utcnow() - ATTENTION_WINDOW
    failed_filter = (
        TrainingJob.status == JobStatus.FAILED,
        TrainingJob.created_at >= since,
    )
    failed_rows = list(
        (
            await session.execute(
                scoped(
                    select(TrainingJob)
                    .where(*failed_filter)
                    .order_by(desc(TrainingJob.created_at))
                    .limit(5),
                    TrainingJob.project_id,
                )
            )
        ).scalars()
    )
    failed_total = await _count(
        session,
        scoped(select(func.count(TrainingJob.id)).where(*failed_filter), TrainingJob.project_id),
    )
    pending_approvals = await _count(
        session,
        scoped(
            select(func.count(ApprovalRequest.id)).where(
                ApprovalRequest.status == approval_service.PENDING
            ),
            ApprovalRequest.project_id,
        ),
    )
    orphaned = await _count(
        session,
        scoped(
            select(func.count(TrainingJob.id)).where(TrainingJob.status == JobStatus.ORPHANED),
            TrainingJob.project_id,
        ),
    )
    size = func.coalesce(func.sum(Checkpoint.size_bytes), 0)
    heavy_rows = (
        await session.execute(
            scoped(
                select(TrainingJob.id, TrainingJob.name, size, func.count(Checkpoint.id))
                .join(TrainingRun, TrainingRun.job_id == TrainingJob.id)
                .join(Checkpoint, Checkpoint.run_id == TrainingRun.id)
                .where(Checkpoint.deleted_at.is_(None), Checkpoint.is_protected.is_(False))
                .group_by(TrainingJob.id, TrainingJob.name)
                .order_by(desc(size))
                .limit(3),
                TrainingJob.project_id,
            )
        )
    ).all()
    return {
        "window_days": ATTENTION_WINDOW.days,
        "failed_runs": [
            {
                "job_id": str(job.id),
                "name": job.name,
                "error_code": job.error_code,
                "error_message": job.error_message,
                "finished_at": job.finished_at,
                "created_at": job.created_at,
            }
            for job in failed_rows
        ],
        "failed_runs_total": failed_total,
        "pending_approvals": pending_approvals,
        "orphaned_jobs": orphaned,
        # Reclaimable space: protected checkpoints (best / tied to a version) are
        # not counted, because cleanup does not reclaim them.
        "checkpoint_heavy_runs": [
            {
                "job_id": str(job_id),
                "name": name,
                "checkpoint_bytes": int(total or 0),
                "checkpoints": int(count or 0),
            }
            for job_id, name, total, count in heavy_rows
            if total
        ],
    }
