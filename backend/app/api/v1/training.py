"""Training templates, jobs and runs."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Query, Request
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import aggregate_order_by
from sqlalchemy.orm import defer, load_only

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    assert_dataset_version_in_project,
    client_ip,
    get_project_for_user,
    resolve_project_scope,
    scope_to_projects,
    visible_project_ids,
)
from app.core.config import settings
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.db.base import utcnow
from app.models.dataset import Dataset, DatasetVersion
from app.models.enums import JobStatus
from app.models.model import BaseModelCatalog
from app.models.outputs import Artifact, Checkpoint
from app.models.sweep import HyperparameterSweep
from app.models.training import JobEvent, TrainingJob, TrainingLog, TrainingMetric, TrainingRun
from app.schemas.common import DeleteConfirmation, MessageResponse, Page
from app.schemas.training import (
    CancelRequest,
    CheckpointOut,
    GenerationSample,
    GenerationSamplesOut,
    JobCreate,
    JobDeleteResult,
    JobDetail,
    JobEventOut,
    JobOut,
    LogLine,
    MetricPoint,
    MetricSeries,
    PreflightRequest,
    PreflightResult,
    ResumeRequest,
    RunOut,
    SweepCreate,
    SweepDeleteResult,
    SweepDetail,
    SweepOut,
    SweepPlan,
    SweepPlanRequest,
    SweepUpdate,
    TemplateOut,
    TokenizationPreviewRequest,
)
from app.services import datasets as dataset_service
from app.services import metric_sampling, retention, storage
from app.services import training_jobs as service
from app.services.audit import AuditAction, record_audit
from app.services.credentials import hf_token_configured
from app.services.dataset_validation import split_jsonl_lines
from app.services.queue import QUEUE_GPU, enqueue
from app.services.run_preview import build_preview
from app.templates import all_templates, get_template

router = APIRouter(tags=["training"])


# --- Templates -------------------------------------------------------------


@router.get(
    "/templates",
    response_model=list[TemplateOut],
    summary="Training templates",
    dependencies=[Allow("authenticated")],
)
async def list_templates(session: DbSession, _user: CurrentUser) -> list[TemplateOut]:
    """Templates and defaults adjusted for THIS MACHINE.

    The schema defaults are written for CUDA (QLoRA). On a node without
    bitsandbytes, a form opened with these defaults failed preflight on the first
    try. The defaults are adjusted on the server for the node's capability;
    `hardware_defaults` says what changed and why.
    """
    from app.services import nodes, training_defaults

    node = await nodes.current_node(session)
    items: list[TemplateOut] = []
    for spec in all_templates():
        hardware = training_defaults.hardware_defaults(spec, node)
        items.append(
            TemplateOut(
                key=spec.key,
                name=spec.name,
                description=spec.description,
                modality=str(spec.modality),
                task_type=str(spec.task_type),
                version=spec.version,
                accepted_formats=[str(f) for f in spec.accepted_formats],
                requires_base_model=spec.requires_base_model,
                requires_tokenization_preview=spec.requires_tokenization_preview,
                supports_resume=spec.supports_resume,
                supports_generation_samples=spec.supports_generation_samples,
                supports_init_from=spec.supports_init_from,
                tags=list(spec.tags),
                config_schema=training_defaults.apply_schema_defaults(
                    spec.config_schema(), hardware.get("overrides") or {}
                ),
                hardware_defaults=hardware,
            )
        )
    return items


# --- Preflight and preview -------------------------------------------------


@router.post(
    "/training/preflight",
    response_model=PreflightResult,
    summary="VRAM and configuration preflight check",
    # The calculation writes no record: everyone who reads the project sees the preflight.
    dependencies=[Allow("project:read")],
)
async def preflight(
    payload: PreflightRequest, session: DbSession, user: CurrentUser
) -> PreflightResult:
    await get_project_for_user(session, payload.project_id, user)
    await _assert_dataset_in_project(session, user, payload.project_id, payload.dataset_version_id)
    return await service.preflight(session, payload)


async def _assert_dataset_in_project(
    session: DbSession, user: Any, project_id: uuid.UUID, version_id: uuid.UUID | None
) -> None:
    """The training dataset version must belong to the job's project.

    Only `project_id` used to be checked: by giving another project's version id,
    training (and preflight statistics) could be run with that project's data.
    """
    if version_id is not None:
        await assert_dataset_version_in_project(
            session, user, project_id=project_id, version_id=version_id
        )


@router.post(
    "/training/run-preview",
    summary="Preview of the config.json sent to the container",
    dependencies=[Allow("project:read")],
)
async def run_preview(
    payload: PreflightRequest, session: DbSession, user: CurrentUser
) -> dict[str, Any]:
    """Show what the form in the UI turns into behind the scenes.

    The returned `config_json` is produced by the SAME function as the real run's
    `/workspace/config.json` file; it is not a sample or an approximation. Only
    `run_id` / `mlflow_run_id` are placeholders, because they are produced at
    queue time.
    """
    await get_project_for_user(session, payload.project_id, user)
    await _assert_dataset_in_project(session, user, payload.project_id, payload.dataset_version_id)
    # The config that passed schema and range validation is used, not the raw form.
    # Fields not sent get the SAME node defaults as preflight.
    from app.services import nodes, training_defaults

    spec = get_template(payload.template_key)
    node = await nodes.current_node(session)
    resolved = spec.parse_config(
        training_defaults.fill_hardware_defaults(spec, payload.config, node)
    ).model_dump()
    if resolved.get("quantization") == training_defaults.AUTO_QUANTIZATION:
        # `auto` is resolved with the memory estimate; the preview shows the same
        # decision as the real job.
        decided = await service.preflight(session, payload)
        resolved["quantization"] = decided.resolved_config["quantization"]
    return await build_preview(
        session,
        template_key=payload.template_key,
        config=resolved,
        dataset_version_id=payload.dataset_version_id,
        base_model_id=payload.base_model_id,
        resume_from_checkpoint_id=None,
        hf_token_configured=await hf_token_configured(),
        init_from_model_version_id=payload.init_from_model_version_id,
        raw_config=payload.config,
    )


@router.post(
    "/training/tokenization-preview",
    summary="Tokenization and label-mask preview (required for SFT)",
    dependencies=[Allow("training:run")],
)
async def tokenization_preview(
    payload: TokenizationPreviewRequest, session: DbSession, user: CurrentUser
) -> dict[str, Any]:
    from app.services.tokenization import build_preview

    spec = get_template(payload.template_key)
    if not spec.requires_tokenization_preview:
        raise ValidationError(
            f"The '{spec.key}' template does not use a tokenization preview.",
            code="preview_not_applicable",
        )
    # The fingerprint must match the resolution in job creation: missing fields
    # get the node default (see training_defaults.fill_hardware_defaults).
    from app.services import nodes, training_defaults

    node = await nodes.current_node(session)
    config = spec.parse_config(
        training_defaults.fill_hardware_defaults(spec, payload.config, node)
    ).model_dump()

    version = await dataset_service.get_version(session, payload.dataset_version_id)
    dataset = await dataset_service.get_dataset(session, version.dataset_id)
    await get_project_for_user(session, dataset.project_id, user)
    # If the client sent no format, the dataset's SAVED format is used;
    # preflight and training apply the same rule (BUG-22).
    service.resolve_dataset_format(spec, payload.config, config, dataset.dataset_format)

    # Format compatibility is checked HERE too. The preflight check already rejects
    # it, but the preview runs BEFORE it and is the first screen the user sees. For an
    # incompatible dataset the preview could not find the fields and rendered every
    # row EMPTY; the result looked "successful" but was a meaningless output
    # (token_count always the same, content empty).
    if spec.accepted_formats and dataset.dataset_format not in {
        str(fmt) for fmt in spec.accepted_formats
    }:
        raise ValidationError(
            f"The '{spec.key}' template does not accept the '{dataset.dataset_format}' "
            f"format. Accepted: {', '.join(str(f) for f in spec.accepted_formats)}.",
            code="format_mismatch",
            detail={
                "dataset_format": dataset.dataset_format,
                "accepted": [str(f) for f in spec.accepted_formats],
            },
        )

    base_model = (
        await session.execute(
            select(BaseModelCatalog).where(BaseModelCatalog.id == payload.base_model_id)
        )
    ).scalar_one_or_none()
    if base_model is None:
        raise NotFoundError("Base model not found.")
    model_ref = base_model.local_path or base_model.hf_id
    if not model_ref:
        raise ValidationError(
            "The base model has no hf_id or local_path.", code="model_ref_missing"
        )

    # Only row files, streamed, and the first 2000 rows: media assets (PNG/WAV) are
    # not downloaded, a large file is not loaded fully into memory.
    rows: list[dict[str, Any]] = await dataset_service.read_version_rows(
        session, version, limit=2000
    )

    if not rows:
        raise ValidationError("The dataset has no readable rows.", code="empty_dataset")

    preview = await build_preview(
        model_ref=model_ref,
        rows=rows,
        dataset_format=str(config.get("dataset_format", dataset.dataset_format)),
        max_seq_length=int(config.get("max_seq_length", 1024)),
        chat_template_source=str(config.get("chat_template_source", "base_model")),
        custom_chat_template=config.get("custom_chat_template"),
        system_prompt=config.get("system_prompt"),
        train_on_completions_only=bool(config.get("train_on_completions_only", True)),
        pad_token=config.get("pad_token"),
        eos_token=config.get("eos_token"),
        padding_side=str(config.get("padding_side", "right")),
        sample_count=payload.sample_count,
        all_rows_for_stats=rows,
        # Continued pretraining uses these two settings; the preview must behave the
        # same as the training script.
        append_eos=bool(config.get("append_eos", True)),
        packing=bool(config.get("packing", False)),
    )
    from app.services.tokenization import preview_fingerprint

    # The confirmation fingerprint must be verifiable on the server (BUG-5).
    preview.fingerprint = preview_fingerprint(
        template_key=spec.key,
        dataset_version_id=payload.dataset_version_id,
        base_model_id=payload.base_model_id,
        config=config,
    )
    return preview.to_dict()


# --- Jobs ------------------------------------------------------------------


@router.post(
    "/training/jobs",
    response_model=JobDetail,
    status_code=201,
    summary="Start a training run",
    dependencies=[Allow("training:run")],
)
async def create_job(
    payload: JobCreate, request: Request, session: DbSession, user: CurrentUser
) -> JobDetail:
    await get_project_for_user(session, payload.project_id, user)
    await _assert_dataset_in_project(session, user, payload.project_id, payload.dataset_version_id)
    job = await service.create_job(session, payload, user_id=user.id)
    await record_audit(
        session,
        action=AuditAction.JOB_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="training_job",
        object_id=job.id,
        project_id=job.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "template": job.template_key,
            "estimated_vram_mb": job.estimated_vram_mb,
            "is_mock": job.is_mock,
        },
    )
    await session.commit()
    await enqueue("run_training_job", str(job.id), queue=QUEUE_GPU, priority=job.priority)
    detail = JobDetail.model_validate(job)
    detail.queue_position = await service.queue_position(session, job)
    return detail


@router.post(
    "/training/sweeps",
    response_model=SweepOut,
    status_code=201,
    summary="Start a hyperparameter sweep",
    dependencies=[Allow("training:run")],
)
async def create_sweep(
    payload: SweepCreate, request: Request, session: DbSession, user: CurrentUser
) -> SweepOut:
    """Generate trials from the search space and queue them.

    There is NO separate runner: every trial is a normal training job and goes
    through all the rules unchanged, including preflight, the VRAM gate, the disk
    threshold, the queue and retention. The single-GPU constraint is thus kept --
    trials run in turn.
    """
    await get_project_for_user(session, payload.project_id, user)
    await _assert_dataset_in_project(session, user, payload.project_id, payload.dataset_version_id)
    sweep, jobs = await service.create_sweep(session, payload, user_id=user.id)
    await record_audit(
        session,
        action=AuditAction.SWEEP_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="hyperparameter_sweep",
        object_id=sweep.id,
        project_id=sweep.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "template": sweep.template_key,
            "strategy": sweep.strategy,
            "requested": sweep.requested_trials,
            "queued": sweep.queued_trials,
            "rejected": len(sweep.rejected_json or []),
        },
    )
    await session.commit()
    for job in jobs:
        await enqueue("run_training_job", str(job.id), queue=QUEUE_GPU, priority=job.priority)
    return SweepOut.model_validate(sweep)


@router.post(
    "/training/sweeps/plan",
    response_model=SweepPlan,
    summary="Sweep plan (preflight without creating)",
    dependencies=[Allow("project:read")],
)
async def plan_sweep(payload: SweepPlanRequest, session: DbSession, user: CurrentUser) -> SweepPlan:
    """Preflight result, estimated VRAM and duration of every trial; no record is written.

    The UI calls this as the form changes: the user sees which combination will be
    rejected and why before pressing "Start sweep".
    """
    await get_project_for_user(session, payload.project_id, user)
    await _assert_dataset_in_project(session, user, payload.project_id, payload.dataset_version_id)
    return SweepPlan.model_validate(await service.plan_sweep(session, payload))


@router.get(
    "/training/init-from-candidates",
    summary="Chainable model versions",
    dependencies=[Allow("project:read")],
)
async def init_from_candidates(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID = Query(),
    template_key: str = Query(max_length=80),
    base_model_id: uuid.UUID | None = Query(default=None),
) -> list[dict[str, Any]]:
    """Model versions whose weights this job can start from.

    The eligibility rule lives ON THE SERVER: the UI does not compute which version
    can be chained, it asks. Keeping the same rule in two places has caused drift
    many times in this project.

    The conditions are the same as `resolve_init_from_version`: same project, same
    base model, a causal LM template that produces an adapter, a checkpoint that is
    not deleted, a non-mock version.
    """
    await get_project_for_user(session, project_id, user)
    spec = get_template(template_key)
    if not spec.supports_init_from:
        return []

    from app.models.model import FineTunedModel, ModelVersion
    from app.models.outputs import Checkpoint

    chainable = {item.key for item in all_templates() if item.supports_init_from}

    stmt = (
        select(ModelVersion, FineTunedModel, TrainingJob)
        .join(FineTunedModel, FineTunedModel.id == ModelVersion.fine_tuned_model_id)
        .join(TrainingRun, TrainingRun.id == ModelVersion.source_run_id)
        .join(TrainingJob, TrainingJob.id == TrainingRun.job_id)
        .join(Checkpoint, Checkpoint.id == ModelVersion.source_checkpoint_id)
        .where(
            TrainingJob.project_id == project_id,
            TrainingJob.template_key.in_(chainable),
            ModelVersion.is_mock.is_(False),
            Checkpoint.deleted_at.is_(None),
        )
        .order_by(ModelVersion.created_at.desc())
        .limit(50)
    )
    if base_model_id is not None:
        stmt = stmt.where(TrainingJob.base_model_id == base_model_id)

    rows = (await session.execute(stmt)).all()
    return [
        {
            "id": str(version.id),
            "model_name": model.name,
            "version_no": version.version_no,
            "source_template_key": job.template_key,
            "status": version.status,
            "created_at": version.created_at.isoformat(),
        }
        for version, model, job in rows
    ]


@router.get(
    "/training/sweeps",
    response_model=list[SweepOut],
    summary="Sweeps",
    dependencies=[Allow("project:read")],
)
async def list_sweeps(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID = Query(),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[SweepOut]:
    await get_project_for_user(session, project_id, user)
    rows = (
        await session.execute(
            select(HyperparameterSweep)
            .where(HyperparameterSweep.project_id == project_id)
            .order_by(HyperparameterSweep.created_at.desc(), HyperparameterSweep.id.desc())
            .limit(limit)
            .offset(offset)
        )
    ).scalars()
    return [SweepOut.model_validate(row) for row in rows]


async def _load_sweep(session: DbSession, sweep_id: uuid.UUID, user: Any) -> HyperparameterSweep:
    sweep = (
        await session.execute(select(HyperparameterSweep).where(HyperparameterSweep.id == sweep_id))
    ).scalar_one_or_none()
    if sweep is None:
        raise NotFoundError("Sweep not found.")
    await get_project_for_user(session, sweep.project_id, user)
    return sweep


async def _sweep_detail(session: DbSession, sweep: HyperparameterSweep) -> SweepDetail:
    """Rank trials by metric.

    Naming the best is not enough: if the gap between the winner and the second is
    small, the ranking can change with the next seed. The gap and the spread across
    trials are reported together.
    """
    from app.services import sweeps as sweep_service

    rows = (
        await session.execute(
            select(TrainingJob, TrainingRun)
            .outerjoin(TrainingRun, TrainingRun.job_id == TrainingJob.id)
            .where(TrainingJob.sweep_id == sweep.id)
            .order_by(TrainingJob.queued_at)
        )
    ).all()

    trials: list[dict[str, Any]] = []
    finished_metrics: list[dict[str, Any]] = []
    for job, run in rows:
        metrics = (run.final_metrics_json if run else None) or {}
        if job.status == "completed":
            finished_metrics.append(metrics)
        trials.append(
            {
                "job_id": str(job.id),
                "name": job.name,
                "status": job.status,
                "config": job.config_json,
                "metric_value": sweep_service.metric_value(metrics, sweep.metric_key),
                "duration_seconds": run.duration_seconds if run else None,
                "error_code": job.error_code,
                # A shrunk retry after OOM: its configuration is the shrunk setting,
                # not what the sweep generated.
                "retry_of_job_id": str(job.retry_of_job_id) if job.retry_of_job_id else None,
            }
        )

    detail = SweepDetail.model_validate(sweep)
    detail.summary = sweep_service.summarize(trials, sweep.metric_key, sweep=sweep)
    # Metrics the completed trials REALLY produced: if the ranking metric is not among
    # them (free text in old sweeps) the user can change the metric and re-rank;
    # trials do not run again.
    reported = sweep_service.reported_metrics(finished_metrics)
    detail.summary["reported_metrics"] = reported
    detail.summary["metric_options"] = sorted(
        set(sweep_service.metric_options(sweep.template_key)) | set(reported) | {sweep.metric_key}
    )
    detail.summary["metric_missing"] = bool(finished_metrics) and not any(
        trial["metric_value"] is not None for trial in trials
    )
    return detail


@router.get(
    "/training/sweeps/{sweep_id}",
    response_model=SweepDetail,
    summary="Sweep results (leaderboard)",
    dependencies=[Allow("project:read")],
)
async def get_sweep(sweep_id: uuid.UUID, session: DbSession, user: CurrentUser) -> SweepDetail:
    sweep = await _load_sweep(session, sweep_id, user)
    return await _sweep_detail(session, sweep)


@router.patch(
    "/training/sweeps/{sweep_id}",
    response_model=SweepDetail,
    summary="Change the sweep's ranking metric",
    dependencies=[Allow("training:run")],
)
async def update_sweep(
    sweep_id: uuid.UUID,
    payload: SweepUpdate,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> SweepDetail:
    """The ranking metric can change later; trials do NOT RUN again.

    The metric must be one of the metrics the trials produced or the template
    reports.
    """
    from app.services import sweeps as sweep_service

    sweep = await _load_sweep(session, sweep_id, user)
    detail = await _sweep_detail(session, sweep)
    raw = payload.metric_key.strip()
    if raw in detail.summary.get("reported_metrics", []):
        metric_key = raw
    else:
        metric_key = sweep_service.normalize_metric_key(sweep.template_key, raw)
    previous = sweep.metric_key
    sweep.metric_key = metric_key
    await record_audit(
        session,
        action=AuditAction.SWEEP_UPDATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="hyperparameter_sweep",
        object_id=sweep.id,
        project_id=sweep.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"metric_key": {"from": previous, "to": metric_key}},
    )
    await session.commit()
    return await _sweep_detail(session, sweep)


@router.post(
    "/training/sweeps/{sweep_id}/cancel",
    response_model=SweepDetail,
    summary="Cancel the pending and running trials of a sweep",
    dependencies=[Allow("training:run", archived_ok=True)],
)
async def cancel_sweep(
    sweep_id: uuid.UUID,
    payload: CancelRequest,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> SweepDetail:
    """Queued trials stop right away, the running trial stops with SIGTERM.

    The only way to stop a sweep used to be cancelling every trial one by one;
    8 separate confirmations for an 8-trial sweep.
    """
    from app.services import job_state

    sweep = await _load_sweep(session, sweep_id, user)
    jobs = (
        (await session.execute(select(TrainingJob).where(TrainingJob.sweep_id == sweep.id)))
        .scalars()
        .all()
    )
    active = [
        job for job in jobs if not job_state.is_terminal(job.status) and not job.cancel_requested_at
    ]
    if not active:
        raise ConflictError(
            "The sweep has no pending or running trial to cancel.",
            code="sweep_not_active",
        )
    for job in active:
        await service.request_cancel(session, job, reason=payload.reason)
    await record_audit(
        session,
        action=AuditAction.SWEEP_CANCEL,
        user_id=user.id,
        actor_email=user.email,
        object_type="hyperparameter_sweep",
        object_id=sweep.id,
        project_id=sweep.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"reason": payload.reason, "trials": len(active)},
    )
    await session.commit()
    await session.refresh(sweep)
    return await _sweep_detail(session, sweep)


@router.post(
    "/training/sweeps/{sweep_id}/delete",
    response_model=SweepDeleteResult,
    summary="Delete a sweep (requires name confirmation)",
    dependencies=[Allow("training:delete", archived_ok=True)],
)
async def delete_sweep(
    sweep_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> SweepDeleteResult:
    """Trials that never ran are deleted with the sweep; trials that ran stay as training jobs.

    A sweep with a waiting or running trial is not deleted (`sweep_active`):
    `POST /training/sweeps/{id}/cancel` first.
    """
    sweep = await _load_sweep(session, sweep_id, user)
    if payload.confirm_name != sweep.name:
        raise ValidationError(
            "To confirm, you must type the sweep name exactly.",
            code="confirmation_mismatch",
            detail={"expected": sweep.name},
        )
    name, project_id = sweep.name, sweep.project_id
    result = await service.delete_sweep(session, sweep)
    await record_audit(
        session,
        action=AuditAction.SWEEP_DELETE,
        user_id=user.id,
        actor_email=user.email,
        object_type="hyperparameter_sweep",
        object_id=sweep_id,
        project_id=project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"name": name, "reason": payload.reason, **result},
    )
    await session.commit()
    return SweepDeleteResult(**result)


@router.get(
    "/training/jobs",
    response_model=Page[JobOut],
    summary="List jobs",
    dependencies=[Allow("project:read")],
)
async def list_jobs(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID | None = Query(default=None),
    status: list[str] | None = Query(default=None),
    template_key: str | None = Query(default=None),
    search: str | None = Query(default=None, max_length=200),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Page[JobOut]:
    scope = await resolve_project_scope(session, user, project_id)
    rows, total = await service.list_jobs(
        session,
        project_id=project_id,
        status=status,
        template_key=template_key,
        search=search,
        limit=limit,
        offset=offset,
        project_ids=scope,
    )
    from app.services.metric_semantics import primary_metric

    rows = list(rows)
    # The LATEST run of every job in one query; the list shows the primary metric.
    latest: dict[uuid.UUID, TrainingRun] = {}
    if rows:
        for run in (
            await session.execute(
                select(TrainingRun)
                # Only what the primary metric needs: heavy columns such as repro_json
                # (avg. 2 KB) are not in the list response.
                .options(
                    load_only(
                        TrainingRun.id,
                        TrainingRun.job_id,
                        TrainingRun.final_metrics_json,
                        TrainingRun.created_at,
                    )
                )
                .where(TrainingRun.job_id.in_([j.id for j in rows]))
                .order_by(TrainingRun.created_at)
            )
        ).scalars():
            latest[run.job_id] = run
    items = []
    for job in rows:
        item = JobOut.model_validate(job)
        last_run = latest.get(job.id)
        if last_run is not None:
            item.primary_metric = primary_metric(
                last_run.final_metrics_json,
                template_key=job.template_key,
                preferred=(job.config_json or {}).get("metric_for_best_model"),
            )
        items.append(item)
    return Page(items=items, total=total, limit=limit, offset=offset)


@router.get(
    "/training/jobs/{job_id}",
    response_model=JobDetail,
    summary="Job detail",
    dependencies=[Allow("project:read")],
)
async def get_job(job_id: uuid.UUID, session: DbSession, user: CurrentUser) -> JobDetail:
    job = await service.get_job(session, job_id)
    await get_project_for_user(session, job.project_id, user)
    detail = JobDetail.model_validate(job)
    run = await service.latest_run(session, job_id)
    detail.run = await _run_out(session, run) if run else None
    detail.queue_position = await service.queue_position(session, job)
    if job.dataset_version_id:
        version = (
            await session.execute(
                select(DatasetVersion).where(DatasetVersion.id == job.dataset_version_id)
            )
        ).scalar_one_or_none()
        if version is not None:
            dataset = (
                await session.execute(select(Dataset).where(Dataset.id == version.dataset_id))
            ).scalar_one()
            detail.dataset_name = f"{dataset.name} v{version.version_no}"
    if job.base_model_id:
        base_model = (
            await session.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.id == job.base_model_id)
            )
        ).scalar_one_or_none()
        detail.base_model_name = base_model.display_name if base_model else None
    return detail


@router.post(
    "/training/jobs/{job_id}/cancel",
    response_model=JobOut,
    summary="Cancel a training run",
    dependencies=[Allow("training:run", archived_ok=True)],
)
async def cancel_job(
    job_id: uuid.UUID,
    payload: CancelRequest,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> JobOut:
    """Stop a running job with SIGTERM: the current step finishes, a checkpoint is written.

    Confirming by typing the job name is a safeguard in the UI; the API takes only
    an optional `reason` (S18: the summary used to say otherwise).
    """
    job = await service.get_job(session, job_id)
    await get_project_for_user(session, job.project_id, user)
    updated = await service.request_cancel(session, job, reason=payload.reason)
    await record_audit(
        session,
        action=AuditAction.JOB_CANCEL,
        user_id=user.id,
        actor_email=user.email,
        object_type="training_job",
        object_id=job_id,
        project_id=job.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"reason": payload.reason},
    )
    return JobOut.model_validate(updated)


@router.post(
    "/training/jobs/{job_id}/delete",
    response_model=JobDeleteResult,
    summary="Delete a finished training run (requires name confirmation)",
    dependencies=[Allow("training:delete", archived_ok=True)],
)
async def delete_job(
    job_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> JobDeleteResult:
    """Runs, metrics, logs, checkpoints and MinIO files are deleted.

    A waiting/running job, a sweep trial, a job that produced a model version or
    whose checkpoint was evaluated is not deleted (the lineage is kept).
    """
    job = await service.get_job(session, job_id)
    await get_project_for_user(session, job.project_id, user)
    if payload.confirm_name.strip() != job.name:
        raise ValidationError(
            "To confirm, type the training run name exactly.",
            code="confirmation_mismatch",
            detail={"expected": job.name},
        )
    name, project_id = job.name, job.project_id
    template_key, dataset_version_id = job.template_key, job.dataset_version_id
    result = await service.delete_job(session, job)
    await record_audit(
        session,
        action=AuditAction.TRAINING_JOB_DELETE,
        user_id=user.id,
        actor_email=user.email,
        object_type="training_job",
        object_id=job_id,
        project_id=project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "name": name,
            "template_key": template_key,
            "dataset_version_id": str(dataset_version_id) if dataset_version_id else None,
            "reason": payload.reason,
            **result,
        },
    )
    return JobDeleteResult(message="Training run deleted.", **result)


@router.post(
    "/training/jobs/{job_id}/resume",
    response_model=JobOut,
    status_code=201,
    summary="Resume from a checkpoint",
    dependencies=[Allow("training:run")],
)
async def resume_job(
    job_id: uuid.UUID,
    payload: ResumeRequest,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> JobOut:
    job = await service.get_job(session, job_id)
    await get_project_for_user(session, job.project_id, user)
    resumed = await service.create_resume_job(
        session,
        job,
        checkpoint_id=payload.checkpoint_id,
        user_id=user.id,
        name_suffix=payload.name_suffix,
    )
    await record_audit(
        session,
        action=AuditAction.JOB_RESUME,
        user_id=user.id,
        actor_email=user.email,
        object_type="training_job",
        object_id=resumed.id,
        project_id=job.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"resumed_from": str(job_id)},
    )
    await session.commit()
    await enqueue("run_training_job", str(resumed.id), queue=QUEUE_GPU, priority=resumed.priority)
    return JobOut.model_validate(resumed)


# --- Runs ------------------------------------------------------------------


async def _run_with_access(session: DbSession, run_id: uuid.UUID, user: CurrentUser) -> TrainingRun:
    run = (
        await session.execute(select(TrainingRun).where(TrainingRun.id == run_id))
    ).scalar_one_or_none()
    if run is None:
        raise NotFoundError("Run not found.")
    await get_project_for_user(session, run.project_id, user)
    return run


async def _run_out(session: Any, run: Any) -> RunOut:
    """Return the run with its resource summary.

    The summary is derived from the saved fields; no extra measurement is made. For
    energy, telemetry samples are read - if there is no power value (MPS) it stays None.
    """
    from app.services import resources
    from app.services.metric_semantics import primary_metric

    payload = RunOut.model_validate(run)
    payload.resource_usage = await resources.run_usage(session, run)
    job = (
        await session.execute(select(TrainingJob).where(TrainingJob.id == run.job_id))
    ).scalar_one_or_none()
    payload.primary_metric = primary_metric(
        run.final_metrics_json,
        template_key=job.template_key if job else None,
        preferred=(job.config_json or {}).get("metric_for_best_model") if job else None,
    )
    return payload


@router.get(
    "/runs",
    response_model=Page[RunOut],
    summary="List runs",
    dependencies=[Allow("project:read")],
)
async def list_runs(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Page[RunOut]:
    from sqlalchemy import func

    scope = await resolve_project_scope(session, user, project_id)
    # repro_json (environment, library versions; avg. 2 KB) is not in the response.
    stmt = scope_to_projects(
        select(TrainingRun).options(defer(TrainingRun.repro_json)), TrainingRun.project_id, scope
    )
    count_stmt = scope_to_projects(
        select(func.count(TrainingRun.id)), TrainingRun.project_id, scope
    )
    total = int((await session.execute(count_stmt)).scalar_one())
    rows = (
        await session.execute(
            stmt.order_by(TrainingRun.created_at.desc()).limit(limit).offset(offset)
        )
    ).scalars()
    return Page(
        items=[RunOut.model_validate(r) for r in rows], total=total, limit=limit, offset=offset
    )


@router.get(
    "/runs/compare",
    summary="Run comparison: is the difference real",
    dependencies=[Allow("project:read")],
)
async def compare_runs(
    session: DbSession,
    user: CurrentUser,
    jobs: str = Query(min_length=1, max_length=400, description="Comma-separated job IDs"),
    baseline: uuid.UUID | None = Query(default=None),
) -> dict[str, Any]:
    """Compare two or more runs on the SAME measurement.

    For every metric a verdict is given relative to the reference run:
    distinguishable, indistinguishable, incomparable, no interval. A winner is
    named ONLY when the 95% interval of the paired (per-sample) difference
    excludes zero; for a metric without per-sample scores, only when the two
    intervals do not overlap (`method` says which rule decided).

    The screen used to put in-training metrics side by side; which one was higher
    was visible, whether the difference was noise was not.
    """
    from app.services import comparison

    try:
        job_ids = [uuid.UUID(part) for part in jobs.split(",") if part.strip()]
    except ValueError as exc:
        raise ValidationError("Invalid job ID.", code="invalid_job_id") from exc
    if not 2 <= len(job_ids) <= 5:
        raise ValidationError(
            "A comparison takes between 2 and 5 runs.", code="compare_count_invalid"
        )
    for job_id in job_ids:
        job = (
            await session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
        ).scalar_one_or_none()
        if job is None:
            raise NotFoundError("Job not found.")
        await get_project_for_user(session, job.project_id, user)
    return await comparison.build(session, job_ids, baseline_job_id=baseline)


@router.get(
    "/runs/{run_id}",
    response_model=RunOut,
    summary="Run detail",
    dependencies=[Allow("project:read")],
)
async def get_run(run_id: uuid.UUID, session: DbSession, user: CurrentUser) -> RunOut:
    return await _run_out(session, await _run_with_access(session, run_id, user))


@router.get(
    "/runs/{run_id}/report", summary="Run report (Markdown)", dependencies=[Allow("project:read")]
)
async def run_report(run_id: uuid.UUID, session: DbSession, user: CurrentUser) -> dict[str, Any]:
    """A single-piece report of a single run.

    It repeats the data on the screen but adds two things: it MERGES information
    spread over five tabs and writes warnings drawn from the numbers (was automatic
    shrinking done, was energy really measured, is the gold set sufficient). It
    produces no new number.
    """
    from app.services import run_report as report_service

    run = await _run_with_access(session, run_id, user)
    markdown = await report_service.build_report(session, run)
    return {
        "run_id": str(run.id),
        "generated_at": utcnow().isoformat(),
        "markdown": markdown,
    }


@router.get(
    "/runs/{run_id}/evidence",
    summary="Run evidence: environment and preflight calibration",
    dependencies=[Allow("project:read")],
)
async def run_evidence(run_id: uuid.UUID, session: DbSession, user: CurrentUser) -> dict[str, Any]:
    """WHERE this run's numbers came from, in one place.

    It answers two questions:

    1. *Can I reproduce this?* It looks at the environment block in the repro
       package: the image's immutable id, git state, library versions,
       accelerator. One of three verdicts is returned, with the fact that brought
       the verdict down written out.
    2. *Did the preflight estimate hold?* It shows the VRAM estimate computed BEFORE
       the run and the peak MEASURED during the run in the same report; which
       seq/batch/quantization the estimate was made for is shown next to it.

    The two lived in separate places and nobody put them side by side.
    """
    from app.services import vram as vram_service

    run = await _run_with_access(session, run_id, user)
    job = (
        await session.execute(select(TrainingJob).where(TrainingJob.id == run.job_id))
    ).scalar_one_or_none()
    repro = run.repro_json or {}
    return {
        "run_id": str(run.id),
        "environment": repro.get("environment"),
        "git": repro.get("git"),
        "library_versions": repro.get("library_versions") or {},
        "dataset": repro.get("dataset") or {},
        "vram_calibration": vram_service.calibration_report(
            estimate=dict(job.vram_estimate_json or {}) if job else None,
            peak_vram_mb=run.peak_vram_mb,
            config=dict(job.config_json or {}) if job else None,
            peak_host_ram_mb=run.peak_host_ram_mb,
        ),
    }


@router.get(
    "/runs/{run_id}/metrics",
    response_model=list[MetricSeries],
    summary="Run metrics",
    dependencies=[Allow("project:read")],
)
async def run_metrics(
    run_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
    keys: list[str] | None = Query(default=None, max_length=100),
    max_points: int = Query(
        default=metric_sampling.DEFAULT_MAX_POINTS,
        ge=metric_sampling.MIN_POINTS,
        le=metric_sampling.MAX_POINTS_LIMIT,
        description=(
            "Maximum points per key. Extra points are thinned with min/max buckets; "
            "the first and last points are always included."
        ),
    ),
    after_step: int | None = Query(
        default=None, ge=-1, description="Only points AFTER this step (incremental fetch)"
    ),
) -> list[MetricSeries]:
    """Run metrics; at most `max_points` points per series.

    All points used to be loaded as ORM objects: 1.7 s of event loop and 20 MB of
    JSON for 10 keys x 20k steps. Now each key's columns are aggregated as arrays
    in the database (no Python object per row) and the series is downsampled while
    keeping peak/trough points.
    """
    await _run_with_access(session, run_id, user)
    metric = TrainingMetric
    order = (metric.step, metric.ts)
    stmt = select(
        metric.key,
        func.array_agg(aggregate_order_by(metric.step, *order)),
        func.array_agg(aggregate_order_by(metric.value, *order)),
        func.array_agg(aggregate_order_by(metric.epoch, *order)),
        # date_part returns float8 (extract returns numeric; decoding Decimal is slow).
        func.array_agg(aggregate_order_by(func.date_part("epoch", metric.ts), *order)),
    ).where(metric.run_id == run_id)
    if keys:
        stmt = stmt.where(metric.key.in_(keys))
    if after_step is not None:
        stmt = stmt.where(metric.step > after_step)
    rows = (await session.execute(stmt.group_by(metric.key).order_by(metric.key))).all()

    out: list[MetricSeries] = []
    for key, steps, values, epochs, stamps in rows:
        # A SINGLE point per step: the first (earliest) measurement at that step. Old
        # runners wrote the re-measurement of the best checkpoint as a second point at
        # the last step; the chart showed that instead of the step's real value. That
        # measurement is in the run's summary (`final_metrics_json`).
        distinct = [i for i in range(len(steps)) if i == 0 or steps[i] != steps[i - 1]]
        kept = metric_sampling.downsample_minmax(distinct, max_points, value=values.__getitem__)
        out.append(
            MetricSeries(
                key=key,
                points=[
                    MetricPoint(
                        step=steps[i],
                        epoch=epochs[i],
                        value=values[i],
                        ts=datetime.fromtimestamp(round(stamps[i], 6), tz=UTC),
                    )
                    for i in kept
                ],
                total_points=len(distinct),
                downsampled=len(kept) < len(distinct),
            )
        )
    return out


@router.get(
    "/runs/{run_id}/logs",
    response_model=list[LogLine],
    summary="Run logs",
    dependencies=[Allow("project:read")],
)
async def run_logs(
    run_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
    after_seq: int = Query(default=0, ge=0),
    level: str | None = Query(default=None),
    search: str | None = Query(default=None, max_length=200),
    limit: int = Query(default=500, ge=1, le=5000),
) -> list[LogLine]:
    await _run_with_access(session, run_id, user)
    stmt = select(TrainingLog).where(TrainingLog.run_id == run_id, TrainingLog.seq > after_seq)
    if level:
        stmt = stmt.where(TrainingLog.level == level.upper())
    if search:
        stmt = stmt.where(TrainingLog.message.ilike(f"%{search}%"))
    rows = (await session.execute(stmt.order_by(TrainingLog.seq).limit(limit))).scalars()
    return [LogLine(ts=r.ts, level=r.level, message=r.message, seq=r.seq) for r in rows]


@router.get(
    "/runs/{run_id}/events",
    response_model=list[JobEventOut],
    summary="Run timeline",
    dependencies=[Allow("project:read")],
)
async def run_events(
    run_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
    limit: int = Query(default=200, ge=1, le=1000),
    types: list[str] | None = Query(
        default=None,
        alias="type",
        max_length=20,
        description="Only these event types (e.g. status, stage, checkpoint, error)",
    ),
) -> list[JobEventOut]:
    """Status/stage/checkpoint/error events, newest first.

    Metric events are no longer written to the timeline (`training_metrics`
    already keeps them); `metric` rows in old records are also left out by
    default - otherwise the 200-item window filled up with metrics and status
    transitions were not visible. Use `type=metric` if wanted.
    """
    run = await _run_with_access(session, run_id, user)
    type_filter = JobEvent.type.in_(types) if types else JobEvent.type != "metric"
    stmt = select(JobEvent).where(JobEvent.job_id == run.job_id, type_filter)
    rows = (await session.execute(stmt.order_by(JobEvent.ts.desc()).limit(limit))).scalars()
    return [JobEventOut.model_validate(e) for e in rows]


@router.get(
    "/runs/{run_id}/checkpoints",
    response_model=list[CheckpointOut],
    summary="Run checkpoints",
    dependencies=[Allow("project:read")],
)
async def run_checkpoints(
    run_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
    include_deleted: bool = Query(default=False),
) -> list[CheckpointOut]:
    await _run_with_access(session, run_id, user)
    stmt = select(Checkpoint).where(Checkpoint.run_id == run_id)
    if not include_deleted:
        stmt = stmt.where(Checkpoint.deleted_at.is_(None))
    rows = (await session.execute(stmt.order_by(Checkpoint.step.desc()))).scalars()
    return [CheckpointOut.model_validate(c) for c in rows]


@router.post(
    "/checkpoints/{checkpoint_id}/protect",
    response_model=CheckpointOut,
    summary="Protect a checkpoint from retention",
    dependencies=[Allow("training:run", archived_ok=True)],
)
async def protect_checkpoint(
    checkpoint_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
    protect: bool = Query(default=True),
) -> CheckpointOut:
    checkpoint = (
        await session.execute(select(Checkpoint).where(Checkpoint.id == checkpoint_id))
    ).scalar_one_or_none()
    if checkpoint is None:
        raise NotFoundError("Checkpoint not found.")
    run = await _run_with_access(session, checkpoint.run_id, user)
    assert run is not None
    checkpoint.is_protected = protect
    await session.flush()
    return CheckpointOut.model_validate(checkpoint)


@router.post(
    "/checkpoints/{checkpoint_id}/delete",
    response_model=MessageResponse,
    summary="Delete a checkpoint (requires name confirmation)",
    dependencies=[Allow("training:delete", archived_ok=True)],
)
async def delete_checkpoint(
    checkpoint_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
    allow_best: bool = Query(
        default=False,
        description=(
            "Also delete the run's BEST checkpoint. Rejected by default; given "
            "explicitly to reclaim the weight space of an archived version."
        ),
    ),
) -> MessageResponse:
    checkpoint = (
        await session.execute(select(Checkpoint).where(Checkpoint.id == checkpoint_id))
    ).scalar_one_or_none()
    if checkpoint is None:
        raise NotFoundError("Checkpoint not found.")
    run = await _run_with_access(session, checkpoint.run_id, user)
    expected = f"step-{checkpoint.step}"
    if payload.confirm_name != expected:
        raise ValidationError(
            f"To confirm, you must type '{expected}'.",
            code="confirmation_mismatch",
            detail={"expected": expected},
        )
    if checkpoint.deleted_at is not None:
        raise ConflictError("The checkpoint is already deleted.", code="checkpoint_deleted")
    if checkpoint.is_protected:
        raise ConflictError(
            "A protected checkpoint cannot be deleted; remove the protection first.",
            code="checkpoint_protected",
        )
    # This checkpoint is the model version's weights: if it is deleted, the version's
    # evaluation and export fail with "no weights". Only protection used to be
    # checked. ARCHIVED versions do not count as a blocker: archiving retires the
    # version and only this way can the weights' space be reclaimed (the message used
    # to say "archive first" but the code also counted archived versions as a blocker).
    from app.models.model import FineTunedModel, ModelVersion

    bound = (
        await session.execute(
            select(FineTunedModel.name, ModelVersion.version_no)
            .join(FineTunedModel, FineTunedModel.id == ModelVersion.fine_tuned_model_id)
            .where(
                ModelVersion.source_checkpoint_id == checkpoint.id,
                ModelVersion.archived_at.is_(None),
            )
            .order_by(ModelVersion.version_no)
        )
    ).all()
    if bound:
        names = [f"{name} v{version_no}" for name, version_no in bound]
        raise ConflictError(
            f"This checkpoint holds the weights of these model versions: {', '.join(names)}; "
            "if it is deleted, the versions can no longer be evaluated or exported. "
            "Archive those versions first.",
            code="checkpoint_in_use",
            detail={"model_versions": names},
        )
    # The best checkpoint is the run's default weights: version creation and
    # evaluation use it; the retention policy never deletes it either.
    if (checkpoint.is_best or run.best_checkpoint_id == checkpoint.id) and not allow_best:
        raise ConflictError(
            "The best checkpoint cannot be deleted: creating a version from the run and "
            "evaluation use these weights.",
            code="checkpoint_best",
        )
    await retention.delete_checkpoint(session, checkpoint, reason="manual")
    await record_audit(
        session,
        action=AuditAction.CHECKPOINT_DELETE,
        user_id=user.id,
        actor_email=user.email,
        object_type="checkpoint",
        object_id=checkpoint_id,
        project_id=run.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "step": checkpoint.step,
            "reason": payload.reason,
            "best": bool(checkpoint.is_best or run.best_checkpoint_id == checkpoint.id),
        },
    )
    return MessageResponse(
        message=(
            "Checkpoint deleted. The object store may free the disk with a delay; "
            "free space may not grow right away."
        )
    )


@router.get(
    "/runs/{run_id}/samples",
    response_model=GenerationSamplesOut,
    summary="Generation samples",
    dependencies=[Allow("project:read")],
)
async def run_samples(
    run_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
    steps: list[int] | None = Query(default=None),
) -> GenerationSamplesOut:
    await _run_with_access(session, run_id, user)
    artifacts = list(
        (
            await session.execute(
                select(Artifact).where(Artifact.run_id == run_id, Artifact.type == "samples")
            )
        ).scalars()
    )
    samples: list[GenerationSample] = []
    found_steps: list[int] = []
    for artifact in artifacts:
        step = int((artifact.metadata_json or {}).get("step", 0))
        if steps and step not in steps:
            continue
        found_steps.append(step)
        try:
            content = await storage.get_bytes(artifact.bucket, artifact.s3_key)
        except Exception:  # noqa: S112 - a deleted artifact does not block the others
            continue
        for line in split_jsonl_lines(content.decode("utf-8", errors="replace")):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except ValueError:
                continue
            samples.append(
                GenerationSample(
                    step=step,
                    prompt=str(item.get("prompt", "")),
                    output=str(item.get("output", "")),
                )
            )
    return GenerationSamplesOut(run_id=run_id, steps=sorted(set(found_steps)), samples=samples)


@router.get(
    "/runs/{run_id}/repro-url",
    summary="Reproduction bundle download URL",
    dependencies=[Allow("project:read")],
)
async def repro_url(
    run_id: uuid.UUID, request: Request, session: DbSession, user: CurrentUser
) -> dict[str, Any]:
    run = await _run_with_access(session, run_id, user)
    artifact = (
        await session.execute(
            select(Artifact).where(Artifact.run_id == run_id, Artifact.type == "repro")
        )
    ).scalar_one_or_none()
    if artifact is None:
        raise NotFoundError("There is no reproduction bundle for this run.")
    url = await storage.presigned_get_url(
        artifact.bucket, artifact.s3_key, filename=f"repro-{run_id}.json"
    )
    await record_audit(
        session,
        action=AuditAction.DOWNLOAD_URL,
        user_id=user.id,
        actor_email=user.email,
        object_type="artifact",
        object_id=artifact.id,
        project_id=run.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
    )
    return {"url": url, "expires_in": settings.presigned_url_ttl_seconds}


@router.get("/queue", summary="Queue status", dependencies=[Allow("infrastructure:read")])
async def queue_state(session: DbSession, user: CurrentUser) -> dict[str, Any]:
    """The GPU is shared: the order and position are visible to everyone; the NAME and
    id of other projects' jobs are hidden (`restricted: true`)."""
    from app.services.disk import disk_status

    visible = await visible_project_ids(session, user)

    def entry(job: TrainingJob, **extra: Any) -> dict[str, Any]:
        if visible is None or job.project_id in visible:
            return {"id": str(job.id), "name": job.name, **extra}
        return {"id": None, "name": None, "restricted": True, **extra}

    queued = list(
        (
            await session.execute(
                select(service.TrainingJob)
                .where(service.TrainingJob.status == JobStatus.QUEUED)
                .order_by(service.TrainingJob.queued_at)
                .limit(20)
            )
        ).scalars()
    )
    running = (
        await session.execute(
            select(service.TrainingJob).where(
                service.TrainingJob.status.in_([JobStatus.PREPARING, JobStatus.RUNNING])
            )
        )
    ).scalars()
    disk = await disk_status(session)
    return {
        "queued": [entry(j, queued_at=j.queued_at, position=i + 1) for i, j in enumerate(queued)],
        "running": [entry(j, stage=j.stage) for j in running],
        "gpu_concurrency": settings.gpu_worker_max_jobs,
        "disk": disk.to_dict(),
    }
