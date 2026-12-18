"""Evaluation suites and runs (Section 12)."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Query, Request
from sqlalchemy import select

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    assert_dataset_version_in_project,
    assert_same_project,
    checkpoint_project_id,
    client_ip,
    get_project_for_user,
    model_version_project_id,
    resolve_project_scope,
)
from app.core.errors import ValidationError
from app.models.evaluation import EvaluationSuite
from app.models.model import FineTunedModel, ModelVersion
from app.schemas.common import DeleteConfirmation, MessageResponse, Page
from app.schemas.evaluation import (
    EvaluationRunCreate,
    EvaluationRunDetail,
    EvaluationRunOut,
    PredictionDiff,
    SuiteCreate,
    SuiteDeleteResult,
    SuiteOut,
    SuiteTrend,
)
from app.services import eval_history, registry
from app.services import evaluation as service
from app.services.audit import AuditAction, record_audit
from app.services.metric_semantics import primary_metric
from app.services.queue import QUEUE_GPU, enqueue

router = APIRouter(tags=["evaluations"])


@router.post(
    "/evaluation-suites",
    response_model=SuiteOut,
    status_code=201,
    summary="Create an evaluation set",
    dependencies=[Allow("evaluation:run")],
)
async def create_suite(payload: SuiteCreate, session: DbSession, user: CurrentUser) -> SuiteOut:
    await get_project_for_user(session, payload.project_id, user)
    # The suite's dataset must belong to this project: otherwise another project's
    # texts would get into the prediction file (and the report) (BUG-evalexp-25).
    await assert_dataset_version_in_project(
        session, user, project_id=payload.project_id, version_id=payload.dataset_version_id
    )
    suite = await service.create_suite(
        session,
        project_id=payload.project_id,
        name=payload.name,
        description=payload.description,
        task_type=payload.task_type,
        modality=payload.modality,
        dataset_version_id=payload.dataset_version_id,
        metric_config=payload.metric_config,
        is_gold=payload.is_gold,
        user_id=user.id,
    )
    return SuiteOut.model_validate(suite)


@router.get(
    "/evaluation-suites",
    response_model=list[SuiteOut],
    summary="List sets",
    dependencies=[Allow("project:read")],
)
async def list_suites(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID = Query(),
    # Suites accumulate for every new dataset version and task; the list was
    # unbounded (BUG-perf-2). The default is larger than what the UI shows at
    # once; the response shape (array) does not change.
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[SuiteOut]:
    await get_project_for_user(session, project_id, user)
    rows = (
        await session.execute(
            select(EvaluationSuite)
            .where(EvaluationSuite.project_id == project_id)
            .order_by(EvaluationSuite.created_at.desc(), EvaluationSuite.id.desc())
            .limit(limit)
            .offset(offset)
        )
    ).scalars()
    suites = list(rows)
    counts = await service.suite_run_counts(session, [s.id for s in suites])
    return [
        SuiteOut.model_validate(s).model_copy(update={"run_count": counts.get(s.id, 0)})
        for s in suites
    ]


@router.post(
    "/evaluation-suites/{suite_id}/delete",
    response_model=SuiteDeleteResult,
    summary="Delete an evaluation set (with its runs and results)",
    dependencies=[Allow("evaluation:delete", archived_ok=True)],
)
async def delete_suite(
    suite_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    admin: CurrentUser,
) -> SuiteDeleteResult:
    """The suite's name is typed exactly for confirmation. A gold set and a suite
    with a running evaluation are not deleted; the suite's dataset is not deleted."""
    suite = await service.get_suite(session, suite_id)
    await get_project_for_user(session, suite.project_id, admin)
    if payload.confirm_name != suite.name:
        raise ValidationError(
            "To confirm, you must type the set name exactly.",
            code="confirmation_mismatch",
            detail={"expected": suite.name},
        )
    snapshot = {
        "name": suite.name,
        "project_id": str(suite.project_id),
        "dataset_version_id": str(suite.dataset_version_id),
        "task_type": suite.task_type,
    }
    result = await service.delete_suite(session, suite)
    await record_audit(
        session,
        action=AuditAction.EVALUATION_SUITE_DELETE,
        user_id=admin.id,
        actor_email=admin.email,
        object_type="evaluation_suite",
        object_id=suite_id,
        project_id=uuid.UUID(snapshot["project_id"]),
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={**snapshot, **result, "reason": payload.reason},
    )
    return SuiteDeleteResult(message="Evaluation set deleted.", **result)


@router.post(
    "/evaluation-suites/{suite_id}/gold",
    response_model=SuiteOut,
    summary="Mark / unmark as gold set",
    dependencies=[Allow("evaluation:run")],
)
async def set_gold(
    suite_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
    is_gold: bool = Query(default=True),
) -> SuiteOut:
    suite = await service.get_suite(session, suite_id)
    await get_project_for_user(session, suite.project_id, user)
    updated = await registry.set_gold_suite(session, suite, is_gold=is_gold)
    return SuiteOut.model_validate(updated)


@router.post(
    "/evaluation-runs",
    response_model=EvaluationRunOut,
    status_code=201,
    summary="Start an evaluation",
    dependencies=[Allow("evaluation:run")],
)
async def create_run(
    payload: EvaluationRunCreate,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> EvaluationRunOut:
    # A per-run `config` was accepted and SILENTLY dropped:
    # a user could send "max_samples: 5" and think the whole suite was measured.
    # The definition of the measurement is IN THE SUITE (the suite_version fingerprint
    # covers it); a per-run change would make two results with the same fingerprint
    # incomparable. So it is not used and is REJECTED.
    if payload.config:
        raise ValidationError(
            "Per-run configuration is not supported; the submitted fields would be ignored "
            f"({', '.join(sorted(payload.config))}). Set the measurement options in "
            "the evaluation set's metric_config field (create a new set).",
            code="run_config_not_supported",
            detail={"fields": sorted(payload.config)},
        )
    if payload.inference_session_id is not None and (
        payload.model_version_id is not None or payload.checkpoint_id is not None
    ):
        raise ValidationError(
            "A model version or checkpoint cannot be given together with a session target.",
            code="target_ambiguous",
        )
    suite = await service.get_suite(session, payload.suite_id)
    await get_project_for_user(session, suite.project_id, user)
    await _assert_target_in_project(session, user, payload, suite.project_id)
    # With network egress off, the job is not queued if the base model is not cached.
    from app.services import egress_gate

    if payload.model_version_id is not None:
        base = await egress_gate.base_model_of_version(session, payload.model_version_id)
    elif payload.checkpoint_id is not None:
        base = await egress_gate.base_model_of_checkpoint(session, payload.checkpoint_id)
    else:
        # With a session target the model is already loaded in the session; no weights to download.
        base = (None, None)
    await egress_gate.assert_models_available_offline([base], purpose="evaluation")
    run = await service.create_evaluation_run(
        session,
        suite=suite,
        model_version_id=payload.model_version_id,
        checkpoint_id=payload.checkpoint_id,
        baseline_kind=payload.baseline,
        user_id=user.id,
        inference_session_id=payload.inference_session_id,
        judge_session_id=payload.judge_session_id,
    )
    await record_audit(
        session,
        action=AuditAction.EVALUATION_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="evaluation_run",
        object_id=run.id,
        project_id=suite.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "suite": suite.name,
            "baseline": payload.baseline,
            "inference_session_id": (
                str(payload.inference_session_id) if payload.inference_session_id else None
            ),
            "judge_session_id": (
                str(payload.judge_session_id) if payload.judge_session_id else None
            ),
        },
    )
    await session.commit()
    await enqueue("run_evaluation", str(run.id), queue=QUEUE_GPU)
    return EvaluationRunOut.model_validate(run)


async def _assert_target_in_project(
    session: DbSession, user: Any, payload: EvaluationRunCreate, project_id: uuid.UUID
) -> None:
    """The evaluated version/checkpoint must be in the suite's project.

    Permission used to be checked only on the SUITE's project; with a suite you
    had access to, you could evaluate a version from another project and read the
    result. A resource of an inaccessible project returns 403 (BUG-evalexp-7), a
    resource of an accessible but different project returns 422.
    """
    if payload.model_version_id is not None:
        await assert_same_project(
            session,
            user,
            project_id=project_id,
            ref_project_id=await model_version_project_id(session, payload.model_version_id),
            code="target_project_mismatch",
            message="The model version and the evaluation set must be in the same project.",
        )
    if payload.checkpoint_id is not None:
        await assert_same_project(
            session,
            user,
            project_id=project_id,
            ref_project_id=await checkpoint_project_id(session, payload.checkpoint_id),
            code="target_project_mismatch",
            message="The checkpoint and the evaluation set must be in the same project.",
        )


def _headline(
    results: dict[str, Any] | None, suite: EvaluationSuite | None
) -> dict[str, Any] | None:
    """Headline metric: the same priority as the promotion gate and the trend.

    First the suite's `primary_metric`, otherwise the task type's natural metric
    (`metric_semantics`). The list and the decision screen must show the same number.
    """
    if not results:
        return None
    config = (suite.metric_config_json or {}) if suite is not None else {}
    preferred = config.get("primary_metric")
    return primary_metric(
        results,
        template_key=suite.task_type if suite is not None else None,
        preferred=str(preferred) if preferred else None,
    )


async def _version_names(session: DbSession, version_ids: set[uuid.UUID]) -> dict[uuid.UUID, str]:
    """Version id -> "model vN"; a single query (for the list)."""
    if not version_ids:
        return {}
    rows = await session.execute(
        select(ModelVersion.id, ModelVersion.version_no, FineTunedModel.name)
        .join(FineTunedModel, FineTunedModel.id == ModelVersion.fine_tuned_model_id)
        .where(ModelVersion.id.in_(version_ids))
    )
    return {row[0]: f"{row[2]} v{row[1]}" for row in rows}


@router.get(
    "/evaluation-runs",
    response_model=Page[EvaluationRunOut],
    summary="List evaluations",
    dependencies=[Allow("project:read")],
)
async def list_runs(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID | None = Query(default=None),
    suite_id: uuid.UUID | None = Query(default=None),
    model_version_id: uuid.UUID | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Page[EvaluationRunOut]:
    scope = await resolve_project_scope(session, user, project_id)
    rows, total = await service.list_runs(
        session,
        project_id=project_id,
        suite_id=suite_id,
        model_version_id=model_version_id,
        limit=limit,
        offset=offset,
        project_ids=scope,
    )
    suite_ids = {r.suite_id for r in rows}
    suites = (
        {
            s.id: s
            for s in (
                await session.execute(
                    select(EvaluationSuite).where(EvaluationSuite.id.in_(suite_ids))
                )
            ).scalars()
        }
        if suite_ids
        else {}
    )
    names = await _version_names(
        session, {r.model_version_id for r in rows if r.model_version_id is not None}
    )
    items: list[EvaluationRunOut] = []
    for row in rows:
        item = EvaluationRunOut.model_validate(row)
        if row.model_version_id is not None:
            item.model_name = names.get(row.model_version_id)
        elif row.inference_session_id is not None or row.target_json:
            item.model_name = service.session_target_label(row)
        item.headline_metric = _headline(row.results_json, suites.get(row.suite_id))
        items.append(item)
    return Page(items=items, total=total, limit=limit, offset=offset)


@router.post(
    "/evaluation-runs/{eval_run_id}/cancel",
    response_model=MessageResponse,
    summary="Cancel an evaluation",
    dependencies=[Allow("evaluation:run", archived_ok=True)],
)
async def cancel_run(
    eval_run_id: uuid.UUID, request: Request, session: DbSession, user: CurrentUser
) -> MessageResponse:
    run = await service.get_run(session, eval_run_id)
    await get_project_for_user(session, run.project_id, user)
    running = service.request_cancel(run)
    await session.flush()
    await record_audit(
        session,
        action=AuditAction.EVALUATION_CANCEL,
        user_id=user.id,
        actor_email=user.email,
        object_type="evaluation_run",
        object_id=run.id,
        project_id=run.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"was_running": running},
    )
    return MessageResponse(
        message=(
            "Cancel request received; the running container is being stopped and "
            "partial predictions will be deleted."
            if running
            else "The queued evaluation was cancelled."
        )
    )


@router.get(
    "/evaluation-runs/{eval_run_id}",
    response_model=EvaluationRunDetail,
    summary="Evaluation report",
    dependencies=[Allow("project:read")],
)
async def get_run(
    eval_run_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> EvaluationRunDetail:
    run = await service.get_run(session, eval_run_id)
    await get_project_for_user(session, run.project_id, user)
    suite = await service.get_suite(session, run.suite_id)
    detail = EvaluationRunDetail.model_validate(run)
    detail.suite_name = suite.name
    detail.has_baseline = bool((run.baseline_comparison_json or {}).get("available"))
    if run.model_version_id:
        detail.model_name = await service.model_name_for_version(session, run.model_version_id)
    else:
        detail.model_name = service.session_target_label(run)
    detail.headline_metric = _headline(run.results_json, suite)
    return detail


@router.get(
    "/evaluation-suites/{suite_id}/trend",
    response_model=SuiteTrend,
    summary="Trend of the set across versions",
    dependencies=[Allow("project:read")],
)
async def suite_trend(
    suite_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
    metric: str | None = Query(default=None, description="The primary metric when left empty"),
    limit: int = Query(default=50, ge=2, le=200),
) -> SuiteTrend:
    """A single result is not a curve.

    Two evaluations could be compared, but "how did this suite do over the last
    ten versions" had no answer; a regression is visible only when looking in order.
    """
    suite = await service.get_suite(session, suite_id)
    await get_project_for_user(session, suite.project_id, user)
    trend = await eval_history.suite_trend(session, suite_id=suite_id, metric=metric, limit=limit)
    return SuiteTrend.model_validate(trend)


@router.get(
    "/evaluation-runs/{eval_run_id}/diff",
    response_model=PredictionDiff,
    summary="Per-example difference between two evaluations",
    dependencies=[Allow("project:read")],
)
async def prediction_diff(
    eval_run_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
    against: uuid.UUID = Query(description="The evaluation to use as the baseline"),
    top_n: int = Query(default=50, ge=1, le=200),
) -> PredictionDiff:
    """Which SAMPLES got worse.

    A drop in the total score does not say what broke; the average can also stay
    the same while half improves and half gets worse.
    """
    run = await service.get_run(session, eval_run_id)
    await get_project_for_user(session, run.project_id, user)
    diff = await eval_history.prediction_diff(
        session, base_run_id=against, candidate_run_id=eval_run_id, top_n=top_n
    )
    return PredictionDiff.model_validate(diff)
