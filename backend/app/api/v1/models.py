"""Registry: fine-tuned models, versions, model card, file browser."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any, TypeVar

from fastapi import APIRouter, Query, Request
from fastapi.responses import PlainTextResponse
from sqlalchemy import ColumnElement, Row, func, select

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    assert_same_project,
    client_ip,
    get_project_for_user,
    require_project_permission,
    resolve_project_scope,
    scope_to_projects,
)
from app.core.config import settings
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.db.base import utcnow
from app.models.enums import ModelVersionStatus
from app.models.identity import Project
from app.models.model import BaseModelCatalog, FineTunedModel, ModelCard, ModelVersion
from app.models.outputs import Artifact, Checkpoint, ExportJob
from app.models.training import TrainingJob, TrainingRun
from app.schemas.common import DeleteConfirmation, MessageResponse, Page, QuestionnaireUpdate
from app.schemas.model import (
    FileNode,
    FileTree,
    FineTunedModelCreate,
    FineTunedModelOut,
    ModelCardUpdate,
    ModelVersionCreate,
    ModelVersionDeleteResult,
    ModelVersionDetail,
    ModelVersionOut,
    PromoteGateResult,
    StatusChangeRequest,
)
from app.services import model_card as card_service
from app.services import registry, storage
from app.services.audit import AuditAction, record_audit

router = APIRouter(tags=["models"])


@router.post(
    "/models",
    response_model=FineTunedModelOut,
    status_code=201,
    summary="Create a model",
    dependencies=[Allow("model:write")],
)
async def create_model(
    payload: FineTunedModelCreate, session: DbSession, user: CurrentUser
) -> FineTunedModelOut:
    await get_project_for_user(session, payload.project_id, user)
    existing = (
        await session.execute(
            select(FineTunedModel).where(
                FineTunedModel.project_id == payload.project_id,
                FineTunedModel.name == payload.name,
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        raise ConflictError(
            "A model with the same name already exists in this project.", code="model_name_taken"
        )
    model = FineTunedModel(
        project_id=payload.project_id,
        name=payload.name,
        description=payload.description,
        base_model_id=payload.base_model_id,
        task_type=payload.task_type,
        modality=payload.modality,
        created_by_id=user.id,
    )
    session.add(model)
    await session.flush()
    return FineTunedModelOut.model_validate(model)


class ModelListItem(FineTunedModelOut):
    """List row: summary of the latest version and the version count.

    The Models page used to fetch a separate version list for every card (21
    requests for 20 models), showed only the first five versions, silently cut
    the rest and said "No records" until the request finished.
    """

    latest_version: ModelVersionOut | None = None
    version_count: int = 0


async def _attach_version_summaries(session: DbSession, items: list[ModelListItem]) -> None:
    """Latest version and version count of the models on the page: ONE query.

    Window functions rank and count per model; only the highest-numbered version
    of each model is read (no N+1).
    """
    if not items:
        return
    ranked = (
        select(
            ModelVersion.id.label("version_id"),
            func.row_number()
            .over(
                partition_by=ModelVersion.fine_tuned_model_id,
                order_by=ModelVersion.version_no.desc(),
            )
            .label("rank"),
            func.count(ModelVersion.id)
            .over(partition_by=ModelVersion.fine_tuned_model_id)
            .label("total"),
        )
        .where(ModelVersion.fine_tuned_model_id.in_([item.id for item in items]))
        .subquery()
    )
    rows: Sequence[Row[ModelVersion, int]] = (
        await session.execute(
            select(ModelVersion, ranked.c.total)
            .join(ranked, ranked.c.version_id == ModelVersion.id)
            .where(ranked.c.rank == 1)
        )
    ).all()
    latest = {version.fine_tuned_model_id: (version, int(total)) for version, total in rows}
    for item in items:
        found = latest.get(item.id)
        if found is None:
            continue
        version, total = found
        item.latest_version = _with_primary(ModelVersionOut.model_validate(version), item.task_type)
        item.version_count = total


@router.get(
    "/models",
    response_model=Page[ModelListItem],
    summary="List models",
    dependencies=[Allow("project:read")],
)
async def list_models(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Page[ModelListItem]:
    # Called without a project: only visible projects (BUG-evalexp-5).
    scope = await resolve_project_scope(session, user, project_id)
    stmt = scope_to_projects(
        select(FineTunedModel).where(FineTunedModel.archived_at.is_(None)),
        FineTunedModel.project_id,
        scope,
    )
    count_stmt = scope_to_projects(
        select(func.count(FineTunedModel.id)).where(FineTunedModel.archived_at.is_(None)),
        FineTunedModel.project_id,
        scope,
    )
    total = int((await session.execute(count_stmt)).scalar_one())
    rows = (
        await session.execute(
            stmt.order_by(FineTunedModel.created_at.desc()).limit(limit).offset(offset)
        )
    ).scalars()
    items = [ModelListItem.model_validate(m) for m in rows]
    await _attach_version_summaries(session, items)
    return Page(items=items, total=total, limit=limit, offset=offset)


@router.get(
    "/models/{model_id}",
    response_model=FineTunedModelOut,
    summary="Model detail",
    dependencies=[Allow("project:read")],
)
async def get_model(
    model_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> FineTunedModelOut:
    model = (
        await session.execute(select(FineTunedModel).where(FineTunedModel.id == model_id))
    ).scalar_one_or_none()
    if model is None:
        raise NotFoundError("Model not found.")
    await get_project_for_user(session, model.project_id, user)
    return FineTunedModelOut.model_validate(model)


@router.get(
    "/models/{model_id}/versions",
    response_model=list[ModelVersionOut],
    summary="Model versions",
    dependencies=[Allow("project:read")],
)
async def list_versions(
    model_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
    # Every training run produces a new version; the list was unbounded (BUG-perf-2).
    # The response shape (array) does not change; the total is version_count in the
    # `/models` summary.
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[ModelVersionOut]:
    model = (
        await session.execute(select(FineTunedModel).where(FineTunedModel.id == model_id))
    ).scalar_one_or_none()
    if model is None:
        raise NotFoundError("Model not found.")
    await get_project_for_user(session, model.project_id, user)
    rows = (
        await session.execute(
            select(ModelVersion)
            .where(ModelVersion.fine_tuned_model_id == model_id)
            .order_by(ModelVersion.version_no.desc())
            .limit(limit)
            .offset(offset)
        )
    ).scalars()
    return [_with_primary(ModelVersionOut.model_validate(v), model.task_type) for v in rows]


@router.post(
    "/model-versions",
    response_model=ModelVersionOut,
    status_code=201,
    summary="Create a model version from a run",
    dependencies=[Allow("model:write")],
)
async def create_version(
    payload: ModelVersionCreate,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> ModelVersionOut:
    """A version from a completed run (or one of its checkpoints).

    Permission is checked on the RUN's project and the model and the run must be in
    the same project. Only the model's project used to be checked: you could attach
    another project's run as a version of your own model.
    """
    run = (
        await session.execute(select(TrainingRun).where(TrainingRun.id == payload.source_run_id))
    ).scalar_one_or_none()
    if run is None:
        raise NotFoundError("Source run not found.")
    await get_project_for_user(session, run.project_id, user)

    if payload.fine_tuned_model_id is not None:
        model = (
            await session.execute(
                select(FineTunedModel).where(FineTunedModel.id == payload.fine_tuned_model_id)
            )
        ).scalar_one_or_none()
        if model is None:
            raise NotFoundError("Model not found.")
        # The version is written to the MODEL's project: access there is needed too.
        await get_project_for_user(session, model.project_id, user)
        # The model and the run must be in the same project (an admin can link explicitly).
        await assert_same_project(
            session,
            user,
            project_id=model.project_id,
            ref_project_id=run.project_id,
            code="run_project_mismatch",
            message="The run and the model must be in the same project.",
        )
    else:
        model = await _model_for_run(session, run, name=str(payload.model_name), user=user)

    if payload.source_checkpoint_id is not None:
        checkpoint = (
            await session.execute(
                select(Checkpoint).where(Checkpoint.id == payload.source_checkpoint_id)
            )
        ).scalar_one_or_none()
        if checkpoint is None or checkpoint.run_id != run.id:
            raise ValidationError(
                "The checkpoint does not belong to this run.", code="checkpoint_run_mismatch"
            )
        # A version from a deleted checkpoint is a version without weights:
        # evaluation and export would fail only when clicked.
        if checkpoint.deleted_at is not None:
            raise ConflictError(
                "This checkpoint was deleted; a version cannot be created.",
                code="checkpoint_deleted",
            )

    version = await registry.create_version(
        session,
        fine_tuned_model_id=model.id,
        source_run_id=run.id,
        source_checkpoint_id=payload.source_checkpoint_id,
        notes=payload.notes,
    )
    await card_service.get_or_create_card(session, version)
    await record_audit(
        session,
        action=AuditAction.MODEL_VERSION_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="model_version",
        object_id=version.id,
        project_id=model.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"version_no": version.version_no, "is_mock": version.is_mock},
    )
    return ModelVersionOut.model_validate(version)


async def _model_for_run(
    session: DbSession, run: TrainingRun, *, name: str, user: CurrentUser
) -> FineTunedModel:
    """Model by name: the existing one, otherwise a new model from the run's template.

    The SAME rule as "model name to produce" in the training form
    (`training_jobs._get_or_create_model`): task type and modality come from the
    template, the base model from the run's job. If the two paths followed separate
    rules, the same name could be recorded with two different task types.
    """
    from app.services.training_jobs import _get_or_create_model
    from app.templates import get_template

    job = (
        await session.execute(select(TrainingJob).where(TrainingJob.id == run.job_id))
    ).scalar_one()
    spec = get_template(job.template_key)
    model_id = await _get_or_create_model(
        session,
        project_id=run.project_id,
        name=name,
        base_model_id=job.base_model_id,
        task_type=str(spec.task_type),
        modality=str(spec.modality),
        user_id=user.id,
    )
    return (
        await session.execute(select(FineTunedModel).where(FineTunedModel.id == model_id))
    ).scalar_one()


@router.get(
    "/model-versions",
    response_model=Page[ModelVersionDetail],
    summary="Registry: model versions across the project",
    dependencies=[Allow("project:read")],
)
async def list_all_versions(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID = Query(),
    status: list[str] | None = Query(default=None),
    include_mock: bool = Query(default=True),
    source_run_id: uuid.UUID | None = Query(
        default=None, description="Only versions produced by this run"
    ),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Page[ModelVersionDetail]:
    await get_project_for_user(session, project_id, user)

    models = {
        m.id: m
        for m in (
            await session.execute(
                select(FineTunedModel).where(FineTunedModel.project_id == project_id)
            )
        ).scalars()
    }
    if not models:
        return Page(items=[], total=0, limit=limit, offset=offset)

    conditions: list[ColumnElement[bool]] = [ModelVersion.fine_tuned_model_id.in_(list(models))]
    if status:
        conditions.append(ModelVersion.status.in_(status))
    if not include_mock:
        conditions.append(ModelVersion.is_mock.is_(False))
    if source_run_id is not None:
        conditions.append(ModelVersion.source_run_id == source_run_id)

    total = int(
        (await session.execute(select(func.count(ModelVersion.id)).where(*conditions))).scalar_one()
    )
    rows = list(
        (
            await session.execute(
                select(ModelVersion)
                .where(*conditions)
                .order_by(ModelVersion.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
        ).scalars()
    )

    base_models = {
        b.id: b
        for b in (
            await session.execute(
                select(BaseModelCatalog).where(
                    BaseModelCatalog.id.in_(
                        [m.base_model_id for m in models.values() if m.base_model_id]
                    )
                )
            )
        ).scalars()
    }

    items: list[ModelVersionDetail] = []
    for row in rows:
        model = models[row.fine_tuned_model_id]
        detail = _with_primary(ModelVersionDetail.model_validate(row), model.task_type)
        detail.model_name = model.name
        detail.project_id = model.project_id
        base_model = base_models.get(model.base_model_id) if model.base_model_id else None
        if base_model is not None:
            detail.base_model_name = base_model.display_name
            detail.base_model_license = base_model.license
        items.append(detail)

    return Page(items=items, total=total, limit=limit, offset=offset)


_VersionT = TypeVar("_VersionT", bound=ModelVersionOut)


def _with_primary(out: _VersionT, task_type: str | None) -> _VersionT:
    """Decide the version's primary metric on the server (metric_semantics)."""
    from app.services.metric_semantics import primary_metric

    out.primary_metric = primary_metric(out.metrics_snapshot_json, template_key=task_type)
    return out


async def _version_with_access(
    session: DbSession, version_id: uuid.UUID, user: CurrentUser
) -> tuple[ModelVersion, FineTunedModel]:
    version = await registry.get_version(session, version_id)
    model = (
        await session.execute(
            select(FineTunedModel).where(FineTunedModel.id == version.fine_tuned_model_id)
        )
    ).scalar_one()
    await get_project_for_user(session, model.project_id, user)
    return version, model


@router.get(
    "/model-versions/{version_id}",
    response_model=ModelVersionDetail,
    summary="Model version detail",
    dependencies=[Allow("project:read")],
)
async def get_version(
    version_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> ModelVersionDetail:
    version, model = await _version_with_access(session, version_id, user)
    detail = _with_primary(ModelVersionDetail.model_validate(version), model.task_type)
    detail.model_name = model.name
    detail.project_id = model.project_id
    if model.base_model_id:
        base_model = (
            await session.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.id == model.base_model_id)
            )
        ).scalar_one_or_none()
        if base_model is not None:
            detail.base_model_name = base_model.display_name
            detail.base_model_license = base_model.license
    detail.artifact_count = int(
        (
            await session.execute(
                select(func.count(Artifact.id)).where(Artifact.model_version_id == version_id)
            )
        ).scalar_one()
    )
    detail.export_count = int(
        (
            await session.execute(
                select(func.count(ExportJob.id)).where(ExportJob.model_version_id == version_id)
            )
        ).scalar_one()
    )
    return detail


@router.get(
    "/model-versions/{version_id}/promote-gate",
    response_model=PromoteGateResult,
    summary="Evaluate the gold set promotion gate",
    dependencies=[Allow("project:read")],
)
async def promote_gate(
    version_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> PromoteGateResult:
    version, _ = await _version_with_access(session, version_id, user)
    return await registry.evaluate_promote_gate(session, version)


@router.post(
    "/model-versions/{version_id}/status",
    response_model=ModelVersionOut,
    summary="Change the status (promote/archive)",
    dependencies=[Allow("model:write", archived_ok=True)],
)
async def change_status(
    version_id: uuid.UUID,
    payload: StatusChangeRequest,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> ModelVersionOut:
    version, model = await _version_with_access(session, version_id, user)
    previous = version.status
    # The route is open in an archive, because archiving a version is cleanup.
    # Validation, promotion and return to draft are not done in an archived project.
    if payload.status != ModelVersionStatus.ARCHIVED:
        project = await session.get(Project, model.project_id)
        if project is not None and project.archived_at is not None:
            raise ConflictError(
                "The project is archived; restore it before making changes.",
                code="project_archived",
                detail={"project_id": str(project.id), "permission": "model:write"},
            )
    # Promotion needs `model:promote`, archiving `model:delete` (maintainer,
    # owner); validation and return to draft `model:write` (contributor). Every
    # researcher used to be able to bypass the quality gate by writing a reason.
    if payload.status == ModelVersionStatus.PROMOTED:
        from app.services import approvals

        # Two-person rule: the endpoint does not turn the job into a request SILENTLY;
        # it rejects it and the client creates an explicit approval request (a
        # contributor can also open a request; that is why the rule is stated before
        # the permission).
        if await approvals.project_requires_approval(session, model.project_id):
            raise approvals.two_person_error(approvals.PROMOTE)
    extra = {
        ModelVersionStatus.PROMOTED: "model:promote",
        ModelVersionStatus.ARCHIVED: "model:delete",
    }.get(payload.status)
    if extra is not None:
        project = await session.get(Project, model.project_id)
        assert project is not None
        await require_project_permission(session, user, project, extra, request=request)
    updated, gate = await registry.change_status(
        session,
        version,
        target=payload.status,
        user_id=user.id,
        override_reason=payload.override_reason,
    )
    # The action is derived from the TARGET STATUS. The default used to be
    # MODEL_ARCHIVE and was changed only for `promoted`; the `validated` and `draft`
    # transitions were written to the audit log as "Model archive".
    if payload.status == ModelVersionStatus.PROMOTED:
        action = (
            AuditAction.MODEL_PROMOTE_OVERRIDE
            if gate is not None and not gate.allowed
            else AuditAction.MODEL_PROMOTE
        )
    elif payload.status == ModelVersionStatus.ARCHIVED:
        action = AuditAction.MODEL_ARCHIVE
    else:
        action = AuditAction.MODEL_STATUS_CHANGE
    await record_audit(
        session,
        action=action,
        user_id=user.id,
        actor_email=user.email,
        object_type="model_version",
        object_id=version_id,
        project_id=model.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "from": previous,
            "to": str(payload.status),
            "override_reason": payload.override_reason,
            "gate": gate.model_dump() if gate else None,
        },
    )
    await card_service.get_or_create_card(session, updated)
    return ModelVersionOut.model_validate(updated)


@router.get(
    "/model-versions/{version_id}/card", summary="Model card", dependencies=[Allow("project:read")]
)
async def get_card(version_id: uuid.UUID, session: DbSession, user: CurrentUser) -> dict[str, Any]:
    version, _ = await _version_with_access(session, version_id, user)
    return await card_service.card_payload(session, version)


@router.put(
    "/model-versions/{version_id}/card",
    summary="Edit the model card",
    dependencies=[Allow("model:write")],
)
async def update_card(
    version_id: uuid.UUID,
    payload: ModelCardUpdate,
    session: DbSession,
    user: CurrentUser,
) -> dict[str, Any]:
    version, _ = await _version_with_access(session, version_id, user)
    card = (
        await session.execute(select(ModelCard).where(ModelCard.model_version_id == version_id))
    ).scalar_one_or_none()
    if card is None:
        card = await card_service.get_or_create_card(session, version)
    card.edited_markdown = payload.edited_markdown
    card.edited_by_id = user.id
    await session.flush()
    return await card_service.card_payload(session, version)


@router.get(
    "/model-versions/{version_id}/files",
    response_model=FileTree,
    summary="File browser (Files tab)",
    dependencies=[Allow("project:read")],
)
async def list_files(version_id: uuid.UUID, session: DbSession, user: CurrentUser) -> FileTree:
    version, _ = await _version_with_access(session, version_id, user)
    nodes: list[FileNode] = []

    artifacts = list(
        (
            await session.execute(select(Artifact).where(Artifact.model_version_id == version_id))
        ).scalars()
    )
    for artifact in artifacts:
        nodes.append(
            FileNode(
                name=artifact.s3_key.rsplit("/", 1)[-1],
                path=artifact.s3_key,
                size_bytes=artifact.size_bytes,
                sha256=artifact.sha256,
                created_at=artifact.created_at,
                artifact_id=artifact.id,
                artifact_type=artifact.type,
                bucket=artifact.bucket,
            )
        )

    if version.source_checkpoint_id:
        checkpoint = (
            await session.execute(
                select(Checkpoint).where(Checkpoint.id == version.source_checkpoint_id)
            )
        ).scalar_one_or_none()
        if checkpoint is not None and checkpoint.deleted_at is None:
            # The trailing "/" is required: the "step-5" prefix also listed
            # "step-50/..." objects (another checkpoint's files).
            for item in await storage.list_objects(
                settings.s3_bucket_artifacts, _checkpoint_prefix(checkpoint.s3_prefix)
            ):
                nodes.append(
                    FileNode(
                        name=item["key"].rsplit("/", 1)[-1],
                        path=item["key"],
                        size_bytes=item["size"],
                        created_at=item["last_modified"],
                        artifact_type="checkpoint",
                        bucket=settings.s3_bucket_artifacts,
                    )
                )

    return FileTree(
        model_version_id=version_id,
        files=sorted(nodes, key=lambda n: n.path),
        total_size_bytes=sum(n.size_bytes for n in nodes),
    )


def _checkpoint_prefix(s3_prefix: str) -> str:
    return s3_prefix.rstrip("/") + "/"


def _is_safe_key(path: str) -> bool:
    """No absolute, backward (`..`), empty-segment or control-character paths."""
    if not path or path.startswith("/") or "\\" in path:
        return False
    if any(ord(char) < 32 for char in path):
        return False
    return all(part not in {"", ".", ".."} for part in path.split("/"))


async def _is_version_object(
    session: DbSession, version: ModelVersion, *, bucket: str, path: str
) -> bool:
    """Is the object this version's OWN object?

    Allowed (what the Files tab and the export page show):
    1. registered artifacts tied to the version or the version's exports
       (bucket + key exactly),
    2. objects under the prefix of the version's (not deleted) source checkpoint,
    3. outputs of this version's evaluations (`evaluations/<id>/...`),
    4. objects under the output prefix of this version's export jobs.
    """
    from sqlalchemy import or_

    from app.models.evaluation import EvaluationRun

    if not _is_safe_key(path):
        return False
    artifact = (
        await session.execute(
            select(Artifact.id)
            .where(
                Artifact.bucket == bucket,
                Artifact.s3_key == path,
                or_(
                    Artifact.model_version_id == version.id,
                    Artifact.export_job_id.in_(
                        select(ExportJob.id).where(ExportJob.model_version_id == version.id)
                    ),
                ),
            )
            .limit(1)
        )
    ).scalar_one_or_none()
    if artifact is not None:
        return True
    if bucket == settings.s3_bucket_exports:
        # 4. Objects under the output prefix of this version's export jobs:
        #    `exports/<version>/<target>/<job>/...`. Not every file in the folder
        #    (for example adapter/LICENSE_NOTICE.txt) is recorded as a separate
        #    artifact; allowing only registered ones made the version's OWN
        #    export outputs impossible to download.
        parts = path.split("/")
        if len(parts) < 5 or parts[0] != "exports" or parts[1] != str(version.id):
            return False
        try:
            export_id = uuid.UUID(parts[3])
        except ValueError:
            return False
        owned_export = (
            await session.execute(
                select(ExportJob.id).where(
                    ExportJob.id == export_id,
                    ExportJob.model_version_id == version.id,
                    ExportJob.target == parts[2],
                )
            )
        ).scalar_one_or_none()
        return owned_export is not None
    if bucket != settings.s3_bucket_artifacts:
        return False

    if version.source_checkpoint_id is not None:
        checkpoint = (
            await session.execute(
                select(Checkpoint).where(Checkpoint.id == version.source_checkpoint_id)
            )
        ).scalar_one_or_none()
        if (
            checkpoint is not None
            and checkpoint.deleted_at is None
            and path.startswith(_checkpoint_prefix(checkpoint.s3_prefix))
        ):
            return True

    parts = path.split("/")
    if len(parts) >= 3 and parts[0] == "evaluations":
        try:
            eval_run_id = uuid.UUID(parts[1])
        except ValueError:
            return False
        owned = (
            await session.execute(
                select(EvaluationRun.id).where(
                    EvaluationRun.id == eval_run_id,
                    EvaluationRun.model_version_id == version.id,
                )
            )
        ).scalar_one_or_none()
        return owned is not None
    return False


@router.get(
    "/model-versions/{version_id}/download-url",
    summary="Time-limited download URL and download command",
    dependencies=[Allow("project:read")],
)
async def download_url(
    version_id: uuid.UUID,
    request: Request,
    session: DbSession,
    user: CurrentUser,
    path: str = Query(max_length=600),
    bucket: str = Query(default=""),
) -> dict[str, Any]:
    version, model = await _version_with_access(session, version_id, user)
    target_bucket = bucket or settings.s3_bucket_artifacts
    if target_bucket not in {settings.s3_bucket_artifacts, settings.s3_bucket_exports}:
        raise ValidationError("Invalid bucket.", code="invalid_bucket")
    # The path may ONLY be one of this version's own objects. A presigned URL used
    # to be produced for any key: through your own version, another project's
    # weights and prediction files could be downloaded.
    if not await _is_version_object(session, version, bucket=target_bucket, path=path):
        raise NotFoundError("The file does not belong to this version.", code="file_not_in_version")

    head = await storage.head_object(target_bucket, path)
    if head is None:
        raise NotFoundError("File not found.")
    size = int(head.get("ContentLength", 0))
    filename = path.rsplit("/", 1)[-1]
    url = await storage.presigned_get_url(target_bucket, path, filename=filename)

    await record_audit(
        session,
        action=AuditAction.DOWNLOAD_URL,
        user_id=user.id,
        actor_email=user.email,
        object_type="model_version_file",
        object_id=version_id,
        project_id=model.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"path": path, "size_bytes": size},
    )
    return {
        "url": url,
        "expires_in": settings.presigned_url_ttl_seconds,
        "filename": filename,
        "size_bytes": size,
        "large_file_warning": size > 2 * 1024**3,
        "curl": f'curl -L -o "{filename}" "{url}"',
        "wget": f'wget -O "{filename}" "{url}"',
    }


@router.post(
    "/model-versions/{version_id}/archive",
    response_model=MessageResponse,
    summary="Archive a model version (requires name confirmation)",
    dependencies=[Allow("model:delete", archived_ok=True)],
)
async def archive_version(
    version_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> MessageResponse:
    version, model = await _version_with_access(session, version_id, user)
    expected = f"{model.name} v{version.version_no}"
    if payload.confirm_name != expected:
        raise ValidationError(
            f"To confirm, you must type '{expected}'.",
            code="confirmation_mismatch",
            detail={"expected": expected},
        )
    version.status = str(ModelVersionStatus.ARCHIVED)
    version.archived_at = utcnow()
    await session.flush()
    await record_audit(
        session,
        action=AuditAction.MODEL_ARCHIVE,
        user_id=user.id,
        actor_email=user.email,
        object_type="model_version",
        object_id=version_id,
        project_id=model.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"reason": payload.reason},
    )
    return MessageResponse(message="Model version archived.")


@router.post(
    "/model-versions/{version_id}/delete",
    response_model=ModelVersionDeleteResult,
    summary="Delete a model version (requires name confirmation)",
    dependencies=[Allow("model:delete", archived_ok=True)],
)
async def delete_version(
    version_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> ModelVersionDeleteResult:
    """The version record and its model card are deleted; the weights stay with the
    source checkpoint. A promoted, exported, evaluated or still used version is not
    deleted (`services/registry.delete_version`). Open in an archived project,
    because deleting is cleanup."""
    version, model = await _version_with_access(session, version_id, user)
    expected = f"{model.name} v{version.version_no}"
    if payload.confirm_name.strip() != expected:
        raise ValidationError(
            f"To confirm, you must type '{expected}'.",
            code="confirmation_mismatch",
            detail={"expected": expected},
        )
    snapshot = {
        "model_id": str(model.id),
        "model_name": model.name,
        "version_no": version.version_no,
        "status": version.status,
        "source_run_id": str(version.source_run_id) if version.source_run_id else None,
        "source_checkpoint_id": (
            str(version.source_checkpoint_id) if version.source_checkpoint_id else None
        ),
        "reason": payload.reason,
    }
    result = await registry.delete_version(session, version)
    await record_audit(
        session,
        action=AuditAction.MODEL_DELETE,
        user_id=user.id,
        actor_email=user.email,
        object_type="model_version",
        object_id=version_id,
        project_id=model.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail=snapshot,
    )
    return ModelVersionDeleteResult(
        message="Model version deleted.", model_id=model.id, version_no=result["version_no"]
    )


# --- Declarations and compliance file (Annex XI) ----------------------------


@router.get(
    "/model-versions/{version_id}/declarations",
    summary="Model declarations",
    dependencies=[Allow("project:read")],
)
async def get_declarations(
    version_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> dict[str, Any]:
    from app.services import dossier, questionnaire

    version, _ = await _version_with_access(session, version_id, user)
    answers = dict(version.declarations_json or {})
    return {
        "questions": questionnaire.describe(dossier.DECLARATION_QUESTIONS, answers),
        "completeness": questionnaire.completeness(dossier.DECLARATION_QUESTIONS, answers),
    }


@router.put(
    "/model-versions/{version_id}/declarations",
    summary="Update the model declarations",
    dependencies=[Allow("model:write")],
)
async def update_declarations(
    version_id: uuid.UUID,
    payload: QuestionnaireUpdate,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> dict[str, Any]:
    from app.services import dossier, questionnaire

    version, model = await _version_with_access(session, version_id, user)
    version.declarations_json = questionnaire.merge_answers(
        dossier.DECLARATION_QUESTIONS,
        version.declarations_json,
        payload.answers,
        user_id=str(user.id),
    )
    await record_audit(
        session,
        action=AuditAction.MODEL_DECLARATIONS_UPDATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="model_version",
        object_id=version_id,
        project_id=model.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"keys": sorted(payload.answers)},
    )
    await session.commit()
    answers = dict(version.declarations_json or {})
    return {
        "questions": questionnaire.describe(dossier.DECLARATION_QUESTIONS, answers),
        "completeness": questionnaire.completeness(dossier.DECLARATION_QUESTIONS, answers),
    }


@router.get(
    "/model-versions/{version_id}/dossier",
    summary="Compliance file (Annex XI + NIST AI RMF)",
    dependencies=[Allow("project:read")],
)
async def get_dossier(
    version_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> dict[str, Any]:
    """The single-piece evidence of how the model was produced.

    Each item carries one of five states: measured, declared, substantiated,
    missing, out of scope. Measurement and declaration are not mixed.
    """
    from app.services import dossier

    version, _ = await _version_with_access(session, version_id, user)
    return await dossier.build(session, version)


@router.get(
    "/model-versions/{version_id}/dossier.md",
    summary="Compliance file (Markdown download)",
    response_class=PlainTextResponse,
    dependencies=[Allow("project:read")],
)
async def download_dossier(
    version_id: uuid.UUID,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> PlainTextResponse:
    from app.services import dossier

    version, model = await _version_with_access(session, version_id, user)
    built = await _exported_dossier(session, request, user, version, model, fmt="markdown")
    filename = f"dossier-{model.name}-v{version.version_no}.md".replace(" ", "_")
    return PlainTextResponse(
        dossier.render_markdown(built),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get(
    "/model-versions/{version_id}/dossier/export",
    summary="Compliance file (recorded export, JSON)",
    dependencies=[Allow("project:read")],
)
async def export_dossier(
    version_id: uuid.UUID,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> dict[str, Any]:
    """The same content as `/dossier`; the difference is that taking it is audited.

    The UI builds the downloaded Markdown from this response IN ITS OWN LANGUAGE
    (item titles and summaries are translated from codes). `dossier.md` keeps the
    server's ASCII Turkish text for API clients; both leave the same record.
    """
    version, model = await _version_with_access(session, version_id, user)
    return await _exported_dossier(session, request, user, version, model, fmt="json")


async def _exported_dossier(
    session: DbSession,
    request: Request,
    user: CurrentUser,
    version: ModelVersion,
    model: FineTunedModel,
    *,
    fmt: str,
) -> dict[str, Any]:
    """The file is a document that goes outside; who took it and when is recorded."""
    from app.services import dossier

    built = await dossier.build(session, version)
    await record_audit(
        session,
        action=AuditAction.MODEL_DOSSIER_EXPORT,
        user_id=user.id,
        actor_email=user.email,
        object_type="model_version",
        object_id=version.id,
        project_id=model.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"complete": built["summary"]["complete"], "format": fmt},
    )
    await session.commit()
    return built
