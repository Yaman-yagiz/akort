"""Labeling endpoints (Section 10)."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import RedirectResponse
from sqlalchemy import select

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    assert_dataset_version_in_project,
    audit_restricted_access,
    client_ip,
    get_project_for_user,
)
from app.core.config import settings
from app.core.errors import NotFoundError
from app.models.labeling import LabelTask
from app.schemas.dataset import DatasetVersionOut
from app.schemas.labeling import (
    AnnotationCreate,
    AnnotationOut,
    JudgeReferenceCreate,
    LabelProjectCreate,
    LabelProjectDetail,
    LabelProjectOut,
    LabelStudioImport,
    LabelTaskOut,
)
from app.services import datasets as dataset_service
from app.services import evaluation as evaluation_service
from app.services import labeling as service
from app.services import storage
from app.services.audit import AuditAction, record_audit
from app.services.queue import QUEUE_CPU, enqueue

router = APIRouter(prefix="/labeling", tags=["labeling"])


@router.post(
    "/projects",
    response_model=LabelProjectDetail,
    status_code=201,
    summary="Etiketleme projesi olustur",
    dependencies=[Allow("labeling:manage")],
)
async def create_project(
    payload: LabelProjectCreate,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> LabelProjectDetail:
    await get_project_for_user(session, payload.project_id, user)
    # The source version must belong to this project (BUG-labeling-2): otherwise
    # another project's rows were opened as tasks, and the export wrote a new
    # version to THAT project.
    await assert_dataset_version_in_project(
        session,
        user,
        project_id=payload.project_id,
        version_id=payload.source_dataset_version_id,
    )
    label_project = await service.create_label_project(
        session,
        project_id=payload.project_id,
        name=payload.name,
        description=payload.description,
        kind=payload.kind,
        source_dataset_version_id=payload.source_dataset_version_id,
        label_schema=payload.label_schema,
        user_id=user.id,
        guideline_md=payload.guideline_md,
        golden_examples=payload.golden_examples,
    )
    await record_audit(
        session,
        action=AuditAction.LABEL_PROJECT_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="label_project",
        object_id=label_project.id,
        project_id=payload.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"kind": str(payload.kind), "golden": len(payload.golden_examples)},
    )
    detail = LabelProjectDetail.model_validate(label_project)
    detail.progress = await service.progress(session, label_project.id)
    return detail


@router.post(
    "/judge-reference",
    response_model=LabelProjectDetail,
    status_code=201,
    summary="Yargic gecerliligi icin insan referans kumesi olustur",
    dependencies=[Allow("labeling:manage")],
)
async def create_judge_reference(
    payload: JudgeReferenceCreate,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> LabelProjectDetail:
    """Produce a human reference set from a completed evaluation.

    Until now the judge's validity rested only on its OWN internal consistency.
    A consistent, unbiased and readable judge can still be wrong - consistently
    wrong. Only an outside measure can tell that.

    In the produced tasks the judge's score is NOT VISIBLE: if it were, the human's
    score would anchor on it and kappa would measure influence, not agreement.
    """
    from app.services import judge_agreement

    eval_run = await evaluation_service.get_run(session, payload.eval_run_id)
    await get_project_for_user(session, eval_run.project_id, user)
    label_project = await judge_agreement.build_reference_project(
        session,
        eval_run=eval_run,
        user_id=user.id,
        sample_size=payload.sample_size,
        seed=payload.seed,
        guideline_md=payload.guideline_md,
        name=payload.name,
    )
    await record_audit(
        session,
        action=AuditAction.LABEL_PROJECT_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="label_project",
        object_id=label_project.id,
        project_id=eval_run.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"kind": "judge-score", "eval_run_id": str(payload.eval_run_id)},
    )
    await session.commit()
    detail = LabelProjectDetail.model_validate(label_project)
    detail.progress = await service.progress(session, label_project.id)
    return detail


@router.post(
    "/projects/{label_project_id}/judge-agreement",
    summary="Insan referansiyla yargic uyumunu hesapla ve degerlendirmeye yaz",
    dependencies=[Allow("labeling:manage")],
)
async def compute_judge_agreement(
    label_project_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
) -> dict[str, Any]:
    """Compute kappa and RENEW the verdict of the source evaluation.

    If the verdict were not renewed, the judge would keep carrying the "not
    measured" stamp - even though the measurement was made.
    """
    from app.services import judge_agreement

    label_project = await service.get_label_project(session, label_project_id)
    await get_project_for_user(session, label_project.project_id, user)
    report = await judge_agreement.attach_to_evaluation(session, label_project)
    await session.commit()
    return report


@router.get(
    "/projects",
    response_model=list[LabelProjectOut],
    summary="Etiketleme projeleri",
    dependencies=[Allow("project:read")],
)
async def list_projects(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID = Query(),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> list[LabelProjectOut]:
    await get_project_for_user(session, project_id, user)
    from app.models.labeling import LabelProject

    rows = (
        await session.execute(
            select(LabelProject)
            .where(LabelProject.project_id == project_id)
            .order_by(LabelProject.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    ).scalars()
    return [LabelProjectOut.model_validate(p) for p in rows]


async def _project_with_access(
    session: DbSession, label_project_id: uuid.UUID, user: CurrentUser
) -> Any:
    label_project = await service.get_label_project(session, label_project_id)
    await get_project_for_user(session, label_project.project_id, user)
    return label_project


async def _source_dataset_with_access(
    session: DbSession, label_project: Any, user: CurrentUser
) -> Any:
    """The source dataset: every operation that touches it (reads/writes) also needs
    access to the SOURCE's project. So that nothing is written to another project
    through a cross-project labeling project created before the fix."""
    version = await dataset_service.get_version(session, label_project.source_dataset_version_id)
    dataset = await dataset_service.get_dataset(session, version.dataset_id)
    await get_project_for_user(session, dataset.project_id, user)
    return dataset


@router.get(
    "/projects/{label_project_id}",
    response_model=LabelProjectDetail,
    summary="Etiketleme projesi detayi",
    dependencies=[Allow("project:read")],
)
async def get_project(
    label_project_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> LabelProjectDetail:
    label_project = await _project_with_access(session, label_project_id, user)
    detail = LabelProjectDetail.model_validate(label_project)
    detail.progress = await service.progress(session, label_project_id)
    return detail


@router.get(
    "/projects/{label_project_id}/tasks",
    response_model=list[LabelTaskOut],
    summary="Gorevleri listele",
    dependencies=[Allow("project:read")],
)
async def list_tasks(
    label_project_id: uuid.UUID,
    request: Request,
    session: DbSession,
    user: CurrentUser,
    status: str | None = Query(default=None),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
) -> list[LabelTaskOut]:
    label_project = await _project_with_access(session, label_project_id, user)
    # Task payloads are the content of the source rows: access to the source's
    # project is also needed; for restricted data the access is audited.
    dataset = await _source_dataset_with_access(session, label_project, user)
    stmt = select(LabelTask).where(LabelTask.label_project_id == label_project_id)
    if status:
        stmt = stmt.where(LabelTask.status == status)
    rows = list(
        (
            await session.execute(stmt.order_by(LabelTask.order_index).offset(offset).limit(limit))
        ).scalars()
    )
    if rows:
        await audit_restricted_access(
            session,
            request,
            user,
            dataset=dataset,
            version_id=label_project.source_dataset_version_id,
            via="label_tasks",
            detail={"label_project_id": str(label_project_id), "count": len(rows)},
        )
    return [LabelTaskOut.model_validate(t) for t in rows]


@router.get(
    "/projects/{label_project_id}/next-task",
    response_model=LabelTaskOut | None,
    summary="Siradaki gorev",
    dependencies=[Allow("labeling:annotate")],
)
async def next_task(
    label_project_id: uuid.UUID,
    request: Request,
    session: DbSession,
    user: CurrentUser,
    after_index: int | None = Query(default=None),
) -> LabelTaskOut | None:
    label_project = await _project_with_access(session, label_project_id, user)
    task = await service.next_task(session, label_project_id, after_index=after_index)
    if task is not None:
        # A task IS the CONTENT of the source row: for restricted data the access is recorded.
        dataset = await _source_dataset_with_access(session, label_project, user)
        await audit_restricted_access(
            session,
            request,
            user,
            dataset=dataset,
            version_id=label_project.source_dataset_version_id,
            via="label_task",
            detail={"label_project_id": str(label_project_id), "task_id": str(task.id)},
        )
    return LabelTaskOut.model_validate(task) if task else None


@router.post(
    "/tasks/{task_id}/annotate",
    response_model=AnnotationOut,
    summary="Gorevi etiketle",
    dependencies=[Allow("labeling:annotate")],
)
async def annotate(
    task_id: uuid.UUID,
    payload: AnnotationCreate,
    session: DbSession,
    user: CurrentUser,
) -> AnnotationOut:
    task = (
        await session.execute(select(LabelTask).where(LabelTask.id == task_id))
    ).scalar_one_or_none()
    if task is None:
        raise NotFoundError("Gorev bulunamadi.")
    await _project_with_access(session, task.label_project_id, user)
    annotation = await service.annotate(
        session,
        task=task,
        value=payload.value,
        duration_ms=payload.duration_ms,
        is_uncertain=payload.is_uncertain,
        user_id=user.id,
    )
    return AnnotationOut.model_validate(annotation)


@router.post(
    "/tasks/{task_id}/skip",
    response_model=LabelTaskOut,
    summary="Gorevi atla",
    dependencies=[Allow("labeling:annotate")],
)
async def skip(task_id: uuid.UUID, session: DbSession, user: CurrentUser) -> LabelTaskOut:
    task = (
        await session.execute(select(LabelTask).where(LabelTask.id == task_id))
    ).scalar_one_or_none()
    if task is None:
        raise NotFoundError("Gorev bulunamadi.")
    await _project_with_access(session, task.label_project_id, user)
    return LabelTaskOut.model_validate(await service.skip_task(session, task))


@router.get(
    "/projects/{label_project_id}/export/label-studio",
    summary="Label Studio JSON disa aktarim",
    dependencies=[Allow("project:read")],
)
async def export_label_studio(
    label_project_id: uuid.UUID,
    request: Request,
    session: DbSession,
    user: CurrentUser,
    limit: int = Query(default=service.MAX_TASKS, ge=1, le=service.MAX_TASKS),
    offset: int = Query(default=0, ge=0),
) -> list[dict[str, Any]]:
    label_project = await _project_with_access(session, label_project_id, user)
    await _source_dataset_with_access(session, label_project, user)
    payload = await service.export_label_studio(session, label_project, limit=limit, offset=offset)
    await record_audit(
        session,
        action=AuditAction.LABEL_EXPORT,
        user_id=user.id,
        actor_email=user.email,
        object_type="label_project",
        object_id=label_project_id,
        project_id=label_project.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"task_count": len(payload)},
    )
    return payload


@router.post(
    "/projects/{label_project_id}/import/label-studio",
    summary="Label Studio JSON ice aktarim",
    dependencies=[Allow("labeling:manage")],
)
async def import_label_studio(
    label_project_id: uuid.UUID,
    payload: LabelStudioImport,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> dict[str, Any]:
    label_project = await _project_with_access(session, label_project_id, user)
    result = await service.import_label_studio(
        session, label_project, payload.tasks, user_id=user.id
    )
    await record_audit(
        session,
        action=AuditAction.LABEL_IMPORT,
        user_id=user.id,
        actor_email=user.email,
        object_type="label_project",
        object_id=label_project_id,
        project_id=label_project.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail=result,
    )
    return result


@router.post(
    "/projects/{label_project_id}/export/dataset-version",
    response_model=DatasetVersionOut,
    status_code=201,
    summary="Etiketli ciktiyi yeni DatasetVersion olarak uret",
    dependencies=[Allow("labeling:manage")],
)
async def export_dataset_version(
    label_project_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> DatasetVersionOut:
    label_project = await _project_with_access(session, label_project_id, user)
    # The output is written as a new version to the SOURCE dataset: write access to
    # that project is also needed.
    await _source_dataset_with_access(session, label_project, user)
    version = await service.export_to_dataset_version(session, label_project, user_id=user.id)
    await session.commit()
    await enqueue("validate_dataset_version", str(version.id), queue=QUEUE_CPU)
    return DatasetVersionOut.model_validate(version)


async def _task_audio_url(
    task_id: uuid.UUID, request: Request, session: DbSession, user: CurrentUser
) -> tuple[str, int]:
    task = (
        await session.execute(select(LabelTask).where(LabelTask.id == task_id))
    ).scalar_one_or_none()
    if task is None:
        raise NotFoundError("Gorev bulunamadi.")
    label_project = await _project_with_access(session, task.label_project_id, user)

    audio_path = str((task.payload_json or {}).get("audio_path", ""))
    if not audio_path:
        raise NotFoundError("Bu gorevde ses dosyasi yok.")

    dataset = await _source_dataset_with_access(session, label_project, user)
    version = await dataset_service.get_version(session, label_project.source_dataset_version_id)
    files = await dataset_service.version_files(session, version.id)
    target = next(
        (f for f in files if f.filename == audio_path or f.filename == audio_path.split("/")[-1]),
        None,
    )
    if target is None:
        raise NotFoundError("Ses dosyasi veri seti versiyonunda bulunamadi.")

    await audit_restricted_access(
        session,
        request,
        user,
        dataset=dataset,
        version_id=version.id,
        via="label_audio",
        detail={"task_id": str(task_id), "filename": target.filename},
    )
    ttl = dataset_service.presigned_ttl_for(dataset)
    url = await storage.presigned_get_url(
        settings.s3_bucket_datasets, target.s3_key, expires_in=ttl, filename=target.filename
    )
    return url, ttl


@router.get(
    "/tasks/{task_id}/audio",
    summary="Transcript duzeltme gorevinin ses dosyasi (presigned yonlendirme)",
    dependencies=[Allow("project:read")],
)
async def task_audio(
    task_id: uuid.UUID, request: Request, session: DbSession, user: CurrentUser
) -> RedirectResponse:
    url, _ttl = await _task_audio_url(task_id, request, session, user)
    return RedirectResponse(url, status_code=307)


@router.get(
    "/tasks/{task_id}/audio-url",
    summary="Transcript duzeltme gorevinin ses dosyasi icin sureli adres",
    dependencies=[Allow("project:read")],
)
async def task_audio_url(
    task_id: uuid.UUID, request: Request, session: DbSession, user: CurrentUser
) -> dict[str, object]:
    """For the player in the browser: `<audio src>` cannot send an Authorization
    header; a redirecting endpoint would return 401. The UI gets the address from
    this endpoint with credentials, and the player reads directly from S3 (CSP
    `media-src`)."""
    url, ttl = await _task_audio_url(task_id, request, session, user)
    return {"url": url, "expires_in": ttl}
