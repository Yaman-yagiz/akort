"""Dataset endpoints."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.orm import defer

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    audit_restricted_access,
    client_ip,
    get_project_for_user,
    require_project_permission,
    resolve_project_scope,
)
from app.core.config import settings
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.db.base import utcnow
from app.models.dataset import DatasetUpload, DatasetVersion
from app.models.enums import DataClassification, DatasetFileRole, DatasetVersionStatus
from app.schemas.common import DeleteConfirmation, MessageResponse, Page, QuestionnaireUpdate
from app.schemas.dataset import (
    DatasetCardOut,
    DatasetCardUpdate,
    DatasetCreate,
    DatasetDetail,
    DatasetFileOut,
    DatasetListItem,
    DatasetOut,
    DatasetPreview,
    DatasetPreviewRow,
    DatasetUpdate,
    DatasetVersionDetail,
    DatasetVersionOut,
    FinalizeRequest,
    RemoteImportRequest,
    RemoteInspectRequest,
    RemoteInspectResult,
    UploadInit,
    UploadOut,
    VersionCreate,
)
from app.services import dataset_import, storage
from app.services import datasets as service
from app.services.audit import AuditAction, record_audit
from app.services.credentials import get_hf_token, get_kaggle_token
from app.services.queue import QUEUE_CPU, enqueue

router = APIRouter(tags=["datasets"])

MAX_CHUNK_BYTES = 64 * 1024 * 1024


# --- Dataset CRUD ----------------------------------------------------------


@router.post(
    "/datasets",
    response_model=DatasetDetail,
    status_code=201,
    summary="Create a dataset",
    dependencies=[Allow("dataset:write")],
)
async def create_dataset(
    payload: DatasetCreate, request: Request, session: DbSession, user: CurrentUser
) -> DatasetDetail:
    await get_project_for_user(session, payload.project_id, user)
    dataset, version = await service.create_dataset(session, payload, user_id=user.id)
    await record_audit(
        session,
        action=AuditAction.DATASET_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="dataset",
        object_id=dataset.id,
        project_id=dataset.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "name": dataset.name,
            "modality": dataset.modality,
            "classification": dataset.classification,
        },
    )
    detail = DatasetDetail.model_validate(dataset)
    detail.latest_version = DatasetVersionOut.model_validate(version)
    detail.version_count = 1
    return detail


@router.get(
    "/datasets",
    response_model=Page[DatasetListItem],
    summary="List datasets",
    dependencies=[Allow("project:read")],
)
async def list_datasets(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID | None = Query(default=None),
    modality: str | None = Query(default=None),
    task_type: str | None = Query(default=None),
    search: str | None = Query(default=None, max_length=160),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Page[DatasetListItem]:
    # Called without a project: only visible projects (BUG-datasets-15).
    scope = await resolve_project_scope(session, user, project_id)
    rows, total = await service.list_datasets(
        session,
        project_id=project_id,
        limit=limit,
        offset=offset,
        search=search,
        modality=modality,
        task_type=task_type,
        project_ids=scope,
    )
    items = [DatasetListItem.model_validate(d) for d in rows]
    await _attach_latest_versions(session, items)
    return Page(items=items, total=total, limit=limit, offset=offset)


async def _attach_latest_versions(session: DbSession, items: list[DatasetListItem]) -> None:
    """Latest version and version count of the datasets on the page: two queries.

    Instead of a version request per row (N+1); heavy JSON columns (statistics,
    validation errors) are not read since the list row does not show them.
    """
    if not items:
        return
    ids = [item.id for item in items]
    latest = {
        version.dataset_id: version
        for version in (
            await session.execute(
                select(DatasetVersion)
                .options(
                    defer(DatasetVersion.stats_json),
                    defer(DatasetVersion.split_config_json),
                    defer(DatasetVersion.validation_errors_json),
                    defer(DatasetVersion.lineage_json),
                )
                .where(DatasetVersion.dataset_id.in_(ids))
                .ext(distinct_on(DatasetVersion.dataset_id))
                .order_by(DatasetVersion.dataset_id, DatasetVersion.version_no.desc())
            )
        ).scalars()
    }
    counts = {
        dataset_id: int(count)
        for dataset_id, count in (
            await session.execute(
                select(DatasetVersion.dataset_id, func.count(DatasetVersion.id))
                .where(DatasetVersion.dataset_id.in_(ids))
                .group_by(DatasetVersion.dataset_id)
            )
        ).all()
    }
    for item in items:
        version = latest.get(item.id)
        item.latest_version = DatasetVersionOut.model_validate(version) if version else None
        item.version_count = counts.get(item.id, 0)


@router.get(
    "/datasets/{dataset_id}",
    response_model=DatasetDetail,
    summary="Dataset detail",
    dependencies=[Allow("project:read")],
)
async def get_dataset(
    dataset_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> DatasetDetail:
    dataset = await service.get_dataset(session, dataset_id)
    await get_project_for_user(session, dataset.project_id, user)
    detail = DatasetDetail.model_validate(dataset)
    latest = await service.latest_version(session, dataset_id)
    detail.latest_version = DatasetVersionOut.model_validate(latest) if latest else None
    detail.version_count = int(
        (
            await session.execute(
                select(func.count(DatasetVersion.id)).where(DatasetVersion.dataset_id == dataset_id)
            )
        ).scalar_one()
    )
    return detail


@router.patch(
    "/datasets/{dataset_id}",
    response_model=DatasetOut,
    summary="Update a dataset",
    dependencies=[Allow("dataset:write")],
)
async def update_dataset(
    dataset_id: uuid.UUID,
    payload: DatasetUpdate,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> DatasetOut:
    dataset = await service.get_dataset(session, dataset_id)
    await get_project_for_user(session, dataset.project_id, user)
    previous = dataset.classification
    updated, classification_changed = await service.update_dataset(session, dataset, payload)
    if classification_changed:
        await record_audit(
            session,
            action=AuditAction.DATASET_CLASSIFICATION_CHANGE,
            user_id=user.id,
            actor_email=user.email,
            object_type="dataset",
            object_id=dataset_id,
            project_id=dataset.project_id,
            ip=client_ip(request),
            user_agent=request.headers.get("user-agent"),
            detail={"from": previous, "to": updated.classification},
        )
    return DatasetOut.model_validate(updated)


@router.post(
    "/datasets/{dataset_id}/archive",
    response_model=MessageResponse,
    summary="Archive a dataset (requires name confirmation)",
    dependencies=[Allow("dataset:delete", archived_ok=True)],
)
async def archive_dataset(
    dataset_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> MessageResponse:
    dataset = await service.get_dataset(session, dataset_id)
    await get_project_for_user(session, dataset.project_id, user)
    if payload.confirm_name != dataset.name:
        raise ValidationError(
            "To confirm, you must type the dataset name exactly.",
            code="confirmation_mismatch",
            detail={"expected": dataset.name},
        )
    dataset.archived_at = utcnow()
    await session.flush()
    await record_audit(
        session,
        action=AuditAction.DATASET_DELETE,
        user_id=user.id,
        actor_email=user.email,
        object_type="dataset",
        object_id=dataset_id,
        project_id=dataset.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"reason": payload.reason},
    )
    return MessageResponse(message="Dataset archived.")


class DeletionResult(BaseModel):
    message: str
    objects_removed: int
    freed_bytes: int
    versions_removed: int = 0


@router.post(
    "/datasets/{dataset_id}/delete",
    response_model=DeletionResult,
    summary="Permanently delete a dataset (requires name confirmation)",
    dependencies=[Allow("dataset:delete", archived_ok=True)],
)
async def delete_dataset(
    dataset_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> DeletionResult:
    """All versions and MinIO objects are deleted; storage is reclaimed.

    Archiving does NOT DELETE the data and keeps the name locked. A dataset with a
    version used in training, evaluation, a sweep, labeling or a RAG corpus cannot
    be deleted (so the model lineage does not break); archive it in that case.
    """
    dataset = await service.get_dataset(session, dataset_id)
    await get_project_for_user(session, dataset.project_id, user)
    if payload.confirm_name != dataset.name:
        raise ValidationError(
            "To confirm, you must type the dataset name exactly.",
            code="confirmation_mismatch",
            detail={"expected": dataset.name},
        )
    project_id, name = dataset.project_id, dataset.name
    result = await service.delete_dataset(session, dataset)
    await record_audit(
        session,
        action=AuditAction.DATASET_DELETE,
        user_id=user.id,
        actor_email=user.email,
        object_type="dataset",
        object_id=dataset_id,
        project_id=project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"mode": "purge", "name": name, "reason": payload.reason, **result},
    )
    return DeletionResult(
        message=(
            "Dataset permanently deleted. The object store may free the disk with a delay; "
            "free space may not grow right away."
        ),
        objects_removed=int(result["objects_removed"]),
        freed_bytes=int(result["freed_bytes"]),
        versions_removed=int(result["versions_removed"]),
    )


# --- Dataset card ----------------------------------------------------------


@router.get(
    "/datasets/{dataset_id}/card",
    response_model=DatasetCardOut,
    summary="Dataset card",
    dependencies=[Allow("project:read")],
)
async def get_card(dataset_id: uuid.UUID, session: DbSession, user: CurrentUser) -> DatasetCardOut:
    dataset = await service.get_dataset(session, dataset_id)
    await get_project_for_user(session, dataset.project_id, user)
    card = await service.get_or_create_card(session, dataset)
    return DatasetCardOut.model_validate(card)


@router.put(
    "/datasets/{dataset_id}/card",
    response_model=DatasetCardOut,
    summary="Edit the dataset card",
    dependencies=[Allow("dataset:write")],
)
async def update_card(
    dataset_id: uuid.UUID,
    payload: DatasetCardUpdate,
    session: DbSession,
    user: CurrentUser,
) -> DatasetCardOut:
    dataset = await service.get_dataset(session, dataset_id)
    await get_project_for_user(session, dataset.project_id, user)
    card = await service.get_or_create_card(session, dataset)
    card.edited_markdown = payload.edited_markdown
    card.edited_by_id = user.id
    await session.flush()
    return DatasetCardOut.model_validate(card)


# --- Versions --------------------------------------------------------------


@router.get(
    "/datasets/{dataset_id}/versions",
    response_model=list[DatasetVersionOut],
    summary="List versions",
    dependencies=[Allow("project:read")],
)
async def list_versions(
    dataset_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> list[DatasetVersionOut]:
    dataset = await service.get_dataset(session, dataset_id)
    await get_project_for_user(session, dataset.project_id, user)
    rows = (
        await session.execute(
            select(DatasetVersion)
            .where(DatasetVersion.dataset_id == dataset_id)
            .order_by(DatasetVersion.version_no.desc())
            .limit(limit)
            .offset(offset)
        )
    ).scalars()
    return [DatasetVersionOut.model_validate(v) for v in rows]


@router.post(
    "/datasets/{dataset_id}/versions",
    response_model=DatasetVersionOut,
    status_code=201,
    summary="Create a new version",
    dependencies=[Allow("dataset:write")],
)
async def create_version(
    dataset_id: uuid.UUID,
    payload: VersionCreate,
    session: DbSession,
    user: CurrentUser,
) -> DatasetVersionOut:
    dataset = await service.get_dataset(session, dataset_id)
    await get_project_for_user(session, dataset.project_id, user)
    version = await service.create_version(session, dataset, user_id=user.id, notes=payload.notes)
    # If the client sent no split setting, the previous version's is inherited.
    version.split_config_json = (
        payload.split_config.model_dump()
        if "split_config" in payload.model_fields_set
        else await service.inherited_split_config(
            session, dataset.id, before_version_no=version.version_no
        )
    )
    await session.flush()
    return DatasetVersionOut.model_validate(version)


async def _version_with_access(
    session: DbSession, version_id: uuid.UUID, user: CurrentUser
) -> tuple[DatasetVersion, object]:
    version = await service.get_version(session, version_id)
    dataset = await service.get_dataset(session, version.dataset_id)
    await get_project_for_user(session, dataset.project_id, user)
    return version, dataset


@router.get(
    "/dataset-versions/{version_id}",
    response_model=DatasetVersionDetail,
    summary="Version detail",
    dependencies=[Allow("project:read")],
)
async def get_version(
    version_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> DatasetVersionDetail:
    version, _ = await _version_with_access(session, version_id, user)
    # We fill the `files` relationship explicitly, without triggering a lazy load.
    return DatasetVersionDetail(
        **DatasetVersionOut.model_validate(version).model_dump(),
        stats_json=version.stats_json or {},
        split_config_json=version.split_config_json or {},
        validation_errors_json=version.validation_errors_json or [],
        lineage_json=version.lineage_json or {},
        files=[
            DatasetFileOut.model_validate(f)
            for f in await service.version_files(session, version_id)
        ],
    )


@router.post(
    "/dataset-versions/{version_id}/delete",
    response_model=DeletionResult,
    summary="Permanently delete a dataset version (requires name confirmation)",
    dependencies=[Allow("dataset:write", archived_ok=True)],
)
async def delete_dataset_version(
    version_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> DeletionResult:
    """The confirmation text has the form `<dataset name> v<no>`.

    Only an admin can delete a ready (validated) version; a version used in
    training, evaluation, a sweep, labeling or a RAG corpus can NEVER be deleted
    (409 `version_in_use`). The only version of a dataset cannot be deleted;
    delete the whole dataset instead.
    """
    version, dataset = await _version_with_access(session, version_id, user)
    expected = f"{dataset.name} v{version.version_no}"  # type: ignore[attr-defined]
    if payload.confirm_name != expected:
        raise ValidationError(
            f"To confirm, you must type '{expected}'.",
            code="confirmation_mismatch",
            detail={"expected": expected},
        )
    if version.status == str(DatasetVersionStatus.READY):
        # A ready (validated) version is the source of training runs: deleting it needs
        # `dataset:delete` (maintainer, owner, admin). It used to be admin only.
        from app.models.identity import Project

        project = await session.get(Project, dataset.project_id)  # type: ignore[attr-defined]
        assert project is not None
        await require_project_permission(session, user, project, "dataset:delete", request=request)
    version_no = version.version_no
    project_id = dataset.project_id  # type: ignore[attr-defined]
    result = await service.delete_version(session, dataset, version)  # type: ignore[arg-type]
    await record_audit(
        session,
        action=AuditAction.DATASET_DELETE,
        user_id=user.id,
        actor_email=user.email,
        object_type="dataset_version",
        object_id=version_id,
        project_id=project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "mode": "version_delete",
            "version_no": version_no,
            "reason": payload.reason,
            **result,
        },
    )
    return DeletionResult(
        message=f"v{version_no} permanently deleted.",
        objects_removed=int(result["objects_removed"]),
        freed_bytes=int(result["freed_bytes"]),
        versions_removed=1,
    )


@router.get(
    "/dataset-versions/{version_id}/diff",
    summary="Difference between two versions (added/removed rows, split drift)",
    dependencies=[Allow("project:read")],
)
async def diff_versions(
    version_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
    against: uuid.UUID = Query(description="The (earlier) version to compare against"),
) -> dict[str, Any]:
    """Diff in the `against` -> `version_id` direction. Both must be in the same dataset."""
    target, dataset = await _version_with_access(session, version_id, user)
    base = await service.get_version(session, against)
    if base.dataset_id != target.dataset_id:
        raise ValidationError(
            "Both versions must belong to the same dataset.", code="different_datasets"
        )
    del dataset
    return await service.diff_versions(session, base, target)


@router.post(
    "/dataset-versions/{version_id}/files",
    response_model=DatasetFileOut,
    status_code=201,
    summary="Single-step file upload (small files)",
    dependencies=[Allow("dataset:write")],
)
async def upload_file(
    version_id: uuid.UUID,
    request: Request,
    session: DbSession,
    user: CurrentUser,
    file: UploadFile = File(...),
    role: DatasetFileRole = Form(default=DatasetFileRole.RAW),
) -> DatasetFileOut:
    version, dataset = await _version_with_access(session, version_id, user)
    service.assert_dataset_writable(dataset)  # type: ignore[arg-type]
    service.assert_version_mutable(version)
    content = await file.read()
    # Dataset uploads also count toward the project quota and the disk threshold.
    await service.assert_upload_capacity(
        session,
        dataset.project_id,  # type: ignore[attr-defined]
        len(content),
    )
    row = await service.upload_single_file(
        session,
        dataset,  # type: ignore[arg-type]
        version,
        filename=file.filename or "data.jsonl",
        role=role,
        content=content,
    )
    await record_audit(
        session,
        action=AuditAction.DATASET_UPLOAD,
        user_id=user.id,
        actor_email=user.email,
        object_type="dataset_version",
        object_id=version_id,
        project_id=dataset.project_id,  # type: ignore[attr-defined]
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"filename": row.filename, "size_bytes": row.size_bytes, "role": str(role)},
    )
    return DatasetFileOut.model_validate(row)


@router.post(
    "/dataset-versions/{version_id}/uploads",
    response_model=UploadOut,
    status_code=201,
    summary="Start a multipart upload",
    dependencies=[Allow("dataset:write")],
)
async def init_upload(
    version_id: uuid.UUID,
    payload: UploadInit,
    session: DbSession,
    user: CurrentUser,
) -> UploadOut:
    version, dataset = await _version_with_access(session, version_id, user)
    service.assert_dataset_writable(dataset)  # type: ignore[arg-type]
    service.assert_version_mutable(version)
    await service.assert_upload_capacity(
        session,
        dataset.project_id,  # type: ignore[attr-defined]
        int(payload.total_size_bytes or 0),
    )
    record = await service.init_upload(session, dataset, version, payload)  # type: ignore[arg-type]
    return UploadOut.model_validate(record)


async def _get_upload(
    session: DbSession, version_id: uuid.UUID, upload_id: uuid.UUID
) -> DatasetUpload:
    upload = (
        await session.execute(
            select(DatasetUpload).where(
                DatasetUpload.id == upload_id,
                DatasetUpload.dataset_version_id == version_id,
            )
        )
    ).scalar_one_or_none()
    if upload is None:
        raise NotFoundError("Upload session not found.")
    return upload


@router.put(
    "/dataset-versions/{version_id}/uploads/{upload_id}/chunks/{chunk_index}",
    response_model=UploadOut,
    summary="Upload a chunk",
    dependencies=[Allow("dataset:write")],
)
async def upload_chunk(
    version_id: uuid.UUID,
    upload_id: uuid.UUID,
    chunk_index: int,
    session: DbSession,
    user: CurrentUser,
    file: UploadFile = File(...),
) -> UploadOut:
    await _version_with_access(session, version_id, user)
    upload = await _get_upload(session, version_id, upload_id)
    data = await file.read()
    if len(data) > MAX_CHUNK_BYTES:
        raise ValidationError("A chunk cannot exceed 64 MiB.", code="chunk_too_large")
    updated = await service.upload_chunk(session, upload, chunk_index=chunk_index, data=data)
    return UploadOut.model_validate(updated)


@router.post(
    "/dataset-versions/{version_id}/uploads/{upload_id}/complete",
    response_model=DatasetFileOut,
    summary="Complete the multipart upload",
    dependencies=[Allow("dataset:write")],
)
async def complete_upload(
    version_id: uuid.UUID,
    upload_id: uuid.UUID,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> DatasetFileOut:
    version, dataset = await _version_with_access(session, version_id, user)
    upload = await _get_upload(session, version_id, upload_id)
    row = await service.complete_upload(session, version, upload)
    await record_audit(
        session,
        action=AuditAction.DATASET_UPLOAD,
        user_id=user.id,
        actor_email=user.email,
        object_type="dataset_version",
        object_id=version_id,
        project_id=dataset.project_id,  # type: ignore[attr-defined]
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"filename": row.filename, "size_bytes": row.size_bytes, "chunked": True},
    )
    return DatasetFileOut.model_validate(row)


@router.delete(
    "/dataset-versions/{version_id}/uploads/{upload_id}",
    response_model=MessageResponse,
    summary="Cancel an unfinished upload",
    dependencies=[Allow("dataset:write", archived_ok=True)],
)
async def abort_upload(
    version_id: uuid.UUID, upload_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> MessageResponse:
    await _version_with_access(session, version_id, user)
    upload = await _get_upload(session, version_id, upload_id)
    await service.abort_upload(session, upload)
    return MessageResponse(message="Upload cancelled and cleaned up.")


@router.post(
    "/dataset-versions/{version_id}/files/{file_id}/delete",
    response_model=MessageResponse,
    summary="Delete a file from a version that is not ready yet (requires file name confirmation)",
    dependencies=[Allow("dataset:write", archived_ok=True)],
)
async def delete_dataset_file(
    version_id: uuid.UUID,
    file_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> MessageResponse:
    """Remove a wrongly uploaded file; 409 on ready (immutable) versions."""
    version, dataset = await _version_with_access(session, version_id, user)
    target = next(
        (f for f in await service.version_files(session, version_id) if f.id == file_id), None
    )
    if target is None:
        raise NotFoundError("File not found.")
    if payload.confirm_name != target.filename:
        raise ValidationError(
            "To confirm, you must type the file name exactly.",
            code="confirmation_mismatch",
            detail={"expected": target.filename},
        )
    filename, size = target.filename, target.size_bytes
    await service.delete_file(session, dataset, version, target)  # type: ignore[arg-type]
    await record_audit(
        session,
        action=AuditAction.DATASET_DELETE,
        user_id=user.id,
        actor_email=user.email,
        object_type="dataset_file",
        object_id=file_id,
        project_id=dataset.project_id,  # type: ignore[attr-defined]
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "mode": "file_delete",
            "version_id": str(version_id),
            "filename": filename,
            "size_bytes": size,
            "reason": payload.reason,
        },
    )
    return MessageResponse(message=f"'{filename}' deleted.")


@router.post(
    "/dataset-versions/{version_id}/validate",
    response_model=DatasetVersionOut,
    summary="Start the validation and preparation pipeline",
    dependencies=[Allow("dataset:write")],
)
async def validate_version(
    version_id: uuid.UUID,
    payload: FinalizeRequest,
    session: DbSession,
    user: CurrentUser,
) -> DatasetVersionOut:
    version, dataset = await _version_with_access(session, version_id, user)
    updated = await service.request_validation(
        session,
        version,
        split_config=payload.split_config,
        # If not sent, the threshold saved on the version is kept.
        leakage_threshold=(
            payload.leakage_threshold if "leakage_threshold" in payload.model_fields_set else None
        ),
        dataset=dataset,  # type: ignore[arg-type]
    )
    await session.commit()
    await enqueue("validate_dataset_version", str(version_id), queue=QUEUE_CPU)
    return DatasetVersionOut.model_validate(updated)


@router.get(
    "/dataset-versions/{version_id}/preview",
    response_model=DatasetPreview,
    summary="Preview of the first N rows",
    dependencies=[Allow("project:read")],
)
async def preview_version(
    version_id: uuid.UUID,
    request: Request,
    session: DbSession,
    user: CurrentUser,
    limit: int = Query(default=20, ge=1, le=200),
    split: str | None = Query(default=None, pattern="^(train|validation|test)$"),
) -> DatasetPreview:
    version, dataset = await _version_with_access(session, version_id, user)
    # Row content of restricted data is being read: the access is audited (5.4).
    await audit_restricted_access(
        session,
        request,
        user,
        dataset=dataset,
        version_id=version_id,
        via="preview",
        detail={"limit": limit, "split": split},
    )
    rows, total = await service.preview_rows(session, version, limit=limit, split=split)
    return DatasetPreview(
        format=dataset.dataset_format,  # type: ignore[attr-defined]
        rows=[DatasetPreviewRow(**row) for row in rows],
        total=total,
    )


@router.get(
    "/dataset-versions/{version_id}/files/{file_id}/download-url",
    summary="Generate a time-limited download URL",
    dependencies=[Allow("project:read")],
)
async def download_url(
    version_id: uuid.UUID,
    file_id: uuid.UUID,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> dict[str, object]:
    _version, dataset = await _version_with_access(session, version_id, user)
    files = await service.version_files(session, version_id)
    target = next((f for f in files if f.id == file_id), None)
    if target is None:
        raise NotFoundError("File not found.")
    if str(dataset.classification) == str(DataClassification.RESTRICTED):  # type: ignore[attr-defined]
        # Content of a restricted file: `dataset:restricted` (a viewer cannot download).
        from app.models.identity import Project

        project = await session.get(Project, dataset.project_id)  # type: ignore[attr-defined]
        assert project is not None
        await require_project_permission(
            session, user, project, "dataset:restricted", request=request
        )

    ttl = service.presigned_ttl_for(dataset)  # type: ignore[arg-type]
    url = await storage.presigned_get_url(
        settings.s3_bucket_datasets, target.s3_key, expires_in=ttl, filename=target.filename
    )
    await record_audit(
        session,
        action=AuditAction.DATASET_DOWNLOAD_URL,
        user_id=user.id,
        actor_email=user.email,
        object_type="dataset_file",
        object_id=file_id,
        project_id=dataset.project_id,  # type: ignore[attr-defined]
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "filename": target.filename,
            "classification": dataset.classification,  # type: ignore[attr-defined]
            "ttl_seconds": ttl,
        },
    )
    return {
        "url": url,
        "expires_in": ttl,
        "filename": target.filename,
        "size_bytes": target.size_bytes,
        "sha256": target.sha256,
    }


@router.post(
    "/dataset-versions/{version_id}/revalidate",
    response_model=DatasetVersionOut,
    summary="Revalidate an invalid version",
    dependencies=[Allow("dataset:write")],
)
async def revalidate(
    version_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> DatasetVersionOut:
    """Revalidate an `invalid` version (or one STUCK in `validating`).

    In a failed import without a data file there is nothing to validate; in that
    case the import is retried. Validation used to run with an empty file list
    and ERASE the import error.
    """
    version, dataset = await _version_with_access(session, version_id, user)
    stale = service.validation_is_stale(version)
    if version.status != str(DatasetVersionStatus.INVALID) and not stale:
        raise ConflictError(
            "Only versions in the 'invalid' state (or stuck in validation) can be revalidated.",
            code="not_invalid",
        )
    service.assert_dataset_writable(dataset)  # type: ignore[arg-type]
    has_data = any(
        service.is_data_file(f) for f in await service.version_files(session, version_id)
    )
    retry_import = not has_data and bool((version.lineage_json or {}).get("import"))
    version.status = str(
        DatasetVersionStatus.UPLOADING if retry_import else DatasetVersionStatus.VALIDATING
    )
    await session.flush()
    await session.commit()
    if retry_import:
        await enqueue("import_remote_dataset", str(version_id), queue=QUEUE_CPU)
    else:
        await enqueue("validate_dataset_version", str(version_id), queue=QUEUE_CPU)
    return DatasetVersionOut.model_validate(version)


# --- Import from a remote source --------------------------------------------


@router.post(
    "/datasets/import/inspect",
    response_model=RemoteInspectResult,
    summary="Inspect a remote dataset (saves NOTHING)",
    dependencies=[Allow("dataset:write")],
)
async def inspect_remote_dataset(
    payload: RemoteInspectRequest, session: DbSession, user: CurrentUser
) -> RemoteInspectResult:
    """Return the columns, sample rows and the suggested field mapping.

    On the Kaggle side the archive is downloaded (needed for sampling), on the
    Hugging Face side only the first rows are read from datasets-server. No
    record is created.
    """
    del session
    del user
    # The preview rejects it too: the user should not work on the field mapping
    # and hit a wall at the very end.
    dataset_import.assert_importable(payload.dataset_format)
    if payload.source_type == "huggingface":
        found = await dataset_import.inspect_huggingface(
            payload.source_ref,
            config=payload.config,
            split=payload.split,
            token=await get_hf_token(),
        )
    else:
        found = await dataset_import.inspect_kaggle(
            payload.source_ref, filename=payload.file, token=await get_kaggle_token()
        )

    target = payload.dataset_format
    return RemoteInspectResult(
        source_type=found["source_type"],
        ref=found["ref"],
        columns=found["columns"],
        rows=found["rows"],
        available=found.get("available", []),
        available_files=found.get("available_files", []),
        config=found.get("config"),
        split=found.get("split"),
        file=found.get("file"),
        suggested_mapping=dataset_import.suggest_mapping(found["columns"], target),
        required_fields=list(dataset_import.REQUIRED_FIELDS.get(target, ())),
        optional_fields=list(dataset_import.OPTIONAL_FIELDS.get(target, ())),
        total_rows=found.get("total_rows"),
        max_rows=dataset_import.MAX_IMPORT_ROWS,
    )


@router.post(
    "/datasets/import",
    response_model=DatasetDetail,
    status_code=201,
    summary="Import a remote dataset (queued)",
    dependencies=[Allow("dataset:write")],
)
async def import_remote_dataset_endpoint(
    payload: RemoteImportRequest, request: Request, session: DbSession, user: CurrentUser
) -> DatasetDetail:
    """Create the dataset and the first version, and queue the fetch job.

    The fetched rows go through the EXISTING validation pipeline: there is no
    privileged path for data from outside.
    """
    await get_project_for_user(session, payload.project_id, user)
    # If the format is not supported at all, stop BEFORE the dataset is CREATED;
    # otherwise an empty dataset and version would be left behind.
    dataset_import.assert_importable(payload.dataset_format)
    # A malformed source id is also rejected at the very start: a bad request must
    # get 422 regardless of disk or quota state (the id used to be checked AFTER the
    # dataset was created; with a full disk it returned 507).
    source_ref = dataset_import.validate_remote_ref(payload.source_ref)
    # A missing mapping is rejected before the import starts; failing in the worker
    # would make the user wait and leave an empty version.
    missing = [
        field
        for field in dataset_import.REQUIRED_FIELDS.get(payload.dataset_format, ())
        if not payload.mapping.get(field)
    ]
    if missing:
        raise ValidationError(
            f"The import cannot start until these fields are mapped: {', '.join(missing)}",
            code="mapping_incomplete",
        )
    keep_columns = dataset_import.check_keep_columns(
        payload.keep_columns, mapping=payload.mapping, target=payload.dataset_format
    )
    # The data to fetch also counts toward the quota and the disk threshold; so that
    # an import does not start and stop halfway on a full disk.
    await service.assert_upload_capacity(session, payload.project_id, 0)

    dataset, version = await service.create_dataset(
        session,
        DatasetCreate(
            project_id=payload.project_id,
            name=payload.name,
            description=payload.description,
            modality=payload.modality,
            task_type=payload.task_type,
            dataset_format=payload.dataset_format,
            license=payload.license,
        ),
        user_id=user.id,
    )
    dataset.source_type = payload.source_type
    dataset.source_ref = source_ref
    dataset.source_meta_json = {
        "config": payload.config,
        "split": payload.split,
        "file": payload.file,
        "limit": payload.limit,
        "mapping": payload.mapping,
        "keep_columns": keep_columns,
        "drop_duplicates": payload.drop_duplicates,
    }
    # The plan is written to the version's provenance: which settings it was fetched
    # with must stay readable later.
    version.lineage_json = {
        **(version.lineage_json or {}),
        "import": {
            "source_type": payload.source_type,
            "source_ref": dataset.source_ref,
            "config": payload.config,
            "split": payload.split,
            "file": payload.file,
            "limit": payload.limit,
            "mapping": payload.mapping,
            "keep_columns": keep_columns,
            "drop_duplicates": payload.drop_duplicates,
        },
    }
    await session.flush()
    # The second flush produces an UPDATE, and since `updated_at` is refreshed on the
    # server side the attribute goes stale. If Pydantic tries to read it
    # synchronously it fails with `MissingGreenlet`; so it is refreshed explicitly.
    await session.refresh(dataset)

    await record_audit(
        session,
        action=AuditAction.DATASET_IMPORT,
        user_id=user.id,
        actor_email=user.email,
        object_type="dataset",
        object_id=dataset.id,
        project_id=payload.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "source_type": payload.source_type,
            "source_ref": dataset.source_ref,
            "limit": payload.limit,
        },
    )
    await enqueue("import_remote_dataset", str(version.id), queue=QUEUE_CPU)
    detail = DatasetDetail.model_validate(dataset)
    detail.latest_version = DatasetVersionOut.model_validate(version)
    detail.version_count = 1
    return detail


# --- Datasheet (Annex XI 2(c)) ---------------------------------------------


async def _datasheet_payload(session: Any, dataset: Any) -> dict[str, Any]:
    from app.services import datasheet, questionnaire

    latest = await service.latest_version(session, dataset.id)
    answers = dict(dataset.datasheet_json or {})
    return {
        "dataset_id": str(dataset.id),
        "version_id": str(latest.id) if latest else None,
        "questions": questionnaire.describe(datasheet.QUESTIONS, answers),
        "completeness": questionnaire.completeness(datasheet.QUESTIONS, answers),
        # The measured and declared halves are in SEPARATE fields: the two are not mixed.
        "measured": datasheet.measured_facts(dataset, latest),
        "labeling": await datasheet.labeling_provenance(session, latest),
    }


@router.get(
    "/datasets/{dataset_id}/datasheet",
    summary="Datasheet (measured + declared)",
    dependencies=[Allow("project:read")],
)
async def get_datasheet(
    dataset_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> dict[str, Any]:
    dataset = await service.get_dataset(session, dataset_id)
    await get_project_for_user(session, dataset.project_id, user)
    return await _datasheet_payload(session, dataset)


@router.put(
    "/datasets/{dataset_id}/datasheet",
    summary="Update the datasheet declarations",
    dependencies=[Allow("dataset:write")],
)
async def update_datasheet(
    dataset_id: uuid.UUID,
    payload: QuestionnaireUpdate,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> dict[str, Any]:
    from app.services import datasheet, questionnaire

    dataset = await service.get_dataset(session, dataset_id)
    await get_project_for_user(session, dataset.project_id, user)
    dataset.datasheet_json = questionnaire.merge_answers(
        datasheet.QUESTIONS,
        dataset.datasheet_json,
        payload.answers,
        user_id=str(user.id),
    )
    await record_audit(
        session,
        action=AuditAction.DATASET_DATASHEET_UPDATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="dataset",
        object_id=dataset.id,
        project_id=dataset.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"keys": sorted(payload.answers)},
    )
    await session.commit()
    return await _datasheet_payload(session, dataset)


# --- Format detection and sample files (R20) --------------------------------
#
# Paths are NOT under `/datasets/...`: since `/datasets/{dataset_id}` expects a
# UUID, `/datasets/formats` would hit that route and return 422.


class FormatDetectRequest(BaseModel):
    """The first lines of the file. The whole file is not sent; upload is separate."""

    model_config = ConfigDict(extra="forbid")

    sample: str = Field(min_length=1, max_length=512 * 1024)


def _demo_sample_files() -> dict[str, Path]:
    """Format -> sample file under `scripts/demo_data` (if any).

    The mapping is read from the demo seed's own list; the same files feed both
    the demo datasets and the "download sample file" link.
    """
    from app.core.paths import demo_data_dir
    from app.seed.demo import DEMO_DATASETS

    root = demo_data_dir()
    if root is None:
        return {}
    files: dict[str, Path] = {}
    for entry in DEMO_DATASETS:
        path = root / str(entry["file"])
        if path.is_file():
            files.setdefault(str(entry["dataset_format"]), path)
    return files


@router.get(
    "/dataset-formats",
    summary="Dataset formats (signature, sample, templates)",
    dependencies=[Allow("authenticated")],
)
async def list_dataset_formats(_user: CurrentUser) -> list[dict[str, Any]]:
    from app.services.dataset_format_detect import format_catalog

    return format_catalog(set(_demo_sample_files()))


@router.post(
    "/dataset-formats/detect",
    summary="Detect the format from the first lines of a file and preview it (saves nothing)",
    dependencies=[Allow("authenticated")],
)
async def detect_dataset_format(payload: FormatDetectRequest, _user: CurrentUser) -> dict[str, Any]:
    from app.services.dataset_format_detect import detect

    return detect(payload.sample)


@router.get(
    "/dataset-formats/{dataset_format}/sample",
    summary="Sample JSONL file for a format",
    response_class=PlainTextResponse,
    dependencies=[Allow("authenticated")],
)
async def dataset_format_sample(dataset_format: str, _user: CurrentUser) -> PlainTextResponse:
    path = _demo_sample_files().get(dataset_format)
    if path is None:
        raise NotFoundError(
            f"There is no sample file for '{dataset_format}'.", code="sample_not_found"
        )
    return PlainTextResponse(
        path.read_text(encoding="utf-8"),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="{path.name}"'},
    )
