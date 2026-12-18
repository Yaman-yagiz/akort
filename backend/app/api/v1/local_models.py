"""Local models: into the catalog from a server directory, the Ollama store or an
upload (GitHub #4).

The flow is the same as the Hugging Face import: first it is INSPECTED (weights
are not read, no record is created), the user sees what will be written, then it
is added to the catalog. An added model is used everywhere in the base model
catalog: an HF folder in training, sessions, evaluation and RAG; a GGUF only in
sessions (llama.cpp) and, through a session, in evaluation and RAG answers.

This router is mounted BEFORE `/base-models/{id}`: otherwise `local` would be
parsed as a UUID and 422 returned.
"""

from __future__ import annotations

import asyncio
import uuid

from fastapi import APIRouter, Query, Request, Response
from sqlalchemy import select

from app.api.deps import Allow, CurrentUser, DbSession, client_ip
from app.core.errors import ConflictError, ValidationError
from app.models.model import BaseModelCatalog
from app.schemas.model import (
    BaseModelDetail,
    LocalModelCandidateOut,
    LocalModelImportRequest,
    LocalModelListOut,
    LocalModelPathRequest,
    LocalModelPreview,
    LocalModelRootOut,
    LocalUploadChunkOut,
    LocalUploadComplete,
    LocalUploadStart,
    LocalUploadStatus,
)
from app.services import local_model_uploads, local_models
from app.services.audit import AuditAction, record_audit

router = APIRouter(prefix="/base-models/local", tags=["base-models"])


async def _imported(session: DbSession, paths: list[str]) -> dict[str, uuid.UUID]:
    if not paths:
        return {}
    rows = await session.execute(
        select(BaseModelCatalog.local_path, BaseModelCatalog.id).where(
            BaseModelCatalog.local_path.in_(paths), BaseModelCatalog.is_enabled.is_(True)
        )
    )
    return {str(path): model_id for path, model_id in rows.all()}


@router.get(
    "",
    response_model=LocalModelListOut,
    summary="Local models on the server (does NOT write to the catalog)",
    dependencies=[Allow("catalog:manage")],
)
async def list_local_models(session: DbSession, _user: CurrentUser) -> LocalModelListOut:
    roots = local_models.configured_roots()
    candidates = await asyncio.to_thread(local_models.scan)
    imported = await _imported(session, [item.path for item in candidates])
    return LocalModelListOut(
        enabled=bool(roots),
        roots=[
            LocalModelRootOut(source=root.source, path=str(root.path), writable=root.writable)
            for root in roots
        ],
        candidates=[
            LocalModelCandidateOut(
                path=item.path,
                format=item.format,
                source=item.source,
                name=item.name,
                size_bytes=item.size_bytes,
                file_count=item.file_count,
                imported_base_model_id=imported.get(item.path),
            )
            for item in candidates
        ],
        uploads_enabled=any(root.writable for root in roots),
        truncated=len(candidates) >= local_models.MAX_CANDIDATES,
    )


@router.post(
    "/inspect",
    response_model=LocalModelPreview,
    summary="Inspect a local model (does NOT write to the catalog)",
    dependencies=[Allow("catalog:manage")],
)
async def inspect_local_model(
    payload: LocalModelPathRequest, session: DbSession, _user: CurrentUser
) -> LocalModelPreview:
    preview = await asyncio.to_thread(local_models.inspect, payload.path)
    existing = (
        await session.execute(
            select(BaseModelCatalog.id).where(
                BaseModelCatalog.key == preview["key"], BaseModelCatalog.is_enabled.is_(True)
            )
        )
    ).scalar_one_or_none()
    return LocalModelPreview(
        **{key: value for key, value in preview.items() if key in LocalModelPreview.model_fields},
        already_exists=existing is not None,
    )


@router.post(
    "",
    response_model=BaseModelDetail,
    status_code=201,
    summary="Add a local model to the catalog",
    dependencies=[Allow("catalog:manage")],
)
async def import_local_model(
    payload: LocalModelImportRequest, request: Request, session: DbSession, user: CurrentUser
) -> BaseModelDetail:
    """The inspection is done again ON THE SERVER; fields sent by the client are not
    trusted."""
    preview = await asyncio.to_thread(local_models.inspect, payload.path)
    fields = local_models.catalog_fields(preview)
    if payload.display_name:
        fields["display_name"] = payload.display_name.strip()
    fields["notes"] = payload.notes

    existing = (
        await session.execute(select(BaseModelCatalog).where(BaseModelCatalog.key == fields["key"]))
    ).scalar_one_or_none()
    # A record that was removed from the catalog (and disabled because it is in use)
    # is re-enabled when added again; past jobs stay tied to the same record.
    if existing is not None and existing.is_enabled and not payload.overwrite:
        raise ConflictError(
            f"'{fields['display_name']}' is already in the catalog.", code="base_model_exists"
        )
    if existing is None:
        entry = BaseModelCatalog(**fields)
        session.add(entry)
    else:
        entry = existing
        for key, value in fields.items():
            # Verification done on this machine and the measured VRAM profile are kept:
            # refreshing does not delete them (the same rule as the Hub import).
            if key in {"is_verified_on_this_gpu", "verified_configs_json", "vram_profile_json"}:
                continue
            setattr(entry, key, value)
        entry.is_enabled = True
    await session.flush()

    await record_audit(
        session,
        action=AuditAction.BASE_MODEL_IMPORT,
        user_id=user.id,
        actor_email=user.email,
        object_type="base_model",
        object_id=entry.id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "source": fields["source"],
            "weights_format": fields["weights_format"],
            "local_path": fields["local_path"],
            "family": fields["family"],
            "param_count": fields["param_count"],
            "overwrite": existing is not None,
        },
    )
    return BaseModelDetail.model_validate(entry)


# --- Upload from the browser ------------------------------------------------------


@router.post(
    "/uploads",
    response_model=LocalUploadStatus,
    status_code=201,
    summary="Start a model upload (in chunks)",
    dependencies=[Allow("catalog:manage")],
)
async def start_upload(
    payload: LocalUploadStart, request: Request, session: DbSession, user: CurrentUser
) -> LocalUploadStatus:
    status = await asyncio.to_thread(
        local_model_uploads.start,
        payload.name,
        [
            local_model_uploads.UploadFile(path=item.path, size_bytes=item.size_bytes)
            for item in payload.files
        ],
        user_id=str(user.id),
    )
    await record_audit(
        session,
        action=AuditAction.LOCAL_MODEL_UPLOAD,
        user_id=user.id,
        actor_email=user.email,
        object_type="local_model_upload",
        object_id=uuid.UUID(status["id"]),
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "name": status["name"],
            "format": status["format"],
            "files": len(status["files"]),
            "size_bytes": sum(item["size_bytes"] for item in status["files"]),
        },
    )
    return LocalUploadStatus.model_validate(status)


@router.get(
    "/uploads/{upload_id}",
    response_model=LocalUploadStatus,
    summary="Upload status (to resume where it left off)",
    dependencies=[Allow("catalog:manage")],
)
async def upload_status(upload_id: uuid.UUID, _user: CurrentUser) -> LocalUploadStatus:
    status = await asyncio.to_thread(local_model_uploads.status, str(upload_id))
    return LocalUploadStatus.model_validate(status)


@router.put(
    "/uploads/{upload_id}/files/{index}",
    response_model=LocalUploadChunkOut,
    summary="Upload a file chunk (body: raw bytes)",
    dependencies=[Allow("catalog:manage")],
)
async def upload_chunk(
    upload_id: uuid.UUID,
    index: int,
    request: Request,
    _user: CurrentUser,
    offset: int = Query(ge=0, description="Start byte of the chunk in the file"),
) -> LocalUploadChunkOut:
    data = bytearray()
    async for piece in request.stream():
        data.extend(piece)
        if len(data) > local_model_uploads.MAX_CHUNK_BYTES:
            raise ValidationError(
                f"A chunk can be at most {local_model_uploads.MAX_CHUNK_BYTES // 2**20} MB.",
                code="local_upload_chunk_too_large",
            )
    result = await asyncio.to_thread(
        local_model_uploads.write_chunk, str(upload_id), index, offset, bytes(data)
    )
    return LocalUploadChunkOut.model_validate(result)


@router.post(
    "/uploads/{upload_id}/complete",
    response_model=LocalUploadComplete,
    summary="Complete the upload (the files become available to the scan)",
    dependencies=[Allow("catalog:manage")],
)
async def complete_upload(upload_id: uuid.UUID, _user: CurrentUser) -> LocalUploadComplete:
    result = await asyncio.to_thread(local_model_uploads.complete, str(upload_id))
    return LocalUploadComplete.model_validate(result)


@router.delete(
    "/uploads/{upload_id}",
    status_code=204,
    summary="Cancel the upload (partial files are deleted)",
    dependencies=[Allow("catalog:manage")],
)
async def abort_upload(upload_id: uuid.UUID, _user: CurrentUser) -> Response:
    await asyncio.to_thread(local_model_uploads.abort, str(upload_id))
    return Response(status_code=204)
