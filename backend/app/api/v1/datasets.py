"""Veri seti endpoint'leri."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select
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
    summary="Veri seti olustur",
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
    summary="Veri setlerini listele",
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
    # Proje secilmeden cagrilinca yalnizca gorulebilir projeler (BUG-datasets-15).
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
    """Sayfadaki veri setlerinin son versiyonu ve versiyon sayisi: iki sorgu.

    Satir basina versiyon istegi (N+1) yerine; agir JSON kolonlari (istatistik,
    dogrulama hatalari) liste satirinda gosterilmedigi icin okunmaz.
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
                .distinct(DatasetVersion.dataset_id)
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
    summary="Veri seti detayi",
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
    summary="Veri seti guncelle",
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
    summary="Veri setini arsivle (ad dogrulamasi gerekir)",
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
            "Onay icin veri seti adini birebir yazmalisiniz.",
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
    return MessageResponse(message="Veri seti arsivlendi.")


class DeletionResult(BaseModel):
    message: str
    objects_removed: int
    freed_bytes: int
    versions_removed: int = 0


@router.post(
    "/datasets/{dataset_id}/delete",
    response_model=DeletionResult,
    summary="Veri setini kalici olarak sil (ad dogrulamasi gerekir)",
    dependencies=[Allow("dataset:delete", archived_ok=True)],
)
async def delete_dataset(
    dataset_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> DeletionResult:
    """Tum versiyonlar ve MinIO nesneleri silinir; depolama geri kazanilir.

    Arsivleme veriyi SILMEZ ve adi kilitli tutar. Bir versiyonu egitimde,
    degerlendirmede, taramada, etiketlemede ya da RAG korpusunda kullanilan
    veri seti silinemez (model soy agaci bozulmasin); o durumda arsivleyin.
    """
    dataset = await service.get_dataset(session, dataset_id)
    await get_project_for_user(session, dataset.project_id, user)
    if payload.confirm_name != dataset.name:
        raise ValidationError(
            "Onay icin veri seti adini birebir yazmalisiniz.",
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
            "Veri seti kalici olarak silindi. Nesne deposu diski gecikmeli bosaltabilir; "
            "bos alan hemen artmayabilir."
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
    summary="Dataset card duzenle",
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


# --- Versiyonlar -----------------------------------------------------------


@router.get(
    "/datasets/{dataset_id}/versions",
    response_model=list[DatasetVersionOut],
    summary="Versiyonlari listele",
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
    summary="Yeni versiyon olustur",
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
    # Istemci bolme ayari gondermediyse onceki versiyonunki devralinir.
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
    summary="Versiyon detayi",
    dependencies=[Allow("project:read")],
)
async def get_version(
    version_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> DatasetVersionDetail:
    version, _ = await _version_with_access(session, version_id, user)
    # `files` iliskisini lazy-load tetiklemeden acikca doldururuz.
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
    summary="Veri seti versiyonunu kalici olarak sil (ad dogrulamasi gerekir)",
    dependencies=[Allow("dataset:write", archived_ok=True)],
)
async def delete_dataset_version(
    version_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> DeletionResult:
    """Onay metni `<veri seti adi> v<no>` bicimindedir.

    Hazir (dogrulanmis) bir versiyonu yalnizca yonetici silebilir; egitimde,
    degerlendirmede, taramada, etiketlemede ya da RAG korpusunda kullanilan
    versiyon HIC silinemez (409 `version_in_use`). Veri setinin tek
    versiyonu silinemez; veri setinin tamami silinir.
    """
    version, dataset = await _version_with_access(session, version_id, user)
    expected = f"{dataset.name} v{version.version_no}"  # type: ignore[attr-defined]
    if payload.confirm_name != expected:
        raise ValidationError(
            f"Onay icin '{expected}' yazmalisiniz.",
            code="confirmation_mismatch",
            detail={"expected": expected},
        )
    if version.status == str(DatasetVersionStatus.READY):
        # Hazir (dogrulanmis) versiyon egitimlerin kaynagidir: silmek icin
        # `dataset:delete` (bakimci, sahip, yonetici). Eskiden yalnizca yonetici.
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
        message=f"v{version_no} kalici olarak silindi.",
        objects_removed=int(result["objects_removed"]),
        freed_bytes=int(result["freed_bytes"]),
        versions_removed=1,
    )


@router.get(
    "/dataset-versions/{version_id}/diff",
    summary="Iki versiyon arasindaki fark (eklenen/cikan satir, split kaymasi)",
    dependencies=[Allow("project:read")],
)
async def diff_versions(
    version_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
    against: uuid.UUID = Query(description="Karsilastirilacak (onceki) versiyon"),
) -> dict[str, Any]:
    """`against` -> `version_id` yonunde fark. Ikisi ayni veri setinde olmalidir."""
    target, dataset = await _version_with_access(session, version_id, user)
    base = await service.get_version(session, against)
    if base.dataset_id != target.dataset_id:
        raise ValidationError(
            "Iki versiyon ayni veri setine ait olmalidir.", code="different_datasets"
        )
    del dataset
    return await service.diff_versions(session, base, target)


@router.post(
    "/dataset-versions/{version_id}/files",
    response_model=DatasetFileOut,
    status_code=201,
    summary="Tek adimli dosya yukleme (kucuk dosyalar)",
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
    # Veri seti yuklemeleri de proje kotasina ve disk esigine sayilir.
    await service.assert_upload_capacity(
        session,
        dataset.project_id,  # type: ignore[attr-defined]
        len(content),
    )
    row = await service.upload_single_file(
        session,
        dataset,  # type: ignore[arg-type]
        version,
        filename=file.filename or "veri.jsonl",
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
    summary="Parcali yukleme baslat",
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
        raise NotFoundError("Yukleme oturumu bulunamadi.")
    return upload


@router.put(
    "/dataset-versions/{version_id}/uploads/{upload_id}/chunks/{chunk_index}",
    response_model=UploadOut,
    summary="Parca yukle",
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
        raise ValidationError("Parca boyutu 64 MiB'i asamaz.", code="chunk_too_large")
    updated = await service.upload_chunk(session, upload, chunk_index=chunk_index, data=data)
    return UploadOut.model_validate(updated)


@router.post(
    "/dataset-versions/{version_id}/uploads/{upload_id}/complete",
    response_model=DatasetFileOut,
    summary="Parcali yuklemeyi tamamla",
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
    summary="Yarim kalan yuklemeyi iptal et",
    dependencies=[Allow("dataset:write", archived_ok=True)],
)
async def abort_upload(
    version_id: uuid.UUID, upload_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> MessageResponse:
    await _version_with_access(session, version_id, user)
    upload = await _get_upload(session, version_id, upload_id)
    await service.abort_upload(session, upload)
    return MessageResponse(message="Yukleme iptal edildi ve temizlendi.")


@router.post(
    "/dataset-versions/{version_id}/files/{file_id}/delete",
    response_model=MessageResponse,
    summary="Henuz hazir olmayan versiyondan dosya sil (dosya adi dogrulamasi gerekir)",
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
    """Hatali yuklenen dosyayi kaldirir; hazir (immutable) versiyonlarda 409."""
    version, dataset = await _version_with_access(session, version_id, user)
    target = next(
        (f for f in await service.version_files(session, version_id) if f.id == file_id), None
    )
    if target is None:
        raise NotFoundError("Dosya bulunamadi.")
    if payload.confirm_name != target.filename:
        raise ValidationError(
            "Onay icin dosya adini birebir yazmalisiniz.",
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
    return MessageResponse(message=f"'{filename}' silindi.")


@router.post(
    "/dataset-versions/{version_id}/validate",
    response_model=DatasetVersionOut,
    summary="Dogrulama ve hazirlama hattini baslat",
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
        # Gonderilmediyse versiyonda kayitli esik korunur.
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
    summary="Ilk N satirin onizlemesi",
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
    # Kisitli veride satir icerigi okunuyor: erisim denetime yazilir (5.4).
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
    summary="Sureli indirme URL'i uret",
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
        raise NotFoundError("Dosya bulunamadi.")
    if str(dataset.classification) == str(DataClassification.RESTRICTED):  # type: ignore[attr-defined]
        # Kisitli dosyanin icerigi: `dataset:restricted` (izleyici indiremez).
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
    summary="Gecersiz versiyonu yeniden dogrula",
    dependencies=[Allow("dataset:write")],
)
async def revalidate(
    version_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> DatasetVersionOut:
    """`invalid` versiyonu (ya da `validating`de TAKILI kalmisi) yeniden dogrular.

    Veri dosyasi olmayan basarisiz bir import'ta dogrulanacak bir sey yoktur;
    bu durumda import yeniden denenir. Eskiden dogrulama bos dosya listesiyle
    kosup import hatasini SILIYORDU.
    """
    version, dataset = await _version_with_access(session, version_id, user)
    stale = service.validation_is_stale(version)
    if version.status != str(DatasetVersionStatus.INVALID) and not stale:
        raise ConflictError(
            "Yalnizca 'invalid' durumundaki (ya da dogrulamada takili kalmis) versiyonlar "
            "yeniden dogrulanabilir.",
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


# --- Uzak kaynaktan import --------------------------------------------------


@router.post(
    "/datasets/import/inspect",
    response_model=RemoteInspectResult,
    summary="Uzak veri setini incele (HICBIR SEY kaydetmez)",
    dependencies=[Allow("dataset:write")],
)
async def inspect_remote_dataset(
    payload: RemoteInspectRequest, session: DbSession, user: CurrentUser
) -> RemoteInspectResult:
    """Kolonlari, ornek satirlari ve onerilen alan eslemesini doner.

    Kaggle tarafinda arsiv indirilir (ornekleme icin gerekli), Hugging Face
    tarafinda yalnizca datasets-server'dan ilk satirlar okunur. Hicbir
    kayit olusmaz.
    """
    del session
    del user
    # Onizleme de reddeder: kullanici alan eslemesiyle ugrasip en sonda
    # duvara carpmamali.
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
    summary="Uzak veri setini iceri aktar (kuyruga alinir)",
    dependencies=[Allow("dataset:write")],
)
async def import_remote_dataset_endpoint(
    payload: RemoteImportRequest, request: Request, session: DbSession, user: CurrentUser
) -> DatasetDetail:
    """Veri setini ve ilk versiyonu olusturur, cekme isini kuyruga alir.

    Cekilen satirlar MEVCUT dogrulama hattindan gecer: disaridan gelen veri
    icin ayricalikli bir yol yoktur.
    """
    await get_project_for_user(session, payload.project_id, user)
    # Format hic desteklenmiyorsa veri seti OLUSTURULMADAN durulur; aksi
    # halde bos bir veri seti ve versiyon geride kalirdi.
    dataset_import.assert_importable(payload.dataset_format)
    # Bicimsiz kaynak kimligi de en basta reddedilir: hatali bir istek, disk
    # ya da kota durumundan bagimsiz olarak 422 almali (eskiden kimlik veri
    # seti olusturulduktan SONRA denetleniyordu; dolu diskte 507 donuyordu).
    source_ref = dataset_import.validate_remote_ref(payload.source_ref)
    # Eksik esleme importu baslatmadan once reddedilir; worker'da dusmesi
    # kullaniciyi bekletip bos bir versiyon birakirdi.
    missing = [
        field
        for field in dataset_import.REQUIRED_FIELDS.get(payload.dataset_format, ())
        if not payload.mapping.get(field)
    ]
    if missing:
        raise ValidationError(
            f"Su alanlar eslenmeden import baslatilamaz: {', '.join(missing)}",
            code="mapping_incomplete",
        )
    keep_columns = dataset_import.check_keep_columns(
        payload.keep_columns, mapping=payload.mapping, target=payload.dataset_format
    )
    # Cekilecek veri de kotaya ve disk esigine sayilir; dolu diskte import
    # baslatilip yarida kalmasin.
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
    # Plan versiyonun kokenine yazilir: hangi ayarla cekildigi sonradan da
    # okunabilir olmali.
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
    # Ikinci flush bir UPDATE uretir ve `updated_at` sunucu tarafinda
    # yenilendigi icin nitelik bayatlar. Pydantic onu senkron okumaya
    # calisirsa `MissingGreenlet` ile duser; bu yuzden acikca tazelenir.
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


# --- Datasheet (Ek XI 2(c)) ------------------------------------------------


async def _datasheet_payload(session: Any, dataset: Any) -> dict[str, Any]:
    from app.services import datasheet, questionnaire

    latest = await service.latest_version(session, dataset.id)
    answers = dict(dataset.datasheet_json or {})
    return {
        "dataset_id": str(dataset.id),
        "version_id": str(latest.id) if latest else None,
        "questions": questionnaire.describe(datasheet.QUESTIONS, answers),
        "completeness": questionnaire.completeness(datasheet.QUESTIONS, answers),
        # Olculen ve beyan edilen yari AYRI alanlarda: ikisi karistirilmaz.
        "measured": datasheet.measured_facts(dataset, latest),
        "labeling": await datasheet.labeling_provenance(session, latest),
    }


@router.get(
    "/datasets/{dataset_id}/datasheet",
    summary="Datasheet (olculen + beyan)",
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
    summary="Datasheet beyanlarini guncelle",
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


# --- Format tespiti ve ornek dosyalar (R20) ---------------------------------
#
# Yollar `/datasets/...` altinda DEGIL: `/datasets/{dataset_id}` UUID
# bekledigi icin `/datasets/formats` o rotaya takilip 422 donerdi.


class FormatDetectRequest(BaseModel):
    """Dosyanin ilk satirlari. Tum dosya gonderilmez; yukleme ayri yapilir."""

    model_config = ConfigDict(extra="forbid")

    sample: str = Field(min_length=1, max_length=512 * 1024)


def _demo_sample_files() -> dict[str, Path]:
    """Format -> `scripts/demo_data` altindaki ornek dosya (varsa).

    Esleme demo seed'inin kendi listesinden okunur; ayni dosyalar hem
    demo veri setlerini hem "ornek dosya indir" baglantisini besler.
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
    summary="Veri seti formatlari (imza, ornek, sablonlar)",
    dependencies=[Allow("authenticated")],
)
async def list_dataset_formats(_user: CurrentUser) -> list[dict[str, Any]]:
    from app.services.dataset_format_detect import format_catalog

    return format_catalog(set(_demo_sample_files()))


@router.post(
    "/dataset-formats/detect",
    summary="Dosyanin ilk satirlarindan format tespiti ve onizleme (kaydetmez)",
    dependencies=[Allow("authenticated")],
)
async def detect_dataset_format(payload: FormatDetectRequest, _user: CurrentUser) -> dict[str, Any]:
    from app.services.dataset_format_detect import detect

    return detect(payload.sample)


@router.get(
    "/dataset-formats/{dataset_format}/sample",
    summary="Format icin ornek JSONL dosyasi",
    response_class=PlainTextResponse,
    dependencies=[Allow("authenticated")],
)
async def dataset_format_sample(dataset_format: str, _user: CurrentUser) -> PlainTextResponse:
    path = _demo_sample_files().get(dataset_format)
    if path is None:
        raise NotFoundError(f"'{dataset_format}' icin ornek dosya yok.", code="sample_not_found")
    return PlainTextResponse(
        path.read_text(encoding="utf-8"),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="{path.name}"'},
    )
