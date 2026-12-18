"""Base model catalog (Section 8.4)."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Query, Request
from sqlalchemy import cast, exists, func, select
from sqlalchemy import false as sa_false
from sqlalchemy.dialects.postgresql import JSONB

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    client_ip,
)
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.models.inference import InferenceSession
from app.models.model import BaseModelCatalog, FineTunedModel
from app.models.outputs import ExportJob
from app.models.rag import RagIndex
from app.models.sweep import HyperparameterSweep
from app.models.training import TrainingJob
from app.schemas.common import DeleteConfirmation, Page
from app.schemas.model import (
    BaseModelCreate,
    BaseModelDeleteOut,
    BaseModelDetail,
    BaseModelOut,
    HubImportPreview,
    HubImportRequest,
)
from app.services import local_models
from app.services.audit import AuditAction, record_audit
from app.services.credentials import get_hf_token
from app.services.hardware import active_accelerator_name, verified_on_active_gpu
from app.services.hf_import import fetch_model_metadata, missing_vram_fields

router = APIRouter(prefix="/base-models", tags=["base-models"])


def _with_verification(row: BaseModelCatalog, active_gpu: str | None) -> BaseModelOut:
    """Return a catalog row with the verification claim COMPUTED.

    Despite its name, the `is_verified_on_this_gpu` column in the record only
    means "there is a measurement record" (the seed carries RTX 4060 measurements).
    The claim "verified on this machine" is made with `verified_on_active_gpu`
    (the same rule as the compatibility matrix); on Apple Silicon an RTX 4060
    measurement is not presented as "verified on this GPU".
    """
    out = BaseModelOut.model_validate(row)
    measured_on = (row.verified_gpu_model or "").strip() or None
    out.is_verified = bool(measured_on) or bool(row.is_verified_on_this_gpu)
    out.is_verified_on_this_gpu = verified_on_active_gpu(measured_on, active_gpu)
    return out


@router.get(
    "",
    response_model=Page[BaseModelOut],
    summary="List base models",
    dependencies=[Allow("authenticated")],
)
async def list_base_models(
    session: DbSession,
    _user: CurrentUser,
    modality: str | None = Query(default=None),
    task_type: str | None = Query(default=None),
    verified_only: bool = Query(default=False, description="Only models verified on this GPU"),
    search: str | None = Query(default=None, max_length=120),
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Page[BaseModelOut]:
    # A single measurement: both the filter and each row's "on this machine?"
    # calculation use the same value.
    active_gpu = await active_accelerator_name()
    stmt = select(BaseModelCatalog).where(BaseModelCatalog.is_enabled.is_(True))
    count_stmt = select(func.count(BaseModelCatalog.id)).where(
        BaseModelCatalog.is_enabled.is_(True)
    )
    if modality:
        stmt = stmt.where(BaseModelCatalog.modality == modality)
        count_stmt = count_stmt.where(BaseModelCatalog.modality == modality)
    if verified_only:
        # The "verified on this GPU" claim is NOT STORED, it is computed: the record's
        # measurement origin is compared with the machine's current accelerator.
        # Without a measurement no record counts as verified - presenting someone
        # else's measurement as your own guarantee would be wrong.
        if active_gpu:
            stmt = stmt.where(BaseModelCatalog.verified_gpu_model == active_gpu)
            count_stmt = count_stmt.where(BaseModelCatalog.verified_gpu_model == active_gpu)
        else:
            stmt = stmt.where(sa_false())
            count_stmt = count_stmt.where(sa_false())
    if search:
        pattern = f"%{search.lower()}%"
        stmt = stmt.where(func.lower(BaseModelCatalog.display_name).like(pattern))
        count_stmt = count_stmt.where(func.lower(BaseModelCatalog.display_name).like(pattern))
    if task_type:
        # The task filter is applied in SQL. It used to be applied in Python AFTER
        # pagination: `total` reported the unfiltered count, and the page came back
        # short.
        task_filter = cast(BaseModelCatalog.task_types, JSONB).contains([task_type])
        stmt = stmt.where(task_filter)
        count_stmt = count_stmt.where(task_filter)

    total = int((await session.execute(count_stmt)).scalar_one())
    rows = list(
        (
            await session.execute(
                stmt.order_by(BaseModelCatalog.param_count).limit(limit).offset(offset)
            )
        ).scalars()
    )
    return Page(
        items=[_with_verification(r, active_gpu) for r in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{base_model_id}",
    response_model=BaseModelDetail,
    summary="Base model detail",
    dependencies=[Allow("authenticated")],
)
async def get_base_model(
    base_model_id: uuid.UUID, session: DbSession, _user: CurrentUser
) -> BaseModelDetail:
    row = (
        await session.execute(select(BaseModelCatalog).where(BaseModelCatalog.id == base_model_id))
    ).scalar_one_or_none()
    if row is None:
        raise NotFoundError("Base model not found.")
    detail = BaseModelDetail.model_validate(row)
    verification = _with_verification(row, await active_accelerator_name())
    detail.is_verified = verification.is_verified
    detail.is_verified_on_this_gpu = verification.is_verified_on_this_gpu
    return detail


@router.get(
    "/{base_model_id}/vram-profile",
    summary="Measured VRAM profile",
    dependencies=[Allow("authenticated")],
)
async def vram_profile(
    base_model_id: uuid.UUID, session: DbSession, _user: CurrentUser
) -> dict[str, Any]:
    row = (
        await session.execute(select(BaseModelCatalog).where(BaseModelCatalog.id == base_model_id))
    ).scalar_one_or_none()
    if row is None:
        raise NotFoundError("Base model not found.")
    return {
        "key": row.key,
        "profile": row.vram_profile_json or {},
        "verified_configs": row.verified_configs_json or [],
        # NOT the flag stored in the record: compares the origin with this machine.
        "is_verified_on_this_gpu": bool(
            row.verified_gpu_model and row.verified_gpu_model == await active_accelerator_name()
        ),
        "verified_gpu_model": row.verified_gpu_model,
    }


@router.post(
    "/inspect",
    response_model=HubImportPreview,
    summary="Inspect a Hugging Face model (does NOT write to the catalog)",
    dependencies=[Allow("catalog:manage")],
)
async def inspect_hub_model(
    payload: HubImportRequest, session: DbSession, _user: CurrentUser
) -> HubImportPreview:
    """Read the repo's `config.json` and return a preview of the catalog row.

    Weights are NOT DOWNLOADED (a config of a few KB is enough) and no record is
    created. After the user confirms what they see, `POST /base-models` is
    called.
    """
    fields = await fetch_model_metadata(payload.repo_id, await get_hf_token())
    hub = fields.pop("hub", {})
    existing = (
        await session.execute(select(BaseModelCatalog).where(BaseModelCatalog.key == fields["key"]))
    ).scalar_one_or_none()
    return HubImportPreview(
        **{key: value for key, value in fields.items() if key in HubImportPreview.model_fields},
        hub=hub,
        already_exists=existing is not None,
        missing_for_vram=missing_vram_fields(fields),
    )


@router.post(
    "",
    response_model=BaseModelDetail,
    status_code=201,
    summary="Add a model to the catalog",
    dependencies=[Allow("catalog:manage")],
)
async def create_base_model(
    payload: BaseModelCreate, request: Request, session: DbSession, user: CurrentUser
) -> BaseModelDetail:
    """Write the confirmed preview to the catalog.

    Metadata is fetched again ON THE SERVER; fields sent by the client are not
    trusted. Otherwise a parameter count passed through the UI could silently
    make the VRAM calculation wrong.
    """
    fields = await fetch_model_metadata(payload.repo_id, await get_hf_token())
    fields.pop("hub", None)
    if payload.display_name:
        fields["display_name"] = payload.display_name
    # The platform's own note (a vision-language model kept for its language model)
    # stays next to the user's.
    fields["notes"] = "\n\n".join(n for n in (fields.get("notes"), payload.notes) if n) or None

    existing = (
        await session.execute(select(BaseModelCatalog).where(BaseModelCatalog.key == fields["key"]))
    ).scalar_one_or_none()
    if existing is not None and not payload.overwrite:
        raise ConflictError(
            f"'{fields['key']}' is already in the catalog.", code="base_model_exists"
        )

    if existing is None:
        entry = BaseModelCatalog(**fields)
        session.add(entry)
    else:
        entry = existing
        for key, value in fields.items():
            # Verification done on this machine is kept: refreshing does not delete it.
            # The VRAM profile (measured peaks of runs, `measured_peaks`) is also this
            # install's measurement; it used to be overwritten by the empty profile
            # from the Hub and the estimate's calibration was silently reset.
            if key in {"is_verified_on_this_gpu", "verified_configs_json", "vram_profile_json"}:
                continue
            setattr(entry, key, value)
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
            "repo_id": payload.repo_id,
            "family": fields["family"],
            "param_count": fields["param_count"],
            "overwrite": existing is not None,
        },
    )
    return BaseModelDetail.model_validate(entry)


@router.delete(
    "/{base_model_id}",
    response_model=BaseModelDeleteOut,
    summary="Remove a local model from the catalog",
    dependencies=[Allow("catalog:manage")],
)
async def delete_base_model(
    base_model_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
    delete_files: bool = Query(
        default=False,
        description="Also delete the files (only for a model uploaded from the browser)",
    ),
) -> BaseModelDeleteOut:
    """An unused local record is deleted; if in use, it is disabled.

    If a training job, sweep, fine-tuned model, RAG index or a past session record
    refers to this model, the row is not deleted (so it is not lost which model the
    history was produced with); it becomes hidden in the catalog. Hugging Face
    records are not deleted through this endpoint. Files are deleted only if they
    are in the platform's own upload directory: the user's own directory or the
    Ollama store is not touched.
    """
    from app.services.inference import ACTIVE

    row = await session.get(BaseModelCatalog, base_model_id)
    if row is None:
        raise NotFoundError("Base model not found.")
    if row.source not in local_models.LOCAL_SOURCES:
        raise ConflictError(
            "Hugging Face catalog entries are not deleted here; only local models are.",
            code="base_model_not_local",
        )
    if payload.confirm_name.strip() != row.display_name:
        raise ValidationError(
            "To confirm, type the model's catalog name exactly.",
            code="confirmation_mismatch",
            detail={"expected": row.display_name},
        )
    serving = (
        await session.execute(
            select(func.count(InferenceSession.id)).where(
                InferenceSession.base_model_id == row.id, InferenceSession.status.in_(ACTIVE)
            )
        )
    ).scalar_one()
    if serving:
        raise ConflictError(
            f"{serving} open session(s) serve this model; stop them first.",
            code="base_model_in_use",
            detail={"sessions": int(serving)},
        )
    referenced = bool(
        (
            await session.execute(
                select(
                    exists().where(TrainingJob.base_model_id == row.id)
                    | exists().where(HyperparameterSweep.base_model_id == row.id)
                    | exists().where(FineTunedModel.base_model_id == row.id)
                    | exists().where(RagIndex.base_model_id == row.id)
                    | exists().where(InferenceSession.base_model_id == row.id)
                    | exists().where(ExportJob.base_model_id == row.id)
                )
            )
        ).scalar_one()
    )
    files_deleted = False
    if delete_files:
        if row.source != local_models.SOURCE_UPLOAD:
            raise ValidationError(
                "Only the files of a model uploaded from the browser are deleted; a "
                "directory on the server and the Ollama store are left alone.",
                code="local_model_files_not_owned",
            )
        if referenced:
            raise ConflictError(
                "This model was used by a training run, a version or a session record; "
                "deleting its files would break resume and export. The entry can be "
                "disabled instead and the files kept.",
                code="base_model_in_use",
            )
        files_deleted = await local_models.delete_upload(row.local_path or "")

    detail = {
        "reason": payload.reason,
        "source": row.source,
        "local_path": row.local_path,
        "referenced": referenced,
        "files_deleted": files_deleted,
    }
    if referenced:
        row.is_enabled = False
    else:
        await session.delete(row)
    await session.flush()
    await record_audit(
        session,
        action=AuditAction.BASE_MODEL_DELETE,
        user_id=user.id,
        actor_email=user.email,
        object_type="base_model",
        object_id=base_model_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail=detail,
    )
    return BaseModelDeleteOut(
        deleted=not referenced, disabled=referenced, files_deleted=files_deleted
    )
