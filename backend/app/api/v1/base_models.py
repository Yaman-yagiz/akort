"""Taban model katalogu (Bolum 8.4)."""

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
    """Katalog satirini dogrulama iddiasi HESAPLANMIS olarak dondurur.

    Kayittaki `is_verified_on_this_gpu` sutunu adina ragmen yalnizca
    "bir olcum kaydi var" demektir (seed RTX 4060 olcumlerini tasir).
    "Bu makinede dogrulandi" iddiasi `verified_on_active_gpu` ile kurulur
    (uyumluluk matrisiyle ayni kural); Apple Silicon'da RTX 4060 olcumu
    "bu GPU'da dogrulandi" diye sunulmaz.
    """
    out = BaseModelOut.model_validate(row)
    measured_on = (row.verified_gpu_model or "").strip() or None
    out.is_verified = bool(measured_on) or bool(row.is_verified_on_this_gpu)
    out.is_verified_on_this_gpu = verified_on_active_gpu(measured_on, active_gpu)
    return out


@router.get(
    "",
    response_model=Page[BaseModelOut],
    summary="Taban modelleri listele",
    dependencies=[Allow("authenticated")],
)
async def list_base_models(
    session: DbSession,
    _user: CurrentUser,
    modality: str | None = Query(default=None),
    task_type: str | None = Query(default=None),
    verified_only: bool = Query(
        default=False, description="Yalnizca bu GPU'da dogrulanmis modeller"
    ),
    search: str | None = Query(default=None, max_length=120),
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Page[BaseModelOut]:
    # Tek olcum: hem suzme hem her satirin "bu makinede mi" hesabi ayni
    # degeri kullanir.
    active_gpu = await active_accelerator_name()
    stmt = select(BaseModelCatalog).where(BaseModelCatalog.is_enabled.is_(True))
    count_stmt = select(func.count(BaseModelCatalog.id)).where(
        BaseModelCatalog.is_enabled.is_(True)
    )
    if modality:
        stmt = stmt.where(BaseModelCatalog.modality == modality)
        count_stmt = count_stmt.where(BaseModelCatalog.modality == modality)
    if verified_only:
        # "Bu GPU'da dogrulandi" iddiasi SAKLANMAZ, hesaplanir: kaydin
        # olcum kokeni ile makinenin o anki hizlandiricisi karsilastirilir.
        # Olcum yoksa hicbir kayit dogrulanmis sayilmaz - baskasinin
        # olcumunu kendi guvencesi gibi sunmak yanlis olurdu.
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
        # Gorev suzmesi SQL'de yapilir. Eskiden sayfalamadan SONRA Python'da
        # yapiliyordu: `total` suzulmemis sayiyi soyluyor, sayfa da eksik
        # donuyordu.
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
    summary="Taban model detayi",
    dependencies=[Allow("authenticated")],
)
async def get_base_model(
    base_model_id: uuid.UUID, session: DbSession, _user: CurrentUser
) -> BaseModelDetail:
    row = (
        await session.execute(select(BaseModelCatalog).where(BaseModelCatalog.id == base_model_id))
    ).scalar_one_or_none()
    if row is None:
        raise NotFoundError("Taban model bulunamadi.")
    detail = BaseModelDetail.model_validate(row)
    verification = _with_verification(row, await active_accelerator_name())
    detail.is_verified = verification.is_verified
    detail.is_verified_on_this_gpu = verification.is_verified_on_this_gpu
    return detail


@router.get(
    "/{base_model_id}/vram-profile",
    summary="Olculmus VRAM profili",
    dependencies=[Allow("authenticated")],
)
async def vram_profile(
    base_model_id: uuid.UUID, session: DbSession, _user: CurrentUser
) -> dict[str, Any]:
    row = (
        await session.execute(select(BaseModelCatalog).where(BaseModelCatalog.id == base_model_id))
    ).scalar_one_or_none()
    if row is None:
        raise NotFoundError("Taban model bulunamadi.")
    return {
        "key": row.key,
        "profile": row.vram_profile_json or {},
        "verified_configs": row.verified_configs_json or [],
        # Kayitta saklanan bayrak DEGIL: kokeni bu makineyle karsilastirir.
        "is_verified_on_this_gpu": bool(
            row.verified_gpu_model and row.verified_gpu_model == await active_accelerator_name()
        ),
        "verified_gpu_model": row.verified_gpu_model,
    }


@router.post(
    "/inspect",
    response_model=HubImportPreview,
    summary="Hugging Face modelini incele (kataloga YAZMAZ)",
    dependencies=[Allow("catalog:manage")],
)
async def inspect_hub_model(
    payload: HubImportRequest, session: DbSession, _user: CurrentUser
) -> HubImportPreview:
    """Repodaki `config.json`'i okur ve katalog satirinin onizlemesini verir.

    Agirlik INDIRILMEZ (birkac KB'lik config yeterlidir) ve hicbir kayit
    olusturulmaz. Kullanici gordugunu onayladiktan sonra `POST /base-models`
    cagirilir.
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
    summary="Kataloga model ekle",
    dependencies=[Allow("catalog:manage")],
)
async def create_base_model(
    payload: BaseModelCreate, request: Request, session: DbSession, user: CurrentUser
) -> BaseModelDetail:
    """Onaylanan onizlemeyi kataloga yazar.

    Metadata SUNUCUDA yeniden cekilir; istemcinin gonderdigi alanlara
    guvenilmez. Aksi halde arayuzden gecirilmis bir parametre sayisi VRAM
    hesabini sessizce yanlislastirabilirdi.
    """
    fields = await fetch_model_metadata(payload.repo_id, await get_hf_token())
    fields.pop("hub", None)
    if payload.display_name:
        fields["display_name"] = payload.display_name
    fields["notes"] = payload.notes

    existing = (
        await session.execute(select(BaseModelCatalog).where(BaseModelCatalog.key == fields["key"]))
    ).scalar_one_or_none()
    if existing is not None and not payload.overwrite:
        raise ConflictError(f"'{fields['key']}' katalogda zaten var.", code="base_model_exists")

    if existing is None:
        entry = BaseModelCatalog(**fields)
        session.add(entry)
    else:
        entry = existing
        for key, value in fields.items():
            # Bu makinede yapilmis dogrulama korunur: tazeleme onu silmez. VRAM
            # profili de (kosularin olculen tepeleri, `measured_peaks`) bu
            # kurulumun olcumudur; eskiden Hub'dan gelen bos profille eziliyor
            # ve tahminin kalibrasyonu sessizce sifirlaniyordu.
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
    summary="Yerel modeli katalogdan kaldir",
    dependencies=[Allow("catalog:manage")],
)
async def delete_base_model(
    base_model_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
    delete_files: bool = Query(
        default=False, description="Yalnizca tarayicidan yuklenen modelin dosyalari da silinir"
    ),
) -> BaseModelDeleteOut:
    """Kullanilmayan yerel kayit silinir; kullaniliyorsa devre disi kalir.

    Egitim isi, tarama, ince ayarli model, RAG indeksi ya da gecmis bir oturum
    kaydi bu modele bagliysa satir silinmez (gecmisin hangi modelle uretildigi
    kaybolmasin); katalogda gorunmez olur. Hugging Face kayitlari bu uctan
    silinmez. Dosyalar yalnizca platformun kendi yukleme dizinindeyse silinir:
    kullanicinin kendi dizinine ya da Ollama deposuna dokunulmaz.
    """
    from app.services.inference import ACTIVE

    row = await session.get(BaseModelCatalog, base_model_id)
    if row is None:
        raise NotFoundError("Taban model bulunamadi.")
    if row.source not in local_models.LOCAL_SOURCES:
        raise ConflictError(
            "Hugging Face katalog kayitlari buradan silinmez; yalnizca yerel modeller.",
            code="base_model_not_local",
        )
    if payload.confirm_name.strip() != row.display_name:
        raise ValidationError(
            "Onay icin modelin katalogdaki adini birebir yazin.",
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
            f"Bu modeli sunan {serving} acik oturum var; once oturumlari durdurun.",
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
                "Yalnizca tarayicidan yuklenen modelin dosyalari silinir; sunucudaki "
                "dizine ve Ollama deposuna dokunulmaz.",
                code="local_model_files_not_owned",
            )
        if referenced:
            raise ConflictError(
                "Bu model bir egitimde, versiyonda ya da oturum kaydinda kullanildi; "
                "dosyalari silinirse devam ettirme ve disa aktarma bozulur. Kayit devre "
                "disi birakilabilir, dosyalar kalir.",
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
