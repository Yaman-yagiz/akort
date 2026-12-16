"""Export job'lari (Bolum 9)."""

from __future__ import annotations

import re
import uuid
from typing import Any

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel
from sqlalchemy import select

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    client_ip,
    get_project_for_user,
    require_project_permission,
    resolve_project_scope,
)
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.db.base import utcnow
from app.models.enums import ExportStatus, ExportTarget
from app.models.model import BaseModelCatalog, FineTunedModel, ModelVersion
from app.models.outputs import Artifact, ExportJob
from app.schemas.common import DeleteConfirmation, MessageResponse, Page
from app.schemas.model import ExportCreate, ExportJobDetail, ExportJobOut, FileNode
from app.services import exports as service
from app.services import hub_publish, retention
from app.services.audit import AuditAction, record_audit
from app.services.queue import enqueue
from app.services.retention import EXTERNAL_BUCKET

router = APIRouter(prefix="/exports", tags=["exports"])

# Dizin ciktilari (adapter, birlestirilmis model) nesne deposunda bir
# `_manifest.json` ile temsil edilir; tek dosya olarak indirilemezler.
_MANIFEST_SUFFIX = "/_manifest.json"

# --- Log metninde host yollari --------------------------------------------
#
# `local-process` saglayicisinda disa aktarim host uzerinde calisir ve log
# satirlari mutlak host yollarini tasir: kullanicinin ev dizini, depo konumu,
# llama.cpp ve sanal ortamin yeri (`/Users/<ad>/Desktop/.../volumes/
# workspaces/export-<id>/output/merged`). Bunlar arayuze ve denetim disina
# sizmamali; ayrica okuyana bir sey anlatmazlar. Sunucu yanit verirken:
#   - isin calisma alani (host ya da konteyner `/workspace`) -> `<workspace>`
#   - `site-packages` altindaki yol -> `<site-packages>/paket/dosya.py`
#   - kalan mutlak yollar -> yalnizca dosya adi
# Eski kayitlar da kapsansin diye temizlik OKUMADA yapilir.
_UUID = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
# Yol bir kelimenin, URL'nin (`http://`) ya da baska bir yolun devami degilse.
_PATH_START = r"(?<![\w/.:~<>@-])"
_SEGMENT = r"[^\s/'\"(),:;<>`]+"
_WORKSPACE_RE = re.compile(
    rf"{_PATH_START}/(?:{_SEGMENT}/)*(?:export|eval|rag)-{_UUID}(?:-\w+)?(?=/|\b|$)"
)
_CONTAINER_WORKSPACE_RE = re.compile(rf"{_PATH_START}/workspace(?=/|\s|$|['\"),:;])")
_SITE_PACKAGES_RE = re.compile(rf"{_PATH_START}/(?:{_SEGMENT}/)*site-packages(?=/)")
_ABSOLUTE_PATH_RE = re.compile(rf"{_PATH_START}/(?:{_SEGMENT}/)+({_SEGMENT})")


def scrub_host_paths(text: str | None) -> str | None:
    """Log/hata metnindeki mutlak host yollarini goreli ve etiketli yapar."""
    if not text:
        return text
    cleaned = _WORKSPACE_RE.sub("<workspace>", text)
    cleaned = _CONTAINER_WORKSPACE_RE.sub("<workspace>", cleaned)
    cleaned = _SITE_PACKAGES_RE.sub("<site-packages>", cleaned)
    return _ABSOLUTE_PATH_RE.sub(r"\1", cleaned)


class ExportDownload(BaseModel):
    """Listeden dogrudan indirilebilecek ana dosya."""

    name: str
    path: str
    bucket: str
    size_bytes: int
    artifact_type: str | None = None


class ExportListItem(ExportJobOut):
    """Liste satiri: hash yerine "model adi vN" ve indirme bilgisi.

    Eskiden liste yalnizca versiyon kimligini veriyordu; kullanici hangi
    modelin disa aktarimi oldugunu bir UUID'den cikarmaya calisiyordu.
    """

    model_name: str | None = None
    version_no: int | None = None
    base_model_ref: str | None = None
    artifact_count: int = 0
    total_size_bytes: int = 0
    download: ExportDownload | None = None
    directory_artifacts: int = 0


async def _enrich(session: DbSession, jobs: list[ExportJob]) -> list[ExportListItem]:
    """Sayfadaki isler icin model adlarini ve ciktilari TEK seferde okur (N+1 yok)."""
    items = [ExportListItem.model_validate(job) for job in jobs]
    if not jobs:
        return items
    version_ids = {job.model_version_id for job in jobs if job.model_version_id is not None}
    names: dict[uuid.UUID, tuple[str, int, str | None]] = {}
    for version_id, model_name, version_no, hf_id, key in (
        await session.execute(
            select(
                ModelVersion.id,
                FineTunedModel.name,
                ModelVersion.version_no,
                BaseModelCatalog.hf_id,
                BaseModelCatalog.key,
            )
            .join(FineTunedModel, FineTunedModel.id == ModelVersion.fine_tuned_model_id)
            .outerjoin(BaseModelCatalog, BaseModelCatalog.id == FineTunedModel.base_model_id)
            .where(ModelVersion.id.in_(version_ids))
        )
    ).all():
        names[version_id] = (model_name, version_no, hf_id or key)
    # Taban modelden (egitimsiz) export: ad katalog kaydindan, versiyon yok.
    base_names: dict[uuid.UUID, tuple[str, str | None]] = {}
    base_ids = {job.base_model_id for job in jobs if job.base_model_id is not None}
    if base_ids:
        for base_id, display_name, hf_id, key in (
            await session.execute(
                select(
                    BaseModelCatalog.id,
                    BaseModelCatalog.display_name,
                    BaseModelCatalog.hf_id,
                    BaseModelCatalog.key,
                ).where(BaseModelCatalog.id.in_(base_ids))
            )
        ).all():
            base_names[base_id] = (display_name, hf_id or key)
    artifacts: dict[uuid.UUID, list[Artifact]] = {}
    for artifact in (
        await session.execute(
            select(Artifact)
            .where(Artifact.export_job_id.in_([job.id for job in jobs]))
            .order_by(Artifact.created_at)
        )
    ).scalars():
        if artifact.export_job_id is not None:
            artifacts.setdefault(artifact.export_job_id, []).append(artifact)
    for item in items:
        item.error_message = scrub_host_paths(item.error_message)
        name = names.get(item.model_version_id) if item.model_version_id else None
        if name is not None:
            item.model_name, item.version_no, item.base_model_ref = name
        base_name = base_names.get(item.base_model_id) if item.base_model_id else None
        if base_name is not None:
            item.model_name, item.base_model_ref = base_name
        produced = artifacts.get(item.id, [])
        item.artifact_count = len(produced)
        # Disari yayinin kaydi (Hub) diskte yer kaplamaz ve indirilemez.
        stored = [a for a in produced if a.bucket != EXTERNAL_BUCKET]
        item.total_size_bytes = sum(a.size_bytes for a in stored)
        files = [a for a in stored if not a.s3_key.endswith(_MANIFEST_SUFFIX)]
        item.directory_artifacts = len(stored) - len(files)
        if files:
            # En buyuk dosya asil ciktidir (GGUF, zip); Modelfile gibi yan
            # dosyalar ayrintida listelenir.
            main = max(files, key=lambda a: a.size_bytes)
            item.download = ExportDownload(
                name=main.name,
                path=main.s3_key,
                bucket=main.bucket,
                size_bytes=main.size_bytes,
                artifact_type=main.type,
            )
    return items


@router.get(
    "/targets", summary="Desteklenen export hedefleri", dependencies=[Allow("authenticated")]
)
async def list_targets(_user: CurrentUser) -> list[dict[str, object]]:
    """Her hedefin bu kurulumda calistirilip calistirilamayacagi da doner.

    `available: false` hedef olusturma aninda reddedilir (or. vLLM dogrulamasi
    host uzerinde CUDA olmadan kosamaz); arayuz bunu once gosterebilir.
    """
    items = _target_catalog()
    for item in items:
        supported, reason = service.host_support(ExportTarget(str(item["target"])))
        item["available"] = supported
        item["unavailable_reason"] = reason
    return items


def _target_catalog() -> list[dict[str, object]]:
    return [
        {
            "target": str(ExportTarget.ADAPTER_ONLY),
            "name": "Yalnizca adapter",
            "description": "LoRA agirliklari + adapter_config.json + README.",
            "requires_gpu": False,
            "options": {},
        },
        {
            "target": str(ExportTarget.MERGED_SAFETENSORS),
            "name": "Birlestirilmis safetensors",
            "description": (
                "merge_and_unload() ile birlestirilmis model; tokenizer, "
                "config.json ve generation_config.json eksiksiz."
            ),
            "requires_gpu": True,
            "options": {"dtype": ["bfloat16", "float16"]},
        },
        {
            "target": str(ExportTarget.GGUF),
            "name": "GGUF (llama.cpp)",
            "description": "convert_hf_to_gguf.py + quantize. Her quantization ayri artifact.",
            "requires_gpu": False,
            "options": {
                "quantizations": service.GGUF_QUANTIZATIONS,
                "all_quantizations": service.GGUF_EXPORT_KEYS,
                "imatrix_required": sorted(service.GGUF_IMATRIX_REQUIRED),
                "outtypes": list(service.GGUF_OUTTYPES),
                "from_base_model": True,
            },
        },
        {
            "target": str(ExportTarget.VLLM_READY),
            "name": "vLLM'e hazir",
            "description": "Birlestirilmis HF formati + vLLM ile yuklenebilirlik dogrulamasi.",
            "requires_gpu": True,
            "options": {"max_model_len": "int"},
        },
        {
            "target": str(ExportTarget.OLLAMA_MODELFILE),
            "name": "Ollama Modelfile",
            "description": "GGUF ile birlikte uretilen Modelfile (gguf hedefine bagli).",
            "requires_gpu": False,
            "options": {"quantizations": service.GGUF_QUANTIZATIONS},
        },
        {
            "target": str(ExportTarget.BUNDLE_ZIP),
            "name": "Paketli arsiv (zip)",
            "description": (
                "Agirliklar, model card, metrikler ve sha256 listesi tek bir "
                "zip icinde. Adapter, causal LM veya GPU gerektirmez: HER "
                "sablonun ciktisi icin calisir."
            ),
            "requires_gpu": False,
            "options": {},
        },
        {
            "target": str(ExportTarget.HF_HUB),
            "name": "Hugging Face Hub'a yayinla",
            "description": (
                "Agirliklari ve model card'i Hugging Face Hub'a yukler. "
                "Ag disina cikan tek hedef; varsayilan depo OZELdir."
            ),
            "requires_gpu": False,
            "options": {
                "repo_id": "string",
                "source": list(hub_publish.PUBLISH_SOURCES),
                "private": "bool",
                "create_pr": "bool",
            },
        },
    ]


@router.get(
    "/publish-readiness/{version_id}",
    summary="Bu versiyon Hugging Face Hub'a yayinlanabilir mi?",
    dependencies=[Allow("project:read")],
)
async def publish_readiness(
    version_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> dict[str, object]:
    """Yayinlama kapisini ONCEDEN gosterir.

    Kullanici depo adini yazip gonderdikten sonra degil, formu acar acmaz
    neyin eksik oldugunu gorur.
    """
    from app.services.registry import project_id_for_version

    version = (
        await session.execute(select(ModelVersion).where(ModelVersion.id == version_id))
    ).scalar_one_or_none()
    if version is None:
        raise NotFoundError("Model versiyonu bulunamadi.")
    # Lisans, uyum dosyasi eksikleri ve export gecmisi projenin bilgisidir
    # (BUG-evalexp-6: erisim denetimi yoktu).
    await get_project_for_user(session, await project_id_for_version(session, version), user)
    readiness = await service.publish_readiness(session, version)
    return readiness.to_dict()


@router.post(
    "",
    response_model=ExportJobOut,
    status_code=201,
    summary="Export baslat",
    dependencies=[Allow("export:run")],
)
async def create_export(
    payload: ExportCreate, request: Request, session: DbSession, user: CurrentUser
) -> ExportJobOut:
    from app.services.registry import get_version, project_id_for_version

    if payload.base_model_id is not None:
        return await _create_base_model_export(payload, request, session, user)
    assert payload.model_version_id is not None  # ExportCreate: tam olarak bir kaynak
    version = await get_version(session, payload.model_version_id)
    project_id = await project_id_for_version(session, version)
    await get_project_for_user(session, project_id, user)

    if payload.target == ExportTarget.HF_HUB:
        await _assert_may_publish(session, project_id, user, request)

    job = await service.create_export_job(
        session,
        model_version_id=payload.model_version_id,
        target=payload.target,
        config=payload.config,
        user_id=user.id,
    )
    await record_audit(
        session,
        action=AuditAction.EXPORT_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="export_job",
        object_id=job.id,
        project_id=project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"target": job.target, "config": job.config_json},
    )
    await session.commit()
    await enqueue("run_export_job", str(job.id), queue=service.queue_for_target(payload.target))
    return ExportJobOut.model_validate(job)


async def _assert_may_publish(
    session: DbSession, project_id: uuid.UUID, user: CurrentUser, request: Request
) -> None:
    """Hub'a yayin: disari cikis geri alinamaz (versiyon ve taban model icin ayni kural)."""
    from app.models.identity import Project
    from app.services import approvals

    # Kural aciksa dort goz ister (istek acilir).
    if await approvals.project_requires_approval(session, project_id):
        raise approvals.two_person_error(approvals.PUBLISH)
    # Hub'a yayin `export:publish` ister (bakimci, sahip, yonetici).
    project = await session.get(Project, project_id)
    assert project is not None
    await require_project_permission(session, user, project, "export:publish", request=request)


async def _create_base_model_export(
    payload: ExportCreate, request: Request, session: DbSession, user: CurrentUser
) -> ExportJobOut:
    """Katalogdaki taban modeli egitimsiz GGUF'a cevirir; is verilen projede kaydedilir."""
    assert payload.base_model_id is not None and payload.project_id is not None
    await get_project_for_user(session, payload.project_id, user)
    if payload.target == ExportTarget.HF_HUB:
        await _assert_may_publish(session, payload.project_id, user, request)
    job = await service.create_base_model_export_job(
        session,
        base_model_id=payload.base_model_id,
        project_id=payload.project_id,
        target=payload.target,
        config=payload.config,
        user_id=user.id,
    )
    await record_audit(
        session,
        action=AuditAction.EXPORT_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="export_job",
        object_id=job.id,
        project_id=payload.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "target": job.target,
            "base_model_id": str(payload.base_model_id),
            "config": job.config_json,
        },
    )
    await session.commit()
    await enqueue("run_export_job", str(job.id), queue=service.queue_for_target(payload.target))
    return ExportJobOut.model_validate(job)


@router.get(
    "",
    response_model=Page[ExportListItem],
    summary="Export listesi",
    dependencies=[Allow("project:read")],
)
async def list_exports(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID | None = Query(default=None),
    model_version_id: uuid.UUID | None = Query(default=None),
    status: list[str] | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Page[ExportListItem]:
    scope = await resolve_project_scope(session, user, project_id)
    rows, total = await service.list_exports(
        session,
        project_id=project_id,
        model_version_id=model_version_id,
        status=status,
        limit=limit,
        offset=offset,
        project_ids=scope,
    )
    return Page(
        items=await _enrich(session, list(rows)),
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{export_id}",
    response_model=ExportJobDetail,
    summary="Export detayi",
    dependencies=[Allow("project:read")],
)
async def get_export(
    export_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> ExportJobDetail:
    job = await service.get_export(session, export_id)
    await get_project_for_user(session, job.project_id, user)
    detail = ExportJobDetail.model_validate(job)
    detail.log_tail = scrub_host_paths(detail.log_tail)
    detail.error_message = scrub_host_paths(detail.error_message)
    artifacts = (
        await session.execute(select(Artifact).where(Artifact.export_job_id == export_id))
    ).scalars()
    detail.artifacts = [
        FileNode(
            name=a.name,
            path=a.s3_key,
            size_bytes=a.size_bytes,
            sha256=a.sha256,
            created_at=a.created_at,
            artifact_id=a.id,
            artifact_type=a.type,
            bucket=a.bucket,
        )
        for a in artifacts
    ]
    return detail


@router.get(
    "/{export_id}/hub-card-draft",
    summary="Tamamlanan GGUF serisi icin model karti taslagi (yayin penceresi)",
    dependencies=[Allow("project:read")],
)
async def hub_card_draft(
    export_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
    repo_id: str = Query(default="", max_length=200),
) -> dict[str, str]:
    """Kaynak, dosya tablosu, kalite olcumu, imatrix ve kullanim; lisans bolumu
    taban modelin kosullarina gore yayinlayan tarafindan tamamlanir."""
    from app.services.gguf_card import draft_card

    job = await service.get_export(session, export_id)
    await get_project_for_user(session, job.project_id, user)
    return {"markdown": await draft_card(session, job, repo_id=repo_id.strip() or None)}


@router.get(
    "/{export_id}/download-url",
    summary="Export ciktisi icin sureli indirme URL'i + indirme komutu",
    dependencies=[Allow("project:read")],
)
async def export_download_url(
    export_id: uuid.UUID,
    request: Request,
    session: DbSession,
    user: CurrentUser,
    path: str = Query(max_length=600),
) -> dict[str, Any]:
    """Taban modelden (egitimsiz) export'un dosyalari: versiyonu olmadigi icin
    `model-versions/{id}/download-url` kullanilamaz. Yol YALNIZCA bu export'un
    kaydettigi bir artifact olabilir (baska isin nesnesine URL uretilmez)."""
    from app.core.config import settings
    from app.services import storage

    job = await service.get_export(session, export_id)
    await get_project_for_user(session, job.project_id, user)
    artifact = (
        await session.execute(
            select(Artifact).where(
                Artifact.export_job_id == job.id,
                Artifact.s3_key == path,
                Artifact.bucket == settings.s3_bucket_exports,
            )
        )
    ).scalar_one_or_none()
    if artifact is None:
        raise NotFoundError("Dosya bu export'a ait degil.", code="file_not_in_export")
    head = await storage.head_object(artifact.bucket, path)
    if head is None:
        raise NotFoundError("Dosya bulunamadi.")
    size = int(head.get("ContentLength", 0))
    filename = path.rsplit("/", 1)[-1]
    url = await storage.presigned_get_url(artifact.bucket, path, filename=filename)
    await record_audit(
        session,
        action=AuditAction.DOWNLOAD_URL,
        user_id=user.id,
        actor_email=user.email,
        object_type="export_file",
        object_id=job.id,
        project_id=job.project_id,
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
    "/{export_id}/cancel",
    response_model=MessageResponse,
    summary="Export iptal et",
    dependencies=[Allow("export:run", archived_ok=True)],
)
async def cancel_export(
    export_id: uuid.UUID, request: Request, session: DbSession, user: CurrentUser
) -> MessageResponse:
    job = await service.get_export(session, export_id)
    await get_project_for_user(session, job.project_id, user)
    if job.status in {
        str(ExportStatus.COMPLETED),
        str(ExportStatus.FAILED),
        str(ExportStatus.CANCELLED),
    }:
        raise ConflictError("Export zaten sonlanmis.", code="export_terminal")
    job.cancel_requested_at = utcnow()
    running = job.status != str(ExportStatus.QUEUED)
    if not running:
        job.status = str(ExportStatus.CANCELLED)
        job.stage = "iptal edildi"
        job.finished_at = utcnow()
    await session.flush()
    await record_audit(
        session,
        action=AuditAction.EXPORT_CANCEL,
        user_id=user.id,
        actor_email=user.email,
        object_type="export_job",
        object_id=export_id,
        project_id=job.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"was_running": running},
    )
    return MessageResponse(
        message=(
            "Iptal istegi alindi; calisan konteyner durduruluyor ve yarim ciktilar silinecek."
            if running
            else "Kuyruktaki export iptal edildi."
        )
    )


class ExportDeletion(BaseModel):
    message: str
    objects_removed: int
    freed_bytes: int
    artifacts_removed: int


def export_confirmation_name(job: ExportJob) -> str:
    """Onay metni: hedef + kimligin ilk 8 karakteri (or. `gguf-1a2b3c4d`)."""
    return f"{job.target}-{str(job.id)[:8]}"


@router.post(
    "/{export_id}/delete",
    response_model=ExportDeletion,
    summary="Export'u ve ciktilarini kalici olarak sil (ad dogrulamasi gerekir)",
    dependencies=[Allow("export:delete", archived_ok=True)],
)
async def delete_export(
    export_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> ExportDeletion:
    """MinIO'daki ciktilar ve artifact kayitlari silinir; denetime yazilir.

    Calisan (kuyrukta/hazirlanan/calisan) export silinemez: once iptal
    edilir. Baska bir aktif yayinin kaynagi olan export da silinemez.
    Hugging Face Hub'a yapilmis bir yayin kaydi silinmez: disari cikmis
    agirliklarin izi kaybolmamali (depo Hub'dan ayrica silinir).
    """
    job = await service.get_export(session, export_id)
    await get_project_for_user(session, job.project_id, user)
    expected = export_confirmation_name(job)
    if payload.confirm_name != expected:
        raise ValidationError(
            f"Onay icin '{expected}' yazmalisiniz.",
            code="confirmation_mismatch",
            detail={"expected": expected},
        )
    if job.status in {
        str(ExportStatus.QUEUED),
        str(ExportStatus.PREPARING),
        str(ExportStatus.RUNNING),
    }:
        raise ConflictError("Calisan bir export silinemez; once iptal edin.", code="export_running")
    if job.target == str(ExportTarget.HF_HUB) and job.status == str(ExportStatus.COMPLETED):
        raise ConflictError(
            "Hugging Face Hub'a yapilmis bir yayinin kaydi silinemez: agirliklar disari "
            "cikti ve bu kayit onun tek izidir. Depoyu Hub uzerinden silebilirsiniz.",
            code="publication_record_protected",
        )
    await service.assert_export_not_in_use(session, job)
    target, version_id, project_id = job.target, job.model_version_id, job.project_id
    base_model_id = job.base_model_id
    result = await retention.purge_export_outputs(session, job)
    await session.delete(job)
    await session.flush()
    await record_audit(
        session,
        action=AuditAction.EXPORT_DELETE,
        user_id=user.id,
        actor_email=user.email,
        object_type="export_job",
        object_id=export_id,
        project_id=project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "target": target,
            "model_version_id": str(version_id) if version_id else None,
            "base_model_id": str(base_model_id) if base_model_id else None,
            "reason": payload.reason,
            **result,
        },
    )
    return ExportDeletion(
        message=(
            "Export ve ciktilari silindi. Nesne deposu diski gecikmeli bosaltabilir; "
            "bos alan hemen artmayabilir."
        ),
        objects_removed=int(result["objects_removed"]),
        freed_bytes=int(result["freed_bytes"]),
        artifacts_removed=int(result["artifacts_removed"]),
    )
