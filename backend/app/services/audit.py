"""Audit log yazimi (Bolum 13.3).

Audit kayitlari degistirilemez: yalnizca INSERT yapilir, guncelleme veya
silme endpoint'i yoktur.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any, cast

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.base import utcnow
from app.models.enums import AuditResult
from app.models.identity import AuditLog


class AuditAction:
    LOGIN = "auth.login"
    LOGIN_FAILED = "auth.login_failed"
    # Hiz siniri asildi: pencere basina BIR kez yazilir (her reddedilen
    # deneme ayri satir olsaydi kaba kuvvet denetim tablosunu sisirirdi).
    LOGIN_RATE_LIMITED = "auth.login_rate_limited"
    LOGOUT = "auth.logout"
    TOKEN_REFRESH = "auth.token_refresh"  # noqa: S105 - islem adi, sir degil
    # Iptal edilmis yenileme belirteci yeniden kullanildi (calinmis olabilir):
    # kullanicinin butun oturumlari kapatildi.
    REFRESH_REUSED = "auth.refresh_reused"
    # Parola degisti (kullanici kendisi ya da yonetici); oturumlar kapatildi.
    PASSWORD_CHANGE = "user.password_change"  # noqa: S105 - islem adi, sir degil
    # Oturum icinde mevcut parola hatali girildi (parola degistirme, MFA kurma/kapatma).
    PASSWORD_VERIFY_FAILED = "auth.password_verify_failed"  # noqa: S105 - islem adi
    # Iki adimli dogrulama (services/mfa). Hatali kod ve kilit ayri yazilir.
    MFA_ENABLE = "user.mfa_enable"
    MFA_DISABLE = "user.mfa_disable"
    MFA_RESET = "user.mfa_reset"
    MFA_RECOVERY_CODES = "user.mfa_recovery_codes"
    MFA_FAILED = "auth.mfa_failed"
    MFA_LOCKED = "auth.mfa_locked"
    API_TOKEN_CREATE = "api_token.create"  # noqa: S105 - islem adi, sir degil
    API_TOKEN_REVOKE = "api_token.revoke"  # noqa: S105 - islem adi, sir degil
    USER_CREATE = "user.create"
    USER_UPDATE = "user.update"
    ROLE_CHANGE = "user.role_change"
    # Kullanici KALICI silinir. Denetim kaydi okunabilir kalir: `actor_email`
    # ayrica saklandigi icin `user_id` NULL'a dusse de kimin yaptigi bellidir.
    USER_DELETE = "user.delete"
    PROJECT_CREATE = "project.create"
    PROJECT_UPDATE = "project.update"
    PROJECT_DELETE = "project.delete"
    # Arsiv veri silmez ve geri alinabilir; eskiden `project.delete` (change=archive)
    # olarak yaziliyordu ve denetimde silme gibi gorunuyordu.
    PROJECT_ARCHIVE = "project.archive"
    PROJECT_UNARCHIVE = "project.unarchive"
    PROJECT_MEMBER_ADD = "project.member_add"
    PROJECT_MEMBER_REMOVE = "project.member_remove"
    # RBAC (0037) islemleri once duz metin yaziliyordu: `known_actions`'ta
    # olmadiklari icin denetim filtresinde ancak bir kayit olusunca, cevirisiz
    # ham anahtarla gorunuyorlardi. Burada tanimli olmayan islem yazilmamali.
    PROJECT_MEMBER_ROLE_CHANGE = "project.member_role_change"
    PROJECT_ACCESS_DENIED = "project.access_denied"
    PERMISSION_DENIED = "permission.denied"
    ROLE_CREATE = "role.create"
    ROLE_UPDATE = "role.update"
    ROLE_DELETE = "role.delete"
    DATASET_CREATE = "dataset.create"
    DATASET_UPLOAD = "dataset.upload"
    DATASET_DELETE = "dataset.delete"
    DATASET_CLASSIFICATION_CHANGE = "dataset.classification_change"
    DATASET_DOWNLOAD_URL = "dataset.download_url"
    # `restricted` veri setinin ICERIGINE erisim (kilavuz 5.4): onizleme ve
    # etiketleme gorevi/ses yonlendirmesi gibi diger okuma yollari.
    DATASET_PREVIEW = "dataset.preview"
    DATASET_ACCESS = "dataset.restricted_access"
    DATASET_IMPORT = "dataset.import"
    DATASET_DATASHEET_UPDATE = "dataset.datasheet_update"
    JOB_CREATE = "training_job.create"
    JOB_CANCEL = "training_job.cancel"
    JOB_RESUME = "training_job.resume"
    SWEEP_CREATE = "hyperparameter_sweep.create"
    SWEEP_UPDATE = "hyperparameter_sweep.update"
    SWEEP_CANCEL = "hyperparameter_sweep.cancel"
    SWEEP_DELETE = "hyperparameter_sweep.delete"
    TRAINING_JOB_DELETE = "training_job.delete"
    JOB_RETRY = "training_job.retry"
    CHECKPOINT_DELETE = "checkpoint.delete"
    # Kaydi hic olusmamis checkpoint nesnelerinin onayli temizligi.
    STORAGE_PURGE_UNREGISTERED = "storage.purge_unregistered"
    MODEL_VERSION_CREATE = "model_version.create"
    MODEL_PROMOTE = "model_version.promote"
    MODEL_PROMOTE_OVERRIDE = "model_version.promote_override"
    MODEL_ARCHIVE = "model_version.archive"
    # `validated` ve `draft` gecisleri de denetime yazilir. Eskiden bunlar
    # MODEL_ARCHIVE olarak kaydediliyordu: kayit "arsivlendi" diyordu ama
    # model dogrulanmisti. Denetim kaydinin yanlis olmasi, olmamasindan
    # daha kotudur.
    MODEL_STATUS_CHANGE = "model_version.status_change"
    MODEL_DELETE = "model_version.delete"
    MODEL_DECLARATIONS_UPDATE = "model_version.declarations_update"
    APPROVAL_REQUEST = "approval.request"
    APPROVAL_APPROVE = "approval.approve"
    APPROVAL_REJECT = "approval.reject"
    APPROVAL_CANCEL = "approval.cancel"
    PROJECT_GOVERNANCE_UPDATE = "project.governance_update"
    MODEL_DOSSIER_EXPORT = "model_version.dossier_export"
    EXPORT_CREATE = "export.create"
    EXPORT_CANCEL = "export.cancel"
    # Export ciktilari (MinIO) ve kayitlari kalici olarak silinir.
    EXPORT_DELETE = "export.delete"
    DOWNLOAD_URL = "artifact.download_url"
    EVALUATION_CREATE = "evaluation.create"
    EVALUATION_CANCEL = "evaluation.cancel"
    # Set, kosulari, metrikleri ve kosu dosyalari (MinIO) kalici silinir.
    EVALUATION_SUITE_DELETE = "evaluation_suite.delete"
    LABEL_PROJECT_CREATE = "label_project.create"
    LABEL_EXPORT = "label_project.export"
    LABEL_IMPORT = "label_project.import"
    # Kimlik bilgisi islemleri: degerin kendisi ASLA detay'a yazilmaz.
    AUDIT_EXPORT = "audit.export"
    AUDIT_RETENTION_PURGE = "audit.retention_purge"
    WEBHOOK_CREATE = "webhook.create"
    WEBHOOK_UPDATE = "webhook.update"
    WEBHOOK_DELETE = "webhook.delete"
    CREDENTIAL_SET = "credential.set"
    CREDENTIAL_CLEAR = "credential.clear"
    # Kayitli token gercek servise karsi sinandi (deger yazilmaz).
    CREDENTIAL_TEST = "credential.test"
    BASE_MODEL_IMPORT = "base_model.import"
    BASE_MODEL_DELETE = "base_model.delete"
    # Tarayicidan model yuklemesi basladi (dosya adi ve boyut; icerik degil).
    LOCAL_MODEL_UPLOAD = "local_model_upload.start"
    RAG_CORPUS_CREATE = "rag_corpus.create"
    RAG_CORPUS_DELETE = "rag_corpus.delete"
    RAG_INDEX_CREATE = "rag_index.create"
    RAG_INDEX_CANCEL = "rag_index.cancel"
    RAG_QUERY_SET_CREATE = "rag_query_set.create"
    RAG_EVALUATION_CREATE = "rag_evaluation.create"
    RAG_EVALUATION_CANCEL = "rag_evaluation.cancel"
    # Gelistirme amacli cikarim oturumu (kurumlara servis degil).
    INFERENCE_SESSION_START = "inference_session.start"
    INFERENCE_SESSION_STOP = "inference_session.stop"
    INFERENCE_SESSION_DELETE = "inference_session.delete"
    INFERENCE_BENCHMARK_CREATE = "inference_benchmark.create"
    INSTRUCTION_PROBE_CREATE = "instruction_probe.create"


def known_actions() -> list[str]:
    """`AuditAction` uzerinde tanimli tum islemler, tanim sirasiyla.

    Arayuz filtre listesini bu fonksiyondan alir. Elle tutulan bir kopya
    kacinilmaz olarak geride kalir: yeni bir islem eklendiginde filtre
    listesi guncellenmezse o kayitlar aranamaz hale gelir.
    """
    return [
        value
        for name, value in vars(AuditAction).items()
        if not name.startswith("_") and isinstance(value, str)
    ]


async def record_audit(
    session: AsyncSession,
    *,
    action: str,
    result: AuditResult | str = AuditResult.SUCCESS,
    user_id: uuid.UUID | None = None,
    actor_email: str | None = None,
    object_type: str | None = None,
    object_id: str | uuid.UUID | None = None,
    project_id: uuid.UUID | None = None,
    ip: str | None = None,
    user_agent: str | None = None,
    detail: dict[str, Any] | None = None,
) -> AuditLog:
    entry = AuditLog(
        ts=utcnow(),
        user_id=user_id,
        actor_email=actor_email,
        action=action,
        object_type=object_type,
        object_id=str(object_id) if object_id is not None else None,
        project_id=project_id,
        ip=ip,
        user_agent=(user_agent or "")[:400] or None,
        result=str(result),
        detail_json=_json_safe(detail or {}),
    )
    session.add(entry)
    await session.flush()
    return entry


def _json_safe(payload: dict[str, Any]) -> dict[str, Any]:
    """UUID/datetime gibi tipleri JSONB'ye yazilabilir hale getirir."""
    return dict(json.loads(json.dumps(payload, default=str, ensure_ascii=False)))


async def purge_expired(*, now: datetime | None = None) -> dict[str, Any]:
    """`audit_retention_days` gunden eski kayitlari siler; 0 ise hicbir sey."""
    from datetime import timedelta

    from sqlalchemy import delete
    from sqlalchemy.engine import CursorResult

    from app.core.config import settings
    from app.db.session import session_scope

    days = settings.audit_retention_days
    if days <= 0:
        return {"deleted": 0, "retention_days": 0}
    cutoff = (now or utcnow()) - timedelta(days=days)
    async with session_scope() as session:
        # DELETE bir CursorResult dondurur; satir sayisi (rowcount) yalnizca orada tanimli.
        result = cast(
            "CursorResult[Any]",
            await session.execute(delete(AuditLog).where(AuditLog.ts < cutoff)),
        )
        deleted = int(result.rowcount or 0)
        if deleted:
            await record_audit(
                session,
                action=AuditAction.AUDIT_RETENTION_PURGE,
                object_type="audit_log",
                detail={
                    "deleted": deleted,
                    "cutoff": cutoff.isoformat(),
                    "retention_days": days,
                },
            )
    return {"deleted": deleted, "cutoff": cutoff.isoformat(), "retention_days": days}
