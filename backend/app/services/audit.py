"""Audit log writing (Section 13.3).

Audit records are immutable: only INSERT is done; there is no update or
delete endpoint.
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
    # Rate limit exceeded: written ONCE per window (if every rejected attempt
    # were a separate row, brute force would bloat the audit table).
    LOGIN_RATE_LIMITED = "auth.login_rate_limited"
    LOGOUT = "auth.logout"
    TOKEN_REFRESH = "auth.token_refresh"  # noqa: S105 - action name, not a secret
    # A revoked refresh token was reused (may be stolen): all of the user's
    # sessions were closed.
    REFRESH_REUSED = "auth.refresh_reused"
    # Password changed (by the user or an admin); sessions were closed.
    PASSWORD_CHANGE = "user.password_change"  # noqa: S105 - action name, not a secret
    # Wrong current password entered within a session (password change, MFA setup/disable).
    PASSWORD_VERIFY_FAILED = "auth.password_verify_failed"  # noqa: S105 - action name
    # Two-step verification (services/mfa). Wrong code and lockout are written separately.
    MFA_ENABLE = "user.mfa_enable"
    MFA_DISABLE = "user.mfa_disable"
    MFA_RESET = "user.mfa_reset"
    MFA_RECOVERY_CODES = "user.mfa_recovery_codes"
    MFA_FAILED = "auth.mfa_failed"
    MFA_LOCKED = "auth.mfa_locked"
    API_TOKEN_CREATE = "api_token.create"  # noqa: S105 - action name, not a secret
    API_TOKEN_REVOKE = "api_token.revoke"  # noqa: S105 - action name, not a secret
    USER_CREATE = "user.create"
    USER_UPDATE = "user.update"
    ROLE_CHANGE = "user.role_change"
    # The user is deleted PERMANENTLY. The audit record stays readable: since
    # `actor_email` is stored separately, who did it is known even if `user_id` becomes NULL.
    USER_DELETE = "user.delete"
    PROJECT_CREATE = "project.create"
    PROJECT_UPDATE = "project.update"
    PROJECT_DELETE = "project.delete"
    # Archive does not delete data and can be undone; it used to be written as
    # `project.delete` (change=archive) and looked like a deletion in the audit log.
    PROJECT_ARCHIVE = "project.archive"
    PROJECT_UNARCHIVE = "project.unarchive"
    PROJECT_MEMBER_ADD = "project.member_add"
    PROJECT_MEMBER_REMOVE = "project.member_remove"
    # RBAC (0037) actions used to be written as plain text: since they were not in
    # `known_actions`, they showed up in the audit filter only once a record existed,
    # as a raw untranslated key. An action not defined here must not be written.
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
    # Access to the CONTENT of a `restricted` dataset (guide 5.4): preview and
    # other read paths such as labeling task/audio routing.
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
    # Approved cleanup of checkpoint objects that never got a record.
    STORAGE_PURGE_UNREGISTERED = "storage.purge_unregistered"
    MODEL_VERSION_CREATE = "model_version.create"
    MODEL_PROMOTE = "model_version.promote"
    MODEL_PROMOTE_OVERRIDE = "model_version.promote_override"
    MODEL_ARCHIVE = "model_version.archive"
    # `validated` and `draft` transitions are also written to the audit log. They
    # used to be recorded as MODEL_ARCHIVE: the record said "archived" but the
    # model had been validated. A wrong audit record is worse than a missing
    # one.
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
    # Export outputs (MinIO) and their records are deleted permanently.
    EXPORT_DELETE = "export.delete"
    DOWNLOAD_URL = "artifact.download_url"
    EVALUATION_CREATE = "evaluation.create"
    EVALUATION_CANCEL = "evaluation.cancel"
    # The set, its runs, metrics and run files (MinIO) are deleted permanently.
    EVALUATION_SUITE_DELETE = "evaluation_suite.delete"
    LABEL_PROJECT_CREATE = "label_project.create"
    LABEL_EXPORT = "label_project.export"
    LABEL_IMPORT = "label_project.import"
    # Credential actions: the value itself is NEVER written to detail.
    AUDIT_EXPORT = "audit.export"
    AUDIT_RETENTION_PURGE = "audit.retention_purge"
    WEBHOOK_CREATE = "webhook.create"
    WEBHOOK_UPDATE = "webhook.update"
    WEBHOOK_DELETE = "webhook.delete"
    CREDENTIAL_SET = "credential.set"
    CREDENTIAL_CLEAR = "credential.clear"
    # A stored token was tested against the real service (value not written).
    CREDENTIAL_TEST = "credential.test"
    BASE_MODEL_IMPORT = "base_model.import"
    BASE_MODEL_DELETE = "base_model.delete"
    # A model upload from the browser started (file name and size; not content).
    LOCAL_MODEL_UPLOAD = "local_model_upload.start"
    RAG_CORPUS_CREATE = "rag_corpus.create"
    RAG_CORPUS_DELETE = "rag_corpus.delete"
    RAG_INDEX_CREATE = "rag_index.create"
    RAG_INDEX_CANCEL = "rag_index.cancel"
    RAG_QUERY_SET_CREATE = "rag_query_set.create"
    RAG_EVALUATION_CREATE = "rag_evaluation.create"
    RAG_EVALUATION_CANCEL = "rag_evaluation.cancel"
    # Inference session for development purposes (not serving to organisations).
    INFERENCE_SESSION_START = "inference_session.start"
    INFERENCE_SESSION_STOP = "inference_session.stop"
    INFERENCE_SESSION_DELETE = "inference_session.delete"
    INFERENCE_BENCHMARK_CREATE = "inference_benchmark.create"
    INSTRUCTION_PROBE_CREATE = "instruction_probe.create"


def known_actions() -> list[str]:
    """All actions defined on `AuditAction`, in definition order.

    The UI takes its filter list from this function. A hand-kept copy
    inevitably falls behind: if the filter list is not updated when a new
    action is added, those records become unsearchable.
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
    """Makes types like UUID/datetime writable to JSONB."""
    return dict(json.loads(json.dumps(payload, default=str, ensure_ascii=False)))


async def purge_expired(*, now: datetime | None = None) -> dict[str, Any]:
    """Deletes records older than `audit_retention_days` days; nothing if 0."""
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
        # DELETE returns a CursorResult; the row count (rowcount) is only defined there.
        result = cast(
            "CursorResult[*tuple[Any, ...]]",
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
