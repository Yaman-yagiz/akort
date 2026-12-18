"""User credentials (Hugging Face token etc.).

The secret's PLAIN TEXT is never returned, under any condition, to any role
(Section 0.2). What goes out: whether it is set, its source, when and by whom
it was changed, and a masked hint (last 4 characters).

The SEPARATION of permissions is deliberate and reading is not the same as writing:

- `GET`    : EVERY authenticated user. A researcher must be able to see whether
             the token is set BEFORE trying to download a model from a gated
             repo; otherwise the only way to learn is to start training and wait
             for it to fail.
- `PUT`    : admin only. Writing a secret is a privileged operation.
- `DELETE` : admin only.
- `POST /{name}/test`: admin only. The token is used on the server; only the
             result (account, scope, access) goes into the response.

Documentation diverging from code is as dangerous as wrong code itself:
the reader trusts a protection that does not exist. Exactly that had happened
in this module; its test is in `test_api_credentials.py`.
"""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    client_ip,
)
from app.core.errors import ConflictError, NotFoundError
from app.schemas.credentials import CredentialIn, CredentialStatusOut, CredentialTestOut
from app.services import credential_checks
from app.services import credentials as credential_service
from app.services.audit import AuditAction, record_audit

router = APIRouter(prefix="/credentials", tags=["credentials"])

# Allowlist of secrets that can be managed from the UI. Operational secrets
# (SECRET_KEY, database password) are NOT here; they come only from the environment.
MANAGED_SECRETS = {
    credential_service.HF_TOKEN_SECRET: (
        "Hugging Face indirme token'i. Yalnizca kapali (gated) ya da ozel depodan model "
        "indiren ise verilir; okuma yetkisi yeterli ve onerilir."
    ),
    credential_service.HF_PUBLISH_TOKEN_SECRET: (
        "Hugging Face yayin token'i (yazma). Yalnizca Hub'a yayin isine verilir; egitim ve "
        "degerlendirme konteynerleri onu gormez."
    ),
    credential_service.KAGGLE_TOKEN_SECRET: (
        "Kaggle API token'i. Herkese acik veri setleri token'siz iner; ozel veri "
        "setleri icin gerekir. Yarismalar (c/...) iceri aktarilamaz."
    ),
}


HF_SECRETS = {credential_service.HF_TOKEN_SECRET, credential_service.HF_PUBLISH_TOKEN_SECRET}


def _check_name(name: str) -> str:
    if name not in MANAGED_SECRETS:
        raise NotFoundError(
            f"Yonetilebilir bir kimlik bilgisi degil: {name}",
            code="unknown_credential",
            detail={"available": sorted(MANAGED_SECRETS)},
        )
    return name


@router.get(
    "",
    response_model=list[CredentialStatusOut],
    summary="Kimlik bilgisi durumlari",
    dependencies=[Allow("authenticated")],
)
async def list_credentials(session: DbSession, _user: CurrentUser) -> list[CredentialStatusOut]:
    """Status is readable; changing it needs admin.

    Without seeing whether the token is set, a researcher cannot understand why
    they cannot choose a gated model. The value still stays hidden.
    """
    rows = []
    for name, description in MANAGED_SECRETS.items():
        status = await credential_service.status(session, name)
        payload = {**status.to_dict(), "description": status.description or description}
        if status.configured and name in HF_SECRETS:
            # The scope is asked from the Hub; the token itself does not go into the response.
            payload["token_scope"] = await credential_service.hf_token_scope(
                await credential_service.read_secret(session, name)
            )
        rows.append(CredentialStatusOut(**payload))
    return rows


@router.put(
    "/{name}",
    response_model=CredentialStatusOut,
    summary="Kimlik bilgisini kaydet",
    dependencies=[Allow("credentials:manage")],
)
async def set_credential(
    name: str,
    payload: CredentialIn,
    request: Request,
    session: DbSession,
    admin: CurrentUser,
) -> CredentialStatusOut:
    _check_name(name)
    status = await credential_service.set_secret(
        session,
        name,
        payload.token.get_secret_value(),
        actor_id=admin.id,
    )
    await record_audit(
        session,
        action=AuditAction.CREDENTIAL_SET,
        user_id=admin.id,
        actor_email=admin.email,
        object_type="credential",
        object_id=name,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        # Only the masked hint is recorded, not the value itself.
        detail={"secret": name, "hint": status.hint},
    )
    return CredentialStatusOut(**status.to_dict())


@router.delete(
    "/{name}",
    response_model=CredentialStatusOut,
    summary="Kimlik bilgisini sil",
    dependencies=[Allow("credentials:manage")],
)
async def clear_credential(
    name: str, request: Request, session: DbSession, admin: CurrentUser
) -> CredentialStatusOut:
    _check_name(name)
    status = await credential_service.clear_secret(session, name, actor_id=admin.id)
    await record_audit(
        session,
        action=AuditAction.CREDENTIAL_CLEAR,
        user_id=admin.id,
        actor_email=admin.email,
        object_type="credential",
        object_id=name,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"secret": name},
    )
    return CredentialStatusOut(**status.to_dict())


@router.post(
    "/{name}/test",
    response_model=CredentialTestOut,
    summary="Kayitli token'i servise karsi sina",
    dependencies=[Allow("credentials:manage")],
)
async def test_credential(
    name: str, request: Request, session: DbSession, admin: CurrentUser
) -> CredentialTestOut:
    """Check the token against the real service (Hugging Face whoami, gated repo HEAD,
    Kaggle).

    Nothing is written or published; no weights are downloaded. The token value
    does not go into the response, the log or the audit record.
    """
    _check_name(name)
    result = await credential_checks.check_credential(session, name)
    if result is None:
        raise ConflictError(
            "Bu kimlik bilgisi tanimli degil; sinanacak bir token yok.",
            code="credential_not_configured",
            detail={"name": name},
        )
    await record_audit(
        session,
        action=AuditAction.CREDENTIAL_TEST,
        user_id=admin.id,
        actor_email=admin.email,
        object_type="credential",
        object_id=name,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"secret": name, "ok": result.ok, "codes": [c.code for c in result.checks]},
    )
    return CredentialTestOut(**result.to_dict())
