"""API token management. These endpoints CANNOT be CALLED with a token (tag: auth)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    client_ip,
    current_grants,
)
from app.core.errors import ForbiddenError, NotFoundError, ValidationError
from app.models.enterprise import ApiToken
from app.models.identity import User
from app.schemas.common import DeleteConfirmation
from app.services import api_tokens
from app.services.audit import AuditAction, record_audit

router = APIRouter(prefix="/api-tokens", tags=["auth"])


class TokenCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    scopes: list[str] = Field(min_length=1, max_length=10)
    lifetime_days: int = Field(
        default=api_tokens.DEFAULT_LIFETIME_DAYS, ge=1, le=api_tokens.MAX_LIFETIME_DAYS
    )


@router.get("/scopes", summary="Token kapsamlari", dependencies=[Allow("authenticated")])
async def list_scopes(_user: CurrentUser) -> dict[str, Any]:
    return {
        "scopes": [{"key": key, "description": text} for key, text in api_tokens.SCOPES.items()],
        "max_lifetime_days": api_tokens.MAX_LIFETIME_DAYS,
    }


@router.get("", summary="API token'larim", dependencies=[Allow("authenticated")])
async def list_tokens(
    session: DbSession, user: CurrentUser, all_users: bool = Query(default=False, alias="all")
) -> list[dict[str, Any]]:
    """The tokens THEMSELVES are not returned; only the prefix, scope and dates."""
    stmt = select(ApiToken, User.email).join(User, User.id == ApiToken.user_id)
    if all_users:
        grants = await current_grants(session, user)
        if not grants.has_global("users:manage"):
            raise ForbiddenError(
                "Tum token'lari yalnizca kullanici yoneticisi gorebilir.",
                code="permission_denied",
                detail={"permission": "users:manage"},
            )
    else:
        stmt = stmt.where(ApiToken.user_id == user.id)
    rows = (await session.execute(stmt.order_by(ApiToken.created_at.desc()))).all()
    return [{**api_tokens.describe(token), "owner": email} for token, email in rows]


@router.post(
    "", status_code=201, summary="API token'i olustur", dependencies=[Allow("api_tokens:use")]
)
async def create_token(
    payload: TokenCreate, request: Request, session: DbSession, user: CurrentUser
) -> dict[str, Any]:
    """The token appears once IN THIS RESPONSE and never appears anywhere again.

    Only its digest is in the database; a lost token cannot be recovered, it is
    revoked and a new one is created.
    """
    # The token of a read-only account (viewer, auditor) cannot carry more permissions
    # than the account.
    viewer_only = (await current_grants(session, user)).read_only
    if viewer_only and set(payload.scopes) - {api_tokens.READ}:
        raise ValidationError(
            "Salt okunur hesap (Gozlemci, Guvenlik denetcisi) yalnizca 'read' kapsamli token "
            "olusturabilir.",
            code="token_scope_exceeds_role",
        )
    token, raw = await api_tokens.create(
        session,
        user_id=user.id,
        name=payload.name,
        scopes=payload.scopes,
        lifetime_days=payload.lifetime_days,
    )
    await record_audit(
        session,
        action=AuditAction.API_TOKEN_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="api_token",
        object_id=token.id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "prefix": token.prefix,
            "scopes": token.scopes,
            "expires_at": token.expires_at.isoformat(),
        },
    )
    await session.commit()
    return {**api_tokens.describe(token), "token": raw}


@router.post(
    "/{token_id}/revoke", summary="API token'ini iptal et", dependencies=[Allow("authenticated")]
)
async def revoke_token(
    token_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> dict[str, Any]:
    token = (
        await session.execute(select(ApiToken).where(ApiToken.id == token_id))
    ).scalar_one_or_none()
    if token is None or (
        token.user_id != user.id
        and not (await current_grants(session, user)).has_global("users:manage")
    ):
        raise NotFoundError("Token bulunamadi.")
    if payload.confirm_name.strip() != token.name:
        raise ValidationError("Onay icin token'in adini yazin.", code="confirmation_mismatch")
    if token.revoked_at is None:
        token.revoked_at = datetime.now(UTC)
    await record_audit(
        session,
        action=AuditAction.API_TOKEN_REVOKE,
        user_id=user.id,
        actor_email=user.email,
        object_type="api_token",
        object_id=token.id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"prefix": token.prefix, "reason": payload.reason},
    )
    await session.commit()
    return api_tokens.describe(token)
