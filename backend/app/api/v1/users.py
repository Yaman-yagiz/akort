"""User management (admin only)."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Query, Request

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    client_ip,
)
from app.api.v1.auth import _user_out
from app.core.errors import ValidationError
from app.models.enums import AuditResult
from app.schemas.auth import UserCreate, UserOut, UserUpdate
from app.schemas.common import DeleteConfirmation, MessageResponse, Page
from app.services import mfa
from app.services import users as user_service
from app.services.audit import AuditAction, record_audit

router = APIRouter(prefix="/users", tags=["users"])


@router.get(
    "",
    response_model=Page[UserOut],
    summary="Kullanicilari listele",
    dependencies=[Allow("users:read")],
)
async def list_users(
    session: DbSession,
    _admin: CurrentUser,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Page[UserOut]:
    rows, total = await user_service.list_users(session, limit=limit, offset=offset)
    return Page(items=[_user_out(u) for u in rows], total=total, limit=limit, offset=offset)


@router.post(
    "",
    response_model=UserOut,
    status_code=201,
    summary="Kullanici olustur",
    dependencies=[Allow("users:manage")],
)
async def create_user(
    payload: UserCreate, request: Request, session: DbSession, admin: CurrentUser
) -> UserOut:
    user = await user_service.create_user(session, payload)
    await record_audit(
        session,
        action=AuditAction.USER_CREATE,
        user_id=admin.id,
        actor_email=admin.email,
        object_type="user",
        object_id=user.id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"roles": payload.roles, "email": payload.email},
    )
    return _user_out(user)


@router.patch(
    "/{user_id}",
    response_model=UserOut,
    summary="Kullanici guncelle",
    dependencies=[Allow("users:manage")],
)
async def update_user(
    user_id: uuid.UUID,
    payload: UserUpdate,
    request: Request,
    session: DbSession,
    admin: CurrentUser,
) -> UserOut:
    user = await user_service.get_user(session, user_id)
    previous_roles = user.role_names
    updated = await user_service.update_user(session, user, payload)
    action = (
        AuditAction.ROLE_CHANGE
        if payload.roles is not None and payload.roles != previous_roles
        else AuditAction.USER_UPDATE
    )
    await record_audit(
        session,
        action=action,
        result=AuditResult.SUCCESS,
        user_id=admin.id,
        actor_email=admin.email,
        object_type="user",
        object_id=updated.id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"from_roles": previous_roles, "to_roles": updated.role_names},
    )
    if payload.password is not None:
        # The password was reset and all of the user's sessions were closed.
        await record_audit(
            session,
            action=AuditAction.PASSWORD_CHANGE,
            user_id=admin.id,
            actor_email=admin.email,
            object_type="user",
            object_id=updated.id,
            ip=client_ip(request),
            user_agent=request.headers.get("user-agent"),
            detail={"by_admin": True, "sessions_revoked": True},
        )
    return _user_out(updated)


@router.delete(
    "/{user_id}",
    response_model=MessageResponse,
    summary="Kullaniciyi sil",
    dependencies=[Allow("users:manage")],
)
async def delete_user(
    user_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    admin: CurrentUser,
) -> MessageResponse:
    """Delete the user PERMANENTLY; the email address is typed exactly for confirmation.

    The email is asked for instead of the name: the display name is NOT unique and
    between two "Ayse Yilmaz"s the wrong account could be deleted.
    """
    user = await user_service.get_user(session, user_id)
    if payload.confirm_name != user.email:
        raise ValidationError(
            "Onay icin kullanicinin e-posta adresini birebir yazmalisiniz.",
            code="confirmation_mismatch",
            detail={"expected": user.email},
        )
    email, display_name = user.email, user.display_name
    roles = list(user.role_names)
    await user_service.delete_user(session, user, acting_user_id=admin.id)
    await record_audit(
        session,
        action=AuditAction.USER_DELETE,
        result=AuditResult.SUCCESS,
        user_id=admin.id,
        actor_email=admin.email,
        object_type="user",
        object_id=user_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"email": email, "display_name": display_name, "roles": roles},
    )
    return MessageResponse(message="Kullanici silindi.")


@router.post(
    "/{user_id}/mfa/reset",
    response_model=UserOut,
    summary="Kullanicinin iki adimli dogrulamasini kaldir (cihaz kayboldu)",
    dependencies=[Allow("users:manage")],
)
async def reset_user_mfa(
    user_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    admin: CurrentUser,
) -> UserOut:
    """The user's email is typed exactly for confirmation. All of the user's sessions
    close; if mandatory, they set it up again at the next login."""
    user = await user_service.get_user(session, user_id)
    if payload.confirm_name != user.email:
        raise ValidationError(
            "Onay icin kullanicinin e-posta adresini birebir yazmalisiniz.",
            code="confirmation_mismatch",
            detail={"expected": user.email},
        )
    await mfa.admin_reset(
        session,
        user,
        actor=admin,
        context=mfa.Context(ip=client_ip(request), user_agent=request.headers.get("user-agent")),
    )
    return _user_out(user)
