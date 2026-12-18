"""Roles and the permission catalog (RBAC; app/core/permissions.py).

Built-in roles (global: admin, security_auditor, operator, researcher, viewer;
project: owner, maintainer, contributor, approver, viewer) can be read but not
changed. An admin defines custom global or project roles.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from app.api.deps import Allow, CurrentUser, DbSession, client_ip
from app.core import permissions as perms
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.models.identity import ProjectMember, Role, UserRole
from app.schemas.common import DeleteConfirmation
from app.services import rbac
from app.services.audit import AuditAction, record_audit

router = APIRouter(prefix="/roles", tags=["users"])

NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{1,39}$")


class PermissionOut(BaseModel):
    code: str
    scope: str
    description: str
    read: bool


class RoleOut(BaseModel):
    id: str | None
    name: str
    scope: str
    title: str
    description: str | None = None
    permissions: list[str]
    is_builtin: bool
    read_only: bool
    # Number of users for a global role, number of memberships for a project role.
    assigned: int = 0


class RoleCreate(BaseModel):
    name: str = Field(min_length=2, max_length=40)
    scope: perms.Scope
    title: str = Field(min_length=2, max_length=80)
    description: str | None = Field(default=None, max_length=500)
    permissions: list[str] = Field(default_factory=list, max_length=len(perms.CATALOG))
    # Global role only: the holder of the role gets no writes from a project role.
    read_only: bool = False


class RoleUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=2, max_length=80)
    description: str | None = Field(default=None, max_length=500)
    permissions: list[str] | None = Field(default=None, max_length=len(perms.CATALOG))
    read_only: bool | None = None


@router.get(
    "/permissions",
    response_model=list[PermissionOut],
    summary="Permission catalog",
    dependencies=[Allow("roles:read")],
)
async def list_permissions() -> list[PermissionOut]:
    return [
        PermissionOut(code=p.code, scope=str(p.scope), description=p.description, read=p.read)
        for p in perms.CATALOG
    ]


async def _assigned(session: Any, row: Role) -> int:
    if row.scope == perms.Scope.GLOBAL:
        stmt = select(func.count(UserRole.id)).where(UserRole.role_id == row.id)
    else:
        stmt = select(func.count(ProjectMember.id)).where(ProjectMember.role == row.name)
    return int((await session.execute(stmt)).scalar_one() or 0)


async def _out(session: Any, row: Role) -> RoleOut:
    return RoleOut(
        **rbac.describe_role(row, row.name, row.scope), assigned=await _assigned(session, row)
    )


@router.get("", response_model=list[RoleOut], summary="Roller", dependencies=[Allow("roles:read")])
async def list_roles(session: DbSession) -> list[RoleOut]:
    rows = list(
        (
            await session.execute(
                select(Role).order_by(Role.scope, Role.is_builtin.desc(), Role.name)
            )
        ).scalars()
    )
    return [await _out(session, row) for row in rows]


def _clean_permissions(codes: list[str], scope: perms.Scope) -> list[str]:
    return perms.validate_codes(codes, scope)


@router.post(
    "",
    response_model=RoleOut,
    status_code=201,
    summary="Create a custom role",
    dependencies=[Allow("roles:manage")],
)
async def create_role(
    payload: RoleCreate, request: Request, session: DbSession, user: CurrentUser
) -> RoleOut:
    if not NAME_RE.match(payload.name):
        raise ValidationError(
            "A role name starts with a lowercase letter and contains letters, digits, '-' "
            "and '_' (2-40).",
            code="invalid_role_name",
        )
    builtin = perms.BUILTIN_GLOBAL if payload.scope == perms.Scope.GLOBAL else perms.BUILTIN_PROJECT
    exists = (
        await session.execute(
            select(Role.id).where(Role.scope == str(payload.scope), Role.name == payload.name)
        )
    ).scalar_one_or_none()
    if payload.name in builtin or exists is not None:
        raise ConflictError("A role with this name already exists.", code="role_exists")
    if payload.scope == perms.Scope.PROJECT and payload.read_only:
        raise ValidationError(
            "Read-only is meaningful only for a global role.", code="read_only_global_only"
        )
    row = Role(
        name=payload.name,
        scope=str(payload.scope),
        title=payload.title,
        description=payload.description,
        permissions=_clean_permissions(payload.permissions, payload.scope),
        is_builtin=False,
        read_only=payload.read_only,
    )
    session.add(row)
    await session.flush()
    await record_audit(
        session,
        action=AuditAction.ROLE_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="role",
        object_id=row.id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"name": row.name, "scope": row.scope, "permissions": row.permissions},
    )
    rbac.forget()
    return await _out(session, row)


async def _custom_role(session: Any, role_id: uuid.UUID) -> Role:
    row = await session.get(Role, role_id)
    if row is None:
        raise NotFoundError("Role not found.")
    if row.is_builtin:
        raise ConflictError(
            "Built-in roles cannot be changed or deleted; create a custom role.",
            code="role_builtin",
        )
    return row


@router.patch(
    "/{role_id}",
    response_model=RoleOut,
    summary="Update a custom role",
    dependencies=[Allow("roles:manage")],
)
async def update_role(
    role_id: uuid.UUID,
    payload: RoleUpdate,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> RoleOut:
    row = await _custom_role(session, role_id)
    before = {"permissions": list(row.permissions or []), "read_only": row.read_only}
    if payload.title is not None:
        row.title = payload.title
    if payload.description is not None:
        row.description = payload.description
    if payload.permissions is not None:
        row.permissions = _clean_permissions(payload.permissions, perms.Scope(row.scope))
    if payload.read_only is not None:
        if row.scope == perms.Scope.PROJECT and payload.read_only:
            raise ValidationError(
                "Read-only is meaningful only for a global role.", code="read_only_global_only"
            )
        row.read_only = payload.read_only
    await record_audit(
        session,
        action=AuditAction.ROLE_UPDATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="role",
        object_id=row.id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "name": row.name,
            "before": before,
            "after": {"permissions": list(row.permissions or []), "read_only": row.read_only},
        },
    )
    rbac.forget()
    return await _out(session, row)


@router.delete(
    "/{role_id}",
    response_model=RoleOut,
    summary="Delete a custom role",
    dependencies=[Allow("roles:manage")],
)
async def delete_role(
    role_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> RoleOut:
    row = await _custom_role(session, role_id)
    if payload.confirm_name.strip() != row.name:
        raise ValidationError(
            f"To confirm, type the role name ('{row.name}').",
            code="confirmation_mismatch",
            detail={"expected": row.name},
        )
    assigned = await _assigned(session, row)
    if assigned:
        raise ConflictError(
            f"This role is assigned to {assigned} "
            + ("user(s)" if row.scope == perms.Scope.GLOBAL else "project membership(s)")
            + "; remove it from them first.",
            code="role_in_use",
            detail={"assigned": assigned},
        )
    out = await _out(session, row)
    await session.delete(row)
    await record_audit(
        session,
        action=AuditAction.ROLE_DELETE,
        user_id=user.id,
        actor_email=user.email,
        object_type="role",
        object_id=role_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"name": out.name, "scope": out.scope},
    )
    rbac.forget()
    return out
