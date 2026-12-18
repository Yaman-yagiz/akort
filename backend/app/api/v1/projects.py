"""Project CRUD."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    client_ip,
    get_project_for_user,
    visible_project_ids,
)
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.models.identity import ProjectMember, User
from app.schemas.common import DeleteConfirmation, MessageResponse, Page
from app.schemas.project import (
    ProjectCreate,
    ProjectDetail,
    ProjectGovernance,
    ProjectOut,
    ProjectUpdate,
)
from app.services import inference as inference_service
from app.services import projects as project_service
from app.services.audit import AuditAction, record_audit
from app.services.queue import QUEUE_CPU, enqueue

router = APIRouter(prefix="/projects", tags=["projects"])


@router.get(
    "",
    response_model=Page[ProjectOut],
    summary="List projects",
    dependencies=[Allow("project:read")],
)
async def list_projects(
    session: DbSession,
    user: CurrentUser,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    search: str | None = Query(default=None, max_length=160),
    include_archived: bool = Query(default=False),
) -> Page[ProjectOut]:
    # Only projects you are a member/owner of (admin: all). The list used to show
    # ALL projects (name, description, domain) to everyone.
    rows, total = await project_service.list_projects(
        session,
        limit=limit,
        offset=offset,
        search=search,
        include_archived=include_archived,
        project_ids=await visible_project_ids(session, user),
    )
    return Page(
        items=[ProjectOut.model_validate(p) for p in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "",
    response_model=ProjectOut,
    status_code=201,
    summary="Create a project",
    dependencies=[Allow("projects:create")],
)
async def create_project(
    payload: ProjectCreate,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> ProjectOut:
    project = await project_service.create_project(session, payload, user_id=user.id)
    await record_audit(
        session,
        action=AuditAction.PROJECT_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="project",
        object_id=project.id,
        project_id=project.id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"name": project.name, "domain": project.domain},
    )
    return ProjectOut.model_validate(project)


@router.get(
    "/{project_id}",
    response_model=ProjectDetail,
    summary="Project detail",
    dependencies=[Allow("project:read")],
)
async def get_project(
    project_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> ProjectDetail:
    project = await get_project_for_user(session, project_id, user)
    stats = await project_service.project_stats(session, project_id)
    detail = ProjectDetail.model_validate(project)
    detail.stats = stats
    return detail


@router.patch(
    "/{project_id}",
    response_model=ProjectOut,
    summary="Update a project",
    dependencies=[Allow("project:update")],
)
async def update_project(
    project_id: uuid.UUID,
    payload: ProjectUpdate,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> ProjectOut:
    project = await get_project_for_user(session, project_id, user)
    updated = await project_service.update_project(session, project, payload)
    await record_audit(
        session,
        action=AuditAction.PROJECT_UPDATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="project",
        object_id=project_id,
        project_id=project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
    )
    return ProjectOut.model_validate(updated)


@router.post(
    "/{project_id}/archive",
    response_model=MessageResponse,
    summary="Archive a project (requires name confirmation)",
    dependencies=[Allow("project:archive")],
)
async def archive_project(
    project_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> MessageResponse:
    project = await get_project_for_user(session, project_id, user)
    if payload.confirm_name != project.name:
        raise ValidationError(
            "To confirm, you must type the project name exactly.",
            code="confirmation_mismatch",
            detail={"expected": project.name},
        )
    if project.archived_at is not None:
        # A second archive overwrote the first date and duplicated the audit record.
        raise ConflictError("The project is already archived.", code="project_already_archived")
    await project_service.archive_project(session, project)
    # So that the project's open inference sessions do not hold memory until their TTL.
    stopping = await inference_service.request_stop_for_project(session, project_id)
    await record_audit(
        session,
        action=AuditAction.PROJECT_ARCHIVE,
        user_id=user.id,
        actor_email=user.email,
        object_type="project",
        object_id=project_id,
        project_id=project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        # Not record deletion but archiving; the distinction is stated explicitly in the detail.
        detail={
            "change": "archive",
            "reason": payload.reason,
            "inference_sessions_stopped": len(stopping),
        },
    )
    if stopping:
        # The record is committed first so that the stop task can read the request.
        await session.commit()
        for session_id in stopping:
            await enqueue("stop_inference_session", str(session_id), queue=QUEUE_CPU)
    return MessageResponse(message="Project archived.")


class UnarchiveRequest(BaseModel):
    reason: str | None = Field(default=None, max_length=1000)


@router.post(
    "/{project_id}/unarchive",
    response_model=ProjectOut,
    summary="Restore an archived project (administrator or project owner)",
    dependencies=[Allow("project:archive")],
)
async def unarchive_project(
    project_id: uuid.UUID,
    request: Request,
    session: DbSession,
    user: CurrentUser,
    payload: UnarchiveRequest | None = None,
) -> ProjectOut:
    """Archiving can be undone; permanent deletion deliberately DOES NOT EXIST.

    A project ties together datasets, runs, model versions, exports and audit
    records. Archiving only removes the project from lists and deletes no data;
    so undoing it is safe and needs no destructive confirmation (typing the name).
    """
    # `project:archive`: project owner and admin (it used to be the creator or admin).
    project = await get_project_for_user(session, project_id, user)
    if project.archived_at is None:
        raise ConflictError("The project is not archived.", code="project_not_archived")
    archived_at = project.archived_at
    project.archived_at = None
    await session.flush()
    await record_audit(
        session,
        action=AuditAction.PROJECT_UNARCHIVE,
        user_id=user.id,
        actor_email=user.email,
        object_type="project",
        object_id=project_id,
        project_id=project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "change": "unarchive",
            "archived_at": archived_at.isoformat(),
            "reason": payload.reason if payload else None,
        },
    )
    await session.commit()
    await session.refresh(project)
    return ProjectOut.model_validate(project)


@router.put(
    "/{project_id}/governance",
    response_model=ProjectOut,
    summary="Two-person rule and quotas (administrator)",
    tags=["governance"],
    dependencies=[Allow("project:governance")],
)
async def update_governance(
    project_id: uuid.UUID,
    payload: ProjectGovernance,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> ProjectOut:
    project = await get_project_for_user(session, project_id, user)
    before = {
        "require_two_person": project.require_two_person,
        "quota_gpu_hours_month": project.quota_gpu_hours_month,
        "quota_storage_gb": project.quota_storage_gb,
    }
    project.require_two_person = payload.require_two_person
    project.quota_gpu_hours_month = payload.quota_gpu_hours_month
    project.quota_storage_gb = payload.quota_storage_gb
    await record_audit(
        session,
        action=AuditAction.PROJECT_GOVERNANCE_UPDATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="project",
        object_id=project_id,
        project_id=project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"before": before, "after": payload.model_dump()},
    )
    await session.commit()
    return ProjectOut.model_validate(project)


# --- Membership --------------------------------------------------------------


class MemberAdd(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    # Project role (owner, maintainer, contributor, approver, viewer or a custom role).
    # If not given, contributor; viewer for a read-only account.
    role: str | None = Field(default=None, max_length=40)


class MemberRoleUpdate(BaseModel):
    role: str = Field(min_length=2, max_length=40)


async def _member_manager(session: Any, project_id: uuid.UUID, user: User) -> Any:
    """Membership is changed by someone with the `project:members` permission (owner, admin)."""
    return await get_project_for_user(session, project_id, user)


async def _assignable_role(
    session: Any, project_id: uuid.UUID, user: User, role: str, request: Request
) -> str:
    """Does the project role to give exist, and does the giver have all its permissions?

    No privilege escalation: a membership manager cannot give a role carrying a
    permission they do not have (for example the two-person rule, which only the
    admin has).
    """
    from app.api.deps import current_grants
    from app.core import permissions as perms
    from app.models.identity import Project
    from app.services import rbac

    custom = await rbac.custom_roles(session)
    if role not in perms.BUILTIN_PROJECT and ("project", role) not in custom:
        valid = sorted({*perms.BUILTIN_PROJECT, *(n for s, n in custom if s == "project")})
        raise ValidationError(
            f"Unknown project role: {role}.",
            code="unknown_project_role",
            detail={"valid_roles": valid},
        )
    wanted = rbac.project_role_permissions(role, custom)
    grants = await current_grants(session, user)
    missing = sorted(wanted - grants.in_project(project_id))
    if missing:
        from app.api.deps import _deny

        project = await session.get(Project, project_id)
        await _deny(session, request, user, missing[0], project_id=getattr(project, "id", None))
    return role


async def _default_member_role(session: Any, target: User) -> str:
    """Viewer for a read-only account (only viewer or auditor), contributor for others."""
    from app.core import permissions as perms
    from app.services import rbac

    custom = await rbac.custom_roles(session)
    flags = [rbac.global_role_grant(name, custom)[1] for name in target.role_names]
    if flags and all(flags):
        return "viewer"
    return perms.DEFAULT_PROJECT_ROLE


async def _assert_owner_remains(
    session: Any, project_id: uuid.UUID, member: ProjectMember, new_role: str | None
) -> None:
    """The project's last owner cannot be removed or demoted (no project is left unmanaged)."""
    from sqlalchemy import func

    if member.role != "owner" or new_role == "owner":
        return
    owners = (
        await session.execute(
            select(func.count(ProjectMember.id)).where(
                ProjectMember.project_id == project_id, ProjectMember.role == "owner"
            )
        )
    ).scalar_one()
    if int(owners or 0) <= 1:
        raise ConflictError(
            "The last owner of the project cannot be removed or demoted; make another "
            "member an owner first.",
            code="last_project_owner",
        )


@router.get(
    "/{project_id}/members", summary="Project members", dependencies=[Allow("project:read")]
)
async def list_members(
    project_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> list[dict[str, Any]]:
    """There was a membership table and access read it; but there was NO endpoint
    to manage it. A non-admin user - including those coming through SSO - could
    access a project only if they had created it themselves."""
    await get_project_for_user(session, project_id, user)
    rows = (
        await session.execute(
            select(ProjectMember, User)
            .join(User, User.id == ProjectMember.user_id)
            .where(ProjectMember.project_id == project_id)
            .order_by(User.email)
        )
    ).all()
    return [
        {
            "user_id": str(member_user.id),
            "email": member_user.email,
            "display_name": member_user.display_name,
            "roles": member_user.role_names,
            # Their role in this project (RBAC; app/core/permissions.py).
            "project_role": member.role,
            "auth_provider": member_user.auth_provider,
            "added_at": member.created_at.isoformat(),
        }
        for member, member_user in rows
    ]


@router.post(
    "/{project_id}/members",
    status_code=201,
    summary="Add a member to the project",
    dependencies=[Allow("project:members")],
)
async def add_member(
    project_id: uuid.UUID,
    payload: MemberAdd,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> dict[str, Any]:
    await _member_manager(session, project_id, user)
    target = (
        await session.execute(select(User).where(User.email == payload.email.strip().lower()))
    ).scalar_one_or_none()
    if target is None:
        # An SSO user is created on FIRST LOGIN; they must log in first.
        raise NotFoundError(
            "There is no user with this email. SSO users are created on their first sign-in."
        )
    exists = (
        await session.execute(
            select(ProjectMember).where(
                ProjectMember.project_id == project_id, ProjectMember.user_id == target.id
            )
        )
    ).scalar_one_or_none()
    role = (
        await _assignable_role(session, project_id, user, payload.role, request)
        if payload.role is not None
        else await _default_member_role(session, target)
    )
    if exists is None:
        session.add(ProjectMember(project_id=project_id, user_id=target.id, role=role))
    await record_audit(
        session,
        action=AuditAction.PROJECT_MEMBER_ADD,
        user_id=user.id,
        actor_email=user.email,
        object_type="project",
        object_id=project_id,
        project_id=project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"member_email": target.email, "project_role": role},
    )
    await session.commit()
    return {
        "user_id": str(target.id),
        "email": target.email,
        "added": exists is None,
        "project_role": role if exists is None else exists.role,
    }


@router.patch(
    "/{project_id}/members/{member_id}",
    summary="Change a member's project role",
    dependencies=[Allow("project:members")],
)
async def update_member_role(
    project_id: uuid.UUID,
    member_id: uuid.UUID,
    payload: MemberRoleUpdate,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> dict[str, Any]:
    from app.services import rbac

    await _member_manager(session, project_id, user)
    member = (
        await session.execute(
            select(ProjectMember).where(
                ProjectMember.project_id == project_id, ProjectMember.user_id == member_id
            )
        )
    ).scalar_one_or_none()
    if member is None:
        raise NotFoundError("Member not found.")
    role = await _assignable_role(session, project_id, user, payload.role, request)
    await _assert_owner_remains(session, project_id, member, role)
    before = member.role
    member.role = role
    await record_audit(
        session,
        action=AuditAction.PROJECT_MEMBER_ROLE_CHANGE,
        user_id=user.id,
        actor_email=user.email,
        object_type="project",
        object_id=project_id,
        project_id=project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"member_id": str(member_id), "before": before, "after": role},
    )
    await session.commit()
    rbac.forget()
    return {"user_id": str(member_id), "project_role": role}


@router.post(
    "/{project_id}/members/{member_id}/remove",
    summary="Remove a member",
    dependencies=[Allow("project:members")],
)
async def remove_member(
    project_id: uuid.UUID,
    member_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> dict[str, Any]:
    await _member_manager(session, project_id, user)
    row = (
        await session.execute(
            select(ProjectMember, User)
            .join(User, User.id == ProjectMember.user_id)
            .where(ProjectMember.project_id == project_id, ProjectMember.user_id == member_id)
        )
    ).one_or_none()
    if row is None:
        raise NotFoundError("Member not found.")
    member, member_user = row
    if payload.confirm_name.strip().lower() != member_user.email:
        raise ValidationError("To confirm, type the member's email.", code="confirmation_mismatch")
    await _assert_owner_remains(session, project_id, member, None)
    await session.delete(member)
    await record_audit(
        session,
        action=AuditAction.PROJECT_MEMBER_REMOVE,
        user_id=user.id,
        actor_email=user.email,
        object_type="project",
        object_id=project_id,
        project_id=project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"member_email": member_user.email, "reason": payload.reason},
    )
    await session.commit()
    return {"removed": member_user.email}


@router.get("/{project_id}/quota", summary="Quota usage", dependencies=[Allow("project:read")])
async def project_quota(
    project_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> dict[str, Any]:
    from app.services import quotas

    project = await get_project_for_user(session, project_id, user)
    return await quotas.report(session, project)
