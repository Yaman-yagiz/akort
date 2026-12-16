"""Proje CRUD."""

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
    summary="Projeleri listele",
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
    # Yalnizca uyesi/sahibi olunan projeler (yonetici: hepsi). Eskiden liste
    # herkese TUM projeleri (ad, aciklama, alan) gosteriyordu.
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
    summary="Proje olustur",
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
    summary="Proje detayi",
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
    summary="Proje guncelle",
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
    summary="Projeyi arsivle (ad dogrulamasi gerekir)",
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
            "Onay icin proje adini birebir yazmalisiniz.",
            code="confirmation_mismatch",
            detail={"expected": project.name},
        )
    if project.archived_at is not None:
        # Ikinci arsivleme ilk tarihi ezip denetim kaydini cogaltiyordu.
        raise ConflictError("Proje zaten arsivlenmis.", code="project_already_archived")
    await project_service.archive_project(session, project)
    # Projenin acik cikarim oturumlari bellegi TTL'e kadar tutmasin.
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
        # Kayit silme degil arsivlemedir; ayrim detayda acikca yazilir.
        detail={
            "change": "archive",
            "reason": payload.reason,
            "inference_sessions_stopped": len(stopping),
        },
    )
    if stopping:
        # Durdurma gorevi istegi okuyabilsin diye once kayit islenir.
        await session.commit()
        for session_id in stopping:
            await enqueue("stop_inference_session", str(session_id), queue=QUEUE_CPU)
    return MessageResponse(message="Proje arsivlendi.")


class UnarchiveRequest(BaseModel):
    reason: str | None = Field(default=None, max_length=1000)


@router.post(
    "/{project_id}/unarchive",
    response_model=ProjectOut,
    summary="Arsivlenen projeyi geri al (yonetici ya da proje sahibi)",
    dependencies=[Allow("project:archive")],
)
async def unarchive_project(
    project_id: uuid.UUID,
    request: Request,
    session: DbSession,
    user: CurrentUser,
    payload: UnarchiveRequest | None = None,
) -> ProjectOut:
    """Arsivleme geri alinabilir; kalici silme bilincli olarak YOKTUR.

    Proje; veri setleri, kosular, model versiyonlari, disa aktarimlar ve
    denetim kayitlarini baglar. Arsivleme yalnizca projeyi listelerden
    kaldirir, hicbir veriyi silmez; bu yuzden geri alma guvenlidir ve
    yikici bir onay (ad yazma) gerektirmez.
    """
    # `project:archive`: proje sahibi ve yonetici (eskiden olusturan ya da yonetici).
    project = await get_project_for_user(session, project_id, user)
    if project.archived_at is None:
        raise ConflictError("Proje arsivlenmemis.", code="project_not_archived")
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
    summary="Iki kisi kurali ve kotalar (yonetici)",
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


# --- Uyelik ------------------------------------------------------------------


class MemberAdd(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    # Proje rolu (sahip, bakimci, katkici, onaylayici, izleyici ya da ozel rol).
    # Verilmezse katkici; salt okunur hesaba izleyici.
    role: str | None = Field(default=None, max_length=40)


class MemberRoleUpdate(BaseModel):
    role: str = Field(min_length=2, max_length=40)


async def _member_manager(session: Any, project_id: uuid.UUID, user: User) -> Any:
    """Uyeligi `project:members` yetkisi olan (sahip, yonetici) degistirir."""
    return await get_project_for_user(session, project_id, user)


async def _assignable_role(
    session: Any, project_id: uuid.UUID, user: User, role: str, request: Request
) -> str:
    """Verilecek proje rolu var mi ve veren bu yetkilerin hepsine sahip mi.

    Yetki yukseltme yok: uyelik yoneten, kendinde olmayan bir yetkiyi (ornegin
    yalnizca yoneticideki iki kisi kurali) tasiyan rolu veremez.
    """
    from app.api.deps import current_grants
    from app.core import permissions as perms
    from app.models.identity import Project
    from app.services import rbac

    custom = await rbac.custom_roles(session)
    if role not in perms.BUILTIN_PROJECT and ("project", role) not in custom:
        valid = sorted({*perms.BUILTIN_PROJECT, *(n for s, n in custom if s == "project")})
        raise ValidationError(
            f"Bilinmeyen proje rolu: {role}.",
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
    """Salt okunur hesaba (yalnizca izleyici ya da denetci) izleyici, digerlerine katkici."""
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
    """Projenin son sahibi cikarilamaz ya da dusurulemez (yonetimsiz proje kalmaz)."""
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
            "Projenin son sahibi cikarilamaz ya da rolu dusurulemez; once baska bir uyeyi "
            "sahip yapin.",
            code="last_project_owner",
        )


@router.get("/{project_id}/members", summary="Proje uyeleri", dependencies=[Allow("project:read")])
async def list_members(
    project_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> list[dict[str, Any]]:
    """Uyelik tablosu vardi ve erisim onu okuyordu; ama onu yonetecek bir
    uc YOKTU. Yonetici olmayan bir kullanici - SSO ile gelenler dahil -
    ancak projeyi kendisi olusturduysa ona erisebiliyordu."""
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
            # Bu projedeki rolu (RBAC; app/core/permissions.py).
            "project_role": member.role,
            "auth_provider": member_user.auth_provider,
            "added_at": member.created_at.isoformat(),
        }
        for member, member_user in rows
    ]


@router.post(
    "/{project_id}/members",
    status_code=201,
    summary="Projeye uye ekle",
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
        # SSO kullanicisi ILK GIRISINDE olusur; once giris yapmasi gerekir.
        raise NotFoundError(
            "Bu e-postayla bir kullanici yok. SSO kullanicilari ilk girislerinde olusur."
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
    summary="Uyenin proje rolunu degistir",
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
        raise NotFoundError("Uye bulunamadi.")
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
    summary="Uyeyi cikar",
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
        raise NotFoundError("Uye bulunamadi.")
    member, member_user = row
    if payload.confirm_name.strip().lower() != member_user.email:
        raise ValidationError("Onay icin uyenin e-postasini yazin.", code="confirmation_mismatch")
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


@router.get("/{project_id}/quota", summary="Kota kullanimi", dependencies=[Allow("project:read")])
async def project_quota(
    project_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> dict[str, Any]:
    from app.services import quotas

    project = await get_project_for_user(session, project_id, user)
    return await quotas.report(session, project)
