"""Etkin yetkinin veritabanindan hesabi (app/core/permissions.py).

Bir istekte yetki birden fazla yerde sorulur (rota bildirimi, proje erisimi,
uclarin icindeki ek kontroller). Hesap istek basina bir kez yapilir ve istegin
baglaminda tutulur; uyelik ya da rol degistiren uc `forget()` ile tazeler.
"""

from __future__ import annotations

import uuid
from contextvars import ContextVar
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.permissions import (
    BUILTIN_GLOBAL,
    BUILTIN_PROJECT,
    CREATOR_PROJECT_ROLE,
    LEGACY_PROJECT_ROLES,
    Grants,
    Scope,
    compute_grants,
)
from app.models.identity import Project, ProjectMember, Role, User

# (kullanici, token mi) -> yetkiler; her istekte `get_current_user` sifirlar.
_cache: ContextVar[dict[tuple[str, bool], Grants] | None] = ContextVar("rbac_cache", default=None)


def reset() -> None:
    _cache.set({})


def forget() -> None:
    """Rol ya da uyelik degisti: bu istekteki hesap yeniden yapilir."""
    cache = _cache.get()
    if cache is not None:
        cache.clear()


async def custom_roles(session: AsyncSession) -> dict[tuple[str, str], Role]:
    rows = (await session.execute(select(Role).where(Role.is_builtin.is_(False)))).scalars()
    return {(row.scope, row.name): row for row in rows}


def global_role_grant(
    name: str, custom: dict[tuple[str, str], Role]
) -> tuple[frozenset[str], bool]:
    builtin = BUILTIN_GLOBAL.get(name)
    if builtin is not None:
        return builtin.permissions, builtin.read_only
    row = custom.get((str(Scope.GLOBAL), name))
    if row is None:
        # Taninmayan rol yetki vermez (silinmis ozel rol, bozuk kayit).
        return frozenset(), True
    return frozenset(row.permissions or []), bool(row.read_only)


def project_role_permissions(name: str, custom: dict[tuple[str, str], Role]) -> frozenset[str]:
    name = LEGACY_PROJECT_ROLES.get(name, name)
    builtin = BUILTIN_PROJECT.get(name)
    if builtin is not None:
        return builtin.permissions
    row = custom.get((str(Scope.PROJECT), name))
    if row is None:
        return frozenset({"project:read"})
    return frozenset(row.permissions or []) | {"project:read"}


async def memberships(session: AsyncSession, user_id: uuid.UUID) -> dict[str, str]:
    """Proje kimligi -> uyelik rolu.

    Olusturdugu projede uyeligi yoksa ve projenin HIC sahip uyeligi yoksa sahip
    sayilir (0037 oncesi kayitlar; migration bu uyelikleri yazar). Sahip uyeligi
    olan projeden cikarilan olusturan geri gelmez.
    """
    roles = {
        str(project_id): role
        for project_id, role in (
            await session.execute(
                select(ProjectMember.project_id, ProjectMember.role).where(
                    ProjectMember.user_id == user_id
                )
            )
        ).all()
    }
    owned = select(ProjectMember.id).where(
        ProjectMember.project_id == Project.id, ProjectMember.role == CREATOR_PROJECT_ROLE
    )
    for (project_id,) in (
        await session.execute(
            select(Project.id).where(Project.created_by_id == user_id, ~owned.exists())
        )
    ).all():
        roles.setdefault(str(project_id), CREATOR_PROJECT_ROLE)
    return roles


async def grants_for(session: AsyncSession, user: User, *, via_api_token: bool = False) -> Grants:
    cache = _cache.get()
    key = (str(user.id), via_api_token)
    if cache is not None and key in cache:
        return cache[key]
    custom = await custom_roles(session)
    global_roles = [global_role_grant(name, custom) for name in user.role_names]
    member_roles = await memberships(session, user.id)
    grants = compute_grants(
        global_roles=global_roles,
        memberships={
            pid: project_role_permissions(role, custom) for pid, role in member_roles.items()
        },
        via_api_token=via_api_token,
    )
    if cache is None:
        _cache.set({key: grants})
    else:
        cache[key] = grants
    return grants


def describe_role(row: Role | None, name: str, scope: str) -> dict[str, Any]:
    """Rolun arayuze gosterilen hali; hazir rollerde yetkiler koddan."""
    builtin = (BUILTIN_GLOBAL if scope == Scope.GLOBAL else BUILTIN_PROJECT).get(name)
    if builtin is not None:
        return {
            "id": str(row.id) if row is not None else None,
            "name": name,
            "scope": scope,
            "title": builtin.title,
            "description": builtin.description,
            "permissions": sorted(builtin.permissions),
            "is_builtin": True,
            "read_only": builtin.read_only,
        }
    assert row is not None
    return {
        "id": str(row.id),
        "name": row.name,
        "scope": row.scope,
        "title": row.title or row.name,
        "description": row.description,
        "permissions": sorted(row.permissions or []),
        "is_builtin": False,
        "read_only": bool(row.read_only),
    }
