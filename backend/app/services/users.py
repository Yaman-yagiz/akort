"""User and role management."""

from __future__ import annotations

import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.core.security import hash_password
from app.models.enums import RoleName
from app.models.identity import Role, User, UserRole
from app.schemas.auth import UserCreate, UserUpdate


async def _resolve_roles(session: AsyncSession, names: list[str]) -> list[Role]:
    """Global roles (built-in or custom). A project role cannot be given to a user."""
    rows = list(
        (
            await session.execute(select(Role).where(Role.scope == "global", Role.name.in_(names)))
        ).scalars()
    )
    found = {row.name for row in rows}
    unknown = sorted(set(names) - found)
    if unknown:
        valid = (await session.execute(select(Role.name).where(Role.scope == "global"))).scalars()
        raise ValidationError(
            f"Unknown role: {', '.join(unknown)}",
            code="unknown_role",
            detail={"valid_roles": sorted(valid)},
        )
    return rows


async def create_user(session: AsyncSession, payload: UserCreate) -> User:
    email = payload.email.lower().strip()
    existing = (await session.execute(select(User).where(User.email == email))).scalar_one_or_none()
    if existing is not None:
        raise ConflictError("This email is already registered.", code="email_taken")

    user = User(
        email=email,
        password_hash=hash_password(payload.password),
        display_name=payload.display_name,
        is_active=True,
    )
    session.add(user)
    await session.flush()
    for role in await _resolve_roles(session, payload.roles):
        session.add(UserRole(user_id=user.id, role_id=role.id))
    await session.flush()
    await session.refresh(user)
    return user


async def get_user(session: AsyncSession, user_id: uuid.UUID) -> User:
    user = (await session.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
    if user is None:
        raise NotFoundError("User not found.")
    return user


async def _active_admin_count(session: AsyncSession, *, excluding: uuid.UUID) -> int:
    """How many ACTIVE admins are there besides the given user?

    `User.roles` does not hold `Role` directly but the `UserRole` link object;
    `join(User.roles)` alone produces no condition and SQLAlchemy warns about a
    cartesian product. The join is written explicitly.
    """
    return int(
        (
            await session.execute(
                select(func.count(func.distinct(User.id)))
                .join(UserRole, UserRole.user_id == User.id)
                .join(Role, Role.id == UserRole.role_id)
                .where(Role.scope == "global", Role.name == str(RoleName.ADMIN))
                .where(User.id != excluding)
                .where(User.is_active.is_(True))
            )
        ).scalar_one()
    )


async def assert_admin_remains(session: AsyncSession, user: User) -> None:
    """If this user stops being an admin, is any admin left?

    Prevents the platform from locking itself out. Three paths carry the same
    risk and all three go through here: deletion, deactivation and removal of
    the admin role. Previously the update path had NO check at all; an admin
    could deactivate the last admin and shut off user management.
    """
    if RoleName.ADMIN not in user.role_names:
        return
    if await _active_admin_count(session, excluding=user.id) == 0:
        raise ConflictError(
            "There is no other active admin; this account cannot lose the admin role.",
            code="last_admin",
        )


async def update_user(session: AsyncSession, user: User, payload: UserUpdate) -> User:
    # Deactivation and removal of the admin role carry the SAME risk as deletion:
    # if the last admin goes, nobody can reach user management.
    losing_admin = (payload.is_active is False) or (
        payload.roles is not None and str(RoleName.ADMIN) not in payload.roles
    )
    if losing_admin:
        await assert_admin_remains(session, user)

    if payload.display_name is not None:
        user.display_name = payload.display_name
    if payload.is_active is not None:
        user.is_active = payload.is_active
    if payload.password is not None:
        # An admin reset the password: the account may be compromised, old
        # sessions are closed.
        from app.services.auth import revoke_sessions

        user.password_hash = hash_password(payload.password)
        await revoke_sessions(session, user.id)
    if payload.roles is not None:
        roles = await _resolve_roles(session, payload.roles)
        for link in list(user.roles):
            await session.delete(link)
        await session.flush()
        for role in roles:
            session.add(UserRole(user_id=user.id, role_id=role.id))
    await session.flush()
    await session.refresh(user)
    return user


async def change_password(session: AsyncSession, user: User, *, new: str) -> None:
    """Changes the password and closes ALL of the user's sessions.

    Previously old sessions stayed open: someone who stole the password could
    keep their session (14 days with the refresh token) even after the password
    was changed. The caller issues a new token for the session making the
    request. The caller verifies the current password
    (`auth.verify_current_password`: with rate limiting and an audit record).
    """
    from app.services.auth import revoke_sessions

    user.password_hash = hash_password(new)
    await revoke_sessions(session, user.id)


async def list_users(session: AsyncSession, *, limit: int, offset: int) -> tuple[list[User], int]:
    total = (await session.execute(select(func.count(User.id)))).scalar_one()
    rows = (
        await session.execute(
            select(User).order_by(User.created_at.desc()).limit(limit).offset(offset)
        )
    ).scalars()
    return list(rows), int(total)


async def delete_user(session: AsyncSession, user: User, *, acting_user_id: uuid.UUID) -> None:
    """Deletes the user PERMANENTLY.

    The guard conditions keep the system from locking itself out:
      - You cannot delete yourself (so you do not lose access by accident).
      - You cannot delete the last admin; otherwise nobody could reach user
        management again.

    The deleted user's ownership fields (`created_by_id` etc.) become NULL -
    the data is not deleted, its attribution is lost. The audit log stays
    READABLE: `audit_logs.actor_email` is stored separately.

    To keep the account with its history, set `is_active=false` instead of
    deleting it.
    """
    if user.id == acting_user_id:
        raise ConflictError(
            "You cannot delete your own account.",
            code="cannot_delete_self",
        )

    await assert_admin_remains(session, user)

    await session.delete(user)
    await session.flush()
