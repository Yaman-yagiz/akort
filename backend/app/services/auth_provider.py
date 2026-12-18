"""Authentication provider abstraction (Section 3.4).

In this version the only implementation is `LocalAuthProvider` (users in the
database + argon2). The interface is defined so that an OIDC provider can be
added later; OIDC is NOT IMPLEMENTED in this version.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import hash_password_async, needs_rehash, verify_password_async
from app.models.identity import User


@dataclass(slots=True)
class AuthenticatedPrincipal:
    user: User
    roles: list[str]


class AuthProvider(ABC):
    """Provider that verifies a user's identity."""

    kind: str

    @abstractmethod
    async def authenticate(
        self, session: AsyncSession, *, email: str, password: str
    ) -> AuthenticatedPrincipal | None:
        """Returns the principal on success, None otherwise."""

    @abstractmethod
    async def get_by_id(self, session: AsyncSession, user_id: str) -> User | None: ...


class LocalAuthProvider(AuthProvider):
    kind = "local"

    async def authenticate(
        self, session: AsyncSession, *, email: str, password: str
    ) -> AuthenticatedPrincipal | None:
        stmt = select(User).where(User.email == email.lower().strip())
        user = (await session.execute(stmt)).scalar_one_or_none()
        if user is None or not user.is_active or user.auth_provider != "local":
            # An SSO user has NO usable password: local login must not be a way
            # around SSO (when the organisation disables the user in the IdP,
            # access must close too).
            # Timing parity: a dummy verification costing the same as the SINGLE
            # argon2 verification for an existing user is performed.
            await verify_password_async(password, None)
            return None
        # argon2 runs in a separate pool; the event loop is not blocked.
        if not await verify_password_async(password, user.password_hash):
            return None
        if needs_rehash(user.password_hash):
            user.password_hash = await hash_password_async(password)
        return AuthenticatedPrincipal(user=user, roles=user.role_names)

    async def get_by_id(self, session: AsyncSession, user_id: str) -> User | None:
        import uuid as _uuid

        try:
            uid = _uuid.UUID(user_id)
        except ValueError:
            return None
        return (await session.execute(select(User).where(User.id == uid))).scalar_one_or_none()


_provider: AuthProvider = LocalAuthProvider()


def get_auth_provider() -> AuthProvider:
    return _provider
