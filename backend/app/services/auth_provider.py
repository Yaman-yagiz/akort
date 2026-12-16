"""Kimlik dogrulama saglayici soyutlamasi (Bolum 3.4).

Bu surumde tek implementasyon `LocalAuthProvider`'dir (veritabanindaki
kullanicilar + argon2). Arayuz, ileride bir OIDC saglayicisi eklenebilsin
diye tanimlidir; OIDC bu surumde IMPLEMENT EDILMEZ.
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
    """Kullanici kimligini dogrulayan saglayici."""

    kind: str

    @abstractmethod
    async def authenticate(
        self, session: AsyncSession, *, email: str, password: str
    ) -> AuthenticatedPrincipal | None:
        """Basarili ise principal, degilse None doner."""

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
            # SSO kullanicisinin kullanilabilir bir parolasi YOKTUR: yerel
            # giris SSO'yu atlamanin yolu olmamali (kurum kullaniciyi IdP'de
            # kapattiginda erisim de kapanmali).
            # Zamanlama esitligi: var olan kullanicidaki TEK argon2
            # dogrulamasiyla ayni maliyette bir sahte dogrulama yapilir.
            await verify_password_async(password, None)
            return None
        # argon2 ayri bir havuzda kosar; olay dongusu bloklanmaz.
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
