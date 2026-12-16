"""Kullanici ve rol yonetimi."""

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
    """Kuresel roller (hazir ya da ozel). Proje rolu kullaniciya verilemez."""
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
            f"Bilinmeyen rol: {', '.join(unknown)}",
            code="unknown_role",
            detail={"valid_roles": sorted(valid)},
        )
    return rows


async def create_user(session: AsyncSession, payload: UserCreate) -> User:
    email = payload.email.lower().strip()
    existing = (await session.execute(select(User).where(User.email == email))).scalar_one_or_none()
    if existing is not None:
        raise ConflictError("Bu e-posta zaten kayitli.", code="email_taken")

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
        raise NotFoundError("Kullanici bulunamadi.")
    return user


async def _active_admin_count(session: AsyncSession, *, excluding: uuid.UUID) -> int:
    """Verilen kullanici disinda kac AKTIF yonetici var?

    `User.roles` dogrudan `Role` degil, `UserRole` baglanti nesnesi tutar;
    `join(User.roles)` tek basina kosul uretmez ve SQLAlchemy kartezyen
    carpim uyarisi verir. Join acikca yazilir.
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
    """Bu kullanici yoneticilikten cikarsa geride yonetici kalir mi?

    Platformun kendini kilitlemesini onler. Uc yol ayni riski tasir ve
    ucu de buradan gecer: silme, pasife alma ve yonetici rolunun
    kaldirilmasi. Eskiden guncelleme yolunda HIC kontrol yoktu; bir
    yonetici son yoneticiyi pasife alip kullanici yonetimini kapatabilirdi.
    """
    if RoleName.ADMIN not in user.role_names:
        return
    if await _active_admin_count(session, excluding=user.id) == 0:
        raise ConflictError(
            "Sistemde baska aktif yonetici yok; bu hesap yoneticilikten cikarilamaz.",
            code="last_admin",
        )


async def update_user(session: AsyncSession, user: User, payload: UserUpdate) -> User:
    # Pasife alma ve yonetici rolunun kaldirilmasi, silme ile AYNI riski
    # tasir: son yonetici giderse kullanici yonetimine kimse ulasamaz.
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
        # Yonetici parolayi sifirladi: hesap ele gecirilmis olabilir, eski
        # oturumlar kapanir.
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
    """Parolayi degistirir ve kullanicinin BUTUN oturumlarini kapatir.

    Eskiden eski oturumlar acik kaliyordu: parolasi calinan biri parola
    degistirildikten sonra da oturumunu (yenileme belirteciyle 14 gun)
    surdurebilirdi. Cagiran, istegi yapan oturum icin yeni belirtec uretir.
    Mevcut parolayi cagiran dogrular (`auth.verify_current_password`: hiz
    siniri ve denetim kaydiyla).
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
    """Kullaniciyi KALICI siler.

    Koruma sartlari, sistemin kendini kilitlemesini onler:
      - Kendini silemezsin (yanlislikla erisimini kaybetmeyesin diye).
      - Son yoneticiyi silemezsin; aksi halde kullanici yonetimine bir daha
        kimse ulasamaz.

    Silinen kullanicinin sahiplik alanlari (`created_by_id` vb.) NULL'a
    duser - veri silinmez, atfi kaybolur. Denetim kaydi ise OKUNABILIR
    kalir: `audit_logs.actor_email` ayrica saklanir.

    Hesabi tarihcesiyle birlikte korumak isteniyorsa silmek yerine
    `is_active=false` yapin.
    """
    if user.id == acting_user_id:
        raise ConflictError(
            "Kendi hesabinizi silemezsiniz.",
            code="cannot_delete_self",
        )

    await assert_admin_remains(session, user)

    await session.delete(user)
    await session.flush()
