"""Kimlik ve organizasyon varliklari (Bolum 5.1)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class User(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "users"

    email: Mapped[str] = mapped_column(String(320), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Bu andan ONCE verilmis erisim belirtecleri reddedilir: parola degisince,
    # yonetici parolayi sifirlayinca ya da calinmis yenileme belirteci
    # yakalaninca kullanicinin butun oturumlari kapanir.
    sessions_revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Kimligin kaynagi: `local` (parola) ya da `oidc` (kurumsal SSO).
    # SSO kullanicisinin kullanilabilir bir parolasi YOKTUR; yerel girisle
    # SSO'yu atlayamaz.
    auth_provider: Mapped[str] = mapped_column(String(20), nullable=False, default="local")
    external_issuer: Mapped[str | None] = mapped_column(String(400))
    external_subject: Mapped[str | None] = mapped_column(String(255), index=True)

    # Iki adimli dogrulama (TOTP, `services/mfa`). Sir SIFRELI durur
    # (`core/crypto`, MFA'ya ozel alt anahtar). Kurulum tamamlanana dek sir
    # `mfa_pending_*`'tedir; dogru kodla onaylaninca etkin olur.
    mfa_secret_enc: Mapped[bytes | None] = mapped_column(LargeBinary)
    mfa_enabled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    mfa_pending_secret_enc: Mapped[bytes | None] = mapped_column(LargeBinary)
    mfa_pending_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Son kabul edilen TOTP adimi: ayni kod ikinci kez kullanilamaz.
    mfa_last_step: Mapped[int | None] = mapped_column(BigInteger)
    # Ardisik hatali ikinci adim denemesi ve kilit (kaba kuvvete karsi).
    mfa_failed_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    mfa_locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    roles: Mapped[list[UserRole]] = relationship(
        back_populates="user", cascade="all, delete-orphan", lazy="selectin"
    )

    @property
    def role_names(self) -> list[str]:
        return sorted({r.role.name for r in self.roles})

    @property
    def mfa_enabled(self) -> bool:
        return self.mfa_enabled_at is not None and self.mfa_secret_enc is not None


class Role(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "roles"
    # Ad kapsam icinde tekildir: `viewer` hem kuresel hem proje rolu (0037).
    __table_args__ = (UniqueConstraint("scope", "name", name="uq_roles_scope_name"),)

    name: Mapped[str] = mapped_column(String(40), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    # RBAC (app/core/permissions.py): kuresel rol kullaniciya, proje rolu
    # uyelige verilir. Hazir rollerin yetkileri koddadir; `permissions` yalnizca
    # ozel rolun yetkileridir.
    scope: Mapped[str] = mapped_column(String(16), nullable=False, default="global")
    title: Mapped[str | None] = mapped_column(String(80))
    permissions: Mapped[list[Any]] = mapped_column(default=list)
    is_builtin: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    # Kuresel rol: hepsi salt okunur olan hesap proje rolunden yazma alamaz.
    read_only: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


class UserRole(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "user_roles"
    __table_args__ = (UniqueConstraint("user_id", "role_id", name="uq_user_roles_user_id"),)

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    role_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("roles.id", ondelete="CASCADE"), nullable=False
    )

    user: Mapped[User] = relationship(back_populates="roles")
    role: Mapped[Role] = relationship(lazy="joined")


class RefreshToken(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Rotasyonlu refresh token kaydi; yalnizca jti tutulur, token degeri tutulmaz."""

    __tablename__ = "refresh_tokens"

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    jti: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    replaced_by_jti: Mapped[str | None] = mapped_column(String(64))
    user_agent: Mapped[str | None] = mapped_column(String(400))
    ip: Mapped[str | None] = mapped_column(String(64))


class MfaRecoveryCode(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Tek kullanimlik kurtarma kodu. Kodun kendisi tutulmaz, ozeti tutulur."""

    __tablename__ = "mfa_recovery_codes"

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    code_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Organization(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "organizations"

    name: Mapped[str] = mapped_column(String(160), nullable=False)
    slug: Mapped[str] = mapped_column(String(80), unique=True, nullable=False)


class Project(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "projects"
    __table_args__ = (UniqueConstraint("org_id", "slug", name="uq_projects_org_id"),)

    org_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("organizations.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    slug: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    description: Mapped[str | None] = mapped_column(Text)
    domain: Mapped[str] = mapped_column(String(32), nullable=False, default="general")
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    archived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Iki kisi kurali: terfi ve yayin icin istek sahibinden BASKA birinin
    # onayi gerekir.
    require_two_person: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    # Kotalar. None = sinirsiz. GPU-saat takvim ayi basina sayilir.
    quota_gpu_hours_month: Mapped[float | None] = mapped_column(Float)
    quota_storage_gb: Mapped[float | None] = mapped_column(Float)


class ProjectMember(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Satir duzeyi yetkilendirme icin v1'de veri modelinde hazir (Bolum 5.1 notu).

    Uyelik yonetimi UI'i v1 kapsaminda degildir; servis katmani bu tabloyu
    okuyarak proje erisimini kontrol eder.
    """

    __tablename__ = "project_members"
    __table_args__ = (
        UniqueConstraint("project_id", "user_id", name="uq_project_members_project_id"),
    )

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str] = mapped_column(String(40), nullable=False, default="researcher")


class AuditLog(UUIDPrimaryKeyMixin, Base):
    """Degistirilemez kayit: UPDATE/DELETE endpoint'i yoktur (Bolum 13.3)."""

    __tablename__ = "audit_logs"

    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), index=True
    )
    actor_email: Mapped[str | None] = mapped_column(String(320))
    action: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    object_type: Mapped[str | None] = mapped_column(String(60), index=True)
    object_id: Mapped[str | None] = mapped_column(String(64), index=True)
    project_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True), index=True)
    ip: Mapped[str | None] = mapped_column(String(64))
    user_agent: Mapped[str | None] = mapped_column(String(400))
    result: Mapped[str] = mapped_column(String(16), nullable=False)
    detail_json: Mapped[dict[str, Any]] = mapped_column(default=dict)


class SecretReference(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Bir sirrin nereden geldigini tanimlar.

    Iki saglayici vardir:

    - `env`: sir yalnizca ortam degiskenindedir; bu satir sadece bir
      referanstir ve `ciphertext` bostur. Isletim sirlari (PostgreSQL
      parolasi, SECRET_KEY) bu yolu kullanir.
    - `managed`: sir kullanici tarafindan arayuzden girilmistir ve
      `ciphertext` icinde SIFRELI olarak saklanir (bkz. `app.core.crypto`).
      Hugging Face token'i bu yolu kullanir; boylece token depoya veya
      `.env` dosyasina gomulmek zorunda kalmaz.

    Her iki durumda da duz metin hicbir API yanitinda yer almaz; yalnizca
    `hint` (maskeli son karakterler) doner.
    """

    __tablename__ = "secret_references"

    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    provider: Mapped[str] = mapped_column(String(40), nullable=False, default="env")
    # Ortam degiskeni yedegi yalnizca bazi sirlarda var (HF_TOKEN); digerlerinde bos.
    env_var: Mapped[str | None] = mapped_column(String(120), nullable=True)
    description: Mapped[str | None] = mapped_column(Text)
    # Yalnizca provider='managed' icin dolu. Fernet ciktisi (base64 bayt).
    ciphertext: Mapped[bytes | None] = mapped_column(LargeBinary)
    # "••••••••mnop" — kullanicinin dogru token'i tanimasi icin, yeniden
    # uretilmesine yetmeyecek kadar kisa.
    hint: Mapped[str | None] = mapped_column(String(64))
    rotated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    rotated_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
