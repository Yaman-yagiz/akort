"""Identity and organization entities (Section 5.1)."""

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
    # Access tokens issued BEFORE this moment are rejected: when the password
    # changes, an admin resets the password or a stolen refresh token is
    # caught, all of the user's sessions are closed.
    sessions_revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Source of the identity: `local` (password) or `oidc` (enterprise SSO).
    # An SSO user has NO usable password; they cannot bypass SSO with
    # a local login.
    auth_provider: Mapped[str] = mapped_column(String(20), nullable=False, default="local")
    external_issuer: Mapped[str | None] = mapped_column(String(400))
    external_subject: Mapped[str | None] = mapped_column(String(255), index=True)

    # Two-step verification (TOTP, `services/mfa`). The secret is stored ENCRYPTED
    # (`core/crypto`, MFA-specific subkey). Until setup is complete the secret is
    # in `mfa_pending_*`; it becomes active once confirmed with a correct code.
    mfa_secret_enc: Mapped[bytes | None] = mapped_column(LargeBinary)
    mfa_enabled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    mfa_pending_secret_enc: Mapped[bytes | None] = mapped_column(LargeBinary)
    mfa_pending_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Last accepted TOTP step: the same code cannot be used twice.
    mfa_last_step: Mapped[int | None] = mapped_column(BigInteger)
    # Consecutive failed second-step attempts and lockout (against brute force).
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
    # The name is unique within a scope: `viewer` is both a global and a project role (0037).
    __table_args__ = (UniqueConstraint("scope", "name", name="uq_roles_scope_name"),)

    name: Mapped[str] = mapped_column(String(40), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    # RBAC (app/core/permissions.py): a global role is given to a user, a project
    # role to a membership. Built-in roles' permissions are in code; `permissions`
    # holds only a custom role's permissions.
    scope: Mapped[str] = mapped_column(String(16), nullable=False, default="global")
    title: Mapped[str | None] = mapped_column(String(80))
    permissions: Mapped[list[Any]] = mapped_column(default=list)
    is_builtin: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    # Global role: an account whose roles are all read-only gets no writes from a project role.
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
    """Rotating refresh token record; only the jti is kept, not the token value."""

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
    """Single-use recovery code. The code itself is not kept, its digest is."""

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
    # Two-person rule: promotion and publishing need approval from someone
    # OTHER than the requester.
    require_two_person: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    # Quotas. None = unlimited. GPU hours are counted per calendar month.
    quota_gpu_hours_month: Mapped[float | None] = mapped_column(Float)
    quota_storage_gb: Mapped[float | None] = mapped_column(Float)


class ProjectMember(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Ready in the v1 data model for row-level authorization (Section 5.1 note).

    A membership management UI is not in v1 scope; the service layer reads this
    table to check project access.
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
    """Immutable record: there is no UPDATE/DELETE endpoint (Section 13.3)."""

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
    """Describes where a secret comes from.

    There are two providers:

    - `env`: the secret is only in an environment variable; this row is just a
      reference and `ciphertext` is empty. Operational secrets (PostgreSQL
      password, SECRET_KEY) use this path.
    - `managed`: the secret was entered by the user in the UI and is stored
      ENCRYPTED in `ciphertext` (see `app.core.crypto`).
      The Hugging Face token uses this path; so the token does not have to be
      embedded in the repo or the `.env` file.

    In both cases plain text never appears in any API response; only the
    `hint` (masked last characters) is returned.
    """

    __tablename__ = "secret_references"

    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    provider: Mapped[str] = mapped_column(String(40), nullable=False, default="env")
    # Only some secrets have an environment variable fallback (HF_TOKEN); empty for others.
    env_var: Mapped[str | None] = mapped_column(String(120), nullable=True)
    description: Mapped[str | None] = mapped_column(Text)
    # Set only for provider='managed'. Fernet output (base64 bytes).
    ciphertext: Mapped[bytes | None] = mapped_column(LargeBinary)
    # "••••••••mnop" — so the user can recognize the right token, but too short
    # to rebuild it.
    hint: Mapped[str | None] = mapped_column(String(64))
    rotated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    rotated_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
