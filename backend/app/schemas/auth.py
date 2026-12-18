"""Authentication schemas."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, EmailStr, Field

from app.schemas.common import ORMModel


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=256)


class RefreshRequest(BaseModel):
    refresh_token: str


class UserOut(ORMModel):
    id: uuid.UUID
    email: str
    display_name: str
    is_active: bool
    last_login_at: datetime | None = None
    roles: list[str] = Field(default_factory=list)
    # `local` (password) or `oidc` (SSO; MFA is handled by the identity provider).
    auth_provider: str = "local"
    mfa_enabled: bool = False


class UserPermissions(BaseModel):
    """Effective permissions of the signed-in user (app/core/permissions.py)."""

    # Global permissions.
    global_: list[str] = Field(default_factory=list, alias="global")
    # Project permissions that apply in all projects (admin, auditor).
    all_projects: list[str] = Field(default_factory=list)
    # Project id -> permissions in that project.
    projects: dict[str, list[str]] = Field(default_factory=dict)
    # Read-only account: cannot write, whatever the project role.
    read_only: bool = False

    model_config = {"populate_by_name": True}


class MeOut(UserOut):
    permissions: UserPermissions
    # Project id -> membership role (owner, maintainer, contributor, approver, viewer, custom).
    project_roles: dict[str, str] = Field(default_factory=dict)


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"  # noqa: S105 - not a secret, the OAuth2 token type
    expires_in: int
    user: UserOut


class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=256)
    display_name: str = Field(min_length=1, max_length=120)
    roles: list[str] = Field(default_factory=lambda: ["viewer"])


class UserUpdate(BaseModel):
    display_name: str | None = Field(default=None, min_length=1, max_length=120)
    is_active: bool | None = None
    roles: list[str] | None = None
    password: str | None = Field(default=None, min_length=8, max_length=256)


class PasswordChange(BaseModel):
    current_password: str = Field(min_length=8, max_length=256)
    new_password: str = Field(min_length=8, max_length=256)


# --- Two-step verification ------------------------------------------------------

MfaCode = Field(min_length=6, max_length=20, description="6 haneli kod ya da kurtarma kodu")


class MfaChallengeResponse(BaseModel):
    """Password is correct; the session opens after the second step.

    `purpose=verify`: a code is required (`POST /auth/mfa/verify`).
    `purpose=setup`: MFA is mandatory for the role and not set up; set it up first
    (`/auth/mfa/enroll/start` and `/finish`).
    """

    mfa_required: bool = True
    purpose: str
    mfa_token: str
    expires_in: int


class MfaVerifyRequest(BaseModel):
    mfa_token: str = Field(min_length=20, max_length=2000)
    code: str = MfaCode


class MfaTokenRequest(BaseModel):
    mfa_token: str = Field(min_length=20, max_length=2000)


class MfaSetupRequest(BaseModel):
    password: str = Field(min_length=8, max_length=256)


class MfaCodeRequest(BaseModel):
    code: str = MfaCode


class MfaDisableRequest(BaseModel):
    password: str = Field(min_length=8, max_length=256)
    code: str = MfaCode


class MfaSetupOut(BaseModel):
    """Secret to enter in the authenticator app: ONLY once, during setup."""

    secret: str
    otpauth_uri: str
    issuer: str
    account: str


class MfaStatusOut(BaseModel):
    enabled: bool
    enabled_at: datetime | None = None
    required: bool
    managed_by_idp: bool
    recovery_codes_remaining: int


class MfaRecoveryCodesOut(BaseModel):
    """Recovery codes appear ONLY in this response; they are not stored."""

    recovery_codes: list[str]


class MfaEnabledResponse(TokenResponse):
    """MFA turned on: other sessions were closed, this session continues with a new token."""

    recovery_codes: list[str]
