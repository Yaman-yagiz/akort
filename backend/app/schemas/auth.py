"""Kimlik dogrulama semalari."""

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
    # `local` (parola) ya da `oidc` (SSO; MFA'yi kimlik saglayici yurutur).
    auth_provider: str = "local"
    mfa_enabled: bool = False


class UserPermissions(BaseModel):
    """Oturumdaki kullanicinin etkin yetkileri (app/core/permissions.py)."""

    # Kuresel yetkiler.
    global_: list[str] = Field(default_factory=list, alias="global")
    # Butun projelerde gecerli proje yetkileri (yonetici, denetci).
    all_projects: list[str] = Field(default_factory=list)
    # Proje kimligi -> o projedeki yetkiler.
    projects: dict[str, list[str]] = Field(default_factory=dict)
    # Salt okunur hesap: proje rolunden bagimsiz yazamaz.
    read_only: bool = False

    model_config = {"populate_by_name": True}


class MeOut(UserOut):
    permissions: UserPermissions
    # Proje kimligi -> uyelik rolu (sahip, bakimci, katkici, onaylayici, izleyici, ozel).
    project_roles: dict[str, str] = Field(default_factory=dict)


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"  # noqa: S105 - sir degil, OAuth2 token tipi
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


# --- Iki adimli dogrulama -------------------------------------------------------

MfaCode = Field(min_length=6, max_length=20, description="6 haneli kod ya da kurtarma kodu")


class MfaChallengeResponse(BaseModel):
    """Parola dogru; oturum ikinci adimdan sonra acilir.

    `purpose=verify`: kod istenir (`POST /auth/mfa/verify`).
    `purpose=setup`: rol icin MFA zorunlu ve kurulmamis; once kurulur
    (`/auth/mfa/enroll/start` ve `/finish`).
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
    """Kimlik dogrulayici uygulamaya girilecek sir: YALNIZCA kurulumda bir kez."""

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
    """Kurtarma kodlari YALNIZCA bu yanitta gorunur; saklanmaz."""

    recovery_codes: list[str]


class MfaEnabledResponse(TokenResponse):
    """MFA acildi: diger oturumlar kapandi, bu oturum yeni belirtecle surer."""

    recovery_codes: list[str]
