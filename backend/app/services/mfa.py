"""Two-step verification: TOTP and one-time recovery codes.

Flow:

- Setup: a secret is generated and written ENCRYPTED to `mfa_pending_*`; once the
  user confirms with a code read from their app it becomes active and 10 recovery
  codes are shown ONCE (only their digests are stored).
- Login: if the password is correct a session is NOT OPENED; the second step is
  requested with a short-lived intermediate token (`create_mfa_token`). If the code
  or a recovery code is correct the session opens.
- Enforcement (`MFA_REQUIRED_ROLES`): a required user without MFA who logs in
  with a password is redirected to setup without a session; the refresh
  token is not refreshed either until setup is done.

Security rules: the same TOTP step is not accepted twice; after
`mfa_max_failed_attempts` consecutive failed attempts the second step is locked
for `mfa_lockout_minutes` (even if the password is correct); every failure and lock
is written to the audit log. SSO users are out of scope: the identity provider
handles MFA.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import secrets
import uuid
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Literal

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import totp
from app.core.config import settings
from app.core.crypto import decrypt_secret, derive_key, derive_keys, encrypt_secret
from app.core.errors import ConflictError, RateLimitedError, ValidationError
from app.db.base import utcnow
from app.models.enums import AuditResult
from app.models.identity import MfaRecoveryCode, User
from app.services.audit import AuditAction, record_audit

SECRET_PURPOSE = b"mtp.mfa-totp.v1"
RECOVERY_PURPOSE = b"mtp.mfa-recovery.v1"
RECOVERY_CODE_COUNT = 10
# No confusable characters (i, l, o, 0, 1): they are read from paper and typed.
_RECOVERY_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"
_RECOVERY_LENGTH = 10
# If setup is started and not confirmed within this time, it is restarted.
PENDING_TTL = timedelta(minutes=15)

Method = Literal["totp", "recovery"]


@dataclass(frozen=True, slots=True)
class Context:
    """Source of the request, for the audit log."""

    ip: str | None = None
    user_agent: str | None = None


# --- Policy --------------------------------------------------------------------


def is_required(user: User) -> bool:
    """Is MFA required for this user (`MFA_REQUIRED_ROLES`)."""
    if user.auth_provider != "local":
        return False
    required = settings.mfa_required_role_set
    if not required:
        return False
    return "*" in required or bool(required & set(user.role_names))


def needs_setup(user: User) -> bool:
    return is_required(user) and not user.mfa_enabled


def _require_local(user: User) -> None:
    if user.auth_provider != "local":
        raise ConflictError(
            "For a user who signs in with SSO, the identity provider runs two-step verification.",
            code="mfa_managed_by_idp",
        )


# --- Recovery codes ------------------------------------------------------------


def new_recovery_codes(count: int = RECOVERY_CODE_COUNT) -> list[str]:
    codes = []
    for _ in range(count):
        raw = "".join(secrets.choice(_RECOVERY_ALPHABET) for _ in range(_RECOVERY_LENGTH))
        codes.append(f"{raw[:5]}-{raw[5:]}")
    return codes


def _normalize_recovery(code: str) -> str:
    return code.strip().lower().replace("-", "").replace(" ", "")


def recovery_hash(code: str) -> str:
    """Keyed digest: even if the database leaks, the codes cannot be tried offline."""
    return hmac.new(
        derive_key(RECOVERY_PURPOSE), _normalize_recovery(code).encode("utf-8"), hashlib.sha256
    ).hexdigest()


def recovery_hashes(code: str) -> list[str]:
    """Digests of the code with the current and previous keys.

    A digest cannot be reversed: when the key is rotated the codes cannot be
    re-encrypted. Old codes keep working as long as the old key is accepted for
    verification; when the user regenerates their codes they move to the current key.
    """
    normalized = _normalize_recovery(code).encode("utf-8")
    return [
        hmac.new(key, normalized, hashlib.sha256).hexdigest()
        for key in derive_keys(RECOVERY_PURPOSE)
    ]


def _looks_like_recovery(code: str) -> bool:
    normalized = _normalize_recovery(code)
    return len(normalized) == _RECOVERY_LENGTH and all(
        character in _RECOVERY_ALPHABET for character in normalized
    )


async def _replace_recovery_codes(session: AsyncSession, user: User) -> list[str]:
    await session.execute(delete(MfaRecoveryCode).where(MfaRecoveryCode.user_id == user.id))
    codes = new_recovery_codes()
    session.add_all(MfaRecoveryCode(user_id=user.id, code_hash=recovery_hash(c)) for c in codes)
    await session.flush()
    return codes


async def recovery_codes_remaining(session: AsyncSession, user_id: uuid.UUID) -> int:
    return int(
        (
            await session.execute(
                select(func.count(MfaRecoveryCode.id)).where(
                    MfaRecoveryCode.user_id == user_id, MfaRecoveryCode.used_at.is_(None)
                )
            )
        ).scalar_one()
    )


async def status(session: AsyncSession, user: User) -> dict[str, Any]:
    return {
        "enabled": user.mfa_enabled,
        "enabled_at": user.mfa_enabled_at,
        "required": is_required(user),
        "managed_by_idp": user.auth_provider != "local",
        "recovery_codes_remaining": (
            await recovery_codes_remaining(session, user.id) if user.mfa_enabled else 0
        ),
    }


# --- Failed attempts and lockout -----------------------------------------------


def _check_lock(user: User) -> None:
    locked = user.mfa_locked_until
    if locked is not None and locked > utcnow():
        seconds = max(1, math.ceil((locked - utcnow()).total_seconds()))
        raise RateLimitedError(
            f"Too many wrong codes. Try again in {seconds} seconds.",
            retry_after=seconds,
            code="mfa_locked",
        )


async def _fail(session: AsyncSession, user: User, context: Context, *, stage: str) -> None:
    """Counts the failure, locks if needed; persists it and raises.

    Since the request ends with an error the session is rolled back: the counter
    and the audit record are committed FIRST (otherwise brute force would never be counted).
    """
    user.mfa_failed_count = (user.mfa_failed_count or 0) + 1
    locked = user.mfa_failed_count >= settings.mfa_max_failed_attempts
    if locked:
        user.mfa_locked_until = utcnow() + timedelta(minutes=settings.mfa_lockout_minutes)
        user.mfa_failed_count = 0
    await record_audit(
        session,
        action=AuditAction.MFA_LOCKED if locked else AuditAction.MFA_FAILED,
        result=AuditResult.DENIED,
        user_id=user.id,
        actor_email=user.email,
        object_type="user",
        object_id=user.id,
        ip=context.ip,
        user_agent=context.user_agent,
        detail={"stage": stage},
    )
    await session.commit()
    if locked:
        _check_lock(user)
    raise ValidationError("The code is wrong or has expired.", code="mfa_code_invalid")


def _succeeded(user: User) -> None:
    user.mfa_failed_count = 0
    user.mfa_locked_until = None


# --- Setup ---------------------------------------------------------------------


async def begin_setup(session: AsyncSession, user: User) -> tuple[str, str]:
    """(secret, otpauth URL). The secret is returned only in this response."""
    _require_local(user)
    if user.mfa_enabled:
        raise ConflictError("Two-step verification is already on.", code="mfa_already_enabled")
    secret = totp.new_secret()
    user.mfa_pending_secret_enc = encrypt_secret(secret, purpose=SECRET_PURPOSE)
    user.mfa_pending_at = utcnow()
    await session.flush()
    return secret, totp.provisioning_uri(secret, user.email, settings.mfa_issuer)


async def confirm_setup(
    session: AsyncSession, user: User, code: str, context: Context
) -> list[str]:
    """Confirms the pending secret with a code, enables MFA; returns the recovery codes."""
    _require_local(user)
    if user.mfa_enabled:
        raise ConflictError("Two-step verification is already on.", code="mfa_already_enabled")
    pending = decrypt_secret(user.mfa_pending_secret_enc, purpose=SECRET_PURPOSE)
    started = user.mfa_pending_at
    if pending is None or started is None or utcnow() - started > PENDING_TTL:
        raise ConflictError(
            "Setup not found or expired; start again.",
            code="mfa_setup_expired",
        )
    _check_lock(user)
    matched = totp.match(pending, code)
    if matched is None:
        await _fail(session, user, context, stage="setup")
    user.mfa_secret_enc = user.mfa_pending_secret_enc
    user.mfa_enabled_at = utcnow()
    user.mfa_last_step = matched
    user.mfa_pending_secret_enc = None
    user.mfa_pending_at = None
    _succeeded(user)
    codes = await _replace_recovery_codes(session, user)
    await record_audit(
        session,
        action=AuditAction.MFA_ENABLE,
        user_id=user.id,
        actor_email=user.email,
        object_type="user",
        object_id=user.id,
        ip=context.ip,
        user_agent=context.user_agent,
        detail={"method": "totp", "recovery_codes": len(codes)},
    )
    return codes


# --- Verification --------------------------------------------------------------


async def verify(
    session: AsyncSession, user: User, code: str, context: Context, *, stage: str = "login"
) -> Method:
    """Verifies a TOTP or recovery code; on failure counts it and raises."""
    _check_lock(user)
    secret = decrypt_secret(user.mfa_secret_enc, purpose=SECRET_PURPOSE)
    if secret is None:
        # SECRET_KEY changed: the secret cannot be decrypted. The user is not
        # considered to have locked themselves out; an admin resets the MFA.
        raise ConflictError(
            "The two-step verification secret could not be read; ask an admin to reset MFA.",
            code="mfa_secret_unreadable",
        )
    candidate = totp.normalize(code)
    if len(candidate) == totp.DIGITS and candidate.isdigit():
        matched = totp.match(secret, candidate, after_step=user.mfa_last_step)
        if matched is not None:
            user.mfa_last_step = matched
            _succeeded(user)
            await session.flush()
            return "totp"
    elif _looks_like_recovery(code):
        row = (
            await session.execute(
                select(MfaRecoveryCode)
                .where(
                    MfaRecoveryCode.user_id == user.id,
                    MfaRecoveryCode.code_hash.in_(recovery_hashes(code)),
                    MfaRecoveryCode.used_at.is_(None),
                )
                .with_for_update()
            )
        ).scalar_one_or_none()
        if row is not None:
            row.used_at = utcnow()
            _succeeded(user)
            await session.flush()
            return "recovery"
    await _fail(session, user, context, stage=stage)
    raise AssertionError("unreachable")  # pragma: no cover - _fail always raises


# --- Disable, new codes, reset -------------------------------------------------


async def _clear(session: AsyncSession, user: User) -> None:
    user.mfa_secret_enc = None
    user.mfa_enabled_at = None
    user.mfa_pending_secret_enc = None
    user.mfa_pending_at = None
    user.mfa_last_step = None
    _succeeded(user)
    await session.execute(delete(MfaRecoveryCode).where(MfaRecoveryCode.user_id == user.id))
    await session.flush()


async def disable(
    session: AsyncSession, user: User, *, password: str, code: str, context: Context
) -> None:
    """The user disables their own MFA: requires the password AND a valid code."""
    _require_local(user)
    if not user.mfa_enabled:
        raise ConflictError("Two-step verification is already off.", code="mfa_not_enabled")
    if is_required(user):
        raise ConflictError(
            "Two-step verification is required for your role; it cannot be turned off.",
            code="mfa_required_by_policy",
        )
    from app.services.auth import verify_current_password

    await verify_current_password(
        session,
        user,
        password,
        purpose="mfa_disable",
        ip=context.ip,
        user_agent=context.user_agent,
    )
    await verify(session, user, code, context, stage="disable")
    await _clear(session, user)
    await record_audit(
        session,
        action=AuditAction.MFA_DISABLE,
        user_id=user.id,
        actor_email=user.email,
        object_type="user",
        object_id=user.id,
        ip=context.ip,
        user_agent=context.user_agent,
        detail={"by": "self"},
    )


async def regenerate_recovery_codes(
    session: AsyncSession, user: User, *, code: str, context: Context
) -> list[str]:
    _require_local(user)
    if not user.mfa_enabled:
        raise ConflictError("Two-step verification is off.", code="mfa_not_enabled")
    await verify(session, user, code, context, stage="recovery_codes")
    codes = await _replace_recovery_codes(session, user)
    await record_audit(
        session,
        action=AuditAction.MFA_RECOVERY_CODES,
        user_id=user.id,
        actor_email=user.email,
        object_type="user",
        object_id=user.id,
        ip=context.ip,
        user_agent=context.user_agent,
        detail={"recovery_codes": len(codes)},
    )
    return codes


async def admin_reset(
    session: AsyncSession, target: User, *, actor: User, context: Context
) -> None:
    """An admin removes the MFA of a user who lost their device.

    All of the target's sessions are closed; on next login they set it up again
    (if required). An admin cannot remove their own MFA this way (their own
    disable flow asks for the password and a code).
    """
    from app.services.auth import revoke_sessions

    if target.id == actor.id:
        raise ConflictError(
            "Turn off your own two-step verification in Settings (password and code required).",
            code="mfa_reset_self",
        )
    if not target.mfa_enabled and target.mfa_pending_secret_enc is None:
        raise ConflictError(
            "This user does not have two-step verification.", code="mfa_not_enabled"
        )
    await _clear(session, target)
    await revoke_sessions(session, target.id)
    await record_audit(
        session,
        action=AuditAction.MFA_RESET,
        user_id=actor.id,
        actor_email=actor.email,
        object_type="user",
        object_id=target.id,
        ip=context.ip,
        user_agent=context.user_agent,
        detail={"target_email": target.email, "sessions_revoked": True},
    )
