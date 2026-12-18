"""Login, token refresh and logout flows."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from redis.exceptions import RedisError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import AuthenticationError, RateLimitedError, ValidationError
from app.core.logging import get_logger
from app.core.rate_limit import SlidingWindowLimiter, WindowDecision, hashed_key
from app.core.security import (
    create_access_token,
    create_mfa_token,
    create_refresh_token,
    decode_token,
    verify_password_async,
)
from app.db.base import utcnow
from app.models.enums import AuditResult
from app.models.identity import RefreshToken, User
from app.services import mfa
from app.services.audit import AuditAction, record_audit
from app.services.auth_provider import get_auth_provider

log = get_logger(__name__)


@dataclass(slots=True)
class TokenPair:
    access_token: str
    refresh_token: str
    user: User


@dataclass(slots=True)
class MfaChallenge:
    """Password is correct, session not opened yet: waiting for the second step (or its setup)."""

    token: str
    purpose: str
    user: User


# --- Login rate limit --------------------------------------------------------
#
# Three counters (all sliding windows, `settings.login_rate_limit_*`):
# 1. ATTEMPTS per (address, e-mail): counted atomically, reset by a successful
#    login. This is the main limit; a concurrent flood cannot pass at once either.
# 2. FAILED attempts per address: against an attacker trying many e-mails
#    (credential stuffing). Success does not reset it.
# 3. FAILED attempts per e-mail (all addresses): against an attacker who changes
#    address or sets `X-Real-IP`. Success resets it.
# If Redis is unreachable the limit is NOT APPLIED (fails open) and a warning is
# logged: local password login is emergency access, a Redis outage must not
# lock anyone out.

_RL_PREFIX = "login:rl"


@dataclass(frozen=True, slots=True)
class _LoginKeys:
    ip_email: str
    ip: str
    email: str


def _login_keys(limiter_ip: str, email: str) -> _LoginKeys:
    return _LoginKeys(
        ip_email=hashed_key(f"{_RL_PREFIX}:ipe", limiter_ip, email),
        ip=hashed_key(f"{_RL_PREFIX}:ip", limiter_ip),
        email=hashed_key(f"{_RL_PREFIX}:em", email),
    )


def _limiters() -> tuple[SlidingWindowLimiter, SlidingWindowLimiter, SlidingWindowLimiter]:
    window = settings.login_rate_limit_window_seconds
    return (
        SlidingWindowLimiter(limit=settings.login_rate_limit_per_ip_email, window_seconds=window),
        SlidingWindowLimiter(limit=settings.login_rate_limit_per_ip, window_seconds=window),
        SlidingWindowLimiter(limit=settings.login_rate_limit_per_email, window_seconds=window),
    )


async def _redis() -> Any:
    from app.services.queue import get_redis

    return await get_redis()


async def _enforce_login_rate_limit(
    session: AsyncSession,
    keys: _LoginKeys,
    *,
    email: str,
    ip: str | None,
    user_agent: str | None,
) -> None:
    per_pair, per_ip, per_email = _limiters()
    blocked: tuple[str, str, WindowDecision] | None = None
    try:
        redis = await _redis()
        for scope, limiter, key in (("ip", per_ip, keys.ip), ("email", per_email, keys.email)):
            decision = await limiter.check(redis, key)
            if not decision.allowed:
                blocked = (scope, key, decision)
                break
        if blocked is None:
            decision = await per_pair.hit(redis, keys.ip_email)
            if not decision.allowed:
                blocked = ("ip_email", keys.ip_email, decision)
        if blocked is None:
            return
        scope, key, decision = blocked
        # ONE audit record per window: if every rejected attempt were a separate
        # row, brute force would bloat the audit table.
        first = await redis.set(
            f"{_RL_PREFIX}:audited:{key}", "1", nx=True, ex=decision.retry_after_seconds
        )
    except (RedisError, OSError) as exc:
        log.warning("auth.rate_limit_unavailable", error=str(exc))
        return

    if first:
        await record_audit(
            session,
            action=AuditAction.LOGIN_RATE_LIMITED,
            result=AuditResult.DENIED,
            actor_email=email,
            ip=ip,
            user_agent=user_agent,
            detail={
                "scope": scope,
                "attempts_in_window": decision.count,
                "window_seconds": settings.login_rate_limit_window_seconds,
                "retry_after_seconds": decision.retry_after_seconds,
            },
        )
        await session.commit()
    raise RateLimitedError(
        f"Too many sign-in attempts. Try again in {decision.retry_after_seconds} seconds.",
        retry_after=decision.retry_after_seconds,
        code="login_rate_limited",
    )


async def _record_login_outcome(keys: _LoginKeys, *, success: bool) -> None:
    per_pair, per_ip, per_email = _limiters()
    try:
        redis = await _redis()
        if success:
            await per_pair.reset(redis, keys.ip_email)
            await per_email.reset(redis, keys.email)
        else:
            await per_ip.add(redis, keys.ip)
            await per_email.add(redis, keys.email)
    except (RedisError, OSError) as exc:
        log.warning("auth.rate_limit_unavailable", error=str(exc))


# --- Re-asking for the password within a session --------------------------------
#
# Changing the password and setting up/disabling two-step verification require the
# current password. The login rate limit did not cover these endpoints: with a stolen
# access token the password could be tried without limit, and failed attempts were not
# audited. The counter is per user (same limit and window as the login e-mail
# counter); the correct password resets it. If Redis is unreachable the limit is not
# applied (as at login); the audit record is still written.

_REAUTH_PREFIX = "reauth:rl"


def _reauth_limiter() -> SlidingWindowLimiter:
    return SlidingWindowLimiter(
        limit=settings.login_rate_limit_per_email,
        window_seconds=settings.login_rate_limit_window_seconds,
    )


async def verify_current_password(
    session: AsyncSession,
    user: User,
    password: str,
    *,
    purpose: str,
    ip: str | None,
    user_agent: str | None,
) -> None:
    """Verifies the session user's current password; on failure counts and records it."""
    limiter = _reauth_limiter()
    key = hashed_key(f"{_REAUTH_PREFIX}:user", str(user.id))
    redis: Any = None
    try:
        redis = await _redis()
        decision = await limiter.check(redis, key)
    except (RedisError, OSError) as exc:
        log.warning("auth.rate_limit_unavailable", error=str(exc))
        redis, decision = None, None
    if decision is not None and not decision.allowed:
        raise RateLimitedError(
            "Too many wrong password attempts. "
            f"Try again in {decision.retry_after_seconds} seconds.",
            retry_after=decision.retry_after_seconds,
            code="reauth_rate_limited",
        )
    if await verify_password_async(password, user.password_hash):
        if redis is not None:
            try:
                await limiter.reset(redis, key)
            except (RedisError, OSError) as exc:
                log.warning("auth.rate_limit_unavailable", error=str(exc))
        return
    if redis is not None:
        try:
            await limiter.add(redis, key)
        except (RedisError, OSError) as exc:
            log.warning("auth.rate_limit_unavailable", error=str(exc))
    await record_audit(
        session,
        action=AuditAction.PASSWORD_VERIFY_FAILED,
        result=AuditResult.DENIED,
        user_id=user.id,
        actor_email=user.email,
        object_type="user",
        object_id=user.id,
        ip=ip,
        user_agent=user_agent,
        detail={"purpose": purpose},
    )
    # When the request ends with an error the session is rolled back; the audit record must stay.
    await session.commit()
    raise ValidationError("The current password is wrong.", code="wrong_password")


async def login(
    session: AsyncSession,
    *,
    email: str,
    password: str,
    ip: str | None,
    user_agent: str | None,
    limiter_ip: str | None = None,
) -> TokenPair | MfaChallenge:
    keys = _login_keys(limiter_ip or ip or "unknown", email.lower().strip())
    await _enforce_login_rate_limit(session, keys, email=email, ip=ip, user_agent=user_agent)

    provider = get_auth_provider()
    principal = await provider.authenticate(session, email=email, password=password)
    if principal is None:
        await _record_login_outcome(keys, success=False)
        await record_audit(
            session,
            action=AuditAction.LOGIN_FAILED,
            result=AuditResult.DENIED,
            actor_email=email,
            ip=ip,
            user_agent=user_agent,
            detail={"reason": "invalid_credentials"},
        )
        # A rejected login attempt is written PERMANENTLY to the audit log; since the
        # request ends with an error, it is committed before the session is rolled back.
        await session.commit()
        raise AuthenticationError("Wrong email or password.", code="invalid_credentials")

    await _record_login_outcome(keys, success=True)
    user = principal.user
    # Two-step verification: the session is NOT OPENED even if the password is correct. The
    # code comes in the second step (`/auth/mfa/verify`); if required but not set up, setup first.
    if user.auth_provider == "local" and user.mfa_enabled:
        return MfaChallenge(
            token=create_mfa_token(str(user.id), purpose="verify"), purpose="verify", user=user
        )
    if mfa.needs_setup(user):
        return MfaChallenge(
            token=create_mfa_token(str(user.id), purpose="setup"), purpose="setup", user=user
        )
    return await issue_tokens(session, user, roles=principal.roles, ip=ip, user_agent=user_agent)


async def issue_tokens(
    session: AsyncSession,
    user: User,
    *,
    roles: list[str],
    ip: str | None,
    user_agent: str | None,
    method: str = "password",
    detail: dict[str, Any] | None = None,
    audit: bool = True,
) -> TokenPair:
    """Issues session tokens. Password and SSO login use the SAME path.

    If there were two separate issuing paths, one would forget to store the
    refresh token in the database and rotation/revocation would not work there.

    `audit=False`: not a login (refreshing the current session after a password
    change); the caller writes its own audit record.
    """
    user.last_login_at = utcnow()
    refresh, jti, expires_at = create_refresh_token(str(user.id))
    # `rt`: the session the access token is bound to (refresh token). When logout
    # closes that session the access token also becomes invalid at once (`session_ended`).
    access = create_access_token(str(user.id), roles=roles, extra={"rt": jti})
    session.add(
        RefreshToken(
            user_id=user.id,
            jti=jti,
            expires_at=expires_at,
            ip=ip,
            user_agent=(user_agent or "")[:400] or None,
        )
    )
    if not audit:
        return TokenPair(access_token=access, refresh_token=refresh, user=user)
    await record_audit(
        session,
        action=AuditAction.LOGIN,
        user_id=user.id,
        actor_email=user.email,
        object_type="user",
        object_id=user.id,
        ip=ip,
        user_agent=user_agent,
        detail={"method": method, **(detail or {})},
    )
    return TokenPair(access_token=access, refresh_token=refresh, user=user)


# A rotated refresh token coming back within this time is a concurrent
# refresh (two tabs), not theft.
REFRESH_RACE_SECONDS = 30


async def refresh_tokens(
    session: AsyncSession,
    *,
    refresh_token: str,
    ip: str | None,
    user_agent: str | None,
) -> TokenPair:
    payload = decode_token(refresh_token, expected_type="refresh")
    jti = str(payload.get("jti", ""))
    record = (
        await session.execute(select(RefreshToken).where(RefreshToken.jti == jti))
    ).scalar_one_or_none()
    if record is None or record.revoked_at is not None:
        if record is None or record.revoked_at is None or record.replaced_by_jti is None:
            # Unknown session, or one closed by logout/password change: it is only
            # rejected. Treating this as theft would close the new session of a
            # user who changed their password because of an old tab on another
            # device.
            raise AuthenticationError(
                "The session was ended. Sign in again.", code="session_revoked"
            )
        if (utcnow() - record.revoked_at).total_seconds() < REFRESH_RACE_SECONDS:
            # Two tabs of the same browser refreshed at the same time: the second
            # sends the token that was just rotated. Not treated as theft (all
            # sessions would be closed); it is only rejected. The UI uses the new
            # token saved by the other tab. Since the token is already rotated,
            # the rejected side gains nothing.
            raise AuthenticationError(
                "The session was refreshed in another tab.", code="refresh_race"
            )
        # A token that was already replaced (rotated) was reused: it may be stolen.
        # ALL of the user's sessions are closed (refresh tokens and issued access
        # tokens). The request will end with an error and `get_db` will roll back:
        # the revocation is written permanently BEFORE the error. It used to be
        # rolled back and the stolen session stayed open.
        if record is not None:
            await revoke_sessions(session, record.user_id)
            await record_audit(
                session,
                action=AuditAction.REFRESH_REUSED,
                result=AuditResult.DENIED,
                user_id=record.user_id,
                object_type="user",
                object_id=record.user_id,
                ip=ip,
                user_agent=user_agent,
            )
            await session.commit()
        raise AuthenticationError("The session is invalid. Sign in again.", code="refresh_reused")

    user = (
        await session.execute(select(User).where(User.id == record.user_id))
    ).scalar_one_or_none()
    if user is None or not user.is_active:
        raise AuthenticationError("The user is inactive.", code="user_inactive")
    # MFA has become required for their role (policy turned on later) and they have
    # not set it up: the session is not refreshed; setup is required at the next login.
    if mfa.needs_setup(user):
        raise AuthenticationError(
            "Two-step verification is required. Sign in again and set it up.",
            code="mfa_setup_required",
        )

    new_refresh, new_jti, expires_at = create_refresh_token(str(user.id))
    record.revoked_at = utcnow()
    record.replaced_by_jti = new_jti
    session.add(
        RefreshToken(
            user_id=user.id,
            jti=new_jti,
            expires_at=expires_at,
            ip=ip,
            user_agent=(user_agent or "")[:400] or None,
        )
    )
    access = create_access_token(str(user.id), roles=user.role_names, extra={"rt": new_jti})
    await record_audit(
        session,
        action=AuditAction.TOKEN_REFRESH,
        user_id=user.id,
        actor_email=user.email,
        ip=ip,
        user_agent=user_agent,
    )
    return TokenPair(access_token=access, refresh_token=new_refresh, user=user)


# An access token's session is at the end of a chain rotated by refreshes;
# within the access token's lifetime (ACCESS_TOKEN_TTL_MINUTES) the chain
# does not pass more than a few links.
SESSION_CHAIN_MAX = 8


async def session_ended(session: AsyncSession, jti: str) -> bool:
    """Has the session the access token is bound to been closed (logout, password change)?

    When the refresh token is rotated (`replaced_by_jti`) the session continues
    with the new one; if the end of the chain was revoked without a replacement,
    the session has ended. Logout used to revoke only the refresh token; the
    access token kept working until it expired (30 min).
    """
    for _ in range(SESSION_CHAIN_MAX):
        row = (
            await session.execute(
                select(RefreshToken.revoked_at, RefreshToken.replaced_by_jti).where(
                    RefreshToken.jti == jti
                )
            )
        ).one_or_none()
        if row is None or row.revoked_at is None:
            return False
        if not row.replaced_by_jti:
            return True
        jti = row.replaced_by_jti
    return False


async def logout(
    session: AsyncSession,
    *,
    refresh_token: str | None,
    user: User,
    ip: str | None,
    user_agent: str | None,
    session_jti: str | None = None,
) -> None:
    """Closes this session: the refresh token and its access token become invalid.

    If the refresh token in the body belongs to the caller, that session is
    closed; otherwise (lost, someone else's) the session (`rt`) of the access
    token making the request is closed.
    """
    body_jti = ""
    if refresh_token:
        try:
            payload = decode_token(refresh_token, expected_type="refresh")
        except AuthenticationError:
            payload = {}
        body_jti = str(payload.get("jti", ""))
    for jti in (body_jti, session_jti or ""):
        if not jti:
            continue
        record = (
            await session.execute(select(RefreshToken).where(RefreshToken.jti == jti))
        ).scalar_one_or_none()
        # Only the caller's session: the owner used to be ignored, and another
        # user's session could be closed with their token.
        if record is None or record.user_id != user.id:
            continue
        if record.revoked_at is None:
            record.revoked_at = utcnow()
        break
    await record_audit(
        session,
        action=AuditAction.LOGOUT,
        user_id=user.id,
        actor_email=user.email,
        ip=ip,
        user_agent=user_agent,
    )


async def revoke_sessions(session: AsyncSession, user_id: uuid.UUID) -> None:
    """Closes all of the user's sessions.

    Refresh tokens are revoked and `sessions_revoked_at` is stamped: access
    tokens issued before this moment are also rejected
    (`api/deps.get_current_user`). Revoking only refresh tokens would leave a
    compromised access token valid for 30 more minutes. API tokens are separate
    identities; they are revoked from the settings.
    """
    now = utcnow()
    rows = (
        await session.execute(
            select(RefreshToken).where(
                RefreshToken.user_id == user_id, RefreshToken.revoked_at.is_(None)
            )
        )
    ).scalars()
    for row in rows:
        row.revoked_at = now
    user = await session.get(User, user_id)
    if user is not None:
        user.sessions_revoked_at = now
    await session.flush()
