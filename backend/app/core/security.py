"""Password hashing and JWT creation/verification.

In-app JWT is used instead of Keycloak (ADR-0004). Authentication logic is
abstracted behind the `AuthProvider` interface; in this version the only
implementation is `LocalAuthProvider` (see `app/services/auth_provider.py`).
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from app.core.config import settings
from app.core.errors import AuthenticationError

TokenType = Literal["access", "refresh", "job", "mfa"]

# Reasonable cost parameters for a home machine with 8 GB of RAM.
_hasher = PasswordHasher(time_cost=2, memory_cost=64 * 1024, parallelism=2)

# argon2 is deliberately SLOW and memory hungry (~30-60 ms, 64 MB).
# Called directly in an async handler it blocked the event loop: during 40
# concurrent failed logins /health waited 2.1 s. Verification runs in this
# separate, SMALL pool: the event loop stays free, the number of concurrent
# argon2 runs (and their memory, 4 x 64 MB) is bounded; the rest wait in the pool queue.
_ARGON2_WORKERS = 4
_argon2_pool = ThreadPoolExecutor(max_workers=_ARGON2_WORKERS, thread_name_prefix="argon2")

_dummy_hash: str | None = None
_dummy_lock = threading.Lock()


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        _hasher.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False
    return True


def _timing_dummy_hash() -> str:
    """Fixed hash to verify against for a non-existent user (created once).

    Each request used to run `hash_password + verify` (TWO argon2 runs); an
    existing user had a single argon2. The time difference (65 ms / 34 ms)
    revealed whether the email was registered. A SINGLE verification against
    one hash made with the same parameters makes both paths equal.
    """
    global _dummy_hash
    if _dummy_hash is None:
        with _dummy_lock:
            if _dummy_hash is None:
                _dummy_hash = _hasher.hash(uuid.uuid4().hex)
    return _dummy_hash


def verify_dummy_password(password: str) -> bool:
    """Timing equalizer: takes as long as a real verification, always False."""
    verify_password(password, _timing_dummy_hash())
    return False


async def verify_password_async(password: str, password_hash: str | None) -> bool:
    """Version of `verify_password` that does not block the event loop.

    If `password_hash` is None (no user, inactive, SSO) it verifies against the
    dummy hash at the same cost and returns False.
    """
    loop = asyncio.get_running_loop()
    if password_hash is None:
        return await loop.run_in_executor(_argon2_pool, verify_dummy_password, password)
    return await loop.run_in_executor(_argon2_pool, verify_password, password, password_hash)


async def hash_password_async(password: str) -> str:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_argon2_pool, hash_password, password)


def needs_rehash(password_hash: str) -> bool:
    try:
        return _hasher.check_needs_rehash(password_hash)
    except InvalidHashError:
        return True


def signing_keys(token_type: str) -> list[str]:
    """Token signing keys: the current one first (signs), then the accepted ones.

    Session and job tokens are signed with SEPARATE subkeys derived from
    `SECRET_KEY` with HKDF; both used to be signed with the raw `SECRET_KEY`.
    `SECRET_KEY_PREVIOUS` keeps old sessions valid for a while during rotation;
    `accept_legacy_token_signatures` accepts tokens signed with the raw key
    during the transition (including tokens of running jobs).
    """
    from app.core.crypto import hkdf

    kind = "job" if token_type == "job" else "session"  # noqa: S105 - token type, not a secret
    masters = [
        value
        for value in (
            settings.secret_key.get_secret_value(),
            settings.secret_key_previous.get_secret_value(),
        )
        if value
    ]
    keys = [hkdf(master.encode("utf-8"), f"mtp.jwt.{kind}.v1".encode()).hex() for master in masters]
    if settings.accept_legacy_token_signatures:
        keys += masters
    return keys


def _encode(payload: dict[str, Any]) -> str:
    return jwt.encode(
        payload,
        signing_keys(str(payload.get("type", "")))[0],
        algorithm=settings.jwt_algorithm,
    )


def create_access_token(
    subject: str, *, roles: list[str], extra: dict[str, Any] | None = None
) -> str:
    now = datetime.now(UTC)
    payload: dict[str, Any] = {
        "sub": subject,
        "type": "access",
        "roles": roles,
        "iat": int(now.timestamp()),
        # Issue time in milliseconds: when sessions are closed (password
        # change), tokens issued before and after in the same second can be
        # told apart (`issued_before`). `iat` is in seconds.
        "iat_ms": int(now.timestamp() * 1000),
        "exp": int((now + timedelta(minutes=settings.access_token_ttl_minutes)).timestamp()),
        "jti": uuid.uuid4().hex,
    }
    if extra:
        payload.update(extra)
    return _encode(payload)


def issued_before(payload: dict[str, Any], moment: datetime) -> bool:
    """Whether the access token was issued before `moment`.

    Without `iat_ms` (old token) the `iat` in seconds is used and the fraction is
    treated as dropped: an old token issued in that same second is also rejected.
    """
    issued_ms = payload.get("iat_ms")
    if issued_ms is None:
        issued_ms = int(payload.get("iat", 0)) * 1000
    return int(issued_ms) < int(moment.timestamp() * 1000)


def create_refresh_token(subject: str) -> tuple[str, str, datetime]:
    """Return (token, jti, expires_at). The jti is stored in the DB, for rotation."""
    now = datetime.now(UTC)
    expires_at = now + timedelta(days=settings.refresh_token_ttl_days)
    jti = uuid.uuid4().hex
    token = _encode(
        {
            "sub": subject,
            "type": "refresh",
            "iat": int(now.timestamp()),
            "exp": int(expires_at.timestamp()),
            "jti": jti,
        }
    )
    return token, jti, expires_at


def create_job_token(job_id: str, run_id: str) -> str:
    """Token that lets a training container write events only to its own run
    (Section 6.1). Its lifetime is at least the job timeout
    (`settings.job_token_ttl`): the container cannot refresh its token."""
    now = datetime.now(UTC)
    return _encode(
        {
            "sub": f"job:{job_id}",
            "type": "job",
            "job_id": job_id,
            "run_id": run_id,
            "iat": int(now.timestamp()),
            "exp": int((now + settings.job_token_ttl).timestamp()),
            "jti": uuid.uuid4().hex,
        }
    )


def create_mfa_token(subject: str, *, purpose: Literal["verify", "setup"]) -> str:
    """Password verified, second step pending: short-lived intermediate token.

    It is NOT a session (not accepted as an access token): it is valid only for
    `/auth/mfa/verify` (code) or the mandatory setup endpoints (`setup`).
    """
    now = datetime.now(UTC)
    return _encode(
        {
            "sub": subject,
            "type": "mfa",
            "purpose": purpose,
            "iat": int(now.timestamp()),
            "iat_ms": int(now.timestamp() * 1000),
            "exp": int((now + timedelta(minutes=settings.mfa_challenge_ttl_minutes)).timestamp()),
            "jti": uuid.uuid4().hex,
        }
    )


def decode_token(token: str, *, expected_type: TokenType) -> dict[str, Any]:
    payload: dict[str, Any] | None = None
    for key in signing_keys(expected_type):
        try:
            payload = jwt.decode(token, key, algorithms=[settings.jwt_algorithm])
            break
        except jwt.InvalidSignatureError:
            # It may be signed with another (previous or transition) key.
            continue
        except jwt.ExpiredSignatureError as exc:
            # Raised AFTER the signature is verified: the token is ours and has expired.
            raise AuthenticationError("Oturum suresi doldu.", code="token_expired") from exc
        except jwt.InvalidTokenError as exc:
            raise AuthenticationError("Gecersiz kimlik bilgisi.", code="invalid_token") from exc
    if payload is None:
        raise AuthenticationError("Gecersiz kimlik bilgisi.", code="invalid_token")

    if payload.get("type") != expected_type:
        raise AuthenticationError("Gecersiz token tipi.", code="invalid_token_type")
    return payload
