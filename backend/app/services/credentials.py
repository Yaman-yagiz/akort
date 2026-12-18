"""Management of credentials entered by the user.

Why this module exists: the Hugging Face token is a USER secret, not a
deployment secret. It must not come embedded in the repo or the image; it is
personal, rotates and gets revoked. So it is entered from the UI, stored
encrypted (`app.core.crypto`) and passed only to the training/export container
as an environment variable.

The invariant rule of the contract applies here too (Section 0.2): the token's
PLAIN TEXT never appears in any API response or any log line. Only "is it set",
"when", "by whom" and a masked hint go out.

Priority order:
  1. The encrypted value in the database, entered from the UI (`managed`).
  2. The `HF_TOKEN` environment variable — a deliberate fallback for CI and
     headless installs; empty by default.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.crypto import decrypt_secret, encrypt_secret, secret_hint
from app.core.errors import ValidationError
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.session import session_scope
from app.models.identity import SecretReference

log = get_logger(__name__)

HF_TOKEN_SECRET = "hf_token"  # noqa: S105 - secret name, not the secret itself
# A SEPARATE, write-enabled token for publishing to the Hub (P8). Given only to the
# HF Hub export job; training/evaluation containers never see it.
HF_PUBLISH_TOKEN_SECRET = "hf_publish_token"  # noqa: S105 - secret name
KAGGLE_TOKEN_SECRET = "kaggle_token"  # noqa: S105 - secret name, not the secret itself

# Hugging Face tokens start with the `hf_` prefix and are at least ~30 characters.
# This check catches a wrong paste (e.g. a password or URL) early; checking
# validity with HF needs network access and is not done here.
_HF_PREFIX = "hf_"
_HF_MIN_LENGTH = 20

# Kaggle API tokens have no common prefix (old `kaggle.json` keys are plain
# hex, new ones start with `KGAT_`). So only obvious mistakes are caught:
# empty value and whitespace characters.
_KAGGLE_MIN_LENGTH = 16

CredentialSource = Literal["managed", "env", "none"]


@dataclass(slots=True)
class CredentialStatus:
    """The externally exposable state of a secret. The value is NEVER here."""

    name: str
    configured: bool
    source: CredentialSource
    hint: str | None = None
    description: str | None = None
    env_var: str | None = None
    rotated_at: datetime | None = None
    rotated_by_email: str | None = None
    editable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "configured": self.configured,
            "source": self.source,
            "hint": self.hint,
            "description": self.description,
            "env_var": self.env_var,
            "rotated_at": self.rotated_at,
            "rotated_by_email": self.rotated_by_email,
            "editable": self.editable,
        }


async def _row(session: AsyncSession, name: str) -> SecretReference | None:
    return (
        await session.execute(select(SecretReference).where(SecretReference.name == name))
    ).scalar_one_or_none()


def _env_fallback(name: str) -> str | None:
    if name == HF_TOKEN_SECRET and settings.hf_token is not None:
        value = settings.hf_token.get_secret_value().strip()
        return value or None
    return None


async def read_secret(session: AsyncSession, name: str) -> str | None:
    """Returns the secret's PLAIN TEXT. For server-internal use only."""
    row = await _row(session, name)
    if row is not None and row.ciphertext:
        value = decrypt_secret(row.ciphertext)
        if value:
            return value
        # SECRET_KEY may have changed: the record exists but cannot be decrypted.
        log.warning("credentials.undecryptable", secret=name)
    return _env_fallback(name)


async def get_hf_token() -> str | None:
    """Called when training/export starts; opens its own session."""
    async with session_scope() as session:
        return await read_secret(session, HF_TOKEN_SECRET)


async def get_hf_publish_token() -> str | None:
    """For the Hub publish job. Does NOT FALL BACK to the download token: publishing
    explicitly needs a separate write token (so the download token can stay read-only)."""
    async with session_scope() as session:
        return await read_secret(session, HF_PUBLISH_TOKEN_SECRET)


async def hf_publish_token_configured() -> bool:
    return await get_hf_publish_token() is not None


async def hf_token_for(access: str) -> str | None:
    """Token to give to the job process (`services/hf_access`): none/download/publish."""
    if access == "download":
        return await get_hf_token()
    if access == "publish":
        return await get_hf_publish_token()
    return None


# --- Token permission (read from the Hub, without showing the value) ----------

TokenScope = Literal["read", "write"]
_SCOPE_TTL_SECONDS = 600.0
_scope_cache: dict[str, tuple[float, TokenScope | None]] = {}


def scope_from_whoami(payload: dict[str, Any]) -> TokenScope | None:
    """From the `/api/whoami-v2` response: can the token write to repos?

    A classic token has `role` read/write; a fine-grained token lists its
    permissions, repo write is `repo.write` / `repo.content.write`.
    """
    access = ((payload.get("auth") or {}).get("accessToken")) or {}
    role = access.get("role")
    if role == "read":
        return "read"
    if role == "write":
        return "write"
    if role == "fineGrained":
        granted = access.get("fineGrained") or {}
        permissions: list[str] = list(granted.get("global") or [])
        for scoped in granted.get("scoped") or []:
            permissions.extend(scoped.get("permissions") or [])
        writes = any(p.startswith("repo.") and p.endswith(".write") for p in permissions)
        return "write" if writes else "read"
    return None


def remember_token_scope(token: str, scope: TokenScope | None) -> None:
    """Writes a test's fresh result to the permission cache (the panel badge updates at once)."""
    import hashlib
    import time

    key = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
    _scope_cache[key] = (time.monotonic(), scope)


async def hf_token_scope(token: str | None) -> TokenScope | None:
    """The token's permission; None if the Hub is unreachable. The result is kept for 10 min."""
    import asyncio
    import hashlib
    import time

    if not token:
        return None
    key = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
    now = time.monotonic()
    cached = _scope_cache.get(key)
    if cached is not None and now - cached[0] < _SCOPE_TTL_SECONDS:
        return cached[1]

    def _whoami() -> dict[str, Any] | None:
        from huggingface_hub import HfApi

        try:
            return dict(HfApi().whoami(token=token))
        except Exception:  # network error or invalid token: permission unknown
            return None

    payload = await asyncio.to_thread(_whoami)
    scope = scope_from_whoami(payload) if payload else None
    _scope_cache[key] = (now, scope)
    return scope


async def get_kaggle_token() -> str | None:
    """Called by the Kaggle import job. Public datasets download without a token."""
    async with session_scope() as session:
        return await read_secret(session, KAGGLE_TOKEN_SECRET)


async def hf_token_configured() -> bool:
    return await get_hf_token() is not None


async def status(session: AsyncSession, name: str) -> CredentialStatus:
    row = await _row(session, name)
    description = row.description if row else None
    env_var = row.env_var if row else None

    if row is not None and row.ciphertext and decrypt_secret(row.ciphertext):
        email: str | None = None
        if row.rotated_by_id is not None:
            from app.models.identity import User

            email = (
                await session.execute(select(User.email).where(User.id == row.rotated_by_id))
            ).scalar_one_or_none()
        return CredentialStatus(
            name=name,
            configured=True,
            source="managed",
            hint=row.hint,
            description=description,
            env_var=env_var,
            rotated_at=row.rotated_at,
            rotated_by_email=email,
        )

    env_value = _env_fallback(name)
    if env_value:
        return CredentialStatus(
            name=name,
            configured=True,
            source="env",
            hint=secret_hint(env_value),
            description=description,
            env_var=env_var,
        )

    return CredentialStatus(
        name=name,
        configured=False,
        source="none",
        description=description,
        env_var=env_var,
    )


def validate_kaggle_token(value: str) -> str:
    """Format check. The prefix is not required; see `_KAGGLE_MIN_LENGTH`."""
    token = value.strip()
    if not token:
        raise ValidationError("The token must not be empty.", code="empty_token")
    if any(character.isspace() for character in token):
        raise ValidationError("The token must not contain whitespace.", code="invalid_token_format")
    if len(token) < _KAGGLE_MIN_LENGTH:
        raise ValidationError(
            "The token is shorter than expected; it may have been copied incompletely.",
            code="invalid_token_format",
        )
    return token


def validate_hf_token(value: str) -> str:
    """Format check. Does not verify validity; only catches obvious mistakes."""
    token = value.strip()
    if not token:
        raise ValidationError("The token must not be empty.", code="empty_token")
    if any(character.isspace() for character in token):
        raise ValidationError(
            "The token must not contain whitespace. Extra characters may have been "
            "copied along with it.",
            code="invalid_token_format",
        )
    if len(token) < _HF_MIN_LENGTH:
        raise ValidationError(
            "The token is shorter than expected; it may have been copied incompletely.",
            code="invalid_token_format",
        )
    if not token.startswith(_HF_PREFIX):
        raise ValidationError(
            "Hugging Face access tokens start with 'hf_'.",
            code="invalid_token_format",
        )
    return token


async def set_secret(
    session: AsyncSession,
    name: str,
    value: str,
    *,
    actor_id: uuid.UUID | None,
) -> CredentialStatus:
    """Writes the encrypted form of the secret. The plain text is never logged anywhere."""
    validators = {
        HF_TOKEN_SECRET: validate_hf_token,
        HF_PUBLISH_TOKEN_SECRET: validate_hf_token,
        KAGGLE_TOKEN_SECRET: validate_kaggle_token,
    }
    token = validators.get(name, lambda raw: raw.strip())(value)

    row = await _row(session, name)
    if row is None:
        row = SecretReference(
            name=name,
            provider="managed",
            # The environment variable fallback exists only for the download token (HF_TOKEN);
            # showing a fallback that does not exist would mislead.
            env_var=name.upper() if name == HF_TOKEN_SECRET else None,
            description=None,
        )
        session.add(row)

    row.provider = "managed"
    row.ciphertext = encrypt_secret(token)
    row.hint = secret_hint(token)
    row.rotated_at = utcnow()
    row.rotated_by_id = actor_id
    await session.flush()
    log.info("credentials.updated", secret=name)
    return await status(session, name)


async def clear_secret(
    session: AsyncSession, name: str, *, actor_id: uuid.UUID | None
) -> CredentialStatus:
    """Deletes the stored value. If there is an env fallback, the source falls back to it."""
    row = await _row(session, name)
    if row is not None:
        row.ciphertext = None
        row.hint = None
        row.provider = "env"
        row.rotated_at = utcnow()
        row.rotated_by_id = actor_id
        await session.flush()
    log.info("credentials.cleared", secret=name)
    return await status(session, name)
