"""Scoped API tokens: for CI, scripts and integrations.

Why this module exists
----------------------
The only credential was the user JWT: expires in 30 minutes, fully privileged,
tied to a browser session. For a CI pipeline to "start training, read the
result", one had to either write a human's password into the script or renew
the token every 30 minutes. Both are bad.

Three rules
-----------
1. **The token is not stored.** Only its SHA-256 digest is kept; the token is
   shown ONCE when it is created. Even if the database leaks, the tokens
   cannot be used.
2. **Scope starts closed.** A token can only do what it is explicitly granted.
   A write request with a token to an endpoint whose scope is not defined
   (including a newly added router) is REJECTED: a door left open is a
   recurring class of bug in this repo.
3. **A token is never an admin.** Even an admin user's token cannot perform
   admin operations; token, user and secret management cannot be done with a
   token. The damage from a leaked token stays limited.
"""

from __future__ import annotations

import hashlib
import secrets
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import AuthenticationError, ForbiddenError, ValidationError
from app.models.enterprise import ApiToken

TOKEN_PREFIX = "akt_"  # noqa: S105 - format prefix, not a secret
# Tokens created before the rename (DaVinci -> Akort) start with `dvt_`. They are
# looked up by the hash of the whole token, so they keep working until they expire.
LEGACY_TOKEN_PREFIXES = ("dvt_",)
MAX_LIFETIME_DAYS = 365
DEFAULT_LIFETIME_DAYS = 90
MAX_TOKENS_PER_USER = 25

READ = "read"
DATASETS_WRITE = "datasets:write"
TRAINING_WRITE = "training:write"
MODELS_WRITE = "models:write"

SCOPES: dict[str, str] = {
    READ: "Read: projects, datasets, runs, evaluations, models.",
    DATASETS_WRITE: "Dataset upload, validation, datasheet and labeling.",
    TRAINING_WRITE: (
        "Start/cancel training, sweep, evaluation, RAG and inference session jobs; "
        "OpenAI-compatible chat with a session."
    ),
    MODELS_WRITE: "Model version status, declarations and export.",
}

# WRITE scope by route tag. A tag not listed here has NO write access with
# a token (starts closed). `tests/test_api_tokens.py` checks that every
# router tag is in one of these three sets: if a new router is added and
# not classified, the test fails.
WRITE_SCOPE_BY_TAG: dict[str, str] = {
    "datasets": DATASETS_WRITE,
    "labeling": DATASETS_WRITE,
    "training": TRAINING_WRITE,
    "evaluations": TRAINING_WRITE,
    "rag": TRAINING_WRITE,
    # Session start/stop and OpenAI-compatible chat (POST) share the same scope.
    "inference": TRAINING_WRITE,
    "models": MODELS_WRITE,
    "exports": MODELS_WRITE,
}

# Tags that can be READ with the `read` scope but not written with a token.
READ_ONLY_TAGS = frozenset(
    {"projects", "dashboard", "base-models", "hardware", "infrastructure", "health", "views"}
)

# Tags that can NEVER be reached with a token: identity, user, secret, audit,
# approval, webhook and the container->platform event endpoint (`internal`,
# protected by its own job token). A leaked token cannot touch these.
TOKEN_FORBIDDEN_TAGS = frozenset(
    {
        "auth",
        "users",
        "credentials",
        "audit",
        "stream",
        "approvals",
        "governance",
        "internal",
        "webhooks",
    }
)

READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def looks_like_token(value: str) -> bool:
    return value.startswith((TOKEN_PREFIX, *LEGACY_TOKEN_PREFIXES))


def validate_scopes(scopes: list[str]) -> list[str]:
    unknown = sorted(set(scopes) - set(SCOPES))
    if unknown:
        raise ValidationError(
            f"Unknown scope: {', '.join(unknown)}.",
            code="unknown_token_scope",
            detail={"allowed": sorted(SCOPES)},
        )
    if not scopes:
        raise ValidationError("Select at least one scope.", code="token_scope_required")
    return sorted(set(scopes))


async def create(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    name: str,
    scopes: list[str],
    lifetime_days: int = DEFAULT_LIFETIME_DAYS,
) -> tuple[ApiToken, str]:
    """Creates a token. The second value is the token ITSELF and is never shown again."""
    if not 1 <= lifetime_days <= MAX_LIFETIME_DAYS:
        # No tokens without expiry: a forgotten token would stay valid forever.
        raise ValidationError(
            f"Lifetime must be between 1 and {MAX_LIFETIME_DAYS} days.",
            code="token_lifetime_invalid",
        )
    active = [
        token
        for token in (
            await session.execute(
                select(ApiToken).where(ApiToken.user_id == user_id, ApiToken.revoked_at.is_(None))
            )
        ).scalars()
        if token.expires_at > datetime.now(UTC)
    ]
    if len(active) >= MAX_TOKENS_PER_USER:
        raise ValidationError(
            f"At most {MAX_TOKENS_PER_USER} active tokens are allowed.", code="too_many_tokens"
        )

    secret = secrets.token_urlsafe(32)
    short = secrets.token_hex(4)
    raw = f"{TOKEN_PREFIX}{short}_{secret}"
    token = ApiToken(
        user_id=user_id,
        name=name.strip(),
        prefix=f"{TOKEN_PREFIX}{short}",
        token_hash=_hash(raw),
        scopes=validate_scopes(scopes),
        expires_at=datetime.now(UTC) + timedelta(days=lifetime_days),
    )
    session.add(token)
    await session.flush()
    return token, raw


async def resolve(session: AsyncSession, raw: str) -> ApiToken:
    """Resolves a raw token to its record; if invalid, says why it is invalid."""
    token = (
        await session.execute(select(ApiToken).where(ApiToken.token_hash == _hash(raw)))
    ).scalar_one_or_none()
    if token is None:
        raise AuthenticationError("Invalid API token.", code="invalid_api_token")
    if token.revoked_at is not None:
        raise AuthenticationError("This API token has been revoked.", code="api_token_revoked")
    if token.expires_at <= datetime.now(UTC):
        raise AuthenticationError("This API token has expired.", code="api_token_expired")
    token.last_used_at = datetime.now(UTC)
    return token


def required_scope(method: str, tags: list[str]) -> str | None:
    """Scope required for this request. None = CANNOT be done with a token."""
    tag_set = set(tags)
    if tag_set & TOKEN_FORBIDDEN_TAGS:
        return None
    known = tag_set & (set(WRITE_SCOPE_BY_TAG) | READ_ONLY_TAGS)
    if not known:
        # Unclassified tag: starts closed.
        return None
    if method.upper() in READ_METHODS:
        return READ
    for tag in tags:
        if tag in WRITE_SCOPE_BY_TAG:
            return WRITE_SCOPE_BY_TAG[tag]
    return None


def authorize(token: ApiToken, *, method: str, tags: list[str]) -> None:
    needed = required_scope(method, tags)
    if needed is None:
        raise ForbiddenError(
            "This action cannot be done with an API token; sign in to do it.",
            code="api_token_not_allowed",
            detail={"tags": sorted(tags)},
        )
    if needed not in (token.scopes or []):
        raise ForbiddenError(
            f"The token does not have the '{needed}' scope.",
            code="api_token_scope_missing",
            detail={"required": needed, "granted": list(token.scopes or [])},
        )


# Permission resource -> token write scope (RBAC; app/core/permissions.py). Write
# permission on a resource not listed here (user, role, secret, membership,
# project management) CANNOT be used with a token.
WRITE_SCOPE_BY_RESOURCE: dict[str, str] = {
    "dataset": DATASETS_WRITE,
    "labeling": DATASETS_WRITE,
    "training": TRAINING_WRITE,
    "evaluation": TRAINING_WRITE,
    "rag": TRAINING_WRITE,
    "inference": TRAINING_WRITE,
    "model": MODELS_WRITE,
    "export": MODELS_WRITE,
}


def scope_for_permission(code: str) -> str | None:
    """Token scope of this permission. None = cannot be used with a token."""
    from app.core.permissions import BY_CODE

    permission = BY_CODE.get(code)
    if permission is None:
        return None
    if permission.read:
        return READ
    return WRITE_SCOPE_BY_RESOURCE.get(code.split(":", 1)[0])


def authorize_permission(scopes: list[str], code: str) -> None:
    """Is the route permission in the token's scope? (Besides the tag check; same closed rule.)"""
    needed = scope_for_permission(code)
    if needed is None:
        raise ForbiddenError(
            "This action cannot be done with an API token; sign in to do it.",
            code="api_token_not_allowed",
            detail={"permission": code},
        )
    if needed not in scopes:
        raise ForbiddenError(
            f"The token does not have the '{needed}' scope.",
            code="api_token_scope_missing",
            detail={"required": needed, "granted": list(scopes), "permission": code},
        )


def describe(token: ApiToken) -> dict[str, Any]:
    """For listings: the token itself is NEVER returned."""
    now = datetime.now(UTC)
    return {
        "id": str(token.id),
        "name": token.name,
        "prefix": token.prefix,
        "scopes": list(token.scopes or []),
        "created_at": token.created_at.isoformat() if token.created_at else None,
        "expires_at": token.expires_at.isoformat(),
        "last_used_at": token.last_used_at.isoformat() if token.last_used_at else None,
        "revoked_at": token.revoked_at.isoformat() if token.revoked_at else None,
        "active": token.revoked_at is None and token.expires_at > now,
    }
