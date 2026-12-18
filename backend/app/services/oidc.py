"""Enterprise SSO: OpenID Connect, Authorization Code + PKCE.

Why this module exists
----------------------
ADR-0004 kept identity inside the application (JWT + argon2) and deliberately
left OIDC out: on a single machine with a few users, the operating cost of
Keycloak outweighed the gain. That decision was right at its own scale.

An enterprise security review, however, asks: "Is the access of an employee
who leaves closed the moment their account is disabled in the IdP?" With local
passwords the answer is no. This module turns that answer into yes. The decision
was opened in ADR-0013.

Security decisions
------------------
- **Server-side flow + PKCE.** The code exchange happens in the backend;
  the client secret never reaches the browser.
- **state and nonce are single-use.** Kept in Redis for 10 minutes and
  deleted as soon as they are read; replay does not work.
- **The ID token signature is verified with the IdP's JWKS.** iss, aud, exp and
  nonce are checked. An unsigned token or one with the "none" algorithm is rejected.
- **Platform tokens are NOT WRITTEN to the URL.** On return the UI gets a
  single-use handoff code valid for 60 seconds; the tokens are fetched with a
  separate POST. A token in the URL would end up in browser history and server logs.
- **NO automatic linking to an existing local account** (default). Someone who
  can change their e-mail in the IdP could take over a local admin account
  with the same e-mail.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import secrets
import time
from typing import Any
from urllib.parse import urlencode

import httpx
import jwt
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import AuthenticationError, ForbiddenError, ValidationError
from app.core.logging import get_logger
from app.core.security import hash_password
from app.models.identity import Role, User, UserRole

log = get_logger(__name__)

STATE_TTL_SECONDS = 600
HANDOFF_TTL_SECONDS = 60
DISCOVERY_TTL_SECONDS = 3600
ALLOWED_ALGORITHMS = ["RS256", "RS384", "RS512", "ES256", "ES384", "PS256"]

_discovery_cache: dict[str, Any] = {"at": 0.0, "doc": None}


def enabled() -> bool:
    return bool(settings.oidc_issuer and settings.oidc_client_id)


def _require_enabled() -> None:
    if not enabled():
        raise ValidationError("Single sign-on is not configured.", code="oidc_disabled")


async def discovery() -> dict[str, Any]:
    now = time.time()
    cached = _discovery_cache.get("doc")
    if cached and now - float(_discovery_cache["at"]) < DISCOVERY_TTL_SECONDS:
        return dict(cached)
    url = settings.oidc_issuer.rstrip("/") + "/.well-known/openid-configuration"
    # If the IdP is unreachable (DNS, connection, timeout) or the response is not JSON,
    # the same clear error instead of a 500: twin of the error seen live in Kaggle import.
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(url)
        doc = response.json() if response.status_code == 200 else None
    except (httpx.TransportError, ValueError) as exc:
        log.warning("oidc.discovery_unreachable", error=type(exc).__name__)
        doc = None
    if not isinstance(doc, dict):
        raise AuthenticationError(
            "The identity provider's configuration could not be read.",
            code="oidc_discovery_failed",
        )
    # The discovery document's issuer must be the SAME as the configured one:
    # otherwise another provider could present itself as this provider.
    if str(doc.get("issuer", "")).rstrip("/") != settings.oidc_issuer.rstrip("/"):
        raise AuthenticationError(
            "The identity provider's issuer does not match the configuration.",
            code="oidc_issuer_mismatch",
        )
    _discovery_cache.update({"at": now, "doc": doc})
    return dict(doc)


def _pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    )
    return verifier, challenge


async def start_login() -> str:
    """The IdP's authorization URL. state/nonce/PKCE are stored in Redis."""
    _require_enabled()
    from app.services.queue import get_redis

    doc = await discovery()
    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)
    verifier, challenge = _pkce_pair()
    redis = await get_redis()
    await redis.set(
        f"oidc:state:{state}",
        json.dumps({"nonce": nonce, "verifier": verifier}),
        ex=STATE_TTL_SECONDS,
    )
    query = urlencode(
        {
            "response_type": "code",
            "client_id": settings.oidc_client_id,
            "redirect_uri": settings.oidc_redirect_uri,
            "scope": settings.oidc_scopes,
            "state": state,
            "nonce": nonce,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
    )
    return f"{doc['authorization_endpoint']}?{query}"


async def _pop(key: str) -> str | None:
    from app.services.queue import get_redis

    redis = await get_redis()
    value = await redis.getdel(key)
    if value is None:
        return None
    return value.decode() if isinstance(value, bytes) else str(value)


async def _exchange_code(code: str, verifier: str) -> dict[str, Any]:
    doc = await discovery()
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.post(
                doc["token_endpoint"],
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": settings.oidc_redirect_uri,
                    "client_id": settings.oidc_client_id,
                    "client_secret": settings.oidc_client_secret.get_secret_value(),
                    "code_verifier": verifier,
                },
                headers={"Accept": "application/json"},
            )
        body = response.json() if response.status_code == 200 else None
        status: int | str = response.status_code
    except (httpx.TransportError, ValueError) as exc:
        body, status = None, type(exc).__name__
    if not isinstance(body, dict):
        # The IdP's error body is not logged; the user gets a generic message.
        log.warning("oidc.token_exchange_failed", status=status)
        raise AuthenticationError(
            "The identity provider did not accept the code.", code="oidc_exchange_failed"
        )
    return body


async def verify_id_token(id_token: str, *, nonce: str) -> dict[str, Any]:
    doc = await discovery()
    jwks = jwt.PyJWKClient(doc["jwks_uri"])
    try:
        # JWKS is fetched with synchronous HTTP; in a separate thread so it does
        # not block the event loop.
        signing_key = await asyncio.to_thread(jwks.get_signing_key_from_jwt, id_token)
        claims: dict[str, Any] = jwt.decode(
            id_token,
            signing_key.key,
            algorithms=ALLOWED_ALGORITHMS,
            audience=settings.oidc_client_id,
            issuer=str(doc["issuer"]),
            options={"require": ["exp", "iat", "sub", "iss", "aud"]},
        )
    except jwt.PyJWTError as exc:
        log.warning("oidc.id_token_invalid", error=type(exc).__name__)
        raise AuthenticationError(
            "The identity token could not be verified.", code="oidc_token_invalid"
        ) from exc
    if not secrets.compare_digest(str(claims.get("nonce", "")), nonce):
        raise AuthenticationError(
            "The identity token does not belong to this sign-in request.",
            code="oidc_nonce_mismatch",
        )
    return claims


def _mapped_roles(claims: dict[str, Any]) -> list[str] | None:
    """Roles the IdP states. None = the IdP SAID nothing about this.

    If the claim is configured and PRESENT in the token, the IdP is the authority:
    with no mapped group the user falls back to the default role. Previously, if
    the mapping was empty the existing roles were kept - a person removed from a
    mapped group KEPT their role.
    """
    if not settings.oidc_role_claim or settings.oidc_role_claim not in claims:
        return None
    raw = claims.get(settings.oidc_role_claim)
    values = raw if isinstance(raw, list) else [raw] if raw else []
    mapping = json.loads(settings.oidc_role_map or "{}")
    roles = sorted({mapping[v] for v in map(str, values) if v in mapping})
    return roles or [settings.oidc_default_role]


async def _set_roles(session: AsyncSession, user: User, role_names: list[str]) -> None:
    # Only global roles (built-in or custom); not a project role with the same name (`viewer`).
    roles = list(
        (
            await session.execute(
                select(Role).where(Role.scope == "global", Role.name.in_(role_names))
            )
        ).scalars()
    )
    # LAZY loading of the relationship does not work in an async session; existing
    # roles are deleted with a query.
    await session.execute(delete(UserRole).where(UserRole.user_id == user.id))
    await session.flush()
    for role in roles:
        session.add(UserRole(user_id=user.id, role_id=role.id))
    await session.flush()
    await session.refresh(user, attribute_names=["roles"])


async def resolve_user(session: AsyncSession, claims: dict[str, Any]) -> User:
    """Finds or creates the platform user from the ID token."""
    issuer = str(claims["iss"])
    subject = str(claims["sub"])
    email = str(claims.get("email") or "").strip().lower()
    if not email:
        raise AuthenticationError(
            "The identity provider did not return an email.", code="oidc_email_missing"
        )
    if claims.get("email_verified") is False:
        raise AuthenticationError(
            "The email address is not verified at the identity provider.",
            code="oidc_email_unverified",
        )
    allowed = [d.strip().lower() for d in settings.oidc_allowed_domains.split(",") if d.strip()]
    if allowed and email.rsplit("@", 1)[-1] not in allowed:
        raise ForbiddenError(
            "This domain has not been given SSO access.", code="oidc_domain_not_allowed"
        )

    user = (
        await session.execute(
            select(User).where(User.external_issuer == issuer, User.external_subject == subject)
        )
    ).scalar_one_or_none()
    mapped = _mapped_roles(claims)
    if user is None:
        existing = (
            await session.execute(select(User).where(User.email == email))
        ).scalar_one_or_none()
        if existing is not None:
            if existing.auth_provider == "local" and not settings.oidc_link_existing_accounts:
                raise ForbiddenError(
                    "A local account exists with this email; SSO does not link to it "
                    "automatically. An admin can move the account to SSO.",
                    code="oidc_local_account_exists",
                )
            existing.auth_provider = "oidc"
            existing.external_issuer = issuer
            existing.external_subject = subject
            user = existing
        else:
            user = User(
                email=email,
                # NO usable password: the hash of a random value.
                password_hash=hash_password(secrets.token_urlsafe(48)),
                display_name=str(claims.get("name") or email.split("@")[0])[:120],
                auth_provider="oidc",
                external_issuer=issuer,
                external_subject=subject,
            )
            session.add(user)
            await session.flush()
            await _set_roles(session, user, mapped or [settings.oidc_default_role])
            return user
    if not user.is_active:
        raise AuthenticationError("The account is inactive.", code="user_inactive")
    if mapped is not None and sorted(user.role_names) != mapped:
        # The IdP is the role source: a person removed from their group loses
        # the role on the next login.
        await _set_roles(session, user, mapped)
    return user


async def finish_login(code: str, state: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Callback: consumes the state, exchanges the code, verifies the ID token."""
    _require_enabled()
    stored = await _pop(f"oidc:state:{state}")
    if stored is None:
        raise AuthenticationError(
            "The sign-in request is invalid or expired; try again.", code="oidc_state_invalid"
        )
    data = json.loads(stored)
    tokens = await _exchange_code(code, data["verifier"])
    id_token = tokens.get("id_token")
    if not id_token:
        raise AuthenticationError(
            "The identity provider returned no ID token.", code="oidc_token_missing"
        )
    claims = await verify_id_token(str(id_token), nonce=data["nonce"])
    return claims, tokens


async def store_handoff(payload: dict[str, Any]) -> str:
    from app.services.queue import get_redis

    code = secrets.token_urlsafe(32)
    redis = await get_redis()
    await redis.set(f"oidc:handoff:{code}", json.dumps(payload), ex=HANDOFF_TTL_SECONDS)
    return code


async def take_handoff(code: str) -> dict[str, Any]:
    stored = await _pop(f"oidc:handoff:{code}")
    if stored is None:
        raise AuthenticationError(
            "The SSO handoff code is invalid or has already been used.",
            code="oidc_handoff_invalid",
        )
    return dict(json.loads(stored))
