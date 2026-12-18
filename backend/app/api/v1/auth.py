"""Authentication endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    client_ip,
    rate_limit_ip,
)
from app.core.config import settings
from app.core.errors import AuthenticationError, ConflictError
from app.core.permissions import AUTHENTICATED
from app.core.security import decode_token, issued_before
from app.models.enums import AuditResult
from app.models.identity import User
from app.schemas.auth import (
    LoginRequest,
    MeOut,
    MfaChallengeResponse,
    MfaCodeRequest,
    MfaDisableRequest,
    MfaEnabledResponse,
    MfaRecoveryCodesOut,
    MfaSetupOut,
    MfaSetupRequest,
    MfaStatusOut,
    MfaTokenRequest,
    MfaVerifyRequest,
    PasswordChange,
    RefreshRequest,
    TokenResponse,
    UserOut,
    UserPermissions,
)
from app.schemas.common import MessageResponse
from app.services import auth as auth_service
from app.services import mfa
from app.services import users as user_service
from app.services.audit import AuditAction, record_audit
from app.services.auth_provider import get_auth_provider

router = APIRouter(prefix="/auth", tags=["auth"])


def _user_out(user: object) -> UserOut:
    return UserOut(
        id=user.id,  # type: ignore[attr-defined]
        email=user.email,  # type: ignore[attr-defined]
        display_name=user.display_name,  # type: ignore[attr-defined]
        is_active=user.is_active,  # type: ignore[attr-defined]
        last_login_at=user.last_login_at,  # type: ignore[attr-defined]
        roles=user.role_names,  # type: ignore[attr-defined]
        auth_provider=user.auth_provider,  # type: ignore[attr-defined]
        mfa_enabled=user.mfa_enabled,  # type: ignore[attr-defined]
    )


def _token_response(pair: auth_service.TokenPair) -> TokenResponse:
    return TokenResponse(
        access_token=pair.access_token,
        refresh_token=pair.refresh_token,
        expires_in=settings.access_token_ttl_minutes * 60,
        user=_user_out(pair.user),
    )


def _mfa_context(request: Request) -> mfa.Context:
    return mfa.Context(ip=client_ip(request), user_agent=request.headers.get("user-agent"))


@router.post(
    "/login",
    response_model=TokenResponse | MfaChallengeResponse,
    summary="Sign in",
    responses={429: {"description": "Too many attempts; respect the `Retry-After` header."}},
    dependencies=[Allow("public")],
)
async def login(
    payload: LoginRequest, request: Request, session: DbSession
) -> TokenResponse | MfaChallengeResponse:
    """If the password is correct a session opens. If two-step verification is on or
    mandatory for the role, the session does NOT OPEN: `mfa_required` and a
    short-lived `mfa_token` are returned (`purpose`: `verify` asks for a code,
    `setup` means set up first)."""
    result = await auth_service.login(
        session,
        email=payload.email,
        password=payload.password,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        limiter_ip=rate_limit_ip(request),
    )
    if isinstance(result, auth_service.MfaChallenge):
        return MfaChallengeResponse(
            purpose=result.purpose,
            mfa_token=result.token,
            expires_in=settings.mfa_challenge_ttl_minutes * 60,
        )
    return _token_response(result)


@router.post(
    "/refresh",
    response_model=TokenResponse,
    summary="Refresh the token",
    dependencies=[Allow("public")],
)
async def refresh(payload: RefreshRequest, request: Request, session: DbSession) -> TokenResponse:
    pair = await auth_service.refresh_tokens(
        session,
        refresh_token=payload.refresh_token,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
    )
    return TokenResponse(
        access_token=pair.access_token,
        refresh_token=pair.refresh_token,
        expires_in=settings.access_token_ttl_minutes * 60,
        user=_user_out(pair.user),
    )


@router.post(
    "/logout",
    response_model=MessageResponse,
    summary="Sign out",
    dependencies=[Allow("authenticated")],
)
async def logout(
    request: Request,
    session: DbSession,
    user: CurrentUser,
    # A default is needed: with only `| None` written, FastAPI still treated the body
    # as required; logout by a client that had lost its refresh token got 422.
    payload: RefreshRequest | None = None,
) -> MessageResponse:
    await auth_service.logout(
        session,
        refresh_token=payload.refresh_token if payload else None,
        user=user,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        # A logout without a body also closes this session (the access token's `rt`).
        session_jti=getattr(request.state, "session_jti", None),
    )
    return MessageResponse(message="Signed out.")


@router.get(
    "/me",
    response_model=MeOut,
    response_model_by_alias=True,
    summary="The signed-in user and their effective permissions",
    dependencies=[Allow(AUTHENTICATED)],
)
async def me(session: DbSession, user: CurrentUser) -> MeOut:
    from app.api.deps import current_grants
    from app.services import rbac

    grants = await current_grants(session, user)
    base = _user_out(user)
    return MeOut(
        **base.model_dump(),
        permissions=UserPermissions(
            **{"global": sorted(grants.global_codes)},
            all_projects=sorted(grants.everywhere),
            projects={pid: sorted(c) for pid, c in grants.projects.items()},
            read_only=grants.read_only,
        ),
        project_roles=await rbac.memberships(session, user.id),
    )


@router.post(
    "/change-password",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Change password (all other sessions are closed)",
    dependencies=[Allow("authenticated")],
)
async def change_password(
    payload: PasswordChange, request: Request, session: DbSession, user: CurrentUser
) -> TokenResponse:
    """When the password changes, all of the user's sessions close; the session making
    this request continues with new tokens (the response is a `TokenResponse`)."""
    ip = client_ip(request)
    user_agent = request.headers.get("user-agent")
    await auth_service.verify_current_password(
        session,
        user,
        payload.current_password,
        purpose="password_change",
        ip=ip,
        user_agent=user_agent,
    )
    await user_service.change_password(session, user, new=payload.new_password)
    await record_audit(
        session,
        action=AuditAction.PASSWORD_CHANGE,
        user_id=user.id,
        actor_email=user.email,
        object_type="user",
        object_id=user.id,
        ip=ip,
        user_agent=user_agent,
        detail={"sessions_revoked": True},
    )
    pair = await auth_service.issue_tokens(
        session,
        user,
        roles=user.role_names,
        ip=ip,
        user_agent=user_agent,
        method="password_change",
        audit=False,
    )
    return TokenResponse(
        access_token=pair.access_token,
        refresh_token=pair.refresh_token,
        expires_in=settings.access_token_ttl_minutes * 60,
        user=_user_out(pair.user),
    )


# --- Two-step verification (TOTP) ------------------------------------------


async def _challenge_user(session: DbSession, token: str, *, purpose: str) -> User:
    """The user of the intermediate token. Invalid if sessions were closed after the
    password was entered (an admin reset MFA, the password changed)."""
    claims = decode_token(token, expected_type="mfa")
    if claims.get("purpose") != purpose:
        raise AuthenticationError("Invalid verification challenge.", code="mfa_challenge_invalid")
    user = await get_auth_provider().get_by_id(session, str(claims.get("sub", "")))
    if user is None or not user.is_active:
        raise AuthenticationError("User not found or inactive.", code="user_inactive")
    revoked = user.sessions_revoked_at
    if revoked is not None and issued_before(claims, revoked):
        raise AuthenticationError("The session was ended. Sign in again.", code="session_revoked")
    return user


@router.post(
    "/mfa/verify",
    response_model=TokenResponse,
    summary="Second step: authenticator code or recovery code",
    responses={
        429: {"description": "Too many wrong codes; the second step is temporarily locked."}
    },
    dependencies=[Allow("public")],
)
async def mfa_verify(
    payload: MfaVerifyRequest, request: Request, session: DbSession
) -> TokenResponse:
    user = await _challenge_user(session, payload.mfa_token, purpose="verify")
    if not user.mfa_enabled:
        raise AuthenticationError("Invalid verification challenge.", code="mfa_challenge_invalid")
    method = await mfa.verify(session, user, payload.code, _mfa_context(request))
    detail: dict[str, Any] = {"mfa": method}
    if method == "recovery":
        detail["recovery_codes_remaining"] = await mfa.recovery_codes_remaining(session, user.id)
    pair = await auth_service.issue_tokens(
        session,
        user,
        roles=user.role_names,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        method=f"password+{method}",
        detail=detail,
    )
    return _token_response(pair)


@router.post(
    "/mfa/enroll/start",
    response_model=MfaSetupOut,
    summary="Required setup: generate the secret (before sign-in)",
    dependencies=[Allow("public")],
)
async def mfa_enroll_start(payload: MfaTokenRequest, session: DbSession) -> MfaSetupOut:
    user = await _challenge_user(session, payload.mfa_token, purpose="setup")
    secret, uri = await mfa.begin_setup(session, user)
    return MfaSetupOut(
        secret=secret, otpauth_uri=uri, issuer=settings.mfa_issuer, account=user.email
    )


@router.post(
    "/mfa/enroll/finish",
    response_model=MfaEnabledResponse,
    summary="Required setup: confirm with a code and sign in",
    dependencies=[Allow("public")],
)
async def mfa_enroll_finish(
    payload: MfaVerifyRequest, request: Request, session: DbSession
) -> MfaEnabledResponse:
    user = await _challenge_user(session, payload.mfa_token, purpose="setup")
    codes = await mfa.confirm_setup(session, user, payload.code, _mfa_context(request))
    pair = await auth_service.issue_tokens(
        session,
        user,
        roles=user.role_names,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        method="password+totp",
        detail={"mfa": "totp", "enrolled": True},
    )
    return MfaEnabledResponse(**_token_response(pair).model_dump(), recovery_codes=codes)


@router.get(
    "/mfa",
    response_model=MfaStatusOut,
    summary="Two-factor authentication status",
    dependencies=[Allow("authenticated")],
)
async def mfa_status(session: DbSession, user: CurrentUser) -> MfaStatusOut:
    return MfaStatusOut(**await mfa.status(session, user))


@router.post(
    "/mfa/setup",
    response_model=MfaSetupOut,
    summary="Start setting up two-factor authentication (requires password)",
    dependencies=[Allow("authenticated")],
)
async def mfa_setup(
    payload: MfaSetupRequest, request: Request, session: DbSession, user: CurrentUser
) -> MfaSetupOut:
    if user.auth_provider != "local":
        raise ConflictError(
            "For a user who signs in with SSO, the identity provider handles two-factor "
            "authentication.",
            code="mfa_managed_by_idp",
        )
    await auth_service.verify_current_password(
        session,
        user,
        payload.password,
        purpose="mfa_setup",
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
    )
    secret, uri = await mfa.begin_setup(session, user)
    return MfaSetupOut(
        secret=secret, otpauth_uri=uri, issuer=settings.mfa_issuer, account=user.email
    )


@router.post(
    "/mfa/enable",
    response_model=MfaEnabledResponse,
    summary="Confirm with a code and turn on (other sessions are closed)",
    dependencies=[Allow("authenticated")],
)
async def mfa_enable(
    payload: MfaCodeRequest, request: Request, session: DbSession, user: CurrentUser
) -> MfaEnabledResponse:
    """Sessions on other devices were opened without MFA: they are closed. The session
    making this request continues with a new token; recovery codes only in this response."""
    codes = await mfa.confirm_setup(session, user, payload.code, _mfa_context(request))
    await auth_service.revoke_sessions(session, user.id)
    pair = await auth_service.issue_tokens(
        session,
        user,
        roles=user.role_names,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        method="mfa_enable",
        audit=False,
    )
    return MfaEnabledResponse(**_token_response(pair).model_dump(), recovery_codes=codes)


@router.post(
    "/mfa/disable",
    response_model=MfaStatusOut,
    summary="Turn off two-factor authentication (requires password and code)",
    dependencies=[Allow("authenticated")],
)
async def mfa_disable(
    payload: MfaDisableRequest, request: Request, session: DbSession, user: CurrentUser
) -> MfaStatusOut:
    await mfa.disable(
        session, user, password=payload.password, code=payload.code, context=_mfa_context(request)
    )
    return MfaStatusOut(**await mfa.status(session, user))


@router.post(
    "/mfa/recovery-codes",
    response_model=MfaRecoveryCodesOut,
    summary="New recovery codes (the old ones stop working)",
    dependencies=[Allow("authenticated")],
)
async def mfa_recovery_codes(
    payload: MfaCodeRequest, request: Request, session: DbSession, user: CurrentUser
) -> MfaRecoveryCodesOut:
    codes = await mfa.regenerate_recovery_codes(
        session, user, code=payload.code, context=_mfa_context(request)
    )
    return MfaRecoveryCodesOut(recovery_codes=codes)


# --- Enterprise SSO (OIDC) -------------------------------------------------


class SsoExchange(BaseModel):
    code: str = Field(min_length=10, max_length=200)


@router.get("/oidc/config", summary="SSO configuration (public)", dependencies=[Allow("public")])
async def oidc_config() -> dict[str, Any]:
    """Whether the login screen should show the SSO button.

    Contains no secrets: the client secret and IdP details are NOT RETURNED.
    """
    from app.services import oidc

    return {"enabled": oidc.enabled(), "provider_name": settings.oidc_provider_name}


@router.get(
    "/oidc/login",
    summary="Start SSO sign-in",
    response_class=RedirectResponse,
    dependencies=[Allow("public")],
)
async def oidc_login() -> RedirectResponse:
    from app.services import oidc

    return RedirectResponse(await oidc.start_login(), status_code=302)


@router.get(
    "/oidc/callback",
    summary="SSO callback",
    response_class=RedirectResponse,
    dependencies=[Allow("public")],
)
async def oidc_callback(
    request: Request,
    session: DbSession,
    code: str | None = Query(default=None, max_length=2000),
    state: str | None = Query(default=None, max_length=200),
    error: str | None = Query(default=None, max_length=200),
) -> RedirectResponse:
    """Exchange the code, match the user, return with a SINGLE-USE handoff code.

    Platform tokens are not written to the URL: they would end up in browser history
    and server logs. The UI turns the handoff code into a token with a POST.
    """
    from urllib.parse import urlencode

    from app.core.errors import AppError
    from app.services import oidc

    target = settings.oidc_frontend_url
    if error or not code or not state:
        return RedirectResponse(
            f"{target}?{urlencode({'sso_error': error or 'oidc_missing_code'})}", 302
        )
    try:
        claims, _ = await oidc.finish_login(code, state)
        user = await oidc.resolve_user(session, claims)
        pair = await auth_service.issue_tokens(
            session,
            user,
            roles=user.role_names,
            ip=client_ip(request),
            user_agent=request.headers.get("user-agent"),
            method="oidc",
            detail={"issuer": claims.get("iss")},
        )
        await session.commit()
    except AppError as exc:
        await session.rollback()
        await record_audit(
            session,
            action=AuditAction.LOGIN_FAILED,
            result=AuditResult.DENIED,
            ip=client_ip(request),
            user_agent=request.headers.get("user-agent"),
            detail={"method": "oidc", "reason": exc.code},
        )
        await session.commit()
        return RedirectResponse(f"{target}?{urlencode({'sso_error': exc.code})}", 302)
    handoff = await oidc.store_handoff(
        {
            "access_token": pair.access_token,
            "refresh_token": pair.refresh_token,
            "user_id": str(pair.user.id),
        }
    )
    return RedirectResponse(f"{target}?{urlencode({'sso': handoff})}", 302)


@router.post(
    "/oidc/exchange",
    response_model=TokenResponse,
    summary="Exchange the SSO handoff code for a token",
    dependencies=[Allow("public")],
)
async def oidc_exchange(payload: SsoExchange, session: DbSession) -> TokenResponse:
    from app.services import oidc
    from app.services.auth_provider import get_auth_provider

    data = await oidc.take_handoff(payload.code)
    user = await get_auth_provider().get_by_id(session, str(data["user_id"]))
    if user is None or not user.is_active:
        raise AuthenticationError("User not found or inactive.", code="user_inactive")
    return TokenResponse(
        access_token=str(data["access_token"]),
        refresh_token=str(data["refresh_token"]),
        expires_in=settings.access_token_ttl_minutes * 60,
        user=_user_out(user),
    )
