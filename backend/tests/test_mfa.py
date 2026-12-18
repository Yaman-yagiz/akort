"""Two-step verification: TOTP (RFC 6238), recovery codes, enforcement, lockout."""

from __future__ import annotations

import re
import time
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from app.core import totp

from .conftest import requires_docker

RFC_KEY = b"12345678901234567890"


# --- TOTP core (no Docker needed) ----------------------------------------------


@pytest.mark.parametrize(
    ("moment", "expected"),
    [
        (59, "94287082"),
        (1111111109, "07081804"),
        (1111111111, "14050471"),
        (1234567890, "89005924"),
        (2000000000, "69279037"),
        (20000000000, "65353130"),
    ],
)
def test_rfc6238_sha1_reference_vectors(moment: int, expected: str) -> None:
    assert totp.hotp(RFC_KEY, moment // totp.PERIOD, digits=8) == expected


def test_a_code_is_accepted_one_step_either_side_but_not_further() -> None:
    secret = totp.new_secret()
    now = 1_700_000_015.0
    code = totp.code_at(secret, now)
    assert totp.match(secret, code, at=now) == totp.step_at(now)
    assert totp.match(secret, code, at=now + 30) == totp.step_at(now)
    assert totp.match(secret, code, at=now - 30) == totp.step_at(now)
    assert totp.match(secret, code, at=now + 90) is None
    # Spaced input (apps show "123 456") is accepted.
    assert totp.match(secret, f"{code[:3]} {code[3:]}", at=now) is not None


def test_a_used_step_is_never_accepted_again() -> None:
    secret = totp.new_secret()
    now = 1_700_000_015.0
    step = totp.step_at(now)
    code = totp.code_at(secret, now)
    assert totp.match(secret, code, at=now, after_step=step) is None
    assert totp.match(secret, code, at=now, after_step=step - 1) == step


@pytest.mark.parametrize("code", ["", "12345", "1234567", "abcdef", "12 34 5"])
def test_malformed_codes_never_match(code: str) -> None:
    assert totp.match(totp.new_secret(), code) is None


def test_the_provisioning_uri_carries_the_authenticator_defaults() -> None:
    uri = totp.provisioning_uri("JBSWY3DPEHPK3PXP", "ali@ofis.local", "Akort")
    assert uri.startswith("otpauth://totp/Akort:ali@ofis.local?")
    for part in ("secret=JBSWY3DPEHPK3PXP", "issuer=Akort", "digits=6", "period=30"):
        assert part in uri
    assert "algorithm=SHA1" in uri
    assert len(totp.new_secret()) == 32


def test_recovery_codes_are_readable_unique_and_hashed_case_insensitively() -> None:
    from app.services import mfa

    codes = mfa.new_recovery_codes()
    assert len(codes) == 10 and len(set(codes)) == 10
    assert all(re.fullmatch(r"[a-hj-km-np-z2-9]{5}-[a-hj-km-np-z2-9]{5}", c) for c in codes)
    variant = codes[0].upper().replace("-", " ")
    assert mfa.recovery_hash(codes[0]) == mfa.recovery_hash(variant)
    assert mfa.recovery_hash(codes[0]) != mfa.recovery_hash(codes[1])


@pytest.mark.parametrize(
    ("required", "provider", "roles", "expected"),
    [
        ("", "local", ["admin"], False),
        ("admin", "local", ["admin"], True),
        ("admin", "local", ["researcher"], False),
        ("admin, researcher", "local", ["researcher"], True),
        ("*", "local", ["viewer"], True),
        # SSO: the identity provider handles MFA.
        ("*", "oidc", ["admin"], False),
    ],
)
def test_the_policy_follows_roles_and_skips_sso(
    monkeypatch: pytest.MonkeyPatch, required: str, provider: str, roles: list[str], expected: bool
) -> None:
    from app.core.config import settings
    from app.services import mfa

    monkeypatch.setattr(settings, "mfa_required_roles", required)
    user = SimpleNamespace(auth_provider=provider, role_names=roles, mfa_enabled=False)
    assert mfa.is_required(user) is expected  # type: ignore[arg-type]
    assert mfa.needs_setup(user) is expected  # type: ignore[arg-type]


def test_an_sso_user_cannot_enroll() -> None:
    from app.core.errors import ConflictError
    from app.services import mfa

    with pytest.raises(ConflictError) as raised:
        mfa._require_local(SimpleNamespace(auth_provider="oidc"))  # type: ignore[arg-type]
    assert raised.value.code == "mfa_managed_by_idp"


# --- API (real Postgres + Redis) -----------------------------------------------

PASSWORD = "mfa-test-parola-1"


async def _user(client: Any, admin_headers: dict[str, str], roles: list[str] | None = None) -> str:
    email = f"mfa-{uuid.uuid4().hex[:8]}@example.com"
    response = await client.post(
        "/api/v1/users",
        json={
            "email": email,
            "password": PASSWORD,
            "display_name": "MFA Test",
            "roles": roles or ["researcher"],
        },
        headers=admin_headers,
    )
    assert response.status_code == 201, response.text
    return email


async def _login(client: Any, email: str) -> dict[str, Any]:
    response = await client.post("/api/v1/auth/login", json={"email": email, "password": PASSWORD})
    assert response.status_code == 200, response.text
    return dict(response.json())


def _bearer(body: dict[str, Any]) -> dict[str, str]:
    return {"Authorization": f"Bearer {body['access_token']}"}


def _next_code(secret: str) -> str:
    # The step used during setup is not accepted again: the code of the next step
    # (within the window) is used.
    return totp.code_at(secret, time.time() + totp.PERIOD)


async def _enable(client: Any, email: str) -> tuple[str, list[str], dict[str, Any]]:
    tokens = await _login(client, email)
    setup = await client.post(
        "/api/v1/auth/mfa/setup", json={"password": PASSWORD}, headers=_bearer(tokens)
    )
    assert setup.status_code == 200, setup.text
    secret = setup.json()["secret"]
    enabled = await client.post(
        "/api/v1/auth/mfa/enable", json={"code": totp.code_at(secret)}, headers=_bearer(tokens)
    )
    assert enabled.status_code == 200, enabled.text
    body = enabled.json()
    return secret, body["recovery_codes"], body


async def _challenge(client: Any, email: str, purpose: str = "verify") -> str:
    body = await _login(client, email)
    assert body.get("mfa_required") is True, body
    assert body["purpose"] == purpose
    assert "access_token" not in body
    return str(body["mfa_token"])


@pytest.mark.integration
@requires_docker
async def test_after_enabling_a_password_alone_opens_no_session(
    client: Any, admin_headers: dict[str, str]
) -> None:
    email = await _user(client, admin_headers)
    secret, codes, enabled = await _enable(client, email)
    assert len(codes) == 10
    assert enabled["user"]["mfa_enabled"] is True

    mfa_token = await _challenge(client, email)
    # The intermediate token is not a session.
    me = await client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {mfa_token}"})
    assert me.status_code == 401
    wrong = await client.post(
        "/api/v1/auth/mfa/verify", json={"mfa_token": mfa_token, "code": "000000"}
    )
    assert wrong.status_code == 422
    assert wrong.json()["code"] == "mfa_code_invalid"

    verified = await client.post(
        "/api/v1/auth/mfa/verify", json={"mfa_token": mfa_token, "code": _next_code(secret)}
    )
    assert verified.status_code == 200, verified.text
    me = await client.get("/api/v1/auth/me", headers=_bearer(verified.json()))
    assert me.status_code == 200 and me.json()["email"] == email

    logins = await client.get(
        "/api/v1/audit-logs", params={"action": "auth.login", "limit": 50}, headers=admin_headers
    )
    methods = [
        row["detail"].get("method")
        for row in logins.json()["items"]
        if row.get("actor_email") == email
    ]
    assert "password+totp" in methods


@pytest.mark.integration
@requires_docker
async def test_a_code_and_a_recovery_code_work_only_once(
    client: Any, admin_headers: dict[str, str]
) -> None:
    email = await _user(client, admin_headers)
    secret, codes, _ = await _enable(client, email)
    code = _next_code(secret)
    first = await client.post(
        "/api/v1/auth/mfa/verify",
        json={"mfa_token": await _challenge(client, email), "code": code},
    )
    assert first.status_code == 200
    replay = await client.post(
        "/api/v1/auth/mfa/verify",
        json={"mfa_token": await _challenge(client, email), "code": code},
    )
    assert replay.status_code == 422

    recovery = codes[0].upper()  # accepted even in upper case
    used = await client.post(
        "/api/v1/auth/mfa/verify",
        json={"mfa_token": await _challenge(client, email), "code": recovery},
    )
    assert used.status_code == 200, used.text
    again = await client.post(
        "/api/v1/auth/mfa/verify",
        json={"mfa_token": await _challenge(client, email), "code": recovery},
    )
    assert again.status_code == 422
    status = await client.get("/api/v1/auth/mfa", headers=_bearer(used.json()))
    assert status.json()["recovery_codes_remaining"] == 9


@pytest.mark.integration
@requires_docker
async def test_repeated_wrong_codes_lock_the_second_step(
    client: Any, admin_headers: dict[str, str]
) -> None:
    from app.core.config import settings

    email = await _user(client, admin_headers)
    secret, _, _ = await _enable(client, email)
    mfa_token = await _challenge(client, email)
    statuses = []
    for _ in range(settings.mfa_max_failed_attempts):
        response = await client.post(
            "/api/v1/auth/mfa/verify", json={"mfa_token": mfa_token, "code": "123456"}
        )
        statuses.append(response.status_code)
    # The counter is persisted on every request (a failure is not rolled back): the last one locks.
    assert statuses[:-1] == [422] * (settings.mfa_max_failed_attempts - 1)
    assert statuses[-1] == 429
    locked = await client.post(
        "/api/v1/auth/mfa/verify", json={"mfa_token": mfa_token, "code": _next_code(secret)}
    )
    assert locked.status_code == 429
    assert locked.json()["code"] == "mfa_locked"
    assert int(locked.headers["retry-after"]) > 0

    audit = await client.get(
        "/api/v1/audit-logs", params={"action": "auth.mfa_locked"}, headers=admin_headers
    )
    assert any(row.get("actor_email") == email for row in audit.json()["items"])


@pytest.mark.integration
@requires_docker
async def test_enabling_closes_the_other_sessions(
    client: Any, admin_headers: dict[str, str]
) -> None:
    email = await _user(client, admin_headers)
    other = await _login(client, email)
    _secret, _, enabled = await _enable(client, email)
    # The other session opened without MFA is closed; this session continues with the new token.
    stale = await client.get("/api/v1/auth/me", headers=_bearer(other))
    assert stale.status_code == 401
    assert (await client.get("/api/v1/auth/me", headers=_bearer(enabled))).status_code == 200
    refreshed = await client.post(
        "/api/v1/auth/refresh", json={"refresh_token": other["refresh_token"]}
    )
    assert refreshed.status_code == 401


@pytest.mark.integration
@requires_docker
async def test_disabling_needs_the_password_and_a_code(
    client: Any, admin_headers: dict[str, str]
) -> None:
    email = await _user(client, admin_headers)
    secret, _, enabled = await _enable(client, email)
    headers = _bearer(enabled)
    wrong_password = await client.post(
        "/api/v1/auth/mfa/disable",
        json={"password": "yanlis-parola-9", "code": _next_code(secret)},
        headers=headers,
    )
    assert wrong_password.status_code == 422
    assert wrong_password.json()["code"] == "wrong_password"
    wrong_code = await client.post(
        "/api/v1/auth/mfa/disable", json={"password": PASSWORD, "code": "000000"}, headers=headers
    )
    assert wrong_code.status_code == 422
    # A wrong code does not end the session (422; with 401 the UI would log out).
    assert (await client.get("/api/v1/auth/me", headers=headers)).status_code == 200
    disabled = await client.post(
        "/api/v1/auth/mfa/disable",
        json={"password": PASSWORD, "code": _next_code(secret)},
        headers=headers,
    )
    assert disabled.status_code == 200, disabled.text
    assert disabled.json()["enabled"] is False
    assert "access_token" in await _login(client, email)


@pytest.mark.integration
@requires_docker
async def test_new_recovery_codes_replace_the_old_ones(
    client: Any, admin_headers: dict[str, str]
) -> None:
    email = await _user(client, admin_headers)
    secret, old_codes, enabled = await _enable(client, email)
    fresh = await client.post(
        "/api/v1/auth/mfa/recovery-codes",
        json={"code": _next_code(secret)},
        headers=_bearer(enabled),
    )
    assert fresh.status_code == 200
    new_codes = fresh.json()["recovery_codes"]
    assert len(new_codes) == 10 and not set(new_codes) & set(old_codes)
    stale = await client.post(
        "/api/v1/auth/mfa/verify",
        json={"mfa_token": await _challenge(client, email), "code": old_codes[1]},
    )
    assert stale.status_code == 422
    ok = await client.post(
        "/api/v1/auth/mfa/verify",
        json={"mfa_token": await _challenge(client, email), "code": new_codes[0]},
    )
    assert ok.status_code == 200


@pytest.mark.integration
@requires_docker
async def test_the_secret_is_encrypted_at_rest_and_shown_only_once(
    client: Any, admin_headers: dict[str, str]
) -> None:
    import sqlalchemy as sa
    from app.db.session import session_scope
    from app.models.identity import MfaRecoveryCode, User

    email = await _user(client, admin_headers)
    secret, codes, enabled = await _enable(client, email)
    async with session_scope() as session:
        user = (await session.execute(sa.select(User).where(User.email == email))).scalar_one()
        assert user.mfa_secret_enc and secret.encode() not in user.mfa_secret_enc
        hashes = (
            (
                await session.execute(
                    sa.select(MfaRecoveryCode.code_hash).where(MfaRecoveryCode.user_id == user.id)
                )
            )
            .scalars()
            .all()
        )
    assert len(hashes) == 10 and not set(hashes) & set(codes)
    headers = _bearer(enabled)
    for path in ("/api/v1/auth/mfa", "/api/v1/auth/me"):
        response = await client.get(path, headers=headers)
        assert secret not in response.text and codes[0] not in response.text
    users = await client.get("/api/v1/users", params={"limit": 200}, headers=admin_headers)
    row = next(u for u in users.json()["items"] if u["email"] == email)
    assert row["mfa_enabled"] is True and secret not in users.text


@pytest.mark.integration
@requires_docker
async def test_a_required_role_enrolls_before_any_session_exists(
    client: Any, admin_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.core.config import settings

    email = await _user(client, admin_headers)
    before_policy = await _login(client, email)
    monkeypatch.setattr(settings, "mfa_required_roles", "researcher")

    # The policy was turned on later: the old session is not refreshed.
    refresh = await client.post(
        "/api/v1/auth/refresh", json={"refresh_token": before_policy["refresh_token"]}
    )
    assert refresh.status_code == 401
    assert refresh.json()["code"] == "mfa_setup_required"

    mfa_token = await _challenge(client, email, purpose="setup")
    # The setup token cannot be used for code verification.
    misuse = await client.post(
        "/api/v1/auth/mfa/verify", json={"mfa_token": mfa_token, "code": "123456"}
    )
    assert misuse.status_code == 401
    started = await client.post("/api/v1/auth/mfa/enroll/start", json={"mfa_token": mfa_token})
    assert started.status_code == 200, started.text
    secret = started.json()["secret"]
    assert started.json()["otpauth_uri"].startswith("otpauth://totp/")
    finished = await client.post(
        "/api/v1/auth/mfa/enroll/finish",
        json={"mfa_token": mfa_token, "code": totp.code_at(secret)},
    )
    assert finished.status_code == 200, finished.text
    body = finished.json()
    assert len(body["recovery_codes"]) == 10
    assert (await client.get("/api/v1/auth/me", headers=_bearer(body))).status_code == 200

    status = await client.get("/api/v1/auth/mfa", headers=_bearer(body))
    assert status.json()["required"] is True
    refused = await client.post(
        "/api/v1/auth/mfa/disable",
        json={"password": PASSWORD, "code": _next_code(secret)},
        headers=_bearer(body),
    )
    assert refused.status_code == 409
    assert refused.json()["code"] == "mfa_required_by_policy"
    # The next login now asks for a code.
    await _challenge(client, email, purpose="verify")


@pytest.mark.integration
@requires_docker
async def test_an_admin_resets_a_lost_device(
    client: Any, admin_headers: dict[str, str], researcher_headers: dict[str, str]
) -> None:
    email = await _user(client, admin_headers)
    secret, _, enabled = await _enable(client, email)
    pending = await _challenge(client, email)
    users = await client.get("/api/v1/users", params={"limit": 200}, headers=admin_headers)
    user_id = next(u["id"] for u in users.json()["items"] if u["email"] == email)

    forbidden = await client.post(
        f"/api/v1/users/{user_id}/mfa/reset",
        json={"confirm_name": email},
        headers=researcher_headers,
    )
    assert forbidden.status_code == 403
    mismatch = await client.post(
        f"/api/v1/users/{user_id}/mfa/reset",
        json={"confirm_name": "baska@example.com"},
        headers=admin_headers,
    )
    assert mismatch.status_code == 422
    reset = await client.post(
        f"/api/v1/users/{user_id}/mfa/reset", json={"confirm_name": email}, headers=admin_headers
    )
    assert reset.status_code == 200, reset.text
    assert reset.json()["mfa_enabled"] is False

    # The user's sessions and the pending second step were closed.
    assert (await client.get("/api/v1/auth/me", headers=_bearer(enabled))).status_code == 401
    stale = await client.post(
        "/api/v1/auth/mfa/verify", json={"mfa_token": pending, "code": _next_code(secret)}
    )
    assert stale.status_code == 401
    assert "access_token" in await _login(client, email)

    me = await client.get("/api/v1/auth/me", headers=admin_headers)
    own = await client.post(
        f"/api/v1/users/{me.json()['id']}/mfa/reset",
        json={"confirm_name": me.json()["email"]},
        headers=admin_headers,
    )
    assert own.status_code == 409
    assert own.json()["code"] == "mfa_reset_self"
    audit = await client.get(
        "/api/v1/audit-logs", params={"action": "user.mfa_reset"}, headers=admin_headers
    )
    assert any(row["detail"].get("target_email") == email for row in audit.json()["items"])


@pytest.mark.integration
@requires_docker
async def test_an_api_token_cannot_manage_mfa(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    token = (
        await client.post(
            "/api/v1/api-tokens",
            json={"name": "mfa-deneme", "scopes": ["read"], "lifetime_days": 1},
            headers=researcher_headers,
        )
    ).json()["token"]
    for method, path, body in (
        ("get", "/api/v1/auth/mfa", None),
        ("post", "/api/v1/auth/mfa/setup", {"password": "researcher12345"}),
    ):
        call = getattr(client, method)
        kwargs: dict[str, Any] = {"headers": {"Authorization": f"Bearer {token}"}}
        if body is not None:
            kwargs["json"] = body
        response = await call(path, **kwargs)
        assert response.status_code == 403
        assert response.json()["code"] == "api_token_not_allowed"
