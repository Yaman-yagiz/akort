"""Behaviour of the session endpoints: password change, logout, refresh, token scopes.

Besides the response code the EFFECT is checked: which password logs in, which
token still works, which row is written to the audit log. Each test creates its
own user; the shared demo accounts' passwords and sessions do not change.
Failed login attempts use a separate `X-Real-IP`: so that the per-address
failed attempt counter does not lock out other tests' logins.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

PASSWORD = "davranis-parola-123"
NEW_PASSWORD = "davranis-yeni-456"


async def _new_user(
    client: Any, admin_headers: dict[str, str], roles: list[str] | None = None
) -> dict[str, str]:
    email = f"oturum-davranis-{uuid.uuid4().hex[:8]}@example.com"
    response = await client.post(
        "/api/v1/users",
        json={
            "email": email,
            "display_name": "Oturum Davranisi",
            "password": PASSWORD,
            "roles": roles or ["researcher"],
        },
        headers=admin_headers,
    )
    assert response.status_code == 201, response.text
    return {"id": response.json()["id"], "email": email}


async def _login(client: Any, email: str, password: str = PASSWORD) -> dict[str, Any]:
    response = await client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert response.status_code == 200, response.text
    return dict(response.json())


async def _login_status(client: Any, email: str, password: str) -> int:
    """A login that may fail: from a separate address (does not inflate the shared counter)."""
    response = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
        headers={"X-Real-IP": f"10.77.{uuid.uuid4().int % 250}.{uuid.uuid4().int % 250}"},
    )
    return int(response.status_code)


def _bearer(tokens: dict[str, Any]) -> dict[str, str]:
    return {"Authorization": f"Bearer {tokens['access_token']}"}


async def _audit_rows(
    client: Any, admin_headers: dict[str, str], action: str, email: str
) -> list[dict[str, Any]]:
    response = await client.get(
        "/api/v1/audit-logs",
        params={"action": action, "search": email, "limit": 100},
        headers=admin_headers,
    )
    assert response.status_code == 200, response.text
    return [row for row in response.json()["items"] if row["actor_email"] == email]


async def _refresh(client: Any, refresh_token: str) -> Any:
    return await client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_token})


# --- POST /auth/change-password -------------------------------------------------------


async def test_changing_the_password_swaps_which_password_logs_in(
    client: Any, admin_headers: dict[str, str]
) -> None:
    from app.core.config import settings

    user = await _new_user(client, admin_headers)
    tokens = await _login(client, user["email"])

    response = await client.post(
        "/api/v1/auth/change-password",
        json={"current_password": PASSWORD, "new_password": NEW_PASSWORD},
        headers=_bearer(tokens),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == settings.access_token_ttl_minutes * 60
    assert body["user"]["id"] == user["id"] and body["user"]["email"] == user["email"]
    assert body["access_token"] != tokens["access_token"]
    assert body["refresh_token"] != tokens["refresh_token"]

    assert await _login_status(client, user["email"], PASSWORD) == 401
    assert await _login_status(client, user["email"], NEW_PASSWORD) == 200


async def test_changing_the_password_is_audited_with_its_real_action(
    client: Any, admin_headers: dict[str, str]
) -> None:
    user = await _new_user(client, admin_headers)
    tokens = await _login(client, user["email"])
    changed = await client.post(
        "/api/v1/auth/change-password",
        json={"current_password": PASSWORD, "new_password": NEW_PASSWORD},
        headers=_bearer(tokens),
    )
    assert changed.status_code == 200, changed.text

    rows = await _audit_rows(client, admin_headers, "user.password_change", user["email"])
    assert len(rows) == 1
    row = rows[0]
    assert row["result"] == "success"
    assert row["user_id"] == user["id"]
    assert row["object_type"] == "user" and row["object_id"] == user["id"]
    assert row["detail"] == {"sessions_revoked": True}
    # New tokens do not count as logins: the single `auth.login` is the first login.
    assert len(await _audit_rows(client, admin_headers, "auth.login", user["email"])) == 1
    # Passwords appear in no record.
    exported = await client.get(
        "/api/v1/audit-logs", params={"search": user["email"]}, headers=admin_headers
    )
    assert PASSWORD not in exported.text and NEW_PASSWORD not in exported.text


async def test_a_wrong_current_password_changes_nothing(
    client: Any, admin_headers: dict[str, str]
) -> None:
    user = await _new_user(client, admin_headers)
    this_device = await _login(client, user["email"])
    other_device = await _login(client, user["email"])

    refused = await client.post(
        "/api/v1/auth/change-password",
        json={"current_password": "bu-parola-yanlis-1", "new_password": NEW_PASSWORD},
        headers=_bearer(this_device),
    )
    assert refused.status_code == 422
    assert refused.json()["code"] == "wrong_password"

    # No session was closed, the password did not change, no change was written to the audit log.
    for device in (this_device, other_device):
        assert (await client.get("/api/v1/auth/me", headers=_bearer(device))).status_code == 200
    assert (await _refresh(client, other_device["refresh_token"])).status_code == 200
    assert await _login_status(client, user["email"], NEW_PASSWORD) == 401
    assert await _login_status(client, user["email"], PASSWORD) == 200
    assert await _audit_rows(client, admin_headers, "user.password_change", user["email"]) == []


async def test_wrong_current_passwords_are_audited_and_rate_limited_per_user(
    client: Any, admin_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stolen session cannot try passwords without limit.

    A wrong current password on the change-password and MFA setup/disable
    endpoints used to be neither counted nor written to the audit log; the login
    rate limit did not cover these endpoints.
    """
    from app.core.config import settings

    monkeypatch.setattr(settings, "login_rate_limit_per_email", 3)
    user = await _new_user(client, admin_headers)
    tokens = await _login(client, user["email"])

    async def change(current: str) -> Any:
        return await client.post(
            "/api/v1/auth/change-password",
            json={"current_password": current, "new_password": NEW_PASSWORD},
            headers=_bearer(tokens),
        )

    # The correct password resets the counter: two failures + one more wrong attempt
    # does not hit the limit (MFA setup uses the same counter).
    for _ in range(2):
        assert (await change("yanlis-parola-1")).json()["code"] == "wrong_password"
    setup = await client.post(
        "/api/v1/auth/mfa/setup", json={"password": PASSWORD}, headers=_bearer(tokens)
    )
    assert setup.status_code == 200, setup.text
    wrong_setup = await client.post(
        "/api/v1/auth/mfa/setup", json={"password": "yanlis-parola-2"}, headers=_bearer(tokens)
    )
    assert wrong_setup.json()["code"] == "wrong_password"
    for _ in range(2):
        assert (await change("yanlis-parola-3")).json()["code"] == "wrong_password"

    # The third failure filled the window: the correct password also gets 429; password unchanged.
    blocked = await change(PASSWORD)
    assert blocked.status_code == 429, blocked.text
    assert blocked.json()["code"] == "reauth_rate_limited"
    assert blocked.headers.get("retry-after")
    assert await _login_status(client, user["email"], PASSWORD) == 200

    rows = await _audit_rows(client, admin_headers, "auth.password_verify_failed", user["email"])
    purposes = sorted(row["detail"]["purpose"] for row in rows)
    assert purposes == ["mfa_setup"] + ["password_change"] * 4
    assert {row["result"] for row in rows} == {"denied"}
    assert all(row["object_id"] == user["id"] for row in rows)


async def test_a_too_short_new_password_is_refused_before_anything_changes(
    client: Any, admin_headers: dict[str, str]
) -> None:
    user = await _new_user(client, admin_headers)
    tokens = await _login(client, user["email"])
    refused = await client.post(
        "/api/v1/auth/change-password",
        json={"current_password": PASSWORD, "new_password": "kisa"},
        headers=_bearer(tokens),
    )
    assert refused.status_code == 422
    assert refused.json()["code"] == "validation_error"
    locations = [error["loc"] for error in refused.json()["detail"]["errors"]]
    assert ["body", "new_password"] in locations
    assert (await client.get("/api/v1/auth/me", headers=_bearer(tokens))).status_code == 200
    assert await _login_status(client, user["email"], PASSWORD) == 200


async def test_changing_the_password_needs_a_session(client: Any) -> None:
    response = await client.post(
        "/api/v1/auth/change-password",
        json={"current_password": PASSWORD, "new_password": NEW_PASSWORD},
    )
    assert response.status_code == 401


# --- POST /auth/logout ----------------------------------------------------------------


async def test_logging_out_ends_only_that_session(
    client: Any, admin_headers: dict[str, str]
) -> None:
    user = await _new_user(client, admin_headers)
    laptop = await _login(client, user["email"])
    phone = await _login(client, user["email"])

    response = await client.post(
        "/api/v1/auth/logout",
        json={"refresh_token": laptop["refresh_token"]},
        headers=_bearer(laptop),
    )
    assert response.status_code == 200, response.text
    assert response.json()["message"]

    # The logged-out session's refresh token no longer works (not counted as theft).
    spent = await _refresh(client, laptop["refresh_token"])
    assert spent.status_code == 401
    assert spent.json()["code"] == "session_revoked"
    # The access token is invalid at once too: it used to work until it expired (30 min).
    after = await client.get("/api/v1/auth/me", headers=_bearer(laptop))
    assert after.status_code == 401 and after.json()["code"] == "session_revoked"
    # The same user's other session goes on.
    assert (await client.get("/api/v1/auth/me", headers=_bearer(phone))).status_code == 200
    assert (await _refresh(client, phone["refresh_token"])).status_code == 200

    rows = await _audit_rows(client, admin_headers, "auth.logout", user["email"])
    assert len(rows) == 1 and rows[0]["user_id"] == user["id"]


async def test_logging_out_twice_is_harmless(client: Any, admin_headers: dict[str, str]) -> None:
    """The second logout comes with the closed session's token: 401, nothing else changes."""
    user = await _new_user(client, admin_headers)
    tokens = await _login(client, user["email"])
    other = await _login(client, user["email"])
    statuses = []
    for _ in range(2):
        response = await client.post(
            "/api/v1/auth/logout",
            json={"refresh_token": tokens["refresh_token"]},
            headers=_bearer(tokens),
        )
        statuses.append(response.status_code)
    assert statuses == [200, 401]
    assert (await _refresh(client, tokens["refresh_token"])).json()["code"] == "session_revoked"
    assert (await client.get("/api/v1/auth/me", headers=_bearer(other))).status_code == 200
    assert len(await _audit_rows(client, admin_headers, "auth.logout", user["email"])) == 1


async def test_logging_out_without_a_refresh_token_is_still_recorded(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """A client that lost its refresh token must still be able to log out.

    The body was written as optional (`RefreshRequest | None`) but had no
    default: a request without a body was rejected with 422 and the logout was
    not written to the audit log.
    """
    user = await _new_user(client, admin_headers)
    tokens = await _login(client, user["email"])
    other = await _login(client, user["email"])
    response = await client.post("/api/v1/auth/logout", headers=_bearer(tokens))
    assert response.status_code == 200, response.text
    assert len(await _audit_rows(client, admin_headers, "auth.logout", user["email"])) == 1
    # The session is found from the caller's access token (`rt`) and closed; it used
    # to be unknown which session closed, and none was closed.
    assert (await _refresh(client, tokens["refresh_token"])).json()["code"] == "session_revoked"
    assert (await client.get("/api/v1/auth/me", headers=_bearer(tokens))).status_code == 401
    assert (await client.get("/api/v1/auth/me", headers=_bearer(other))).status_code == 200


async def test_logging_out_with_someone_elses_refresh_token_leaves_their_session_alone(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """Logout closes only the caller's session.

    The token's owner used to be ignored: when user A logged out with B's
    refresh token, B's session was closed, while the audit log recorded A's
    logout.
    """
    caller = await _new_user(client, admin_headers)
    victim = await _new_user(client, admin_headers)
    caller_tokens = await _login(client, caller["email"])
    victim_tokens = await _login(client, victim["email"])

    response = await client.post(
        "/api/v1/auth/logout",
        json={"refresh_token": victim_tokens["refresh_token"]},
        headers=_bearer(caller_tokens),
    )
    assert response.status_code == 200, response.text
    assert (await _refresh(client, victim_tokens["refresh_token"])).status_code == 200
    # Someone else's token does not name the session to close: the caller's own session closes.
    assert (await client.get("/api/v1/auth/me", headers=_bearer(caller_tokens))).status_code == 401


async def test_logging_out_ends_every_access_token_of_the_session_chain(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """An access token issued BEFORE the refresh belongs to the same session.

    Once the refresh token is rotated the session goes on with the new one: the old
    access token (two tabs) keeps working; when the chain's tip is closed by logout, it is
    rejected too.
    """
    user = await _new_user(client, admin_headers)
    first = await _login(client, user["email"])
    renewed = (await _refresh(client, first["refresh_token"])).json()
    assert (await client.get("/api/v1/auth/me", headers=_bearer(first))).status_code == 200

    response = await client.post(
        "/api/v1/auth/logout",
        json={"refresh_token": renewed["refresh_token"]},
        headers=_bearer(renewed),
    )
    assert response.status_code == 200, response.text
    for tokens in (first, renewed):
        refused = await client.get("/api/v1/auth/me", headers=_bearer(tokens))
        assert refused.status_code == 401 and refused.json()["code"] == "session_revoked"


async def test_a_closed_session_cannot_open_a_stream_with_the_legacy_query_token(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """SSE's old `?token=` path follows the same rule as the token in the header.

    This path used to only decode the token: a token of a session closed by
    logout or a password change could still open a stream.
    """
    user = await _new_user(client, admin_headers)
    tokens = await _login(client, user["email"])
    logout = await client.post("/api/v1/auth/logout", headers=_bearer(tokens))
    assert logout.status_code == 200, logout.text
    refused = await client.get("/api/v1/system/stream", params={"token": tokens["access_token"]})
    assert refused.status_code == 401 and refused.json()["code"] == "session_revoked"


async def test_logging_out_needs_a_session(client: Any) -> None:
    response = await client.post("/api/v1/auth/logout", json={"refresh_token": "x"})
    assert response.status_code == 401


# --- POST /auth/refresh ---------------------------------------------------------------


async def test_a_refreshed_access_token_works_and_the_refresh_is_audited(
    client: Any, admin_headers: dict[str, str]
) -> None:
    from app.core.config import settings

    user = await _new_user(client, admin_headers)
    tokens = await _login(client, user["email"])

    response = await _refresh(client, tokens["refresh_token"])
    assert response.status_code == 200, response.text
    renewed = response.json()
    assert renewed["user"]["email"] == user["email"]
    assert renewed["expires_in"] == settings.access_token_ttl_minutes * 60
    assert renewed["refresh_token"] != tokens["refresh_token"]

    me = await client.get("/api/v1/auth/me", headers=_bearer(renewed))
    assert me.status_code == 200 and me.json()["id"] == user["id"]
    # A rotated token cannot be used a second time (within the concurrent refresh window
    # it is only rejected, the session is not closed).
    again = await _refresh(client, tokens["refresh_token"])
    assert again.status_code == 401 and again.json()["code"] == "refresh_race"
    assert (await client.get("/api/v1/auth/me", headers=_bearer(renewed))).status_code == 200
    # The new token is rotated in its turn too.
    assert (await _refresh(client, renewed["refresh_token"])).status_code == 200

    rows = await _audit_rows(client, admin_headers, "auth.token_refresh", user["email"])
    assert len(rows) == 2
    assert all(row["user_id"] == user["id"] for row in rows)


async def test_a_refresh_reflects_the_roles_the_user_has_now(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """A role change shows in the response and in permissions on the next refresh."""
    user = await _new_user(client, admin_headers, ["researcher"])
    tokens = await _login(client, user["email"])
    assert tokens["user"]["roles"] == ["researcher"]

    changed = await client.patch(
        f"/api/v1/users/{user['id']}", json={"roles": ["viewer"]}, headers=admin_headers
    )
    assert changed.status_code == 200, changed.text
    renewed = await _refresh(client, tokens["refresh_token"])
    assert renewed.status_code == 200, renewed.text
    assert renewed.json()["user"]["roles"] == ["viewer"]
    me = (await client.get("/api/v1/auth/me", headers=_bearer(renewed.json()))).json()
    assert me["permissions"]["read_only"] is True
    assert "projects:create" not in me["permissions"]["global"]


async def test_an_access_token_is_not_a_refresh_token(
    client: Any, admin_headers: dict[str, str]
) -> None:
    user = await _new_user(client, admin_headers)
    tokens = await _login(client, user["email"])
    response = await _refresh(client, tokens["access_token"])
    assert response.status_code == 401
    assert response.json()["code"] == "invalid_token_type"


async def test_a_deactivated_user_cannot_refresh(
    client: Any, admin_headers: dict[str, str]
) -> None:
    user = await _new_user(client, admin_headers)
    tokens = await _login(client, user["email"])
    deactivated = await client.patch(
        f"/api/v1/users/{user['id']}", json={"is_active": False}, headers=admin_headers
    )
    assert deactivated.status_code == 200, deactivated.text

    refused = await _refresh(client, tokens["refresh_token"])
    assert refused.status_code == 401
    assert refused.json()["code"] == "user_inactive"
    me = await client.get("/api/v1/auth/me", headers=_bearer(tokens))
    assert me.status_code == 401 and me.json()["code"] == "user_inactive"


# --- GET /api-tokens/scopes -----------------------------------------------------------


async def test_the_scope_catalog_is_exactly_what_token_creation_accepts(
    client: Any, admin_headers: dict[str, str]
) -> None:
    from app.services import api_tokens

    user = await _new_user(client, admin_headers)
    headers = _bearer(await _login(client, user["email"]))
    response = await client.get("/api/v1/api-tokens/scopes", headers=headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert [item["key"] for item in body["scopes"]] == list(api_tokens.SCOPES)
    assert all(item["description"] for item in body["scopes"])
    assert body["max_lifetime_days"] == api_tokens.MAX_LIFETIME_DAYS

    # Every listed scope and the longest lifetime are accepted; one day more is not.
    for item in body["scopes"]:
        created = await client.post(
            "/api/v1/api-tokens",
            json={
                "name": f"kapsam-{item['key']}",
                "scopes": [item["key"]],
                "lifetime_days": body["max_lifetime_days"],
            },
            headers=headers,
        )
        assert created.status_code == 201, (item, created.text)
        assert created.json()["scopes"] == [item["key"]]
    too_long = await client.post(
        "/api/v1/api-tokens",
        json={"name": "uzun", "scopes": ["read"], "lifetime_days": body["max_lifetime_days"] + 1},
        headers=headers,
    )
    assert too_long.status_code == 422
    unknown = await client.post(
        "/api/v1/api-tokens",
        json={"name": "yok", "scopes": ["admin:everything"], "lifetime_days": 1},
        headers=headers,
    )
    assert unknown.status_code == 422
    assert unknown.json()["code"] == "unknown_token_scope"
    assert {item["key"] for item in body["scopes"]} == set(unknown.json()["detail"]["allowed"])


async def test_the_scope_catalog_needs_a_session_not_a_token(
    client: Any, admin_headers: dict[str, str]
) -> None:
    assert (await client.get("/api/v1/api-tokens/scopes")).status_code == 401
    user = await _new_user(client, admin_headers)
    headers = _bearer(await _login(client, user["email"]))
    created = await client.post(
        "/api/v1/api-tokens",
        json={"name": "katalog", "scopes": ["read"], "lifetime_days": 1},
        headers=headers,
    )
    assert created.status_code == 201, created.text
    with_token = await client.get(
        "/api/v1/api-tokens/scopes",
        headers={"Authorization": f"Bearer {created.json()['token']}"},
    )
    assert with_token.status_code == 403
    assert with_token.json()["code"] == "api_token_not_allowed"


async def test_a_read_only_account_sees_the_catalog_but_creates_only_read_tokens(
    client: Any, admin_headers: dict[str, str]
) -> None:
    user = await _new_user(client, admin_headers, ["viewer"])
    headers = _bearer(await _login(client, user["email"]))
    listed = await client.get("/api/v1/api-tokens/scopes", headers=headers)
    assert listed.status_code == 200
    assert "training:write" in {item["key"] for item in listed.json()["scopes"]}
    refused = await client.post(
        "/api/v1/api-tokens",
        json={"name": "yazma", "scopes": ["training:write"], "lifetime_days": 1},
        headers=headers,
    )
    assert refused.status_code == 422
    assert refused.json()["code"] == "token_scope_exceeds_role"
