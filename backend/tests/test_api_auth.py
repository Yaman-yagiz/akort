"""Authentication and authorization integration tests."""

from __future__ import annotations

from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


async def test_health_and_readiness(client: Any) -> None:
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

    ready = await client.get("/health/ready")
    body = ready.json()
    # MLflow is unreachable in tests; DB/Redis/MinIO must be green.
    assert body["checks"]["database"] is True
    assert body["checks"]["redis"] is True
    assert body["checks"]["minio"] is True


async def test_login_returns_tokens_and_user(client: Any) -> None:
    response = await client.post(
        "/api/v1/auth/login",
        json={"email": "researcher@example.com", "password": "researcher12345"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["access_token"] and body["refresh_token"]
    assert body["user"]["email"] == "researcher@example.com"
    assert "researcher" in body["user"]["roles"]
    # The secret never appears in any response (Section 13.1).
    assert "password" not in response.text
    assert "password_hash" not in response.text


async def test_login_with_wrong_password_is_denied(client: Any) -> None:
    response = await client.post(
        "/api/v1/auth/login", json={"email": "researcher@example.com", "password": "yanlisparola"}
    )
    assert response.status_code == 401
    assert response.json()["code"] == "invalid_credentials"


async def test_me_requires_token(client: Any) -> None:
    assert (await client.get("/api/v1/auth/me")).status_code == 401


async def test_refresh_rotates_token(client: Any) -> None:
    login = await client.post(
        "/api/v1/auth/login",
        json={"email": "researcher@example.com", "password": "researcher12345"},
    )
    refresh_token = login.json()["refresh_token"]
    response = await client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_token})
    assert response.status_code == 200
    assert response.json()["refresh_token"] != refresh_token

    # The old token cannot be reused.
    reuse = await client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_token})
    assert reuse.status_code == 401


async def test_viewer_cannot_create_project(client: Any, viewer_headers: dict[str, str]) -> None:
    response = await client.post(
        "/api/v1/projects", json={"name": "yasak proje"}, headers=viewer_headers
    )
    assert response.status_code == 403
    # Permission model (RBAC): the rejection carries the code and the missing permission.
    assert response.json()["code"] == "permission_denied"
    assert response.json()["detail"]["permission"] == "projects:create"


async def test_viewer_cannot_read_audit_logs(client: Any, viewer_headers: dict[str, str]) -> None:
    assert (await client.get("/api/v1/audit-logs", headers=viewer_headers)).status_code == 403


async def test_admin_can_read_audit_logs(client: Any, admin_headers: dict[str, str]) -> None:
    response = await client.get("/api/v1/audit-logs", headers=admin_headers)
    assert response.status_code == 200
    actions = {item["action"] for item in response.json()["items"]}
    assert "auth.login" in actions


async def test_failed_login_is_audited(client: Any, admin_headers: dict[str, str]) -> None:
    await client.post(
        "/api/v1/auth/login", json={"email": "researcher@example.com", "password": "bilerekyanlis"}
    )
    response = await client.get(
        "/api/v1/audit-logs", params={"action": "auth.login_failed"}, headers=admin_headers
    )
    assert response.status_code == 200
    assert response.json()["total"] >= 1
    assert response.json()["items"][0]["result"] == "denied"


# --- Closing sessions ---------------------------------------------------------------


async def _new_user(client: Any, admin_headers: dict[str, str], password: str) -> str:
    """Keep the shared demo accounts' passwords unchanged: a user just for this test."""
    import uuid

    email = f"oturum-{uuid.uuid4().hex[:8]}@example.com"
    response = await client.post(
        "/api/v1/users",
        json={
            "email": email,
            "display_name": "Oturum Testi",
            "password": password,
            "roles": ["researcher"],
        },
        headers=admin_headers,
    )
    assert response.status_code == 201, response.text
    return email


async def _login(client: Any, email: str, password: str) -> dict[str, Any]:
    response = await client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert response.status_code == 200, response.text
    return dict(response.json())


def _bearer(tokens: dict[str, Any]) -> dict[str, str]:
    return {"Authorization": f"Bearer {tokens['access_token']}"}


async def _audit_actions(client: Any, admin_headers: dict[str, str]) -> list[str]:
    response = await client.get("/api/v1/audit-logs", params={"limit": 100}, headers=admin_headers)
    return [item["action"] for item in response.json()["items"]]


async def _age_rotation(email: str, seconds: int) -> None:
    """Moves rotated tokens into the past (outside the concurrent refresh window)."""
    from datetime import timedelta

    from app.db.session import session_scope
    from app.models.identity import RefreshToken, User
    from sqlalchemy import select, update

    async with session_scope() as session:
        user_id = (await session.execute(select(User.id).where(User.email == email))).scalar_one()
        await session.execute(
            update(RefreshToken)
            .where(RefreshToken.user_id == user_id, RefreshToken.revoked_at.is_not(None))
            .values(revoked_at=RefreshToken.revoked_at - timedelta(seconds=seconds))
        )


async def test_two_tabs_refreshing_at_once_do_not_sign_the_user_out(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """Two tabs refresh the same token at the same time: the second is not counted as theft."""
    email = await _new_user(client, admin_headers, "ilk-parola-123")
    tokens = await _login(client, email, "ilk-parola-123")
    first = await client.post(
        "/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]}
    )
    second = await client.post(
        "/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]}
    )
    assert first.status_code == 200
    assert second.status_code == 401 and second.json()["code"] == "refresh_race"
    # The first tab's session goes on.
    assert (await client.get("/api/v1/auth/me", headers=_bearer(first.json()))).status_code == 200
    again = await client.post(
        "/api/v1/auth/refresh", json={"refresh_token": first.json()["refresh_token"]}
    )
    assert again.status_code == 200


async def test_a_reused_refresh_token_closes_every_session_for_good(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """When a stolen refresh token is caught, all sessions are closed.

    The revocation used to be ROLLED BACK together with the error (when the
    request ends with 401, `get_db` rolls back): the stolen session stayed open.
    """
    email = await _new_user(client, admin_headers, "ilk-parola-123")
    laptop = await _login(client, email, "ilk-parola-123")
    phone = await _login(client, email, "ilk-parola-123")
    rotated = await client.post(
        "/api/v1/auth/refresh", json={"refresh_token": laptop["refresh_token"]}
    )
    assert rotated.status_code == 200
    await _age_rotation(email, 120)

    reuse = await client.post(
        "/api/v1/auth/refresh", json={"refresh_token": laptop["refresh_token"]}
    )
    assert reuse.status_code == 401
    assert reuse.json()["code"] == "refresh_reused"

    # Permanent: refreshing from the other device and with the rotated token is rejected too.
    for token in (phone["refresh_token"], rotated.json()["refresh_token"]):
        again = await client.post("/api/v1/auth/refresh", json={"refresh_token": token})
        assert again.status_code == 401, token
    # Issued access tokens are invalid too.
    me = await client.get("/api/v1/auth/me", headers=_bearer(phone))
    assert me.status_code == 401
    assert me.json()["code"] == "session_revoked"
    assert "auth.refresh_reused" in await _audit_actions(client, admin_headers)
    # Logging in again works.
    fresh = await _login(client, email, "ilk-parola-123")
    assert (await client.get("/api/v1/auth/me", headers=_bearer(fresh))).status_code == 200


async def test_changing_the_password_signs_out_other_sessions_and_keeps_this_one(
    client: Any, admin_headers: dict[str, str]
) -> None:
    email = await _new_user(client, admin_headers, "eski-parola-123")
    this_device = await _login(client, email, "eski-parola-123")
    other_device = await _login(client, email, "eski-parola-123")

    response = await client.post(
        "/api/v1/auth/change-password",
        json={"current_password": "eski-parola-123", "new_password": "yeni-parola-456"},
        headers=_bearer(this_device),
    )
    assert response.status_code == 200, response.text
    renewed = response.json()
    assert renewed["access_token"] and renewed["refresh_token"]

    # The other device: access and refresh tokens are invalid.
    stale = await client.get("/api/v1/auth/me", headers=_bearer(other_device))
    assert stale.status_code == 401 and stale.json()["code"] == "session_revoked"
    refresh = await client.post(
        "/api/v1/auth/refresh", json={"refresh_token": other_device["refresh_token"]}
    )
    assert refresh.status_code == 401
    # This device's OLD token is invalid too; the new token in the response is valid.
    assert (await client.get("/api/v1/auth/me", headers=_bearer(this_device))).status_code == 401
    assert (await client.get("/api/v1/auth/me", headers=_bearer(renewed))).status_code == 200
    refreshed = await client.post(
        "/api/v1/auth/refresh", json={"refresh_token": renewed["refresh_token"]}
    )
    assert refreshed.status_code == 200
    # The old password no longer works.
    old = await client.post(
        "/api/v1/auth/login", json={"email": email, "password": "eski-parola-123"}
    )
    assert old.status_code == 401
    actions = await _audit_actions(client, admin_headers)
    assert "user.password_change" in actions


async def test_an_admin_password_reset_signs_the_user_out(
    client: Any, admin_headers: dict[str, str]
) -> None:
    email = await _new_user(client, admin_headers, "ilk-parola-123")
    tokens = await _login(client, email, "ilk-parola-123")
    users = await client.get("/api/v1/users", params={"limit": 200}, headers=admin_headers)
    user_id = next(u["id"] for u in users.json()["items"] if u["email"] == email)

    reset = await client.patch(
        f"/api/v1/users/{user_id}", json={"password": "yonetici-verdi-789"}, headers=admin_headers
    )
    assert reset.status_code == 200, reset.text
    me = await client.get("/api/v1/auth/me", headers=_bearer(tokens))
    assert me.status_code == 401 and me.json()["code"] == "session_revoked"
    refresh = await client.post(
        "/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]}
    )
    assert refresh.status_code == 401
    await _login(client, email, "yonetici-verdi-789")
    assert "user.password_change" in await _audit_actions(client, admin_headers)


async def test_the_audit_log_ignores_a_forged_forwarded_for_header(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """`X-Forwarded-For` is a header the client writes; nginx overwrites `X-Real-IP`."""
    email = await _new_user(client, admin_headers, "ilk-parola-123")
    await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "ilk-parola-123"},
        headers={"X-Forwarded-For": "6.6.6.6"},
    )
    await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "ilk-parola-123"},
        headers={"X-Forwarded-For": "6.6.6.6", "X-Real-IP": "10.0.0.7"},
    )
    response = await client.get(
        "/api/v1/audit-logs", params={"limit": 50, "action": "auth.login"}, headers=admin_headers
    )
    mine = [item for item in response.json()["items"] if item.get("actor_email") == email]
    ips = {item.get("ip") for item in mine}
    assert "6.6.6.6" not in ips
    assert "10.0.0.7" in ips
