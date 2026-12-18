"""User deletion and its safeguards.

Deletion is PERMANENT: the user's ownership fields (`created_by_id` etc.)
become NULL. The audit log stays readable anyway because
`audit_logs.actor_email` is stored separately.

Two safeguards keep the system from locking itself out: you cannot delete
yourself and you cannot delete the last admin.
"""

from __future__ import annotations

from typing import Any

import pytest


async def _create_user(
    client: Any, headers: dict[str, str], email: str, roles: list[str]
) -> dict[str, Any]:
    response = await client.post(
        "/api/v1/users",
        json={
            "email": email,
            "display_name": email.split("@")[0],
            "password": "parola12345",
            "roles": roles,
        },
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return response.json()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_delete_requires_the_exact_email(client: Any, admin_headers: dict[str, str]) -> None:
    """The display name is not unique; confirmation asks for the EMAIL."""
    created = await _create_user(client, admin_headers, "silinecek@example.com", ["viewer"])

    wrong = await client.request(
        "DELETE",
        f"/api/v1/users/{created['id']}",
        json={"confirm_name": created["display_name"]},
        headers=admin_headers,
    )
    assert wrong.status_code == 422
    assert wrong.json()["code"] == "confirmation_mismatch"

    right = await client.request(
        "DELETE",
        f"/api/v1/users/{created['id']}",
        json={"confirm_name": "silinecek@example.com"},
        headers=admin_headers,
    )
    assert right.status_code == 200, right.text

    gone = await client.get("/api/v1/users?limit=100", headers=admin_headers)
    emails = {row["email"] for row in gone.json()["items"]}
    assert "silinecek@example.com" not in emails


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cannot_delete_yourself(client: Any, admin_headers: dict[str, str]) -> None:
    """Prevents accidentally losing your own access."""
    me = await client.get("/api/v1/auth/me", headers=admin_headers)
    my_id, my_email = me.json()["id"], me.json()["email"]

    response = await client.request(
        "DELETE",
        f"/api/v1/users/{my_id}",
        json={"confirm_name": my_email},
        headers=admin_headers,
    )
    assert response.status_code == 409
    assert response.json()["code"] == "cannot_delete_self"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_last_admin_cannot_be_deactivated(client: Any, admin_headers: dict[str, str]) -> None:
    """The real lockout risk was not DELETING but DEACTIVATING.

    The update endpoint had no check at all: an admin could deactivate the last
    admin and close user management to everyone.
    """
    me = await client.get("/api/v1/auth/me", headers=admin_headers)
    my_id = me.json()["id"]

    response = await client.patch(
        f"/api/v1/users/{my_id}",
        json={"is_active": False},
        headers=admin_headers,
    )
    assert response.status_code == 409
    assert response.json()["code"] == "last_admin"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_last_admin_cannot_drop_the_admin_role(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """Removing the role hits the same gate."""
    me = await client.get("/api/v1/auth/me", headers=admin_headers)

    response = await client.patch(
        f"/api/v1/users/{me.json()['id']}",
        json={"roles": ["researcher"]},
        headers=admin_headers,
    )
    assert response.status_code == 409
    assert response.json()["code"] == "last_admin"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_a_second_admin_may_be_demoted(client: Any, admin_headers: dict[str, str]) -> None:
    """The safeguard must NOT BLOCK when it is really needed.

    Note: the second account created for this test is demoted, NOT the seed
    admin. Tests share the same database; permanently demoting the seed admin's
    role would make every later test return 403.
    """
    second = await _create_user(client, admin_headers, "dusurulecek@example.com", ["admin"])

    response = await client.patch(
        f"/api/v1/users/{second['id']}",
        json={"roles": ["researcher"]},
        headers=admin_headers,
    )
    assert response.status_code == 200, response.text
    assert response.json()["roles"] == ["researcher"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_deletion_is_audited_with_a_readable_actor(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """A deleted account must stay readable from the log."""
    created = await _create_user(client, admin_headers, "denetim@example.com", ["researcher"])
    await client.request(
        "DELETE",
        f"/api/v1/users/{created['id']}",
        json={"confirm_name": "denetim@example.com"},
        headers=admin_headers,
    )

    logs = await client.get("/api/v1/audit-logs?action=user.delete", headers=admin_headers)
    assert logs.status_code == 200, logs.text
    rows = logs.json()["items"]
    assert rows, "the delete was not written to the audit log"
    latest = rows[0]
    assert latest["actor_email"]
    assert latest["detail"]["email"] == "denetim@example.com"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_researcher_cannot_delete_users(
    client: Any, researcher_headers: dict[str, str], admin_headers: dict[str, str]
) -> None:
    created = await _create_user(client, admin_headers, "korunan@example.com", ["viewer"])
    response = await client.request(
        "DELETE",
        f"/api/v1/users/{created['id']}",
        json={"confirm_name": "korunan@example.com"},
        headers=researcher_headers,
    )
    assert response.status_code == 403
