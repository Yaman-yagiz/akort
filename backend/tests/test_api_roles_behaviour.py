"""Permission catalog and custom role update: a change reaches the role's holders at once.

A role update does not just change the record; it changes what users holding that
role can do on their next request (no new login needed). Built-in roles and
refused updates change nothing.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import login, requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

PASSWORD = "rol-davranis-12345"


async def _user(client: Any, admin: dict[str, str], roles: list[str]) -> dict[str, Any]:
    email = f"rol-{uuid.uuid4().hex[:8]}@example.com"
    created = await client.post(
        "/api/v1/users",
        json={"email": email, "password": PASSWORD, "display_name": email, "roles": roles},
        headers=admin,
    )
    assert created.status_code == 201, created.text
    return {
        "id": created.json()["id"],
        "email": email,
        "headers": await login(client, email, PASSWORD),
    }


async def _role(
    client: Any, admin: dict[str, str], scope: str, permissions: list[str], **extra: Any
) -> dict[str, Any]:
    response = await client.post(
        "/api/v1/roles",
        json={
            "name": f"ozel-{uuid.uuid4().hex[:6]}",
            "scope": scope,
            "title": "Ozel rol",
            "permissions": permissions,
            **extra,
        },
        headers=admin,
    )
    assert response.status_code == 201, response.text
    return dict(response.json())


async def _listed(client: Any, headers: dict[str, str], role_id: str) -> dict[str, Any]:
    roles = (await client.get("/api/v1/roles", headers=headers)).json()
    return dict(next(r for r in roles if r["id"] == role_id))


async def _project(client: Any, headers: dict[str, str]) -> str:
    response = await client.post(
        "/api/v1/projects",
        json={"name": f"rol-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


async def _dataset(client: Any, headers: dict[str, str], project_id: str) -> Any:
    return await client.post(
        "/api/v1/datasets",
        json={
            "project_id": project_id,
            "name": f"ds-{uuid.uuid4().hex[:8]}",
            "modality": "text",
            "task_type": "llm-sft",
            "dataset_format": "instruction",
            "classification": "internal",
        },
        headers=headers,
    )


# --- GET /roles/permissions ------------------------------------------------------------


async def test_the_permission_catalog_lists_every_permission_once_with_its_scope(
    client: Any, admin_headers: dict[str, str]
) -> None:
    from app.core import permissions as perms

    response = await client.get("/api/v1/roles/permissions", headers=admin_headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert [row["code"] for row in body] == [p.code for p in perms.CATALOG]
    for row, permission in zip(body, perms.CATALOG, strict=True):
        assert row == {
            "code": permission.code,
            "scope": str(permission.scope),
            "description": permission.description,
            "read": permission.read,
        }
    assert {row["code"] for row in body if row["scope"] == "global"} == perms.GLOBAL_CODES
    assert {row["code"] for row in body if row["scope"] == "project"} == perms.PROJECT_CODES
    assert {row["code"] for row in body if row["read"]} == perms.READ_CODES


async def test_the_catalog_is_readable_by_every_role_with_roles_read(
    client: Any, admin_headers: dict[str, str]
) -> None:
    expected = (await client.get("/api/v1/roles/permissions", headers=admin_headers)).json()
    for role in ("researcher", "operator", "security_auditor"):
        user = await _user(client, admin_headers, [role])
        response = await client.get("/api/v1/roles/permissions", headers=user["headers"])
        assert response.status_code == 200, role
        assert response.json() == expected, role


# --- PATCH /roles/{role_id} ------------------------------------------------------------


async def test_updating_a_custom_global_role_changes_what_its_holders_can_do_at_once(
    client: Any, admin_headers: dict[str, str]
) -> None:
    role = await _role(client, admin_headers, "global", ["audit:read"])
    holder = await _user(client, admin_headers, [role["name"]])
    assert (await client.get("/api/v1/audit-logs", headers=holder["headers"])).status_code == 200
    assert (await client.get("/api/v1/users", headers=holder["headers"])).status_code == 403

    response = await client.patch(
        f"/api/v1/roles/{role['id']}",
        json={
            "title": "Kullanici okuyucu",
            "description": "Yalnizca kullanici listesi",
            "permissions": ["users:read"],
        },
        headers=admin_headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["id"] == role["id"] and body["name"] == role["name"]
    assert body["title"] == "Kullanici okuyucu"
    assert body["description"] == "Yalnizca kullanici listesi"
    assert body["permissions"] == ["users:read"]
    assert body["is_builtin"] is False and body["assigned"] == 1
    assert await _listed(client, admin_headers, role["id"]) == body

    # Same session, no new login: the new permission applies, the old one is gone.
    refused = await client.get("/api/v1/audit-logs", headers=holder["headers"])
    assert refused.status_code == 403
    assert refused.json()["detail"]["permission"] == "audit:read"
    assert (await client.get("/api/v1/users", headers=holder["headers"])).status_code == 200

    audit = await client.get(
        "/api/v1/audit-logs",
        params={"action": "role.update", "object_id": role["id"]},
        headers=admin_headers,
    )
    rows = audit.json()["items"]
    assert len(rows) == 1
    assert rows[0]["detail"]["name"] == role["name"]
    assert rows[0]["detail"]["before"] == {"permissions": ["audit:read"], "read_only": False}
    assert rows[0]["detail"]["after"] == {"permissions": ["users:read"], "read_only": False}


async def test_a_custom_project_role_update_reaches_its_members(
    client: Any, admin_headers: dict[str, str]
) -> None:
    role = await _role(client, admin_headers, "project", [])
    assert role["permissions"] == ["project:read"]
    owner = await _user(client, admin_headers, ["researcher"])
    member = await _user(client, admin_headers, ["researcher"])
    project_id = await _project(client, owner["headers"])
    added = await client.post(
        f"/api/v1/projects/{project_id}/members",
        json={"email": member["email"], "role": role["name"]},
        headers=owner["headers"],
    )
    assert added.status_code == 201, added.text
    refused = await _dataset(client, member["headers"], project_id)
    assert refused.status_code == 403
    assert refused.json()["detail"]["permission"] == "dataset:write"

    patched = await client.patch(
        f"/api/v1/roles/{role['id']}",
        json={"permissions": ["dataset:write"]},
        headers=admin_headers,
    )
    assert patched.status_code == 200, patched.text
    # A project role always reads the project; the read permission is added automatically.
    assert patched.json()["permissions"] == ["dataset:write", "project:read"]
    assert patched.json()["assigned"] == 1
    assert (await _dataset(client, member["headers"], project_id)).status_code == 201


async def test_marking_a_custom_role_read_only_caps_project_writes(
    client: Any, admin_headers: dict[str, str]
) -> None:
    role = await _role(client, admin_headers, "global", ["projects:create"])
    holder = await _user(client, admin_headers, [role["name"]])
    project_id = await _project(client, holder["headers"])
    assert (await _dataset(client, holder["headers"], project_id)).status_code == 201

    capped = await client.patch(
        f"/api/v1/roles/{role['id']}", json={"read_only": True}, headers=admin_headers
    )
    assert capped.status_code == 200 and capped.json()["read_only"] is True
    # Even as owner in its own project, a read-only account cannot write; it reads.
    assert (await _dataset(client, holder["headers"], project_id)).status_code == 403
    me = (await client.get("/api/v1/auth/me", headers=holder["headers"])).json()
    assert me["permissions"]["read_only"] is True
    assert me["permissions"]["projects"][project_id] == ["project:read"]
    detail = await client.get(f"/api/v1/projects/{project_id}", headers=holder["headers"])
    assert detail.status_code == 200

    lifted = await client.patch(
        f"/api/v1/roles/{role['id']}", json={"read_only": False}, headers=admin_headers
    )
    assert lifted.status_code == 200 and lifted.json()["read_only"] is False
    assert (await _dataset(client, holder["headers"], project_id)).status_code == 201


async def test_a_refused_role_update_leaves_the_role_as_it_was(
    client: Any, admin_headers: dict[str, str]
) -> None:
    role = await _role(client, admin_headers, "project", ["dataset:write"])
    before = await _listed(client, admin_headers, role["id"])

    cases = [
        ({"title": "Yeni ad", "permissions": ["users:manage"]}, "permission_scope_mismatch"),
        ({"title": "Yeni ad", "permissions": ["yok:boyle"]}, "unknown_permission"),
        ({"title": "Yeni ad", "read_only": True}, "read_only_global_only"),
    ]
    for payload, code in cases:
        response = await client.patch(
            f"/api/v1/roles/{role['id']}", json=payload, headers=admin_headers
        )
        assert response.status_code == 422, (payload, response.text)
        assert response.json()["code"] == code
    # The title had changed in the same request; the error rolled back the whole change.
    assert await _listed(client, admin_headers, role["id"]) == before
    audit = await client.get(
        "/api/v1/audit-logs",
        params={"action": "role.update", "object_id": role["id"]},
        headers=admin_headers,
    )
    assert audit.json()["total"] == 0


async def test_builtin_roles_cannot_be_edited_even_by_an_admin(
    client: Any, admin_headers: dict[str, str]
) -> None:
    from app.core import permissions as perms

    roles = (await client.get("/api/v1/roles", headers=admin_headers)).json()
    admin_role = next(r for r in roles if r["scope"] == "global" and r["name"] == "admin")
    viewer_role = next(r for r in roles if r["scope"] == "global" and r["name"] == "viewer")
    for role, payload in (
        (admin_role, {"permissions": ["audit:read"]}),
        (viewer_role, {"read_only": False}),
        (viewer_role, {"title": "Herkes yazar"}),
    ):
        response = await client.patch(
            f"/api/v1/roles/{role['id']}", json=payload, headers=admin_headers
        )
        assert response.status_code == 409, payload
        assert response.json()["code"] == "role_builtin"

    after = {r["id"]: r for r in (await client.get("/api/v1/roles", headers=admin_headers)).json()}
    assert after[admin_role["id"]]["permissions"] == sorted(perms.ALL_CODES)
    assert after[viewer_role["id"]]["read_only"] is True
    assert after[viewer_role["id"]]["title"] == perms.BUILTIN_GLOBAL["viewer"].title


async def test_only_role_managers_can_update_roles(
    client: Any, admin_headers: dict[str, str], researcher_headers: dict[str, str]
) -> None:
    role = await _role(client, admin_headers, "global", ["audit:read"])
    refused = await client.patch(
        f"/api/v1/roles/{role['id']}", json={"permissions": []}, headers=researcher_headers
    )
    assert refused.status_code == 403
    assert refused.json()["code"] == "permission_denied"
    assert refused.json()["detail"]["permission"] == "roles:manage"
    assert (await _listed(client, admin_headers, role["id"]))["permissions"] == ["audit:read"]


async def test_updating_an_unknown_role_is_not_found(
    client: Any, admin_headers: dict[str, str]
) -> None:
    response = await client.patch(
        f"/api/v1/roles/{uuid.uuid4()}", json={"title": "Yok"}, headers=admin_headers
    )
    assert response.status_code == 404
