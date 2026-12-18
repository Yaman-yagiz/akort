"""Removing a member (`/projects/{id}/members/{uid}/remove`): the removed user loses access.

The response saying "removed" is not enough: the removed user's next request must
not reach the project, its datasets or the list; the records they created must not
be deleted (guide 12-yonetim). A refused removal changes nothing.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import login, requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

PASSWORD = "uye-davranis-12345"


async def _user(client: Any, admin: dict[str, str]) -> dict[str, Any]:
    email = f"uye-{uuid.uuid4().hex[:8]}@example.com"
    created = await client.post(
        "/api/v1/users",
        json={"email": email, "password": PASSWORD, "display_name": email, "roles": ["researcher"]},
        headers=admin,
    )
    assert created.status_code == 201, created.text
    return {
        "id": created.json()["id"],
        "email": email,
        "headers": await login(client, email, PASSWORD),
    }


async def _project(client: Any, headers: dict[str, str]) -> str:
    response = await client.post(
        "/api/v1/projects",
        json={"name": f"uye-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


async def _add(
    client: Any, headers: dict[str, str], project_id: str, email: str, role: str
) -> None:
    response = await client.post(
        f"/api/v1/projects/{project_id}/members",
        json={"email": email, "role": role},
        headers=headers,
    )
    assert response.status_code == 201, response.text


async def _remove(
    client: Any, headers: dict[str, str], project_id: str, member_id: str, confirm: str
) -> Any:
    return await client.post(
        f"/api/v1/projects/{project_id}/members/{member_id}/remove",
        json={"confirm_name": confirm, "reason": "ekip degisti"},
        headers=headers,
    )


async def _member_emails(client: Any, headers: dict[str, str], project_id: str) -> set[str]:
    response = await client.get(f"/api/v1/projects/{project_id}/members", headers=headers)
    assert response.status_code == 200, response.text
    return {row["email"] for row in response.json()}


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


async def _visible_project_ids(client: Any, headers: dict[str, str]) -> set[str]:
    response = await client.get("/api/v1/projects", params={"limit": 200}, headers=headers)
    assert response.status_code == 200, response.text
    return {item["id"] for item in response.json()["items"]}


async def test_a_removed_member_loses_access_but_their_records_stay(
    client: Any, admin_headers: dict[str, str]
) -> None:
    owner = await _user(client, admin_headers)
    member = await _user(client, admin_headers)
    project_id = await _project(client, owner["headers"])
    await _add(client, owner["headers"], project_id, member["email"], "contributor")
    created = await _dataset(client, member["headers"], project_id)
    assert created.status_code == 201, created.text
    dataset_id = created.json()["id"]
    assert project_id in await _visible_project_ids(client, member["headers"])

    response = await _remove(client, owner["headers"], project_id, member["id"], member["email"])
    assert response.status_code == 200, response.text
    assert response.json() == {"removed": member["email"]}

    # The next request with the same session: project, dataset and writes are closed.
    denied = await client.get(f"/api/v1/projects/{project_id}", headers=member["headers"])
    assert denied.status_code == 403
    assert (
        await client.get(f"/api/v1/datasets/{dataset_id}", headers=member["headers"])
    ).status_code == 403
    assert (await _dataset(client, member["headers"], project_id)).status_code == 403
    assert project_id not in await _visible_project_ids(client, member["headers"])
    me = (await client.get("/api/v1/auth/me", headers=member["headers"])).json()
    assert project_id not in me["project_roles"]
    assert project_id not in me["permissions"]["projects"]

    # Gone from the member list; the dataset they created was not deleted.
    assert await _member_emails(client, owner["headers"], project_id) == {owner["email"]}
    kept = await client.get(f"/api/v1/datasets/{dataset_id}", headers=owner["headers"])
    assert kept.status_code == 200

    removal = await client.get(
        "/api/v1/audit-logs",
        params={"action": "project.member_remove", "project_id": project_id},
        headers=admin_headers,
    )
    rows = removal.json()["items"]
    assert len(rows) == 1
    assert rows[0]["actor_email"] == owner["email"]
    assert rows[0]["detail"] == {"member_email": member["email"], "reason": "ekip degisti"}
    denial = await client.get(
        "/api/v1/audit-logs",
        params={"action": "project.access_denied", "project_id": project_id},
        headers=admin_headers,
    )
    assert member["email"] in {row["actor_email"] for row in denial.json()["items"]}


async def test_the_confirmation_must_name_the_member(
    client: Any, admin_headers: dict[str, str]
) -> None:
    owner = await _user(client, admin_headers)
    member = await _user(client, admin_headers)
    project_id = await _project(client, owner["headers"])
    await _add(client, owner["headers"], project_id, member["email"], "viewer")

    wrong = await _remove(client, owner["headers"], project_id, member["id"], owner["email"])
    assert wrong.status_code == 422
    assert wrong.json()["code"] == "confirmation_mismatch"
    assert member["email"] in await _member_emails(client, owner["headers"], project_id)
    assert (
        await client.get(f"/api/v1/projects/{project_id}", headers=member["headers"])
    ).status_code == 200

    # The email matches regardless of case and surrounding whitespace.
    shouted = await _remove(
        client, owner["headers"], project_id, member["id"], f"  {member['email'].upper()} "
    )
    assert shouted.status_code == 200, shouted.text
    assert member["email"] not in await _member_emails(client, owner["headers"], project_id)


async def test_only_member_managers_can_remove_members(
    client: Any, admin_headers: dict[str, str]
) -> None:
    owner = await _user(client, admin_headers)
    maintainer = await _user(client, admin_headers)
    member = await _user(client, admin_headers)
    project_id = await _project(client, owner["headers"])
    await _add(client, owner["headers"], project_id, maintainer["email"], "maintainer")
    await _add(client, owner["headers"], project_id, member["email"], "contributor")

    refused = await _remove(
        client, maintainer["headers"], project_id, member["id"], member["email"]
    )
    assert refused.status_code == 403
    assert refused.json()["detail"]["permission"] == "project:members"
    assert member["email"] in await _member_emails(client, owner["headers"], project_id)
    assert (await _dataset(client, member["headers"], project_id)).status_code == 201

    # An admin who is not a member manages members in every project.
    by_admin = await _remove(client, admin_headers, project_id, member["id"], member["email"])
    assert by_admin.status_code == 200, by_admin.text


async def test_a_removed_creator_does_not_come_back_while_another_owner_exists(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """A creator with owner membership stays out once removed from the project (services/rbac)."""
    creator = await _user(client, admin_headers)
    successor = await _user(client, admin_headers)
    project_id = await _project(client, creator["headers"])
    await _add(client, creator["headers"], project_id, successor["email"], "owner")

    removed = await _remove(
        client, successor["headers"], project_id, creator["id"], creator["email"]
    )
    assert removed.status_code == 200, removed.text
    assert (
        await client.get(f"/api/v1/projects/{project_id}", headers=creator["headers"])
    ).status_code == 403
    assert project_id not in await _visible_project_ids(client, creator["headers"])
    assert await _member_emails(client, successor["headers"], project_id) == {successor["email"]}
    # The last remaining owner can no longer be removed.
    last = await _remove(client, admin_headers, project_id, successor["id"], successor["email"])
    assert last.status_code == 409 and last.json()["code"] == "last_project_owner"


async def test_removing_someone_who_is_not_a_member_is_not_found(
    client: Any, admin_headers: dict[str, str]
) -> None:
    owner = await _user(client, admin_headers)
    outsider = await _user(client, admin_headers)
    project_id = await _project(client, owner["headers"])
    for member_id in (outsider["id"], str(uuid.uuid4())):
        response = await _remove(client, owner["headers"], project_id, member_id, "x@y.z")
        assert response.status_code == 404, member_id
