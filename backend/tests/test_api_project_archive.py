"""Project archiving and restoring.

The real problem: the archive endpoint existed but not in the UI, and it could not
be undone; QA projects piled up. Archiving deletes no data: the project drops out
of the default list, shows with `include_archived` and can be restored. Permanent
deletion deliberately does not exist.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


async def _create(client: Any, headers: dict[str, str]) -> dict[str, Any]:
    response = await client.post(
        "/api/v1/projects",
        json={"name": f"arsiv-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return dict(response.json())


async def _listed(client: Any, headers: dict[str, str], **params: Any) -> dict[str, Any]:
    response = await client.get(
        "/api/v1/projects", params={"limit": 200, **params}, headers=headers
    )
    assert response.status_code == 200, response.text
    return {item["id"]: item for item in response.json()["items"]}


async def _archive(client: Any, project: dict[str, Any], headers: dict[str, str]) -> Any:
    return await client.post(
        f"/api/v1/projects/{project['id']}/archive",
        json={"confirm_name": project["name"], "reason": "test"},
        headers=headers,
    )


async def test_archive_requires_the_exact_name_and_hides_the_project(
    client: Any, admin_headers: dict[str, str]
) -> None:
    project = await _create(client, admin_headers)

    wrong = await client.post(
        f"/api/v1/projects/{project['id']}/archive",
        json={"confirm_name": project["name"].upper()},
        headers=admin_headers,
    )
    assert wrong.status_code == 422
    assert wrong.json()["code"] == "confirmation_mismatch"
    assert project["id"] in await _listed(client, admin_headers)

    archived = await _archive(client, project, admin_headers)
    assert archived.status_code == 200, archived.text

    # The default list does not show archived ones; `include_archived` does.
    assert project["id"] not in await _listed(client, admin_headers)
    everything = await _listed(client, admin_headers, include_archived=True)
    assert everything[project["id"]]["archived_at"] is not None
    # Non-archived projects stay in the list too.
    assert any(item["archived_at"] is None for item in everything.values())

    again = await _archive(client, project, admin_headers)
    assert again.status_code == 409
    assert again.json()["code"] == "project_already_archived"


async def test_unarchive_restores_the_project_and_is_audited(
    client: Any, admin_headers: dict[str, str]
) -> None:
    from app.db.session import session_scope
    from app.models.identity import AuditLog
    from sqlalchemy import select

    project = await _create(client, admin_headers)
    assert (await _archive(client, project, admin_headers)).status_code == 200

    restored = await client.post(
        f"/api/v1/projects/{project['id']}/unarchive",
        json={"reason": "yanlislikla arsivlendi"},
        headers=admin_headers,
    )
    assert restored.status_code == 200, restored.text
    assert restored.json()["archived_at"] is None
    assert project["id"] in await _listed(client, admin_headers)

    async with session_scope() as session:
        rows = list(
            (
                await session.execute(select(AuditLog).where(AuditLog.object_id == project["id"]))
            ).scalars()
        )
    changes = [row.detail_json.get("change") for row in rows if row.detail_json]
    assert "archive" in changes
    assert "unarchive" in changes
    # Archiving deletes no data: it shows in the audit log as its own action, not as a deletion.
    actions = {row.action for row in rows}
    assert {"project.archive", "project.unarchive"} <= actions
    assert "project.delete" not in actions

    # Restoring a non-archived project makes no sense: 409, not a silent success.
    twice = await client.post(f"/api/v1/projects/{project['id']}/unarchive", headers=admin_headers)
    assert twice.status_code == 409
    assert twice.json()["code"] == "project_not_archived"


async def test_owner_can_unarchive_but_other_members_and_viewers_cannot(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    viewer_headers: dict[str, str],
) -> None:
    # A project owned by a researcher: the admin archives, the owner restores.
    owned = await _create(client, researcher_headers)
    assert (await _archive(client, owned, admin_headers)).status_code == 200
    # The owner sees their own archived project with `include_archived`.
    assert owned["id"] in await _listed(client, researcher_headers, include_archived=True)
    assert owned["id"] not in await _listed(client, researcher_headers)
    restored = await client.post(
        f"/api/v1/projects/{owned['id']}/unarchive", headers=researcher_headers
    )
    assert restored.status_code == 200, restored.text

    # The admin's project: the researcher is a member but not the owner.
    foreign = await _create(client, admin_headers)
    added = await client.post(
        f"/api/v1/projects/{foreign['id']}/members",
        json={"email": "researcher@example.com"},
        headers=admin_headers,
    )
    assert added.status_code == 201, added.text
    assert (await _archive(client, foreign, admin_headers)).status_code == 200
    denied = await client.post(
        f"/api/v1/projects/{foreign['id']}/unarchive", headers=researcher_headers
    )
    assert denied.status_code == 403
    # Member contributor: archiving needs `project:archive` (owner and admin).
    assert denied.json()["code"] == "permission_denied"
    assert denied.json()["detail"]["permission"] == "project:archive"

    # A viewer cannot write.
    viewer = await client.post(
        f"/api/v1/projects/{foreign['id']}/unarchive", headers=viewer_headers
    )
    assert viewer.status_code == 403

    # The project owner archives their own project (RBAC: owner has `project:archive`;
    # it used to be admin only). A contributor member cannot archive.
    own = await _create(client, researcher_headers)
    assert (await _archive(client, own, researcher_headers)).status_code == 200
    refused = await _archive(client, foreign, researcher_headers)
    assert refused.status_code in (403, 409)
