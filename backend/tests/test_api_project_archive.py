"""Proje arsivleme ve geri alma.

Gercek sorun: arsivleme ucu vardi ama arayuzde yoktu ve geri alinamiyordu;
QA projeleri birikiyordu. Arsivleme hicbir veriyi silmez: proje varsayilan
listeden duser, `include_archived` ile gorunur ve geri alinabilir. Kalici
silme bilincli olarak yoktur.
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

    # Varsayilan liste arsivlenmisi gostermez; `include_archived` gosterir.
    assert project["id"] not in await _listed(client, admin_headers)
    everything = await _listed(client, admin_headers, include_archived=True)
    assert everything[project["id"]]["archived_at"] is not None
    # Arsivlenmemis projeler de listede kalir.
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
    # Arsiv veri silmez: denetimde silme gibi degil kendi eylemiyle gorunur.
    actions = {row.action for row in rows}
    assert {"project.archive", "project.unarchive"} <= actions
    assert "project.delete" not in actions

    # Arsivlenmemis projeyi geri almak anlamsiz: 409, sessiz basari degil.
    twice = await client.post(f"/api/v1/projects/{project['id']}/unarchive", headers=admin_headers)
    assert twice.status_code == 409
    assert twice.json()["code"] == "project_not_archived"


async def test_owner_can_unarchive_but_other_members_and_viewers_cannot(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    viewer_headers: dict[str, str],
) -> None:
    # Sahibi arastirmaci olan proje: yonetici arsivler, sahibi geri alir.
    owned = await _create(client, researcher_headers)
    assert (await _archive(client, owned, admin_headers)).status_code == 200
    # Sahibi arsivlenmis kendi projesini `include_archived` ile gorur.
    assert owned["id"] in await _listed(client, researcher_headers, include_archived=True)
    assert owned["id"] not in await _listed(client, researcher_headers)
    restored = await client.post(
        f"/api/v1/projects/{owned['id']}/unarchive", headers=researcher_headers
    )
    assert restored.status_code == 200, restored.text

    # Yoneticinin projesi: arastirmaci uye olsa da sahibi degildir.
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
    # Uye katkici: arsiv `project:archive` ister (sahip ve yonetici).
    assert denied.json()["code"] == "permission_denied"
    assert denied.json()["detail"]["permission"] == "project:archive"

    # Izleyici yazma yapamaz.
    viewer = await client.post(
        f"/api/v1/projects/{foreign['id']}/unarchive", headers=viewer_headers
    )
    assert viewer.status_code == 403

    # Proje sahibi kendi projesini arsivler (RBAC: `project:archive` sahiptedir;
    # eskiden yalnizca yoneticideydi). Katkici uye arsivleyemez.
    own = await _create(client, researcher_headers)
    assert (await _archive(client, own, researcher_headers)).status_code == 200
    refused = await _archive(client, foreign, researcher_headers)
    assert refused.status_code in (403, 409)
