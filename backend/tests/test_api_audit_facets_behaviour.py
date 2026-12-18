"""Audit filter values (`/audit-logs/facets`): counts follow the real rows.

The real problem (2026-10-25): six actions added with RBAC (`role.create`,
`role.update`, `role.delete`, `project.member_role_change`,
`project.access_denied`, `permission.denied`) were written as plain text instead
of `AuditAction`. Because the filter list is derived from the source, these
actions only showed up once a record existed, as an "old action not in the
code" and with the raw, untranslated key.
"""

from __future__ import annotations

import ast
import uuid
from pathlib import Path
from typing import Any

import pytest
from app.services.audit import known_actions

from .conftest import login, requires_docker

APP = Path(__file__).resolve().parents[1] / "app"
RETIRED_ACTION = "legacy.retired_action"
PROBE_OBJECT = "facet_probe"
RBAC_ACTIONS = {
    "role.create",
    "role.update",
    "role.delete",
    "project.member_role_change",
    "project.access_denied",
    "permission.denied",
}


def _literal_audit_actions() -> dict[str, list[str]]:
    """Plain-text actions in `record_audit(..., action="x.y")` calls."""
    found: dict[str, list[str]] = {}
    for path in sorted(APP.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name != "record_audit":
                continue
            for keyword in node.keywords:
                if keyword.arg == "action" and isinstance(keyword.value, ast.Constant):
                    where = f"{path.relative_to(APP)}:{node.lineno}"
                    found.setdefault(str(keyword.value.value), []).append(where)
    return found


def test_every_literal_audit_action_in_the_code_is_declared() -> None:
    """A plain-text action does not enter the filter list or the translation check."""
    undeclared = {
        action: places
        for action, places in _literal_audit_actions().items()
        if action not in known_actions()
    }
    assert not undeclared, f"actions not declared in AuditAction: {undeclared}"


def test_the_rbac_actions_are_declared() -> None:
    assert set(known_actions()) >= RBAC_ACTIONS
    assert len(known_actions()) == len(set(known_actions())), (
        "the same value is declared under two names"
    )


async def _facets(client: Any, headers: dict[str, str]) -> dict[str, Any]:
    response = await client.get("/api/v1/audit-logs/facets", headers=headers)
    assert response.status_code == 200, response.text
    return dict(response.json())


def _counts(items: list[dict[str, Any]]) -> dict[str, int]:
    return {item["value"]: int(item["count"]) for item in items}


async def _write_retired_row() -> None:
    """An action written by an older version and no longer in the code (records are immutable)."""
    from app.db.session import session_scope
    from app.services.audit import record_audit

    async with session_scope() as session:
        await record_audit(
            session,
            action=RETIRED_ACTION,
            result="error",
            actor_email="eski-surum@example.com",
            object_type=PROBE_OBJECT,
            object_id=uuid.uuid4().hex,
        )


@pytest.mark.integration
@requires_docker
async def test_facet_counts_follow_the_rows_written_meanwhile(
    client: Any, admin_headers: dict[str, str]
) -> None:
    before = await _facets(client, admin_headers)

    failed = await client.post(
        "/api/v1/auth/login",
        json={"email": f"yok-{uuid.uuid4().hex[:8]}@example.com", "password": "yanlis-parola-1"},
        headers={"X-Real-IP": "10.99.0.1"},
    )
    assert failed.status_code == 401
    await _write_retired_row()
    after = await _facets(client, admin_headers)

    actions_before, actions_after = _counts(before["actions"]), _counts(after["actions"])
    assert actions_after["auth.login_failed"] == actions_before["auth.login_failed"] + 1
    assert actions_after[RETIRED_ACTION] == actions_before.get(RETIRED_ACTION, 0) + 1
    # Reading facets creates no record: a second read gives the same counts.
    assert _counts((await _facets(client, admin_headers))["actions"]) == actions_after

    objects_before, objects_after = _counts(before["object_types"]), _counts(after["object_types"])
    assert objects_after[PROBE_OBJECT] == objects_before.get(PROBE_OBJECT, 0) + 1
    results_before, results_after = _counts(before["results"]), _counts(after["results"])
    assert results_after["denied"] == results_before.get("denied", 0) + 1
    assert results_after["error"] == results_before.get("error", 0) + 1


@pytest.mark.integration
@requires_docker
async def test_an_action_missing_from_the_code_stays_listed_after_the_known_ones(
    client: Any, admin_headers: dict[str, str]
) -> None:
    await _write_retired_row()
    body = await _facets(client, admin_headers)
    values = [item["value"] for item in body["actions"]]
    known = known_actions()

    assert values[: len(known)] == known
    assert RETIRED_ACTION in values[len(known) :]
    retired = next(item for item in body["actions"] if item["value"] == RETIRED_ACTION)
    assert retired["group"] == "legacy"
    # The list and the count tell the same truth: the filter returns exactly that many rows.
    page = await client.get(
        "/api/v1/audit-logs", params={"action": RETIRED_ACTION}, headers=admin_headers
    )
    assert page.json()["total"] == retired["count"]
    objects = await client.get(
        "/api/v1/audit-logs", params={"object_type": PROBE_OBJECT}, headers=admin_headers
    )
    probe = next(item for item in body["object_types"] if item["value"] == PROBE_OBJECT)
    assert objects.json()["total"] == probe["count"]
    # Object and outcome values are sorted and unique.
    assert [item["value"] for item in body["object_types"]] == sorted(
        {item["value"] for item in body["object_types"]}
    )
    assert [item["value"] for item in body["results"]] == sorted(
        {item["value"] for item in body["results"]}
    )


@pytest.mark.integration
@requires_docker
async def test_rbac_actions_are_filterable_and_counted(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """A role action shows in the filter list, in its own group and with its real count."""
    before = _counts((await _facets(client, admin_headers))["actions"])
    assert set(before) >= RBAC_ACTIONS

    name = f"facet-{uuid.uuid4().hex[:6]}"
    created = await client.post(
        "/api/v1/roles",
        json={"name": name, "scope": "global", "title": "Facet", "permissions": ["audit:read"]},
        headers=admin_headers,
    )
    assert created.status_code == 201, created.text
    body = await _facets(client, admin_headers)
    after = _counts(body["actions"])
    assert after["role.create"] == before["role.create"] + 1
    groups = {item["value"]: item["group"] for item in body["actions"]}
    assert groups["role.create"] == "role" and groups["permission.denied"] == "permission"

    deleted = await client.request(
        "DELETE",
        f"/api/v1/roles/{created.json()['id']}",
        json={"confirm_name": name},
        headers=admin_headers,
    )
    assert deleted.status_code == 200, deleted.text


@pytest.mark.integration
@requires_docker
async def test_facets_are_for_audit_readers_only(
    client: Any, admin_headers: dict[str, str]
) -> None:
    readers: dict[str, dict[str, str]] = {}
    for role in ("security_auditor", "operator"):
        email = f"facet-{role}-{uuid.uuid4().hex[:6]}@example.com"
        created = await client.post(
            "/api/v1/users",
            json={
                "email": email,
                "display_name": role,
                "password": "facet-parola-123",
                "roles": [role],
            },
            headers=admin_headers,
        )
        assert created.status_code == 201, created.text
        readers[role] = await login(client, email, "facet-parola-123")

    assert (await _facets(client, readers["security_auditor"]))["actions"]
    refused = await client.get("/api/v1/audit-logs/facets", headers=readers["operator"])
    assert refused.status_code == 403
    assert refused.json()["detail"]["permission"] == "audit:read"
