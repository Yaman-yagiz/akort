"""Role-based access control (RBAC): catalog, roles, project roles, custom roles.

Why: there were three global roles and the `role` field of a project membership
was never read for permissions. Every member of a project could do anything in
it; an auditor, operator or approver could not be defined. An archived project
did not block writes (2026-10-15).
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any

import pytest

from .conftest import login

REPO = Path(__file__).resolve().parents[2]
PASSWORD = "rbac-parola-12345"


# --- catalog and route declaration -----------------------------------------------------


def test_every_route_declares_exactly_one_permission() -> None:
    """Default closed: a new endpoint cannot be added without declaring a permission."""
    from app.api.deps import _Gate
    from app.core.routes import api_routes
    from app.main import app

    routes = api_routes(app)
    missing, doubled = [], []
    for route in routes:
        gates = [d.call for d in route.dependant.dependencies if isinstance(d.call, _Gate)]
        if not gates:
            missing.append(f"{sorted(route.methods)} {route.path}")
        elif len(gates) > 1:
            doubled.append(f"{sorted(route.methods)} {route.path}")
    assert not missing, f"endpoint declaring no permission: {missing}"
    assert not doubled, f"endpoint declaring more than one permission: {doubled}"
    # The walk reaches into the included routers: with FastAPI 0.137+ `app.routes`
    # holds one node per router, and a walk over it checked one endpoint and passed.
    assert len(routes) > 200
    assert "/api/v1/projects/{project_id}" in {route.path for route in routes}


def test_the_route_walk_sees_every_documented_endpoint() -> None:
    """The route checks see the endpoints FastAPI serves, with their full paths.

    The OpenAPI schema is FastAPI's own list of what it serves; every operation
    in it must be in the walk the permission, token and coverage checks use.
    """
    from app.core.routes import api_routes
    from app.main import app

    routes = api_routes(app)
    walked = {(method, route.path) for route in routes for method in route.methods}
    documented = {
        (method.upper(), path)
        for path, operations in app.openapi()["paths"].items()
        for method in operations
    }
    assert documented, "the schema lists no operation"
    assert documented <= walked, f"endpoint the route walk misses: {documented - walked}"
    hidden = {
        (method, route.path)
        for route in routes
        if not route.include_in_schema
        for method in route.methods
    }
    assert walked - hidden == documented


def test_an_undeclared_route_is_closed() -> None:
    """A route without a declaration is rejected at authentication (`get_current_user`)."""
    from types import SimpleNamespace

    from app.api.deps import CurrentUser, _require_declared_route
    from app.core.errors import ForbiddenError
    from fastapi import FastAPI
    from fastapi.routing import APIRoute

    probe = FastAPI()

    @probe.get("/probe")
    async def handler(user: CurrentUser) -> dict[str, str]:  # pragma: no cover
        return {}

    route = next(r for r in probe.routes if isinstance(r, APIRoute))
    with pytest.raises(ForbiddenError) as caught:
        _require_declared_route(SimpleNamespace(scope={"route": route}))  # type: ignore[arg-type]
    assert caught.value.code == "route_permission_missing"


async def test_route_permission_missing_checks_routes_of_included_routers() -> None:
    """The check reads the route a request matched in a NESTED router, with its full path.

    FastAPI 0.137+ puts the route as declared on its own router in `scope["route"]`:
    no include prefixes and no dependencies from `include_router`. A permission
    declared on `include_router` counts (FastAPI runs it); a route declaring
    none is closed and reported with its full path.
    """
    import httpx
    from app.api.deps import Allow, get_current_user
    from app.db.session import get_db
    from app.main import _register_exception_handlers
    from fastapi import APIRouter, Depends, FastAPI

    items = APIRouter(prefix="/items")

    @items.get("/{item_id}", dependencies=[Allow("project:read")])
    async def declared(item_id: str) -> dict[str, str]:  # pragma: no cover
        return {}

    # Signs the user in (the check runs there) but declares no permission.
    @items.get("/{item_id}/open", dependencies=[Depends(get_current_user)])
    async def undeclared(item_id: str) -> dict[str, str]:  # pragma: no cover
        return {}

    gated = APIRouter(prefix="/gated")

    @gated.get("/{item_id}")
    async def declared_on_include(item_id: str) -> dict[str, str]:  # pragma: no cover
        return {}

    api = APIRouter()
    api.include_router(items)
    api.include_router(gated, dependencies=[Allow("project:read")])
    probe = FastAPI()
    probe.include_router(api, prefix="/api/v1")
    _register_exception_handlers(probe)

    async def no_db() -> Any:
        yield None

    probe.dependency_overrides[get_db] = no_db
    transport = httpx.ASGITransport(app=probe)
    bearer = {"Authorization": "Bearer not-a-real-token"}
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        closed = await client.get("/api/v1/items/1/open", headers=bearer)
        assert closed.status_code == 403
        assert closed.json()["code"] == "route_permission_missing"
        assert closed.json()["detail"]["path"] == "/api/v1/items/{item_id}/open"
        # Declared routes pass the check and fail later, on the fake token.
        for path in ("/api/v1/items/1", "/api/v1/gated/1"):
            response = await client.get(path, headers=bearer)
            assert response.status_code == 401, path
            assert response.json()["code"] == "invalid_token", path


def test_the_frontend_catalog_matches_the_backend() -> None:
    from app.core.permissions import GLOBAL_CODES, PROJECT_CODES

    text = (REPO / "frontend/src/lib/permissions.ts").read_text(encoding="utf-8")

    def block(name: str) -> set[str]:
        match = re.search(rf"export const {name} = \[(.*?)\] as const", text, re.S)
        assert match, name
        return set(re.findall(r"'([a-z_]+:[a-z_]+)'", match.group(1)))

    assert block("GLOBAL_PERMISSIONS") == set(GLOBAL_CODES)
    assert block("PROJECT_PERMISSIONS") == set(PROJECT_CODES)


def test_every_permission_has_text_in_both_languages() -> None:
    from app.core.permissions import CATALOG

    for language in ("tr", "en"):
        text = (REPO / f"frontend/src/i18n/{language}.ts").read_text(encoding="utf-8")
        block = text[text.index("  permissions: {") : text.index("  permissionResources: {")]
        for permission in CATALOG:
            resource, action = permission.code.split(":")
            section = re.search(rf"\n    {resource}: \{{(.*?)\n    \}}", block, re.S)
            assert section, f"{language}: {resource}"
            # Prettier puts text containing an apostrophe in double quotes.
            pattern = rf"\n      {action}:\s*['\"]"
            assert re.search(pattern, section.group(1)), f"{language}: {permission.code}"


def test_builtin_roles_keep_their_promises() -> None:
    from app.core import permissions as perms

    owner = perms.BUILTIN_PROJECT["owner"].permissions
    contributor = perms.BUILTIN_PROJECT["contributor"].permissions
    # The owner cannot turn off the four-eyes rule in their own project.
    assert "project:governance" not in owner
    assert {"project:members", "project:archive", "project:delete"} <= owner
    # A contributor cannot delete, promote, approve or publish.
    forbidden = {
        "dataset:delete",
        "training:delete",
        "evaluation:delete",
        "model:promote",
        "model:approve",
        "model:delete",
        "export:delete",
        "export:publish",
    }
    assert not (contributor & forbidden)
    assert perms.BUILTIN_PROJECT["approver"].permissions == {"project:read", "model:approve"}
    assert perms.BUILTIN_PROJECT["viewer"].permissions == {"project:read"}
    assert perms.BUILTIN_GLOBAL["admin"].permissions == perms.ALL_CODES
    assert perms.BUILTIN_GLOBAL["viewer"].read_only
    assert perms.BUILTIN_GLOBAL["security_auditor"].read_only
    for role in (*perms.GLOBAL_ROLES, *perms.PROJECT_ROLES):
        assert role.permissions <= perms.ALL_CODES, role.name
    for role in perms.PROJECT_ROLES:
        assert role.permissions <= perms.PROJECT_CODES, role.name


def test_read_only_accounts_and_tokens_are_capped() -> None:
    from app.core import permissions as perms

    contributor = perms.BUILTIN_PROJECT["contributor"].permissions
    viewer = perms.BUILTIN_GLOBAL["viewer"]
    grants = perms.compute_grants(
        global_roles=[(viewer.permissions, viewer.read_only)],
        memberships={"p1": contributor},
    )
    # A read-only account cannot write even with the contributor role.
    assert grants.read_only and grants.in_project("p1") <= perms.READ_CODES
    assert not grants.has_in_project("training:run", "p1")

    admin = perms.BUILTIN_GLOBAL["admin"]
    token = perms.compute_grants(
        global_roles=[(admin.permissions, False)], memberships={}, via_api_token=True
    )
    # Admin token: no access to any project, no global writes.
    assert token.everywhere == frozenset()
    assert not token.has_global("users:manage")
    session = perms.compute_grants(global_roles=[(admin.permissions, False)], memberships={})
    assert session.has_in_project("project:delete", "herhangi")


def test_custom_role_permissions_are_validated() -> None:
    from app.core import permissions as perms
    from app.core.errors import ValidationError

    assert perms.validate_codes(["dataset:write"], perms.Scope.PROJECT) == [
        "dataset:write",
        "project:read",
    ]
    with pytest.raises(ValidationError):
        perms.validate_codes(["users:manage"], perms.Scope.PROJECT)
    with pytest.raises(ValidationError):
        perms.validate_codes(["yok:boyle"], perms.Scope.GLOBAL)


# --- API ------------------------------------------------------------------------------


async def _user(
    client: Any, admin: dict[str, str], roles: list[str]
) -> tuple[str, str, dict[str, str]]:
    email = f"rbac-{uuid.uuid4().hex[:8]}@example.com"
    created = await client.post(
        "/api/v1/users",
        json={"email": email, "password": PASSWORD, "display_name": email, "roles": roles},
        headers=admin,
    )
    assert created.status_code == 201, created.text
    return created.json()["id"], email, await login(client, email, PASSWORD)


async def _project(client: Any, headers: dict[str, str]) -> dict[str, Any]:
    response = await client.post(
        "/api/v1/projects",
        json={"name": f"rbac-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return dict(response.json())


async def _add(
    client: Any, headers: dict[str, str], project_id: str, email: str, role: str | None = None
) -> Any:
    body: dict[str, Any] = {"email": email}
    if role:
        body["role"] = role
    return await client.post(f"/api/v1/projects/{project_id}/members", json=body, headers=headers)


async def _dataset(client: Any, headers: dict[str, str], project_id: str, **extra: Any) -> Any:
    return await client.post(
        "/api/v1/datasets",
        json={
            "project_id": project_id,
            "name": f"ds-{uuid.uuid4().hex[:8]}",
            "modality": "text",
            "task_type": "llm-sft",
            "dataset_format": "instruction",
            "classification": "internal",
            **extra,
        },
        headers=headers,
    )


async def test_the_project_role_decides_what_a_member_can_do(
    client: Any, admin_headers: dict[str, str]
) -> None:
    owner_id, owner_email, owner = await _user(client, admin_headers, ["researcher"])
    member_id, member_email, member = await _user(client, admin_headers, ["researcher"])
    project = await _project(client, owner)
    pid = project["id"]

    # The creator is the owner; /auth/me reports the project and permissions.
    me = (await client.get("/api/v1/auth/me", headers=owner)).json()
    assert me["project_roles"][pid] == "owner"
    assert "project:members" in me["permissions"]["projects"][pid]

    added = await _add(client, owner, pid, member_email, "viewer")
    assert added.status_code == 201, added.text
    refused = await _dataset(client, member, pid)
    assert refused.status_code == 403
    assert refused.json()["code"] == "permission_denied"
    assert refused.json()["detail"]["permission"] == "dataset:write"
    assert (await client.get(f"/api/v1/projects/{pid}", headers=member)).status_code == 200

    # The denial is written to the audit log.
    audit = (
        await client.get(
            "/api/v1/audit-logs",
            params={"action": "permission.denied", "limit": 5},
            headers=admin_headers,
        )
    ).json()
    assert any(item["actor_email"] == member_email for item in audit["items"])

    changed = await client.patch(
        f"/api/v1/projects/{pid}/members/{member_id}", json={"role": "contributor"}, headers=owner
    )
    assert changed.status_code == 200, changed.text
    assert (await _dataset(client, member, pid)).status_code == 201
    # A contributor cannot manage members.
    assert (await _add(client, member, pid, owner_email, "viewer")).status_code == 403

    members = (await client.get(f"/api/v1/projects/{pid}/members", headers=owner)).json()
    roles = {row["email"]: row["project_role"] for row in members}
    assert roles == {owner_email: "owner", member_email: "contributor"}
    assert owner_id != member_id


async def test_a_read_only_account_never_writes_whatever_the_project_role(
    client: Any, admin_headers: dict[str, str]
) -> None:
    _, owner_email, owner = await _user(client, admin_headers, ["researcher"])
    _, viewer_email, viewer = await _user(client, admin_headers, ["viewer"])
    pid = (await _project(client, owner))["id"]
    # Without a role, a read-only account becomes a viewer.
    added = await _add(client, owner, pid, viewer_email)
    assert added.json()["project_role"] == "viewer"
    await client.patch(
        f"/api/v1/projects/{pid}/members/{added.json()['user_id']}",
        json={"role": "contributor"},
        headers=owner,
    )
    assert (await _dataset(client, viewer, pid)).status_code == 403
    me = (await client.get("/api/v1/auth/me", headers=viewer)).json()
    assert me["permissions"]["read_only"] is True
    assert me["permissions"]["projects"][pid] == ["project:read"]
    assert owner_email


async def test_no_one_hands_out_permissions_they_do_not_have(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """The owner cannot grant a custom role carrying `project:governance` (no escalation)."""
    name = f"gov-{uuid.uuid4().hex[:6]}"
    role = await client.post(
        "/api/v1/roles",
        json={
            "name": name,
            "scope": "project",
            "title": "Yonetisimci",
            "permissions": ["project:governance"],
        },
        headers=admin_headers,
    )
    assert role.status_code == 201, role.text
    _, _, owner = await _user(client, admin_headers, ["researcher"])
    _, other_email, _ = await _user(client, admin_headers, ["researcher"])
    pid = (await _project(client, owner))["id"]
    refused = await _add(client, owner, pid, other_email, name)
    assert refused.status_code == 403
    assert refused.json()["detail"]["permission"] == "project:governance"
    # An admin can.
    assert (await _add(client, admin_headers, pid, other_email, name)).status_code == 201


async def test_the_last_owner_stays(client: Any, admin_headers: dict[str, str]) -> None:
    owner_id, owner_email, owner = await _user(client, admin_headers, ["researcher"])
    pid = (await _project(client, owner))["id"]
    demoted = await client.patch(
        f"/api/v1/projects/{pid}/members/{owner_id}", json={"role": "viewer"}, headers=owner
    )
    assert demoted.status_code == 409
    assert demoted.json()["code"] == "last_project_owner"
    removed = await client.post(
        f"/api/v1/projects/{pid}/members/{owner_id}/remove",
        json={"confirm_name": owner_email},
        headers=admin_headers,
    )
    assert removed.status_code == 409


async def test_an_archived_project_is_read_only(client: Any, admin_headers: dict[str, str]) -> None:
    _, _, owner = await _user(client, admin_headers, ["researcher"])
    project = await _project(client, owner)
    pid = project["id"]
    archived = await client.post(
        f"/api/v1/projects/{pid}/archive",
        json={"confirm_name": project["name"], "reason": "test"},
        headers=owner,
    )
    assert archived.status_code == 200, archived.text
    refused = await _dataset(client, owner, pid)
    assert refused.status_code == 409
    assert refused.json()["code"] == "project_archived"
    assert (await client.get(f"/api/v1/projects/{pid}", headers=owner)).status_code == 200
    restored = await client.post(f"/api/v1/projects/{pid}/unarchive", headers=owner)
    assert restored.status_code == 200
    assert (await _dataset(client, owner, pid)).status_code == 201


async def test_an_archived_project_keeps_its_model_stages(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """Status endpoint stays open when archived (archiving a version is cleanup); others do not."""
    from app.db.session import session_scope
    from app.models.model import FineTunedModel, ModelVersion

    _, _, owner = await _user(client, admin_headers, ["researcher"])
    project = await _project(client, owner)
    pid = project["id"]
    async with session_scope() as session:
        model = FineTunedModel(
            project_id=uuid.UUID(pid),
            name=f"arsiv-{uuid.uuid4().hex[:6]}",
            task_type="llm-sft",
            modality="text",
        )
        session.add(model)
        await session.flush()
        version = ModelVersion(fine_tuned_model_id=model.id, version_no=1, status="draft")
        session.add(version)
        await session.flush()
        version_id = str(version.id)
    archived = await client.post(
        f"/api/v1/projects/{pid}/archive",
        json={"confirm_name": project["name"], "reason": "test"},
        headers=owner,
    )
    assert archived.status_code == 200, archived.text
    for target in ("validated", "promoted"):
        refused = await client.post(
            f"/api/v1/model-versions/{version_id}/status",
            json={"status": target, "override_reason": "arsiv testi"},
            headers=owner,
        )
        assert refused.status_code == 409, refused.text
        assert refused.json()["code"] == "project_archived", target
    cleaned = await client.post(
        f"/api/v1/model-versions/{version_id}/status", json={"status": "archived"}, headers=owner
    )
    assert cleaned.status_code == 200, cleaned.text


async def test_a_custom_global_role_grants_exactly_its_permissions(
    client: Any, admin_headers: dict[str, str]
) -> None:
    name = f"denetim-{uuid.uuid4().hex[:6]}"
    created = await client.post(
        "/api/v1/roles",
        json={
            "name": name,
            "scope": "global",
            "title": "Denetim okuyucu",
            "permissions": ["audit:read"],
            "read_only": True,
        },
        headers=admin_headers,
    )
    assert created.status_code == 201, created.text
    role_id = created.json()["id"]
    user_id, _, user = await _user(client, admin_headers, [name])
    assert (await client.get("/api/v1/audit-logs", headers=user)).status_code == 200
    # Only the granted permission from the catalog.
    assert (await client.get("/api/v1/users", headers=user)).status_code == 403
    assert (await _project_attempt(client, user)) == 403

    # A role in use is not deleted; a built-in role cannot be changed.
    in_use = await client.request(
        "DELETE", f"/api/v1/roles/{role_id}", json={"confirm_name": name}, headers=admin_headers
    )
    assert in_use.status_code == 409 and in_use.json()["code"] == "role_in_use"
    roles = (await client.get("/api/v1/roles", headers=admin_headers)).json()
    builtin = next(r for r in roles if r["scope"] == "project" and r["name"] == "owner")
    assert builtin["is_builtin"] and "project:members" in builtin["permissions"]
    patched = await client.patch(
        f"/api/v1/roles/{builtin['id']}", json={"permissions": []}, headers=admin_headers
    )
    assert patched.status_code == 409 and patched.json()["code"] == "role_builtin"

    await client.patch(
        f"/api/v1/users/{user_id}", json={"roles": ["viewer"]}, headers=admin_headers
    )
    wrong = await client.request(
        "DELETE", f"/api/v1/roles/{role_id}", json={"confirm_name": "baska"}, headers=admin_headers
    )
    assert wrong.status_code == 422
    deleted = await client.request(
        "DELETE", f"/api/v1/roles/{role_id}", json={"confirm_name": name}, headers=admin_headers
    )
    assert deleted.status_code == 200, deleted.text


async def _project_attempt(client: Any, headers: dict[str, str]) -> int:
    response = await client.post(
        "/api/v1/projects", json={"name": "olmamali", "domain": "general"}, headers=headers
    )
    return int(response.status_code)


async def test_a_project_viewer_cannot_download_restricted_files(
    client: Any, admin_headers: dict[str, str]
) -> None:
    _, _, owner = await _user(client, admin_headers, ["researcher"])
    _, viewer_email, viewer = await _user(client, admin_headers, ["researcher"])
    pid = (await _project(client, owner))["id"]
    await _add(client, owner, pid, viewer_email, "viewer")
    created = await _dataset(client, owner, pid, classification="restricted")
    assert created.status_code == 201, created.text
    version_id = created.json()["latest_version"]["id"]
    uploaded = await client.post(
        f"/api/v1/dataset-versions/{version_id}/files",
        files={
            "file": ("veri.jsonl", b'{"instruction":"a","output":"b"}\n', "application/x-ndjson")
        },
        data={"role": "raw"},
        headers=owner,
    )
    assert uploaded.status_code == 201, uploaded.text
    file_id = uploaded.json()["id"]
    path = f"/api/v1/dataset-versions/{version_id}/files/{file_id}/download-url"
    denied = await client.get(path, headers=viewer)
    assert denied.status_code == 403
    assert denied.json()["detail"]["permission"] == "dataset:restricted"
    assert (await client.get(path, headers=owner)).status_code == 200


async def test_roles_and_the_catalog_need_their_permissions(
    client: Any, viewer_headers: dict[str, str], researcher_headers: dict[str, str]
) -> None:
    # A researcher sees roles (to pick one when adding a member) but cannot manage them.
    assert (await client.get("/api/v1/roles", headers=researcher_headers)).status_code == 200
    created = await client.post(
        "/api/v1/roles",
        json={"name": "olmaz", "scope": "global", "title": "Olmaz", "permissions": []},
        headers=researcher_headers,
    )
    assert created.status_code == 403
    assert (
        await client.get("/api/v1/roles/permissions", headers=viewer_headers)
    ).status_code == 403
