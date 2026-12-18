"""Scoped API tokens: not stored, start closed, never admin."""

from __future__ import annotations

from typing import Any

import pytest
from app.services import api_tokens

from .conftest import requires_docker


def test_every_router_tag_is_classified_for_tokens() -> None:
    """This test FAILS if a new router is added without being classified.

    An unclassified tag already starts closed (no writes with a token);
    but it must not stay silent: a new area's token policy must be a
    deliberate decision.
    """
    from app.core.routes import api_routes
    from app.main import app

    tags = {str(tag) for route in api_routes(app) for tag in route.tags}
    # The tags of the included routers: `app.routes` holds one node per router.
    assert {"projects", "training", "models"} <= tags
    classified = (
        set(api_tokens.WRITE_SCOPE_BY_TAG)
        | api_tokens.READ_ONLY_TAGS
        | api_tokens.TOKEN_FORBIDDEN_TAGS
    )
    assert tags - classified == set(), f"unclassified tag: {tags - classified}"


def test_an_unknown_tag_is_closed_by_default() -> None:
    assert api_tokens.required_scope("GET", ["yeni-ozellik"]) is None
    assert api_tokens.required_scope("POST", ["yeni-ozellik"]) is None


def test_reads_need_read_and_writes_need_their_own_scope() -> None:
    assert api_tokens.required_scope("GET", ["training"]) == api_tokens.READ
    assert api_tokens.required_scope("POST", ["training"]) == api_tokens.TRAINING_WRITE
    assert api_tokens.required_scope("POST", ["models"]) == api_tokens.MODELS_WRITE
    # No writes with a token on read-only tags.
    assert api_tokens.required_scope("PATCH", ["projects"]) is None


def test_identity_and_secrets_are_never_reachable_with_a_token() -> None:
    for tag in ("auth", "users", "credentials", "audit", "approvals", "governance"):
        assert api_tokens.required_scope("GET", [tag]) is None
        assert api_tokens.required_scope("POST", [tag]) is None


pytestmark_integration = [pytest.mark.integration, requires_docker]


async def _create(
    client: Any, headers: dict[str, str], scopes: list[str], name: str = "ci"
) -> dict[str, Any]:
    response = await client.post(
        "/api/v1/api-tokens",
        json={"name": name, "scopes": scopes, "lifetime_days": 30},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return response.json()


@pytest.mark.integration
@requires_docker
async def test_the_token_is_shown_once_and_never_listed(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    created = await _create(client, researcher_headers, ["read"])
    assert created["token"].startswith("akt_")
    listed = (await client.get("/api/v1/api-tokens", headers=researcher_headers)).json()
    mine = next(t for t in listed if t["id"] == created["id"])
    assert "token" not in mine
    assert mine["prefix"] == created["prefix"]
    # In the database too only the digest is kept.
    from app.db.session import session_scope
    from app.models.enterprise import ApiToken
    from sqlalchemy import select

    async with session_scope() as session:
        row = (
            await session.execute(select(ApiToken).where(ApiToken.prefix == created["prefix"]))
        ).scalar_one()
        assert created["token"] not in (row.token_hash,)
        assert len(row.token_hash) == 64


@pytest.mark.integration
@requires_docker
async def test_a_read_token_reads_but_cannot_start_training(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    token = (await _create(client, researcher_headers, ["read"]))["token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert (await client.get("/api/v1/training/jobs", headers=headers)).status_code == 200
    denied = await client.post("/api/v1/training/jobs", json={}, headers=headers)
    assert denied.status_code == 403
    assert denied.json()["code"] == "api_token_scope_missing"


@pytest.mark.integration
@requires_docker
async def test_a_token_cannot_manage_users_or_tokens(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """A leaked token cannot touch the identity surface - not even an admin's."""
    token = (await _create(client, admin_headers, ["read", "training:write"]))["token"]
    headers = {"Authorization": f"Bearer {token}"}
    for method, path in (
        ("GET", "/api/v1/users"),
        ("GET", "/api/v1/api-tokens"),
        ("GET", "/api/v1/audit-logs"),
    ):
        response = await client.request(method, path, headers=headers)
        assert response.status_code == 403, path
        assert response.json()["code"] == "api_token_not_allowed"


@pytest.mark.integration
@requires_docker
async def test_an_admins_token_is_not_an_admin(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    token = (await _create(client, admin_headers, ["models:write", "read"]))["token"]
    headers = {"Authorization": f"Bearer {token}"}
    project_id = str(seeded["project_id"])
    response = await client.put(
        f"/api/v1/projects/{project_id}/governance",
        json={"require_two_person": False},
        headers=headers,
    )
    assert response.status_code == 403


@pytest.mark.integration
@requires_docker
async def test_a_revoked_token_stops_working(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    created = await _create(client, researcher_headers, ["read"], name="gecici")
    headers = {"Authorization": f"Bearer {created['token']}"}
    assert (await client.get("/api/v1/training/jobs", headers=headers)).status_code == 200
    wrong = await client.post(
        f"/api/v1/api-tokens/{created['id']}/revoke",
        json={"confirm_name": "baska"},
        headers=researcher_headers,
    )
    assert wrong.status_code == 422
    revoked = await client.post(
        f"/api/v1/api-tokens/{created['id']}/revoke",
        json={"confirm_name": "gecici"},
        headers=researcher_headers,
    )
    assert revoked.status_code == 200
    after = await client.get("/api/v1/training/jobs", headers=headers)
    assert after.status_code == 401
    assert after.json()["code"] == "api_token_revoked"


@pytest.mark.integration
@requires_docker
async def test_an_expired_token_is_refused(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from datetime import UTC, datetime, timedelta

    from app.db.session import session_scope
    from app.models.enterprise import ApiToken
    from sqlalchemy import select

    created = await _create(client, researcher_headers, ["read"], name="eski")
    async with session_scope() as session:
        row = (
            await session.execute(
                select(ApiToken).where(ApiToken.id == __import__("uuid").UUID(created["id"]))
            )
        ).scalar_one()
        row.expires_at = datetime.now(UTC) - timedelta(minutes=1)
    response = await client.get(
        "/api/v1/training/jobs", headers={"Authorization": f"Bearer {created['token']}"}
    )
    assert response.status_code == 401
    assert response.json()["code"] == "api_token_expired"


@pytest.mark.integration
@requires_docker
async def test_a_token_from_before_the_rename_still_works(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Tokens minted as DaVinci start with `dvt_`. Scripts and CI jobs that hold one
    must keep working after the upgrade to Akort, until the token expires."""
    import hashlib
    import uuid

    from app.db.session import session_scope
    from app.models.enterprise import ApiToken
    from sqlalchemy import select

    created = await _create(client, researcher_headers, ["read"], name="legacy")
    legacy = "dvt_" + created["token"].removeprefix("akt_")
    async with session_scope() as session:
        row = (
            await session.execute(select(ApiToken).where(ApiToken.id == uuid.UUID(created["id"])))
        ).scalar_one()
        row.token_hash = hashlib.sha256(legacy.encode("utf-8")).hexdigest()
    response = await client.get(
        "/api/v1/training/jobs", headers={"Authorization": f"Bearer {legacy}"}
    )
    assert response.status_code == 200, response.text


@pytest.mark.integration
@requires_docker
async def test_a_viewer_cannot_mint_a_write_token(
    client: Any, viewer_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    response = await client.post(
        "/api/v1/api-tokens",
        json={"name": "x", "scopes": ["training:write"], "lifetime_days": 10},
        headers=viewer_headers,
    )
    assert response.status_code == 422
    assert response.json()["code"] == "token_scope_exceeds_role"


@pytest.mark.integration
@requires_docker
async def test_tokens_without_expiry_do_not_exist(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    response = await client.post(
        "/api/v1/api-tokens",
        json={"name": "sonsuz", "scopes": ["read"], "lifetime_days": 5000},
        headers=researcher_headers,
    )
    assert response.status_code == 422
