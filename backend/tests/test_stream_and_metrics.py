"""SSE ticket (BUG-perf-22) and Prometheus security (BUG-perf-11, BUG-perf-28)."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


async def _own_run(seeded: dict[str, Any]) -> dict[str, str]:
    from .test_api_registry import _make_real_run

    return await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.7})


async def _foreign_run(client: Any, admin_headers: dict[str, str]) -> dict[str, str]:
    from .test_api_registry import _make_real_run

    created = await client.post(
        "/api/v1/projects",
        json={"name": f"akis-yabanci-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=admin_headers,
    )
    return await _make_real_run(uuid.UUID(created.json()["id"]), {"eval/f1_macro": 0.7})


async def _ticket(client: Any, headers: dict[str, str], path: str) -> Any:
    return await client.post("/api/v1/stream-tickets", json={"path": path}, headers=headers)


# --- SSE ticket ----------------------------------------------------------------


async def test_ticket_is_scoped_short_lived_and_checked(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    from app.core.config import settings

    own = await _own_run(seeded)
    issued = await _ticket(client, researcher_headers, f"/v1/runs/{own['run_id']}/stream")
    assert issued.status_code == 201, issued.text
    body = issued.json()
    assert body["expires_in"] == settings.stream_ticket_ttl_seconds <= 60
    assert len(body["ticket"]) >= 32

    # No ticket is ISSUED for a run of a project the user is not a member of.
    foreign = await _foreign_run(client, admin_headers)
    denied = await _ticket(client, researcher_headers, f"/v1/runs/{foreign['run_id']}/stream")
    assert denied.status_code == 403
    # Unknown path.
    unknown = await _ticket(client, researcher_headers, "/v1/datasets")
    assert unknown.status_code == 422
    # No ticket without authentication.
    anonymous = await client.post("/api/v1/stream-tickets", json={"path": "/v1/system/stream"})
    assert anonymous.status_code == 401


async def test_ticket_is_single_use_and_bound_to_its_stream(
    researcher_headers: dict[str, str], seeded: dict[str, Any], live_server: str
) -> None:
    """Real server: the SSE response is a stream, the connection is closed once headers arrive."""
    import httpx

    own = await _own_run(seeded)
    other = await _own_run(seeded)
    path = f"/v1/runs/{own['run_id']}/stream"
    async with httpx.AsyncClient(base_url=live_server, timeout=10) as http:
        ticket = (
            await http.post(
                "/api/v1/stream-tickets", json={"path": path}, headers=researcher_headers
            )
        ).json()["ticket"]
        # It cannot be used on another stream (and this attempt CONSUMES the ticket).
        wrong = await http.get(f"/api/v1/runs/{other['run_id']}/stream", params={"ticket": ticket})
        assert wrong.status_code == 401
        assert wrong.json()["code"] == "stream_ticket_scope_mismatch"

        ticket = (
            await http.post(
                "/api/v1/stream-tickets", json={"path": path}, headers=researcher_headers
            )
        ).json()["ticket"]
        async with http.stream("GET", f"/api{path}", params={"ticket": ticket}) as first:
            assert first.status_code == 200
            assert first.headers["content-type"].startswith("text/event-stream")
        # A second use is rejected.
        second = await http.get(f"/api{path}", params={"ticket": ticket})
        assert second.status_code == 401
        assert second.json()["code"] == "stream_ticket_invalid"
        # Forged ticket.
        forged = await http.get(f"/api{path}", params={"ticket": "x" * 43})
        assert forged.status_code == 401


async def test_expired_ticket_is_refused(seeded: dict[str, Any]) -> None:
    from app.api.v1 import stream
    from app.core.errors import AuthenticationError
    from app.services.queue import get_redis

    ticket = await stream.issue_ticket(seeded["researcher_id"], stream.SYSTEM_SCOPE)
    # As if expired: the key drops out of Redis.
    await (await get_redis()).delete(stream._ticket_key(ticket))
    with pytest.raises(AuthenticationError) as caught:
        await stream.consume_ticket(ticket, stream.SYSTEM_SCOPE)
    assert caught.value.code == "stream_ticket_invalid"
    # The ticket is not kept in plain text in Redis.
    ticket = await stream.issue_ticket(seeded["researcher_id"], stream.SYSTEM_SCOPE)
    keys = [key async for key in (await get_redis()).scan_iter(match="stream:ticket:*")]
    assert all(ticket not in key for key in keys)
    ttl = await (await get_redis()).ttl(stream._ticket_key(ticket))
    assert 0 < ttl <= 60


async def test_legacy_query_token_can_be_disabled(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import settings

    own = await _own_run(seeded)
    token = researcher_headers["Authorization"].split(" ", 1)[1]
    monkeypatch.setattr(settings, "sse_allow_query_token", False)
    response = await client.get(f"/api/v1/runs/{own['run_id']}/stream", params={"token": token})
    assert response.status_code == 401
    assert response.json()["code"] == "stream_query_token_disabled"


async def test_system_stream_redacts_foreign_job_names(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.api.v1 import stream
    from app.db.session import session_scope
    from app.models.training import TrainingJob

    own_project = seeded["project_id"]
    created = await client.post(
        "/api/v1/projects",
        json={"name": f"akis-gizli-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=admin_headers,
    )
    foreign_project = uuid.UUID(created.json()["id"])
    async with session_scope() as session:
        jobs = []
        for project_id, name in ((own_project, "benim-isim"), (foreign_project, "gizli-is")):
            job = TrainingJob(
                project_id=project_id,
                name=name,
                template_key="text-classification",
                template_version="1",
                config_json={},
                status="running",
                stage="training",
                provider_kind="mock",
                is_mock=True,
            )
            session.add(job)
            jobs.append(job)
        await session.flush()
        own_job, foreign_job = (str(job.id) for job in jobs)

    payload = {
        "type": "system_state",
        "active": [
            {"job_id": own_job, "name": "benim-isim", "status": "running"},
            {"job_id": foreign_job, "name": "gizli-is", "status": "running"},
        ],
    }
    cache = stream._JobProjectCache()
    redacted = await stream.redact_foreign_jobs(payload, {own_project}, cache)
    names = [item["name"] for item in redacted["active"]]
    assert names == ["benim-isim", None]
    assert redacted["active"][1]["restricted"] is True
    assert redacted["active"][1]["job_id"] is None
    # The admin (None) sees everything.
    assert await stream.redact_foreign_jobs(payload, None, cache) == payload


# --- Prometheus --------------------------------------------------------------------


async def test_unmatched_paths_share_one_metric_label(client: Any) -> None:
    marker = f"tarama-{uuid.uuid4().hex[:8]}"
    assert (await client.get(f"/{marker}")).status_code == 404
    assert (await client.get(f"/api/v1/{marker}/x")).status_code == 404
    exposed = (await client.get("/metrics")).text
    assert marker not in exposed
    assert 'path="unmatched"' in exposed
    # Written with the matched route template, not the raw ID.
    run_id = uuid.uuid4()
    await client.get(f"/api/v1/runs/{run_id}")
    exposed = (await client.get("/metrics")).text
    assert str(run_id) not in exposed
    assert 'path="/api/v1/runs/{run_id}"' in exposed


async def test_metrics_are_open_by_default_and_can_require_a_token(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.core.config import settings
    from pydantic import SecretStr

    assert (await client.get("/metrics")).status_code == 200

    monkeypatch.setattr(settings, "metrics_token", SecretStr("kazima-sirri-123"))
    assert (await client.get("/metrics")).status_code == 401
    wrong = await client.get("/metrics", headers={"Authorization": "Bearer yanlis"})
    assert wrong.status_code == 401
    right = await client.get("/metrics", headers={"Authorization": "Bearer kazima-sirri-123"})
    assert right.status_code == 200
    assert "akort_http_requests_total" in right.text


async def test_metrics_can_be_limited_to_networks(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The address of the ASGI test client is 127.0.0.1."""
    from app.core.config import settings

    monkeypatch.setattr(settings, "metrics_allowed_networks", "10.0.0.0/8, 172.16.0.0/12")
    assert (await client.get("/metrics")).status_code == 403
    monkeypatch.setattr(settings, "metrics_allowed_networks", "127.0.0.1/32")
    assert (await client.get("/metrics")).status_code == 200
    # An invalid configuration stays CLOSED (fail-closed).
    monkeypatch.setattr(settings, "metrics_allowed_networks", "bu-bir-ag-degil")
    assert (await client.get("/metrics")).status_code == 403
