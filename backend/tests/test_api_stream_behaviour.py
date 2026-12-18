"""Behaviour of the system event stream (SSE): ticket, published event, other projects' job names.

Queue and GPU are shared: every job in a `system_state` event is visible to everyone
(the user must know why they are waiting), while another project's job id and name
are hidden; an admin sees everything. A ticket is single-use and only valid on the
stream it was issued for. The stream connects to the app directly over ASGI
(`httpx.ASGITransport` buffers the response until the app finishes; see
test_api_runs_behaviour).
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Callable
from typing import Any

import pytest

from .conftest import requires_docker
from .test_api_checkpoints_behaviour import _user
from .test_api_runs_behaviour import _AsgiStream, _sse_events

pytestmark = [pytest.mark.integration, requires_docker]

SYSTEM_PATH = "/v1/system/stream"


@pytest.fixture(autouse=True)
def _own_exit_event(monkeypatch: pytest.MonkeyPatch) -> None:
    from sse_starlette.sse import AppStatus

    # sse_starlette's shutdown event binds to the first event loop that waits on it; live
    # server tests may wait in another loop. Each test uses its own event.
    monkeypatch.setattr(AppStatus, "should_exit_event", None)


async def _project(client: Any, headers: dict[str, str]) -> str:
    response = await client.post(
        "/api/v1/projects",
        json={"name": f"akis-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


async def _job(project_id: str, name: str) -> str:
    """A finished job: only for the job -> project mapping (it never enters the queue)."""
    from app.db.session import session_scope
    from app.models.training import TrainingJob

    async with session_scope() as session:
        job = TrainingJob(
            project_id=uuid.UUID(project_id),
            name=name,
            template_key="text-classification",
            template_version="1",
            config_json={},
            status="completed",
            stage="done",
            provider_kind="local-docker",
            is_mock=False,
        )
        session.add(job)
        await session.flush()
        return str(job.id)


async def _ticket(client: Any, headers: dict[str, str], path: str = SYSTEM_PATH) -> str:
    response = await client.post("/api/v1/stream-tickets", json={"path": path}, headers=headers)
    assert response.status_code == 201, response.text
    return str(response.json()["ticket"])


async def _receive(
    client: Any, query: str, payload: dict[str, Any], match: Callable[[dict[str, Any]], bool]
) -> dict[str, str]:
    """Opens the stream, publishes `payload` until subscribed; returns the first matching event."""
    from app.services import events
    from app.services.queue import system_channel

    stop = asyncio.Event()

    async def publisher() -> None:
        # The subscription is set up when the stream starts; anything published before is lost.
        for _ in range(100):
            if stop.is_set():
                return
            await events.publish(system_channel(), payload)
            await asyncio.sleep(0.1)

    async with _AsgiStream(client._transport.app, f"/api{SYSTEM_PATH}", query) as stream:
        status, headers = await stream.start()
        assert status == 200
        assert headers["content-type"].startswith("text/event-stream")
        sender = asyncio.create_task(publisher())
        buffer = b""
        try:
            while True:
                message = await asyncio.wait_for(stream.messages.get(), timeout=15)
                assert message["type"] == "http.response.body", message
                buffer += message.get("body", b"")
                for event in _sse_events(buffer):
                    if event.get("event") != "ping" and match(json.loads(event["data"])):
                        return event
        finally:
            stop.set()
            await asyncio.wait_for(sender, timeout=15)


async def _refused(
    client: Any, query: str, headers: list[tuple[bytes, bytes]] | None = None
) -> Any:
    driver = _AsgiStream(client._transport.app, f"/api{SYSTEM_PATH}", query)
    driver.scope["headers"].extend(headers or [])
    async with driver as stream:
        status, _ = await stream.start()
        return status, json.loads(await stream.body())


def _state(marker: str, own_job: str, foreign_job: str) -> dict[str, Any]:
    """A system state in the same shape as `publish_system_state`."""

    def item(job_id: str, name: str, status: str) -> dict[str, Any]:
        return {
            "job_id": job_id,
            "name": name,
            "status": status,
            "stage": "training",
            "current_step": 40,
            "total_steps": 100,
        }

    return {
        "type": "system_state",
        "marker": marker,
        "queues": {"gpu": 2, "cpu": 0},
        "active": [
            item(own_job, "kendi-isim", "queued"),
            item(foreign_job, "gizli-musteri-isi", "running"),
            item("bozuk-kimlik", "kimligi-bozuk-is", "queued"),
        ],
    }


async def test_the_system_stream_delivers_the_state_and_hides_foreign_job_names(
    client: Any, admin_headers: dict[str, str]
) -> None:
    _, owner = await _user(client, admin_headers)
    own_job = await _job(await _project(client, owner), "kendi-isim")
    foreign_job = await _job(await _project(client, admin_headers), "gizli-musteri-isi")
    marker = uuid.uuid4().hex
    payload = _state(marker, own_job, foreign_job)
    ticket = await _ticket(client, owner)

    event = await _receive(
        client, f"ticket={ticket}", payload, lambda data: data.get("marker") == marker
    )
    assert event["event"] == "system_state"
    assert "gizli-musteri-isi" not in event["data"] and foreign_job not in event["data"]
    data = json.loads(event["data"])
    assert data["queues"] == {"gpu": 2, "cpu": 0}
    own, foreign, broken = data["active"]
    assert own == payload["active"][0]
    # The job's existence, status and progress are visible; its id and name are hidden.
    assert foreign == {**payload["active"][1], "job_id": None, "name": None, "restricted": True}
    assert broken == {**payload["active"][2], "job_id": None, "name": None, "restricted": True}

    # A ticket is single-use.
    status, body = await _refused(client, f"ticket={ticket}")
    assert status == 401 and body["code"] == "stream_ticket_invalid"


async def test_an_admin_sees_every_job_and_other_system_events_pass_unchanged(
    client: Any, admin_headers: dict[str, str]
) -> None:
    foreign_job = await _job(await _project(client, admin_headers), "gizli-musteri-isi")
    own_job = await _job(await _project(client, admin_headers), "kendi-isim")
    marker = uuid.uuid4().hex
    payload = _state(marker, own_job, foreign_job)

    admin_event = await _receive(
        client,
        f"ticket={await _ticket(client, admin_headers)}",
        payload,
        lambda data: data.get("marker") == marker,
    )
    admin_active = json.loads(admin_event["data"])["active"]
    assert admin_active[:2] == payload["active"][:2]
    # A job whose id cannot be resolved goes to the admin as is too (no project to hide).
    assert admin_active[2] == payload["active"][2]

    _, researcher = await _user(client, admin_headers)
    orphans = {"type": "orphans_detected", "count": 2, "exports": 0, "marker": marker}
    event = await _receive(
        client,
        f"ticket={await _ticket(client, researcher)}",
        orphans,
        lambda data: data.get("marker") == marker,
    )
    assert event["event"] == "orphans_detected"
    assert json.loads(event["data"]) == orphans


async def test_the_system_stream_needs_its_own_ticket_or_a_session(
    client: Any, admin_headers: dict[str, str]
) -> None:
    from .test_api_registry import _make_real_run

    _, owner = await _user(client, admin_headers)
    project_id = await _project(client, owner)
    run = await _make_real_run(uuid.UUID(project_id), {"eval/f1_macro": 0.5})
    run_path = f"/v1/runs/{run['run_id']}/stream"
    run_ticket = await _ticket(client, owner, run_path)

    status, body = await _refused(client, f"ticket={run_ticket}")
    assert status == 401 and body["code"] == "stream_ticket_scope_mismatch"
    # A ticket tried on the wrong stream is used up too; it is no longer valid on its own stream.
    driver = _AsgiStream(client._transport.app, f"/api{run_path}", f"ticket={run_ticket}")
    async with driver as stream:
        run_status, _ = await stream.start()
        assert run_status == 401
        assert json.loads(await stream.body())["code"] == "stream_ticket_invalid"

    status, body = await _refused(client, "")
    assert status == 401 and body["code"] == "missing_credentials"
    status, body = await _refused(client, "ticket=uydurma-bilet")
    assert status == 401 and body["code"] == "stream_ticket_invalid"
    unknown = await client.post(
        "/api/v1/stream-tickets", json={"path": "/v1/baska/stream"}, headers=owner
    )
    assert unknown.status_code == 422 and unknown.json()["code"] == "unknown_stream_path"

    # A session sent in a header opens the stream too (clients other than EventSource).
    token = owner["Authorization"].encode()
    driver = _AsgiStream(client._transport.app, f"/api{SYSTEM_PATH}", "")
    driver.scope["headers"].append((b"authorization", token))
    async with driver as stream:
        status, _ = await stream.start()
        assert status == 200
