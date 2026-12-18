"""Behaviour of the webhook endpoints: event catalog, update and redelivery.

An update does not just change the record; it changes where, with which secret
and for which events the next delivery is made. A redelivery queues a new attempt
with the same id (the receiver filters out the repeat). No real network is used:
the receiver is `httpx.MockTransport`, DNS is a fixed public address.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import httpx
import pytest

from .conftest import login, requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

SECRET = "ilk-imza-sirri-2026-uzun"
NEW_SECRET = "yeni-imza-sirri-2026-uzun"
URL = "https://hooks.example.com/services/ilkyoltokeni"
NEW_URL = "https://alici.example.org/kanal/yeniyoltokeni"


class _Receiver:
    """Records what the receiver sees; the response code can be changed inside the test."""

    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.requests: list[httpx.Request] = []

    def transport(self) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            return httpx.Response(self.status)

        return httpx.MockTransport(handler)


@pytest.fixture
def queued(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int | None]]:
    """Captures which delivery was scheduled without writing to the queue (arq)."""
    from app.services import webhooks

    calls: list[tuple[str, int | None]] = []

    async def enqueue(delivery_id: uuid.UUID, *, defer_seconds: int | None = None) -> None:
        calls.append((str(delivery_id), defer_seconds))

    monkeypatch.setattr(webhooks, "enqueue_delivery", enqueue)
    return calls


@pytest.fixture
def receiver(monkeypatch: pytest.MonkeyPatch) -> _Receiver:
    from app.services import webhooks

    instance = _Receiver()
    monkeypatch.setattr(webhooks, "_transport", instance.transport())

    async def resolve(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(webhooks, "_resolve", resolve)
    return instance


@pytest.fixture
async def hook(client: Any, admin_headers: dict[str, str], queued: list[Any]) -> Any:
    response = await client.post(
        "/api/v1/webhooks",
        json={
            "name": f"davranis-{uuid.uuid4().hex[:6]}",
            "url": URL,
            "events": ["run.completed", "run.failed"],
            "secret": SECRET,
        },
        headers=admin_headers,
    )
    assert response.status_code == 201, response.text
    body = response.json()
    yield body
    current = await client.get("/api/v1/webhooks", headers=admin_headers)
    name = next((h["name"] for h in current.json() if h["id"] == body["id"]), None)
    if name is not None:
        await client.post(
            f"/api/v1/webhooks/{body['id']}/delete",
            json={"confirm_name": name},
            headers=admin_headers,
        )


async def _patch(client: Any, headers: dict[str, str], hook_id: str, payload: dict) -> Any:
    return await client.patch(f"/api/v1/webhooks/{hook_id}", json=payload, headers=headers)


async def _listed(client: Any, headers: dict[str, str], hook_id: str) -> dict[str, Any]:
    hooks = (await client.get("/api/v1/webhooks", headers=headers)).json()
    return dict(next(h for h in hooks if h["id"] == hook_id))


async def _send_test(client: Any, headers: dict[str, str], hook_id: str) -> dict[str, Any]:
    from app.services import webhooks

    sent = await client.post(f"/api/v1/webhooks/{hook_id}/test", headers=headers)
    assert sent.status_code == 202, sent.text
    await webhooks.deliver(uuid.UUID(sent.json()["id"]))
    return dict(sent.json())


async def _deliveries_of(hook_id: str) -> list[Any]:
    from app.db.session import session_scope
    from app.models.enterprise import WebhookDelivery
    from sqlalchemy import select

    async with session_scope() as session:
        return list(
            (
                await session.execute(
                    select(WebhookDelivery).where(WebhookDelivery.webhook_id == uuid.UUID(hook_id))
                )
            ).scalars()
        )


async def _operator(client: Any, admin_headers: dict[str, str]) -> dict[str, str]:
    email = f"operator-{uuid.uuid4().hex[:6]}@example.com"
    created = await client.post(
        "/api/v1/users",
        json={
            "email": email,
            "display_name": "Operator",
            "password": "operator-parola-1",
            "roles": ["operator"],
        },
        headers=admin_headers,
    )
    assert created.status_code == 201, created.text
    return await login(client, email, "operator-parola-1")


# --- GET /webhooks/events -------------------------------------------------------------


async def test_the_event_catalog_is_what_subscriptions_accept(
    client: Any, admin_headers: dict[str, str], queued: list[Any]
) -> None:
    from app.services import webhooks

    response = await client.get("/api/v1/webhooks/events", headers=admin_headers)
    assert response.status_code == 200, response.text
    body = response.json()
    keys = [item["key"] for item in body["events"]]
    assert keys == list(webhooks.EVENTS)
    assert all(item["description"] for item in body["events"])
    assert body["min_secret_length"] == webhooks.MIN_SECRET_LENGTH
    assert body["signature"]["header"] == "X-Akort-Signature"
    assert body["signature"]["timestamp_header"] == "X-Akort-Timestamp"

    # Every event in the catalog can be subscribed to; the test event is not in the catalog.
    # It is created disabled and deleted: an active webhook subscribed to every event
    # would break other tests' delivery counts.
    created = await client.post(
        "/api/v1/webhooks",
        json={"name": "katalog", "url": URL, "events": keys, "secret": SECRET},
        headers=admin_headers,
    )
    assert created.status_code == 201, created.text
    hook_id = created.json()["id"]
    try:
        await _patch(client, admin_headers, hook_id, {"is_active": False})
        assert created.json()["events"] == sorted(keys)
        assert webhooks.TEST_EVENT not in keys
        refused = await client.post(
            "/api/v1/webhooks",
            json={
                "name": "deneme",
                "url": URL,
                "events": [webhooks.TEST_EVENT],
                "secret": SECRET,
            },
            headers=admin_headers,
        )
        assert refused.status_code == 422 and refused.json()["code"] == "unknown_webhook_event"
    finally:
        await client.post(
            f"/api/v1/webhooks/{hook_id}/delete",
            json={"confirm_name": "katalog"},
            headers=admin_headers,
        )


async def test_the_documented_signature_headers_are_the_ones_sent(
    client: Any, admin_headers: dict[str, str], hook: dict[str, Any], receiver: _Receiver
) -> None:
    from app.services import webhooks

    catalog = (await client.get("/api/v1/webhooks/events", headers=admin_headers)).json()
    await _send_test(client, admin_headers, hook["id"])
    request = receiver.requests[-1]
    signature = request.headers[catalog["signature"]["header"]]
    timestamp = int(request.headers[catalog["signature"]["timestamp_header"]])
    assert webhooks.verify(SECRET, timestamp, request.content, signature)


async def test_the_event_catalog_needs_webhook_management(
    client: Any, admin_headers: dict[str, str], researcher_headers: dict[str, str]
) -> None:
    refused = await client.get("/api/v1/webhooks/events", headers=researcher_headers)
    assert refused.status_code == 403
    assert refused.json()["detail"]["permission"] == "webhooks:manage"
    operator = await _operator(client, admin_headers)
    assert (await client.get("/api/v1/webhooks/events", headers=operator)).status_code == 200


# --- PATCH /webhooks/{id} -------------------------------------------------------------


async def test_a_new_secret_and_url_are_used_by_the_next_delivery(
    client: Any, admin_headers: dict[str, str], hook: dict[str, Any], receiver: _Receiver
) -> None:
    from app.services import webhooks

    response = await _patch(
        client, admin_headers, hook["id"], {"url": NEW_URL, "secret": NEW_SECRET}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["url_hint"].startswith("https://alici.example.org/")
    assert "yeniyoltokeni" not in json.dumps(body) and NEW_SECRET not in json.dumps(body)
    assert await _listed(client, admin_headers, hook["id"]) == {**body, "last_delivery": None}

    await _send_test(client, admin_headers, hook["id"])
    request = receiver.requests[-1]
    assert request.headers["host"] == "alici.example.org"
    assert request.url.path == "/kanal/yeniyoltokeni"
    timestamp = int(request.headers["x-akort-timestamp"])
    signature = request.headers["x-akort-signature"]
    assert webhooks.verify(NEW_SECRET, timestamp, request.content, signature)
    assert not webhooks.verify(SECRET, timestamp, request.content, signature)


async def test_the_audit_names_the_changed_fields_but_never_their_values(
    client: Any, admin_headers: dict[str, str], hook: dict[str, Any]
) -> None:
    renamed = f"{hook['name']}-yeni"
    response = await _patch(
        client,
        admin_headers,
        hook["id"],
        {"name": renamed, "url": NEW_URL, "secret": NEW_SECRET, "events": ["gate.blocked"]},
    )
    assert response.status_code == 200, response.text
    # A field that did not change does not count as a change.
    same = await _patch(client, admin_headers, hook["id"], {"name": renamed, "is_active": True})
    assert same.status_code == 200

    audit = await client.get(
        "/api/v1/audit-logs",
        params={"action": "webhook.update", "object_id": hook["id"]},
        headers=admin_headers,
    )
    rows = audit.json()["items"]
    assert [row["detail"]["changed"] for row in rows] == [[], ["name", "url", "events", "secret"]]
    assert rows[-1]["detail"]["name"] == renamed
    assert rows[-1]["detail"]["url_hint"].startswith("https://alici.example.org/")
    text = audit.text
    assert NEW_SECRET not in text and "yeniyoltokeni" not in text


async def test_events_and_the_active_switch_decide_what_is_sent(
    client: Any, admin_headers: dict[str, str], hook: dict[str, Any], receiver: _Receiver
) -> None:
    from app.services import webhooks

    response = await _patch(
        client, admin_headers, hook["id"], {"events": ["gate.blocked", "gate.blocked"]}
    )
    assert response.status_code == 200, response.text
    assert response.json()["events"] == ["gate.blocked"]
    await webhooks.emit("run.completed", project_id=None, data={"job_id": "j"})
    await webhooks.emit("gate.blocked", project_id=None, data={"gate": "promote"})
    assert [row.event for row in await _deliveries_of(hook["id"])] == ["gate.blocked"]

    off = await _patch(client, admin_headers, hook["id"], {"is_active": False})
    assert off.status_code == 200 and off.json()["is_active"] is False
    await webhooks.emit("gate.blocked", project_id=None, data={"gate": "publish"})
    assert len(await _deliveries_of(hook["id"])) == 1
    # A direct test to a disabled webhook does not reach the receiver either.
    contacted = len(receiver.requests)
    sent = await _send_test(client, admin_headers, hook["id"])
    history = await client.get(f"/api/v1/webhooks/{hook['id']}/deliveries", headers=admin_headers)
    row = next(item for item in history.json() if item["id"] == sent["id"])
    assert row["status"] == "skipped"
    assert len(receiver.requests) == contacted


async def test_a_refused_update_changes_nothing(
    client: Any, admin_headers: dict[str, str], hook: dict[str, Any]
) -> None:
    before = await _listed(client, admin_headers, hook["id"])
    cases = [
        ({"name": "baska-ad", "url": "http://127.0.0.1:5432/"}, "webhook_target_blocked"),
        ({"name": "baska-ad", "events": ["run.exploded"]}, "unknown_webhook_event"),
        ({"name": "baska-ad", "url": "ftp://example.com/x"}, "webhook_url_invalid"),
    ]
    for payload, code in cases:
        response = await _patch(client, admin_headers, hook["id"], payload)
        assert response.status_code == 422, (payload, response.text)
        assert response.json()["code"] == code
    short = await _patch(client, admin_headers, hook["id"], {"secret": "kisa"})
    assert short.status_code == 422
    assert await _listed(client, admin_headers, hook["id"]) == before


async def test_updating_webhooks_needs_webhook_management(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    hook: dict[str, Any],
) -> None:
    refused = await _patch(client, researcher_headers, hook["id"], {"is_active": False})
    assert refused.status_code == 403
    assert (await _listed(client, admin_headers, hook["id"]))["is_active"] is True
    operator = await _operator(client, admin_headers)
    allowed = await _patch(client, operator, hook["id"], {"is_active": False})
    assert allowed.status_code == 200 and allowed.json()["is_active"] is False
    missing = await _patch(client, admin_headers, str(uuid.uuid4()), {"is_active": False})
    assert missing.status_code == 404


# --- POST /webhooks/{id}/deliveries/{delivery_id}/redeliver ---------------------------


async def test_a_failed_delivery_is_redelivered_with_the_same_id(
    client: Any,
    admin_headers: dict[str, str],
    hook: dict[str, Any],
    receiver: _Receiver,
    queued: list[tuple[str, int | None]],
) -> None:
    from app.services import webhooks

    receiver.status = 404  # permanent error: not retried
    sent = await _send_test(client, admin_headers, hook["id"])
    path = f"/api/v1/webhooks/{hook['id']}/deliveries"
    failed = next(d for d in (await client.get(path, headers=admin_headers)).json())
    assert failed["id"] == sent["id"]
    assert failed["status"] == "failed" and failed["response_status"] == 404
    assert failed["attempts"] == 1 and failed["error"]

    queued.clear()
    response = await client.post(f"{path}/{sent['id']}/redeliver", headers=admin_headers)
    assert response.status_code == 202, response.text
    body = response.json()
    # The previous attempt's result is cleared: no old 404 next to "pending".
    assert body["id"] == sent["id"]
    assert body["status"] == "pending" and body["attempts"] == 0
    assert body["error"] is None and body["response_status"] is None
    assert body["delivered_at"] is None
    assert queued == [(sent["id"], None)]

    receiver.status = 200
    result = await webhooks.deliver(uuid.UUID(sent["id"]))
    assert result["status"] == "delivered"
    first, again = receiver.requests[-2], receiver.requests[-1]
    # The receiver recognizes both as the same delivery.
    assert json.loads(first.content)["id"] == json.loads(again.content)["id"] == sent["id"]
    assert again.headers["x-akort-delivery"] == sent["id"]
    history = (await client.get(path, headers=admin_headers)).json()
    assert [d["id"] for d in history] == [sent["id"]]
    assert history[0]["status"] == "delivered" and history[0]["attempts"] == 1
    assert history[0]["response_status"] == 200 and history[0]["error"] is None


async def test_a_delivery_is_redelivered_only_through_its_own_webhook(
    client: Any,
    admin_headers: dict[str, str],
    hook: dict[str, Any],
    receiver: _Receiver,
    queued: list[tuple[str, int | None]],
) -> None:
    receiver.status = 404
    sent = await _send_test(client, admin_headers, hook["id"])
    other = await client.post(
        "/api/v1/webhooks",
        json={"name": "baska", "url": URL, "events": ["run.failed"], "secret": SECRET},
        headers=admin_headers,
    )
    assert other.status_code == 201
    try:
        queued.clear()
        for webhook_id, delivery_id in (
            (other.json()["id"], sent["id"]),
            (hook["id"], str(uuid.uuid4())),
        ):
            response = await client.post(
                f"/api/v1/webhooks/{webhook_id}/deliveries/{delivery_id}/redeliver",
                headers=admin_headers,
            )
            assert response.status_code == 404
        assert queued == []
        (row,) = await _deliveries_of(hook["id"])
        assert row.status == "failed" and row.attempts == 1
    finally:
        await client.post(
            f"/api/v1/webhooks/{other.json()['id']}/delete",
            json={"confirm_name": "baska"},
            headers=admin_headers,
        )


async def test_redelivery_needs_webhook_management(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    hook: dict[str, Any],
    receiver: _Receiver,
    queued: list[tuple[str, int | None]],
) -> None:
    receiver.status = 404
    sent = await _send_test(client, admin_headers, hook["id"])
    queued.clear()
    refused = await client.post(
        f"/api/v1/webhooks/{hook['id']}/deliveries/{sent['id']}/redeliver",
        headers=researcher_headers,
    )
    assert refused.status_code == 403
    assert queued == []
    (row,) = await _deliveries_of(hook["id"])
    assert row.status == "failed"
