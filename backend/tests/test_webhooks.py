"""Webhooks: signature, SSRF protection, secret confidentiality, retries, events."""

from __future__ import annotations

import ast
import inspect
import json
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest

from .conftest import requires_docker

SECRET = "alici-tarafta-da-ayni-sir-2026"
SLACK_URL = "https://hooks.slack.com/services/T000/B000/cokgizliyoltokeni"


# --- Address check (unit) -----------------------------------------------------


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "::1",
        "169.254.169.254",  # cloud metadata
        "0.0.0.0",
        "::ffff:127.0.0.1",  # IPv4-mapped loopback disguise
        "fe80::1",
        "224.0.0.1",
    ],
)
def test_addresses_that_are_always_blocked(address: str) -> None:
    from app.services.webhooks import TargetBlocked, check_address

    for allow_private in (False, True):
        with pytest.raises(TargetBlocked):
            check_address(address, allow_private=allow_private)


@pytest.mark.parametrize("address", ["10.1.2.3", "192.168.1.10", "172.16.0.5", "100.64.3.4"])
def test_private_addresses_need_the_explicit_setting(address: str) -> None:
    from app.services.webhooks import TargetBlocked, check_address

    with pytest.raises(TargetBlocked):
        check_address(address, allow_private=False)
    check_address(address, allow_private=True)


def test_a_public_address_is_allowed() -> None:
    from app.services.webhooks import check_address

    check_address("93.184.216.34", allow_private=False)


async def test_a_name_resolving_to_any_internal_address_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolving one name to both a public and an internal address is a known bypass."""
    from app.services import webhooks

    async def resolve(host: str, port: int) -> list[str]:
        return ["93.184.216.34", "127.0.0.1"]

    monkeypatch.setattr(webhooks, "_resolve", resolve)
    with pytest.raises(webhooks.TargetBlocked):
        await webhooks.resolve_target("https://iki-yuzlu.example.com/hook")


async def test_the_request_is_pinned_to_the_checked_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even if DNS changes between check and connection, the request goes to the checked IP."""
    from app.services import webhooks

    async def resolve(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(webhooks, "_resolve", resolve)
    target = await webhooks.resolve_target("https://alici.example.com:8443/yol?x=1")
    assert target.url == "https://93.184.216.34:8443/yol?x=1"
    assert target.host_header == "alici.example.com:8443"
    # The certificate is verified against the real name, not the IP.
    assert target.sni_hostname == "alici.example.com"


@pytest.mark.parametrize(
    "url",
    [
        "ftp://example.com/x",
        "http://kullanici:parola@example.com/x",
        "http://localhost:5432/",
        "http://127.0.0.1/",
        "http://169.254.169.254/latest/meta-data/",
        "https://example.com/x#parca",
    ],
)
def test_bad_urls_are_refused_at_creation(url: str) -> None:
    from app.core.errors import ValidationError
    from app.services.webhooks import validate_url

    with pytest.raises(ValidationError):
        validate_url(url)


def test_the_url_hint_hides_the_path_token() -> None:
    from app.services.webhooks import url_hint

    hint = url_hint(SLACK_URL)
    assert hint.startswith("https://hooks.slack.com/")
    assert "cokgizliyoltokeni" not in hint
    assert "T000" not in hint


def test_the_signature_covers_the_timestamp() -> None:
    """An old request cannot be replayed with a new timestamp."""
    from app.services.webhooks import sign, verify

    body = b'{"event":"run.completed"}'
    signature = sign(SECRET, 1_700_000_000, body)
    assert verify(SECRET, 1_700_000_000, body, signature)
    assert not verify(SECRET, 1_700_000_001, body, signature)
    assert not verify(SECRET, 1_700_000_000, body + b" ", signature)
    assert not verify("baska-bir-sir-baska-bir-sir", 1_700_000_000, body, signature)


def test_webhook_routes_are_not_reachable_with_an_api_token() -> None:
    from app.services.api_tokens import required_scope

    assert required_scope("GET", ["webhooks"]) is None
    assert required_scope("POST", ["webhooks"]) is None


def test_both_run_failure_paths_notify() -> None:
    """Container verdict and preparation failure: a notification in one and not
    the other is a recurring bug class in this repo."""
    from app.workers import runner

    tree = ast.parse(Path(inspect.getfile(runner)).read_text(encoding="utf-8"))
    callers = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef)
        and any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "_emit_run_event"
            for call in ast.walk(node)
        )
    }
    assert {"_finalize", "_finalize_failure"} <= callers


# --- Integration ---------------------------------------------------------------


@pytest.fixture
def queued(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int | None]]:
    """Captures which deliveries are scheduled without actually writing to the queue."""
    from app.services import webhooks

    calls: list[tuple[str, int | None]] = []

    async def enqueue(delivery_id: uuid.UUID, *, defer_seconds: int | None = None) -> None:
        calls.append((str(delivery_id), defer_seconds))

    monkeypatch.setattr(webhooks, "enqueue_delivery", enqueue)
    return calls


@pytest.fixture
async def hook(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any], queued: list[Any]
) -> Any:
    response = await client.post(
        "/api/v1/webhooks",
        json={
            "name": f"kanal-{uuid.uuid4().hex[:6]}",
            "url": SLACK_URL,
            "events": ["run.completed", "run.failed", "gate.blocked", "approval.requested"],
            "secret": SECRET,
            "project_id": str(seeded["project_id"]),
        },
        headers=admin_headers,
    )
    assert response.status_code == 201, response.text
    body = response.json()
    yield body
    await client.post(
        f"/api/v1/webhooks/{body['id']}/delete",
        json={"confirm_name": body["name"]},
        headers=admin_headers,
    )


@pytest.mark.integration
@requires_docker
async def test_neither_the_secret_nor_the_full_url_is_ever_returned(
    client: Any, admin_headers: dict[str, str], hook: dict[str, Any]
) -> None:
    listed = (await client.get("/api/v1/webhooks", headers=admin_headers)).text
    audit = (
        await client.get(
            "/api/v1/audit-logs", params={"action": "webhook.create"}, headers=admin_headers
        )
    ).text
    for text in (json.dumps(hook), listed, audit):
        assert SECRET not in text
        assert "cokgizliyoltokeni" not in text
    assert hook["url_hint"].startswith("https://hooks.slack.com/")


@pytest.mark.integration
@requires_docker
async def test_the_secret_and_url_are_encrypted_at_rest(hook: dict[str, Any]) -> None:
    from app.db.session import session_scope
    from app.models.enterprise import Webhook
    from sqlalchemy import select

    async with session_scope() as session:
        row = (
            await session.execute(select(Webhook).where(Webhook.id == uuid.UUID(hook["id"])))
        ).scalar_one()
    assert SECRET not in row.secret_ciphertext
    assert "cokgizliyoltokeni" not in row.url_ciphertext


@pytest.mark.integration
@requires_docker
async def test_webhooks_are_admin_only(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    response = await client.post(
        "/api/v1/webhooks",
        json={"name": "x", "url": SLACK_URL, "events": ["run.completed"], "secret": SECRET},
        headers=researcher_headers,
    )
    assert response.status_code == 403
    assert (await client.get("/api/v1/webhooks", headers=researcher_headers)).status_code == 403


@pytest.mark.integration
@requires_docker
async def test_a_short_secret_and_an_unknown_event_are_refused(
    client: Any, admin_headers: dict[str, str]
) -> None:
    short = await client.post(
        "/api/v1/webhooks",
        json={"name": "x", "url": SLACK_URL, "events": ["run.completed"], "secret": "kisa"},
        headers=admin_headers,
    )
    assert short.status_code == 422
    unknown = await client.post(
        "/api/v1/webhooks",
        json={"name": "x", "url": SLACK_URL, "events": ["run.exploded"], "secret": SECRET},
        headers=admin_headers,
    )
    assert unknown.status_code == 422
    assert unknown.json()["code"] == "unknown_webhook_event"


class _Receiver:
    """Records what the receiver sees without going out to the real network."""

    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.requests: list[httpx.Request] = []

    def transport(self) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            return httpx.Response(self.status, headers={"Location": "http://127.0.0.1/"})

        return httpx.MockTransport(handler)


def _public_dns(monkeypatch: pytest.MonkeyPatch, address: str = "93.184.216.34") -> None:
    from app.services import webhooks

    async def resolve(host: str, port: int) -> list[str]:
        return [address]

    monkeypatch.setattr(webhooks, "_resolve", resolve)


@pytest.mark.integration
@requires_docker
async def test_a_delivery_is_signed_and_the_receiver_can_verify_it(
    client: Any,
    admin_headers: dict[str, str],
    hook: dict[str, Any],
    queued: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services import webhooks

    receiver = _Receiver()
    monkeypatch.setattr(webhooks, "_transport", receiver.transport())
    _public_dns(monkeypatch)

    sent = await client.post(f"/api/v1/webhooks/{hook['id']}/test", headers=admin_headers)
    assert sent.status_code == 202
    result = await webhooks.deliver(uuid.UUID(sent.json()["id"]))
    assert result["status"] == "delivered"

    request = receiver.requests[0]
    assert request.url.host == "93.184.216.34"
    assert request.headers["host"] == "hooks.slack.com"
    timestamp = int(request.headers["x-akort-timestamp"])
    assert webhooks.verify(SECRET, timestamp, request.content, request.headers["x-akort-signature"])
    body = json.loads(request.content)
    assert body["event"] == "webhook.test"
    assert body["id"] == sent.json()["id"]

    history = (
        await client.get(f"/api/v1/webhooks/{hook['id']}/deliveries", headers=admin_headers)
    ).json()
    assert history[0]["status"] == "delivered"
    assert history[0]["response_status"] == 200


@pytest.mark.integration
@requires_docker
async def test_a_server_error_is_retried_with_backoff_then_gives_up(
    client: Any,
    admin_headers: dict[str, str],
    hook: dict[str, Any],
    queued: list[tuple[str, int | None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services import webhooks

    receiver = _Receiver(status=503)
    monkeypatch.setattr(webhooks, "_transport", receiver.transport())
    _public_dns(monkeypatch)
    sent = await client.post(f"/api/v1/webhooks/{hook['id']}/test", headers=admin_headers)
    delivery_id = uuid.UUID(sent.json()["id"])
    queued.clear()

    outcomes = [await webhooks.deliver(delivery_id) for _ in range(webhooks.MAX_ATTEMPTS)]
    assert [o["status"] for o in outcomes] == ["retrying"] * 4 + ["failed"]
    assert [defer for _, defer in queued] == list(webhooks.BACKOFF_SECONDS)
    # An exhausted delivery is not retried again.
    assert (await webhooks.deliver(delivery_id))["status"] == "failed"
    assert len(receiver.requests) == webhooks.MAX_ATTEMPTS


@pytest.mark.integration
@requires_docker
async def test_a_redirect_is_not_followed(
    client: Any,
    admin_headers: dict[str, str],
    hook: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A redirect is the easiest way to bypass the address check."""
    from app.services import webhooks

    receiver = _Receiver(status=302)
    monkeypatch.setattr(webhooks, "_transport", receiver.transport())
    _public_dns(monkeypatch)
    sent = await client.post(f"/api/v1/webhooks/{hook['id']}/test", headers=admin_headers)
    result = await webhooks.deliver(uuid.UUID(sent.json()["id"]))
    assert result["status"] == "failed"
    assert len(receiver.requests) == 1


@pytest.mark.integration
@requires_docker
async def test_a_name_that_now_resolves_to_loopback_is_never_contacted(
    client: Any,
    admin_headers: dict[str, str],
    hook: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DNS rebinding: a name public at creation time later resolves to an internal address."""
    from app.services import webhooks

    receiver = _Receiver()
    monkeypatch.setattr(webhooks, "_transport", receiver.transport())
    _public_dns(monkeypatch, "127.0.0.1")
    sent = await client.post(f"/api/v1/webhooks/{hook['id']}/test", headers=admin_headers)
    result = await webhooks.deliver(uuid.UUID(sent.json()["id"]))
    assert result["status"] == "failed"
    assert receiver.requests == []


@pytest.mark.integration
@requires_docker
async def test_events_reach_only_subscribed_hooks_of_the_right_project(
    client: Any, admin_headers: dict[str, str], hook: dict[str, Any], seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.enterprise import WebhookDelivery
    from app.services import webhooks
    from sqlalchemy import select

    project_id = uuid.UUID(str(seeded["project_id"]))
    assert await webhooks.emit("run.completed", project_id=project_id, data={"job_id": "j"}) >= 1
    # An unsubscribed event and another project: no delivery.
    assert await webhooks.emit("disk.threshold", project_id=project_id, data={}) == 0
    assert await webhooks.emit("run.completed", project_id=uuid.uuid4(), data={}) == 0

    async with session_scope() as session:
        rows = list(
            (
                await session.execute(
                    select(WebhookDelivery).where(
                        WebhookDelivery.webhook_id == uuid.UUID(hook["id"])
                    )
                )
            ).scalars()
        )
    assert [row.event for row in rows] == ["run.completed"]
    assert rows[0].payload_json["project_id"] == str(project_id)


@pytest.mark.integration
@requires_docker
async def test_a_blocked_promotion_notifies_even_though_the_request_fails(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    hook: dict[str, Any],
    seeded: dict[str, Any],
) -> None:
    """The error handler rolls back the request; the notification stays in its own session."""
    from app.db.session import session_scope
    from app.models.enterprise import WebhookDelivery
    from sqlalchemy import select

    from .test_api_registry import _make_real_run

    created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    version_id = str(created["version_id"])
    await client.post(
        f"/api/v1/model-versions/{version_id}/status",
        json={"status": "validated"},
        headers=researcher_headers,
    )
    blocked = await client.post(
        f"/api/v1/model-versions/{version_id}/status",
        json={"status": "promoted"},
        headers=admin_headers,
    )
    assert blocked.status_code == 409

    async with session_scope() as session:
        rows = list(
            (
                await session.execute(
                    select(WebhookDelivery).where(
                        WebhookDelivery.webhook_id == uuid.UUID(hook["id"]),
                        WebhookDelivery.event == "gate.blocked",
                    )
                )
            ).scalars()
        )
    assert rows, "the gate got stuck but no notification was created"
    assert rows[0].payload_json["model_version_id"] == version_id
    assert rows[0].payload_json["gate"] == "promote"


@pytest.mark.integration
@requires_docker
async def test_the_disk_alert_fires_once_per_crossing(queued: list[Any]) -> None:
    from app.services import webhooks
    from app.services.queue import get_redis

    await (await get_redis()).delete(webhooks.DISK_STATE_KEY)
    over = {"over_threshold": True, "used_percent": 91.0, "threshold_percent": 85}
    assert await webhooks.notify_disk_state(over) is True
    # The same breach is not reported again at every hourly measurement.
    assert await webhooks.notify_disk_state(over) is False
    assert await webhooks.notify_disk_state({"over_threshold": False}) is False
    assert await webhooks.notify_disk_state(over) is True
    await (await get_redis()).delete(webhooks.DISK_STATE_KEY)


@pytest.mark.integration
@requires_docker
async def test_a_notification_failure_never_breaks_the_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services import webhooks

    def broken() -> Any:
        raise RuntimeError("no database")

    monkeypatch.setattr("app.db.session.session_scope", broken)
    assert await webhooks.emit("run.completed", project_id=uuid.uuid4(), data={}) == 0


@pytest.mark.integration
@requires_docker
async def test_a_blocked_publish_notifies_whatever_the_first_blocker_is(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    hook: dict[str, Any],
    seeded: dict[str, Any],
) -> None:
    """When the general checks (no checkpoint, mock) ran before the gate, publishing
    was rejected but the gate notification was NEVER produced (in live verification)."""
    from app.db.session import session_scope
    from app.models.enterprise import WebhookDelivery
    from app.models.model import ModelVersion
    from sqlalchemy import select

    from .test_api_registry import _make_real_run

    created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    version_id = uuid.UUID(str(created["version_id"]))
    async with session_scope() as session:
        version = (
            await session.execute(select(ModelVersion).where(ModelVersion.id == version_id))
        ).scalar_one()
        version.source_checkpoint_id = None

    response = await client.post(
        "/api/v1/exports",
        json={"model_version_id": str(version_id), "target": "huggingface-hub", "config": {}},
        headers=admin_headers,
    )
    assert response.status_code == 409
    # All blockers come back together; the user does not discover them one by one.
    codes = {b["code"] for b in response.json()["detail"]["blockers"]}
    assert "no_source_checkpoint" in codes

    async with session_scope() as session:
        rows = list(
            (
                await session.execute(
                    select(WebhookDelivery).where(
                        WebhookDelivery.webhook_id == uuid.UUID(hook["id"]),
                        WebhookDelivery.event == "gate.blocked",
                    )
                )
            ).scalars()
        )
    assert [row.payload_json["gate"] for row in rows] == ["publish"]
