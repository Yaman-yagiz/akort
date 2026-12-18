"""Monitoring alerts: Alertmanager -> /internal/alerts -> platform webhooks."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import SecretStr

from .conftest import requires_docker

TOKEN = "t" * 32

FIRING = {
    "status": "firing",
    "labels": {"alertname": "GpuSicaklikYuksek", "severity": "warning", "node": "spark"},
    "annotations": {"summary": "GPU temperature high (86 C)"},
    "startsAt": "2026-10-17T10:00:00Z",
    "endsAt": "0001-01-01T00:00:00Z",
    "fingerprint": "abc123",
}


def test_an_alert_becomes_a_webhook_event() -> None:
    from app.services.monitoring_alerts import describe

    event, data = describe(FIRING)
    assert event == "alert.firing"
    assert data["alert"] == "GpuSicaklikYuksek" and data["severity"] == "warning"
    assert data["summary"].startswith("GPU temperature")
    assert data["ends_at"] is None, "a fired alert has no end"
    assert data["labels"] == {"node": "spark"}
    event, data = describe({**FIRING, "status": "resolved", "endsAt": "2026-10-17T10:20:00Z"})
    assert event == "alert.resolved" and data["ends_at"] == "2026-10-17T10:20:00Z"


def test_the_events_are_known_to_webhooks() -> None:
    from app.services import webhooks

    assert {"alert.firing", "alert.resolved"} <= set(webhooks.EVENTS)


def test_alertmanager_is_wired_to_the_receiver() -> None:
    from pathlib import Path

    import yaml

    infra = Path(__file__).resolve().parents[2] / "infra"
    manager = yaml.safe_load((infra / "alertmanager" / "alertmanager.yml").read_text())
    hook = manager["receivers"][0]["webhook_configs"][0]
    assert hook["url"] == "http://api:8000/internal/alerts"
    assert hook["send_resolved"] is True
    # The token comes from a file; no secret is written to the configuration.
    # The path inside the container (not this machine's /tmp directory).
    assert hook["http_config"]["authorization"]["credentials_file"] == "/tmp/alert-token"  # noqa: S108
    prometheus = yaml.safe_load((infra / "prometheus" / "prometheus.yml").read_text())
    targets = prometheus["alerting"]["alertmanagers"][0]["static_configs"][0]["targets"]
    assert targets == ["alertmanager:9093"]
    compose = yaml.safe_load((infra / "docker-compose.yml").read_text())
    service = compose["services"]["alertmanager"]
    assert service["profiles"] == ["monitoring"]
    assert service["ports"] == ["127.0.0.1:${ALERTMANAGER_PORT:-9093}:9093"]
    assert "ALERT_WEBHOOK_TOKEN" in compose["x-backend-env"]


@pytest.mark.integration
@requires_docker
async def test_the_receiver_needs_its_token_and_forwards(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.core.config import settings
    from app.services import webhooks

    body = {"version": "4", "status": "firing", "alerts": [FIRING]}
    monkeypatch.setattr(settings, "alert_webhook_token", None)
    closed = await client.post("/internal/alerts", json=body)
    assert closed.status_code == 404
    assert closed.json()["code"] == "alert_receiver_disabled"

    monkeypatch.setattr(settings, "alert_webhook_token", SecretStr(TOKEN))
    for header in ({}, {"Authorization": "Bearer yanlis"}, {"Authorization": TOKEN}):
        refused = await client.post("/internal/alerts", json=body, headers=header)
        assert refused.status_code == 401, header
        assert refused.json()["code"] == "invalid_alert_token"

    emitted: list[tuple[str, Any, dict[str, Any]]] = []

    async def fake_emit(event: str, *, project_id: Any, data: dict[str, Any]) -> int:
        emitted.append((event, project_id, data))
        return 1

    monkeypatch.setattr(webhooks, "emit", fake_emit)
    accepted = await client.post(
        "/internal/alerts", json=body, headers={"Authorization": f"Bearer {TOKEN}"}
    )
    assert accepted.status_code == 202, accepted.text
    assert accepted.json() == {"alerts": 1, "deliveries": 1}
    assert emitted[0][0] == "alert.firing"
    assert emitted[0][1] is None, (
        "an alert is install-wide; it does not go to a project-scoped webhook"
    )
    assert emitted[0][2]["alert"] == "GpuSicaklikYuksek"
