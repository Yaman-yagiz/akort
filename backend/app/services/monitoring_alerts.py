"""Forwards Prometheus alerts to platform webhooks (Alertmanager receiver).

Alertmanager (monitoring profile) sends alerts to `POST /internal/alerts`; the
platform delivers each alert to subscribed webhooks as an `alert.firing` /
`alert.resolved` event. So alerts go through the single notification channel that
is signed and retried; no separate e-mail or chat integration is needed.
"""

from __future__ import annotations

import hmac
from typing import Any

from app.core.config import settings
from app.core.errors import AuthenticationError, NotFoundError
from app.core.logging import get_logger
from app.services import webhooks

log = get_logger(__name__)

# Limits on the number and length of labels carried per alert: unlimited data
# does not reach the receiving side.
MAX_LABELS = 20


def authorize(authorization: str | None) -> None:
    """Shared token. If it is not set the receiver is treated as absent (404)."""
    token = settings.alert_webhook_token.get_secret_value() if settings.alert_webhook_token else ""
    if not token:
        raise NotFoundError(
            "The monitoring alert receiver is off (ALERT_WEBHOOK_TOKEN is not set).",
            code="alert_receiver_disabled",
        )
    expected = f"Bearer {token}"
    if not authorization or not hmac.compare_digest(authorization.strip(), expected):
        raise AuthenticationError("Invalid alert token.", code="invalid_alert_token")


def _text(value: Any, limit: int) -> str | None:
    return str(value)[:limit] if value not in (None, "") else None


def describe(alert: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Alertmanager v4 alert -> (event, webhook body)."""
    raw_labels = alert.get("labels")
    raw_annotations = alert.get("annotations")
    labels: dict[str, Any] = raw_labels if isinstance(raw_labels, dict) else {}
    annotations: dict[str, Any] = raw_annotations if isinstance(raw_annotations, dict) else {}
    resolved = alert.get("status") == "resolved"
    event = "alert.resolved" if resolved else "alert.firing"
    extra = {
        str(key)[:60]: str(value)[:200]
        for key, value in list(labels.items())[:MAX_LABELS]
        if key not in {"alertname", "severity"}
    }
    data = {
        "alert": _text(labels.get("alertname"), 120),
        "severity": _text(labels.get("severity"), 20),
        "summary": _text(annotations.get("summary"), 500),
        "description": _text(annotations.get("description"), 2000),
        "starts_at": _text(alert.get("startsAt"), 40),
        "ends_at": _text(alert.get("endsAt"), 40) if resolved else None,
        "fingerprint": _text(alert.get("fingerprint"), 64),
        "labels": extra,
    }
    return event, data


async def forward(alerts: list[dict[str, Any]]) -> int:
    """Queues alerts as webhook events; returns the number of deliveries created."""
    deliveries = 0
    for alert in alerts:
        if not isinstance(alert, dict):
            continue
        event, data = describe(alert)
        sent = await webhooks.emit(event, project_id=None, data=data)
        deliveries += sent
        log.info(
            "monitoring.alert",
            event_name=event,
            alert=data["alert"],
            severity=data["severity"],
            deliveries=sent,
        )
    return deliveries
