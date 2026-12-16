"""Prometheus alarmlarini platform webhook'larina iletir (Alertmanager alicisi).

Alertmanager (izleme profili) alarmlari `POST /internal/alerts`'e gonderir;
platform her alarmi `alert.firing` / `alert.resolved` olayi olarak abone
webhook'lara dagitir. Boylece alarm, imzali ve yeniden denenen tek bildirim
kanalindan gecer; ayrica e-posta ya da sohbet entegrasyonu gerekmez.
"""

from __future__ import annotations

import hmac
from typing import Any

from app.core.config import settings
from app.core.errors import AuthenticationError, NotFoundError
from app.core.logging import get_logger
from app.services import webhooks

log = get_logger(__name__)

# Alarm basina tasinan etiket sayisi ve uzunluk sinirlari: alici tarafa
# sinirsiz veri gitmez.
MAX_LABELS = 20


def authorize(authorization: str | None) -> None:
    """Paylasilan token. Tanimli degilse alici yok sayilir (404)."""
    token = settings.alert_webhook_token.get_secret_value() if settings.alert_webhook_token else ""
    if not token:
        raise NotFoundError(
            "Izleme alarmi alicisi kapali (ALERT_WEBHOOK_TOKEN tanimli degil).",
            code="alert_receiver_disabled",
        )
    expected = f"Bearer {token}"
    if not authorization or not hmac.compare_digest(authorization.strip(), expected):
        raise AuthenticationError("Alarm token'i gecersiz.", code="invalid_alert_token")


def _text(value: Any, limit: int) -> str | None:
    return str(value)[:limit] if value not in (None, "") else None


def describe(alert: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Alertmanager v4 alarmi -> (olay, webhook govdesi)."""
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
    """Alarmlari webhook olayi olarak kuyruklar; olusan gonderim sayisini doner."""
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
