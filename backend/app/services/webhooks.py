"""Event notifications: run finished, gate blocked, disk full, approval pending.

Why this module exists
----------------------
Everything that happened on the platform was visible only in the UI. A team
could not say "post to the channel when training finishes" or "stop CI when
the gate blocks"; that required polling the API every minute.

Three risks and their answers
-----------------------------
1. **Fake notification.** The receiver must know the request came from this
   platform. Every delivery is signed with HMAC-SHA256; the signature also
   covers the timestamp (`v1=HMAC(secret, "<ts>.<body>")`), so an old request
   cannot be replayed. The secret is entered by the USER, stored encrypted
   and never returned in any response.
2. **SSRF.** A webhook is the server making a request on the user's behalf. A
   malicious URL (`http://169.254.169.254/...`, `http://localhost:5432`)
   could scan internal services. The target is resolved AT DELIVERY TIME and
   every address is checked; the request goes to the verified IP (DNS
   rebinding cannot change the address between the check and the
   connection). Redirects are not followed: a redirect is the easiest way to
   bypass the check.
3. **The URL itself may be a secret.** Slack and Teams URLs carry a token in
   the path. The full URL is stored encrypted and masked in responses.

Delivery NEVER breaks the operation that created the event: `emit` swallows
and logs errors. A crashing notification service must not make training look
"failed".
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import json
import socket
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.crypto import decrypt_secret, encrypt_secret
from app.core.errors import NotFoundError, ValidationError
from app.core.logging import get_logger
from app.db.base import utcnow
from app.models.enterprise import Webhook, WebhookDelivery

log = get_logger("webhooks")

EVENTS: dict[str, str] = {
    "run.completed": "A training run finished successfully.",
    "run.failed": "A training run failed or its worker connection was lost.",
    "run.time_limit_risk": (
        "The projected end of a training run exceeds the job time limit (measured ETA)."
    ),
    "run.auto_resumed": (
        "A training run that hit the time limit resumed from its last checkpoint on its own."
    ),
    "gate.blocked": "The promotion or publish gate stopped a version.",
    "disk.threshold": "Disk usage crossed the threshold (new jobs are not queued).",
    "approval.requested": "Two-person rule: an action is waiting for approval.",
    "approval.decided": "An approval request was approved, rejected or failed.",
    # Prometheus rules (Alertmanager -> /internal/alerts): disk, GPU
    # temperature, queue backlog, API error rate.
    "alert.firing": "A monitoring alert fired (disk, GPU temperature, queue, API errors).",
    "alert.resolved": "A monitoring alert resolved.",
}
TEST_EVENT = "webhook.test"

MIN_SECRET_LENGTH = 16
MAX_ATTEMPTS = 5
# Wait after failed attempt n: 30 s, 2 min, 10 min, 30 min.
BACKOFF_SECONDS = (30, 120, 600, 1800)
TIMEOUT_SECONDS = 10.0
# Retried if the receiver returns 5xx or one of these codes; any other 4xx is a
# permanent configuration error (wrong URL, wrong secret) and retrying only
# wears the receiver out for nothing.
RETRYABLE_STATUSES = frozenset({408, 425, 429})

PENDING = "pending"
DELIVERED = "delivered"
RETRYING = "retrying"
FAILED = "failed"
SKIPPED = "skipped"

# To capture the request in tests without going out to the real network.
_transport: httpx.AsyncBaseTransport | None = None


# --- Target check -------------------------------------------------------------


class TargetBlocked(Exception):
    """The target address was rejected for security reasons."""


def check_address(address: str, *, allow_private: bool) -> None:
    """Tells whether an IP can be a webhook target.

    Loopback, link-local (cloud metadata: 169.254.169.254), unspecified,
    multicast and reserved addresses are ALWAYS blocked. Private networks
    (10/8, 172.16/12, 192.168/16, fc00::/7, CGNAT 100.64/10) only when
    `WEBHOOK_ALLOW_PRIVATE_TARGETS` is on.
    """
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        # `::ffff:127.0.0.1` is loopback in disguise.
        ip = ip.ipv4_mapped
    if ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_multicast or ip.is_reserved:
        raise TargetBlocked(f"Delivery to {ip} is always blocked.")
    private = ip.is_private or (
        isinstance(ip, ipaddress.IPv4Address) and ip in ipaddress.ip_network("100.64.0.0/10")
    )
    if private:
        if not allow_private:
            raise TargetBlocked(
                f"{ip} is a private network address; blocked because "
                "WEBHOOK_ALLOW_PRIVATE_TARGETS is off."
            )
        return
    if not ip.is_global:
        raise TargetBlocked(f"{ip} is not a public address.")


async def _resolve(host: str, port: int) -> list[str]:
    infos = await asyncio.to_thread(socket.getaddrinfo, host, port, type=socket.SOCK_STREAM)
    return sorted({str(info[4][0]) for info in infos})


@dataclass(frozen=True)
class Target:
    url: str  # URL that goes to the verified IP
    host_header: str
    sni_hostname: str | None


async def resolve_target(url: str) -> Target:
    """Resolves the URL, checks ALL addresses, pins to the first address."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        addresses = await _resolve(host, port)
    except OSError as exc:
        raise TargetBlocked(f"Could not resolve '{host}'.") from exc
    if not addresses:
        raise TargetBlocked(f"Could not resolve '{host}'.")
    # Making a name resolve to both a public and an internal address is a known
    # bypass: if even one is blocked, the target is rejected.
    for address in addresses:
        check_address(address, allow_private=settings.webhook_allow_private_targets)
    pinned = addresses[0]
    literal = f"[{pinned}]" if ":" in pinned else pinned
    netloc = f"{literal}:{parts.port}" if parts.port else literal
    return Target(
        url=urlunsplit((parts.scheme, netloc, parts.path or "/", parts.query, "")),
        host_header=parts.netloc,
        sni_hostname=host if parts.scheme == "https" else None,
    )


def validate_url(url: str) -> str:
    """Format check at creation time. The address check happens at delivery."""
    url = url.strip()
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"}:
        raise ValidationError("The webhook URL must be http or https.", code="webhook_url_invalid")
    if not parts.hostname:
        raise ValidationError("The webhook URL has no host name.", code="webhook_url_invalid")
    if parts.username or parts.password:
        # If user:password stayed in the URL it would have to be masked in every response.
        raise ValidationError(
            "Do not put a user name/password in the URL; the signing secret provides "
            "authentication.",
            code="webhook_url_invalid",
        )
    if parts.fragment:
        raise ValidationError("The URL cannot contain a fragment (#).", code="webhook_url_invalid")
    host = parts.hostname.lower()
    if host == "localhost" or host.endswith(".localhost"):
        raise ValidationError(
            "Delivery to a loopback target is blocked.", code="webhook_target_blocked"
        )
    try:
        check_address(host, allow_private=settings.webhook_allow_private_targets)
    except ValueError:
        pass  # Not an IP but a name: resolved and checked at delivery time.
    except TargetBlocked as exc:
        raise ValidationError(str(exc), code="webhook_target_blocked") from exc
    return url


def url_hint(url: str) -> str:
    """`https://hooks.slack.com/.../a1b2`: host visible, path hidden."""
    parts = urlsplit(url)
    tail = (parts.path + ("?" + parts.query if parts.query else "")).rstrip("/")
    suffix = tail[-4:] if len(tail) > 8 else ""
    return f"{parts.scheme}://{parts.netloc}/" + (f"...{suffix}" if suffix else "...")


# --- Signature ----------------------------------------------------------------


def sign(secret: str, timestamp: int, body: bytes) -> str:
    mac = hmac.new(secret.encode("utf-8"), f"{timestamp}.".encode() + body, hashlib.sha256)
    return f"v1={mac.hexdigest()}"


def verify(secret: str, timestamp: int, body: bytes, signature: str) -> bool:
    """The check the receiving side does; the example in the docs is the same."""
    return hmac.compare_digest(sign(secret, timestamp, body), signature)


# --- Management ---------------------------------------------------------------


def validate_events(events: list[str]) -> list[str]:
    unknown = sorted(set(events) - set(EVENTS))
    if unknown:
        raise ValidationError(
            f"Unknown event: {', '.join(unknown)}.",
            code="unknown_webhook_event",
            detail={"allowed": sorted(EVENTS)},
        )
    if not events:
        raise ValidationError("Select at least one event.", code="webhook_event_required")
    return sorted(set(events))


def validate_secret(secret: str) -> str:
    if len(secret) < MIN_SECRET_LENGTH:
        raise ValidationError(
            f"The signing secret must be at least {MIN_SECRET_LENGTH} characters.",
            code="webhook_secret_too_short",
        )
    return secret


def _encrypt(value: str) -> str:
    return encrypt_secret(value).decode("ascii")


def _decrypt(value: str) -> str | None:
    return decrypt_secret(value.encode("ascii"))


async def create(
    session: AsyncSession,
    *,
    name: str,
    url: str,
    events: list[str],
    secret: str,
    project_id: uuid.UUID | None,
    user_id: uuid.UUID,
) -> Webhook:
    clean = validate_url(url)
    hook = Webhook(
        project_id=project_id,
        name=name.strip(),
        url_hint=url_hint(clean),
        url_ciphertext=_encrypt(clean),
        events=validate_events(events),
        secret_ciphertext=_encrypt(validate_secret(secret)),
        is_active=True,
        created_by_id=user_id,
    )
    session.add(hook)
    await session.flush()
    return hook


async def update(
    session: AsyncSession,
    hook: Webhook,
    *,
    name: str | None = None,
    url: str | None = None,
    events: list[str] | None = None,
    secret: str | None = None,
    is_active: bool | None = None,
) -> list[str]:
    """Returns the NAMES of the changed fields (values are not written to the audit log)."""
    changed = []
    if name is not None and name.strip() != hook.name:
        hook.name = name.strip()
        changed.append("name")
    if url is not None:
        clean = validate_url(url)
        hook.url_hint = url_hint(clean)
        hook.url_ciphertext = _encrypt(clean)
        changed.append("url")
    if events is not None:
        hook.events = validate_events(events)
        changed.append("events")
    if secret is not None:
        hook.secret_ciphertext = _encrypt(validate_secret(secret))
        changed.append("secret")
    if is_active is not None and is_active != hook.is_active:
        hook.is_active = is_active
        changed.append("is_active")
    await session.flush()
    return changed


async def get(session: AsyncSession, webhook_id: uuid.UUID) -> Webhook:
    hook = (
        await session.execute(select(Webhook).where(Webhook.id == webhook_id))
    ).scalar_one_or_none()
    if hook is None:
        raise NotFoundError("Webhook not found.")
    return hook


def describe(hook: Webhook, *, last: WebhookDelivery | None = None) -> dict[str, Any]:
    """URL masked, NO secret."""
    return {
        "id": str(hook.id),
        "project_id": str(hook.project_id) if hook.project_id else None,
        "name": hook.name,
        "url_hint": hook.url_hint,
        "events": list(hook.events or []),
        "is_active": hook.is_active,
        "created_at": hook.created_at.isoformat() if hook.created_at else None,
        "last_delivery": describe_delivery(last) if last else None,
    }


def describe_delivery(delivery: WebhookDelivery) -> dict[str, Any]:
    return {
        "id": str(delivery.id),
        "event": delivery.event,
        "status": delivery.status,
        "attempts": delivery.attempts,
        "response_status": delivery.response_status,
        "error": delivery.error,
        "created_at": delivery.created_at.isoformat() if delivery.created_at else None,
        "delivered_at": delivery.delivered_at.isoformat() if delivery.delivered_at else None,
    }


# --- Event emission -----------------------------------------------------------


async def enqueue_delivery(delivery_id: uuid.UUID, *, defer_seconds: int | None = None) -> None:
    from app.services.queue import QUEUE_CPU, enqueue

    kwargs: dict[str, Any] = {}
    if defer_seconds:
        kwargs["_defer_by"] = defer_seconds
    await enqueue("deliver_webhook", str(delivery_id), queue=QUEUE_CPU, **kwargs)


async def queue_delivery(
    session: AsyncSession, hook: Webhook, event: str, data: dict[str, Any]
) -> WebhookDelivery:
    delivery = WebhookDelivery(
        webhook_id=hook.id,
        event=event,
        payload_json=json.loads(json.dumps(data, default=str)),
        status=PENDING,
        attempts=0,
    )
    session.add(delivery)
    await session.flush()
    return delivery


async def emit(event: str, *, project_id: uuid.UUID | None, data: dict[str, Any]) -> int:
    """Queues the event to subscribed webhooks. Returns how many deliveries were created.

    Opens its own session and commits on its own: the notification stays even
    if the caller's transaction is rolled back (for example when the gate
    blocks and an error is raised). Errors are SWALLOWED: a notification
    cannot break the operation that created the event.
    """
    if event not in EVENTS:
        raise ValueError(f"undefined event: {event}")
    from app.db.session import session_scope

    try:
        async with session_scope() as session:
            stmt = select(Webhook).where(Webhook.is_active.is_(True))
            if project_id is None:
                stmt = stmt.where(Webhook.project_id.is_(None))
            else:
                stmt = stmt.where(
                    or_(Webhook.project_id == project_id, Webhook.project_id.is_(None))
                )
            rows = (await session.execute(stmt)).scalars()
            hooks = [h for h in rows if event in (h.events or [])]
            body = {**data, "project_id": str(project_id) if project_id else None}
            ids = [(await queue_delivery(session, hook, event, body)).id for hook in hooks]
        for delivery_id in ids:
            await enqueue_delivery(delivery_id)
        return len(ids)
    except Exception as exc:  # a notification must not break the event
        log.warning("webhook.emit_failed", event_name=event, error=type(exc).__name__)
        return 0


# --- Delivery -----------------------------------------------------------------


def envelope(delivery: WebhookDelivery) -> bytes:
    """The signed body. The SAME `id` on redelivery: the receiver dedupes repeats."""
    created: datetime | None = delivery.created_at
    return json.dumps(
        {
            "id": str(delivery.id),
            "event": delivery.event,
            "occurred_at": created.isoformat() if created else None,
            "data": delivery.payload_json,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


async def _post(
    target: Target, headers: dict[str, str], body: bytes, *, hint: str
) -> httpx.Response:
    from app.core import telemetry

    extensions: dict[str, Any] = {}
    if target.sni_hostname:
        # The certificate is verified against the real name, not the IP.
        extensions["sni_hostname"] = target.sni_hostname
    async with httpx.AsyncClient(
        timeout=TIMEOUT_SECONDS, follow_redirects=False, transport=_transport
    ) as client:
        # Automatic HTTP tracing writes the FULL URL; a Slack/Teams URL path is a
        # secret and must not reach the tracing backend (seen in live checks).
        # This client is excluded from auto-tracing; a masked hint is written instead.
        telemetry.untrace_client(client)
        with telemetry.job_span("webhook POST", **{"webhook.url_hint": hint}):
            return await client.post(
                target.url,
                content=body,
                headers={**headers, "Host": target.host_header},
                extensions=extensions,
            )


async def deliver(delivery_id: uuid.UUID) -> dict[str, Any]:
    """Makes a single attempt; schedules the next one if needed."""
    from app.db.session import session_scope

    async with session_scope() as session:
        delivery = (
            await session.execute(select(WebhookDelivery).where(WebhookDelivery.id == delivery_id))
        ).scalar_one_or_none()
        if delivery is None or delivery.status in {DELIVERED, FAILED, SKIPPED}:
            return {"status": delivery.status if delivery else "missing"}
        hook = (
            await session.execute(select(Webhook).where(Webhook.id == delivery.webhook_id))
        ).scalar_one()
        delivery.attempts += 1
        if not hook.is_active:
            delivery.status = SKIPPED
            delivery.error = "Webhook is disabled."
            return {"status": SKIPPED}
        url = _decrypt(hook.url_ciphertext)
        secret = _decrypt(hook.secret_ciphertext)
        if not url or not secret:
            # SECRET_KEY changed: the secret cannot be decrypted. Retrying does not fix it.
            delivery.status = FAILED
            delivery.error = (
                "Could not decrypt the secret (SECRET_KEY may have changed); save the "
                "webhook again."
            )
            return {"status": FAILED}

        body = envelope(delivery)
        timestamp = int(time.time())
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "Akort-Webhook/1",
            "X-Akort-Event": delivery.event,
            "X-Akort-Delivery": str(delivery.id),
            "X-Akort-Timestamp": str(timestamp),
            "X-Akort-Signature": sign(secret, timestamp, body),
        }
        retry = False
        try:
            target = await resolve_target(url)
            response = await _post(target, headers, body, hint=hook.url_hint)
            delivery.response_status = response.status_code
            if 200 <= response.status_code < 300:
                delivery.status = DELIVERED
                delivery.delivered_at = utcnow()
                delivery.error = None
            else:
                delivery.error = f"The receiver returned HTTP {response.status_code}."
                retry = response.status_code >= 500 or response.status_code in RETRYABLE_STATUSES
        except TargetBlocked as exc:
            # A security rejection is permanent; retrying gives the same result.
            delivery.error = str(exc)
        except httpx.HTTPError as exc:
            delivery.error = f"Connection error: {type(exc).__name__}"
            retry = True

        if delivery.status != DELIVERED:
            if retry and delivery.attempts < MAX_ATTEMPTS:
                delivery.status = RETRYING
                wait = BACKOFF_SECONDS[min(delivery.attempts, len(BACKOFF_SECONDS)) - 1]
            else:
                delivery.status = FAILED
                wait = 0
        else:
            wait = 0
        status = delivery.status
        attempts = delivery.attempts
    if status == RETRYING:
        await enqueue_delivery(delivery_id, defer_seconds=wait)
    log.info(
        "webhook.delivery",
        delivery_id=str(delivery_id),
        status=status,
        attempts=attempts,
    )
    return {"status": status, "attempts": attempts, "next_in_seconds": wait or None}


async def redeliver(session: AsyncSession, delivery: WebhookDelivery) -> WebhookDelivery:
    """Requeues a failed delivery with the same `id`."""
    delivery.status = PENDING
    delivery.attempts = 0
    delivery.error = None
    # The previous attempt's response code and delivery time belong to its result: they
    # used to stay and the history showed contradictory rows like "pending - 404".
    delivery.response_status = None
    delivery.delivered_at = None
    await session.flush()
    return delivery


DISK_STATE_KEY = "webhooks:disk_over_threshold"


async def notify_disk_state(disk: dict[str, Any]) -> bool:
    """Notifies once at the moment the disk threshold is CROSSED; not on every measurement.

    With hourly measurement, notifying every time would turn it into an alarm
    whose channel gets muted within an hour. The state is kept in Redis: it
    resets when usage drops below the threshold and the next crossing is
    notified again.
    """
    from app.services.queue import get_redis

    try:
        redis = await get_redis()
        if not disk.get("over_threshold"):
            await redis.delete(DISK_STATE_KEY)
            return False
        if not await redis.set(DISK_STATE_KEY, "1", nx=True):
            return False
    except Exception as exc:  # a notification must not break GC
        log.warning("webhook.disk_state_failed", error=type(exc).__name__)
        return False
    await emit(
        "disk.threshold",
        project_id=None,
        data={
            "used_percent": disk.get("used_percent"),
            "threshold_percent": disk.get("threshold_percent"),
            "free_bytes": disk.get("free_bytes"),
        },
    )
    return True
