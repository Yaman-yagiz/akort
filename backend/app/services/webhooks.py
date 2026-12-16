"""Olay bildirimleri: kosu bitti, kapi takildi, disk doldu, onay bekliyor.

Neden bu modul var
------------------
Platformda olan her sey yalnizca arayuzde gorunuyordu. Bir ekip "egitim
bitince kanala yaz" ya da "kapi takilinca CI'yi durdur" diyemiyordu;
bunun icin API'yi dakikada bir yoklamak gerekiyordu.

Uc risk ve karsiliklari
-----------------------
1. **Sahte bildirim.** Alici, istegin bu platformdan geldigini bilmeli.
   Her gonderim HMAC-SHA256 ile imzalanir; imza zaman damgasini da kapsar
   (`v1=HMAC(sir, "<ts>.<govde>")`), boylece eski bir istek yeniden
   oynatilamaz. Sir KULLANICI tarafindan girilir, sifreli saklanir ve
   hicbir yanitta donmez.
2. **SSRF.** Webhook, sunucunun kullanici adina istek atmasidir. Kotu
   niyetli bir URL (`http://169.254.169.254/...`, `http://localhost:5432`)
   ic servisleri tarayabilirdi. Hedef GONDERIM ANINDA cozulur ve her adres
   denetlenir; istek dogrulanan IP'ye gider (DNS yeniden baglama ile
   denetim ile baglanti arasinda adres degistirilemez). Yonlendirme
   izlenmez: yonlendirme denetimi atlatmanin en kolay yoludur.
3. **URL'nin kendisi sir olabilir.** Slack ve Teams URL'leri yol icinde
   token tasir. Tam URL sifreli saklanir, yanitlarda maskelenir.

Gonderim olayi yaratan islemi ASLA bozmaz: `emit` hata yutar ve loglar.
Bir bildirim servisinin cokmesi egitimin "basarisiz" gorunmesine yol
acmamali.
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
    "run.completed": "Egitim kosusu basariyla bitti.",
    "run.failed": "Egitim kosusu basarisiz oldu ya da worker baglantisi koptu.",
    "run.time_limit_risk": "Egitimin tahmini bitisi is suresi sinirini asiyor (ETA olculdu).",
    "run.auto_resumed": "Sure siniri dolan egitim son checkpoint'inden kendiliginden devam etti.",
    "gate.blocked": "Terfi ya da yayin kapisi bir versiyonu durdurdu.",
    "disk.threshold": "Disk kullanimi esigi asti (yeni isler kuyruga alinmiyor).",
    "approval.requested": "Iki kisi kurali: bir islem onay bekliyor.",
    "approval.decided": "Bir onay istegi onaylandi, reddedildi ya da basarisiz oldu.",
    # Prometheus kurallari (Alertmanager -> /internal/alerts): disk, GPU
    # sicakligi, kuyruk birikmesi, API hata orani.
    "alert.firing": "Izleme alarmi tetiklendi (disk, GPU sicakligi, kuyruk, API hatalari).",
    "alert.resolved": "Izleme alarmi cozuldu.",
}
TEST_EVENT = "webhook.test"

MIN_SECRET_LENGTH = 16
MAX_ATTEMPTS = 5
# Deneme n basarisizsa n. bekleme: 30 sn, 2 dk, 10 dk, 30 dk.
BACKOFF_SECONDS = (30, 120, 600, 1800)
TIMEOUT_SECONDS = 10.0
# Alici 5xx ya da bu kodlari donerse yeniden denenir; diger 4xx kalici
# bir yapilandirma hatasidir (yanlis URL, yanlis sir) ve tekrar denemek
# aliciyi bosuna yorar.
RETRYABLE_STATUSES = frozenset({408, 425, 429})

PENDING = "pending"
DELIVERED = "delivered"
RETRYING = "retrying"
FAILED = "failed"
SKIPPED = "skipped"

# Testte gercek aga cikmadan istegi yakalamak icin.
_transport: httpx.AsyncBaseTransport | None = None


# --- Hedef denetimi -----------------------------------------------------------


class TargetBlocked(Exception):
    """Hedef adres guvenlik nedeniyle reddedildi."""


def check_address(address: str, *, allow_private: bool) -> None:
    """Bir IP'nin webhook hedefi olup olamayacagini soyler.

    Loopback, link-local (bulut metadata: 169.254.169.254), belirtilmemis,
    coklu yayin ve ayrilmis adresler HER ZAMAN engellidir. Ozel aglar
    (10/8, 172.16/12, 192.168/16, fc00::/7, CGNAT 100.64/10) yalnizca
    `WEBHOOK_ALLOW_PRIVATE_TARGETS` acikken.
    """
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        # `::ffff:127.0.0.1` loopback'in kiligidir.
        ip = ip.ipv4_mapped
    if ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_multicast or ip.is_reserved:
        raise TargetBlocked(f"{ip} adresine gonderim her zaman engellidir.")
    private = ip.is_private or (
        isinstance(ip, ipaddress.IPv4Address) and ip in ipaddress.ip_network("100.64.0.0/10")
    )
    if private:
        if not allow_private:
            raise TargetBlocked(
                f"{ip} ozel ag adresi; WEBHOOK_ALLOW_PRIVATE_TARGETS kapali oldugu icin engellendi."
            )
        return
    if not ip.is_global:
        raise TargetBlocked(f"{ip} genel bir adres degil.")


async def _resolve(host: str, port: int) -> list[str]:
    infos = await asyncio.to_thread(socket.getaddrinfo, host, port, type=socket.SOCK_STREAM)
    return sorted({str(info[4][0]) for info in infos})


@dataclass(frozen=True)
class Target:
    url: str  # dogrulanan IP'ye giden URL
    host_header: str
    sni_hostname: str | None


async def resolve_target(url: str) -> Target:
    """URL'yi cozer, TUM adresleri denetler, ilk adrese sabitler."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        addresses = await _resolve(host, port)
    except OSError as exc:
        raise TargetBlocked(f"'{host}' cozulemedi.") from exc
    if not addresses:
        raise TargetBlocked(f"'{host}' cozulemedi.")
    # Bir adi hem genel hem ic adrese cozdurmek bilinen bir atlatmadir:
    # biri bile engelliyse hedef reddedilir.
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
    """Olusturma anindaki bicim denetimi. Adres denetimi gonderimde yapilir."""
    url = url.strip()
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"}:
        raise ValidationError(
            "Webhook URL'i http ya da https olmalidir.", code="webhook_url_invalid"
        )
    if not parts.hostname:
        raise ValidationError("Webhook URL'inde sunucu adi yok.", code="webhook_url_invalid")
    if parts.username or parts.password:
        # Kullanici:parola URL'de kalirsa her yanitta maskelenmesi gerekirdi.
        raise ValidationError(
            "URL'ye kullanici adi/parola yazmayin; imza sirri kimlik dogrulamayi saglar.",
            code="webhook_url_invalid",
        )
    if parts.fragment:
        raise ValidationError("URL parca (#) iceremez.", code="webhook_url_invalid")
    host = parts.hostname.lower()
    if host == "localhost" or host.endswith(".localhost"):
        raise ValidationError(
            "Loopback hedefine gonderim engellidir.", code="webhook_target_blocked"
        )
    try:
        check_address(host, allow_private=settings.webhook_allow_private_targets)
    except ValueError:
        pass  # IP degil, ad: gonderim aninda cozulup denetlenir.
    except TargetBlocked as exc:
        raise ValidationError(str(exc), code="webhook_target_blocked") from exc
    return url


def url_hint(url: str) -> str:
    """`https://hooks.slack.com/.../a1b2`: sunucu gorunur, yol gizli."""
    parts = urlsplit(url)
    tail = (parts.path + ("?" + parts.query if parts.query else "")).rstrip("/")
    suffix = tail[-4:] if len(tail) > 8 else ""
    return f"{parts.scheme}://{parts.netloc}/" + (f"...{suffix}" if suffix else "...")


# --- Imza ---------------------------------------------------------------------


def sign(secret: str, timestamp: int, body: bytes) -> str:
    mac = hmac.new(secret.encode("utf-8"), f"{timestamp}.".encode() + body, hashlib.sha256)
    return f"v1={mac.hexdigest()}"


def verify(secret: str, timestamp: int, body: bytes, signature: str) -> bool:
    """Alici tarafin yapacagi denetim; dokumandaki ornek bununla ayni."""
    return hmac.compare_digest(sign(secret, timestamp, body), signature)


# --- Yonetim ------------------------------------------------------------------


def validate_events(events: list[str]) -> list[str]:
    unknown = sorted(set(events) - set(EVENTS))
    if unknown:
        raise ValidationError(
            f"Bilinmeyen olay: {', '.join(unknown)}.",
            code="unknown_webhook_event",
            detail={"allowed": sorted(EVENTS)},
        )
    if not events:
        raise ValidationError("En az bir olay secilmelidir.", code="webhook_event_required")
    return sorted(set(events))


def validate_secret(secret: str) -> str:
    if len(secret) < MIN_SECRET_LENGTH:
        raise ValidationError(
            f"Imza sirri en az {MIN_SECRET_LENGTH} karakter olmalidir.",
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
    """Degisen alanlarin ADLARI doner (denetim kaydina degerler yazilmaz)."""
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
        raise NotFoundError("Webhook bulunamadi.")
    return hook


def describe(hook: Webhook, *, last: WebhookDelivery | None = None) -> dict[str, Any]:
    """URL maskeli, sir YOK."""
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


# --- Olay yayma ---------------------------------------------------------------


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
    """Olayi abone webhook'lara kuyruklar. Kac gonderim olustugunu doner.

    Kendi oturumunu acar ve kendi basina kaydeder: cagiranin islemi geri
    alinsa bile (ornegin kapi takilip hata yukseldiginde) bildirim kalir.
    Hata YUTULUR: bildirim, olayi yaratan islemi bozamaz.
    """
    if event not in EVENTS:
        raise ValueError(f"tanimsiz olay: {event}")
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
    except Exception as exc:  # bildirim olayi bozmamali
        log.warning("webhook.emit_failed", event_name=event, error=type(exc).__name__)
        return 0


# --- Gonderim -----------------------------------------------------------------


def envelope(delivery: WebhookDelivery) -> bytes:
    """Imzalanan govde. Yeniden gonderimde AYNI `id`: alici tekrari ayiklar."""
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
        # Sertifika IP'ye degil gercek ada gore dogrulanir.
        extensions["sni_hostname"] = target.sni_hostname
    async with httpx.AsyncClient(
        timeout=TIMEOUT_SECONDS, follow_redirects=False, transport=_transport
    ) as client:
        # Otomatik HTTP izi TAM URL'yi yazar; Slack/Teams URL'sinin yolu bir
        # sirdir ve iz arka ucuna gitmemeli (canli dogrulamada goruldu).
        # Bu istemci otomatik izden cikarilir, yerine maskeli ipucu yazilir.
        telemetry.untrace_client(client)
        with telemetry.job_span("webhook POST", **{"webhook.url_hint": hint}):
            return await client.post(
                target.url,
                content=body,
                headers={**headers, "Host": target.host_header},
                extensions=extensions,
            )


async def deliver(delivery_id: uuid.UUID) -> dict[str, Any]:
    """Tek bir denemeyi yapar; gerekirse bir sonrakini zamanlar."""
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
            delivery.error = "Webhook devre disi."
            return {"status": SKIPPED}
        url = _decrypt(hook.url_ciphertext)
        secret = _decrypt(hook.secret_ciphertext)
        if not url or not secret:
            # SECRET_KEY degismis: sir cozulemiyor. Tekrar denemek duzeltmez.
            delivery.status = FAILED
            delivery.error = (
                "Sir cozulemedi (SECRET_KEY degismis olabilir); webhook'u yeniden kaydedin."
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
                delivery.error = f"Alici HTTP {response.status_code} dondu."
                retry = response.status_code >= 500 or response.status_code in RETRYABLE_STATUSES
        except TargetBlocked as exc:
            # Guvenlik reddi kalicidir; yeniden denemek ayni sonucu verir.
            delivery.error = str(exc)
        except httpx.HTTPError as exc:
            delivery.error = f"Baglanti hatasi: {type(exc).__name__}"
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
    """Basarisiz bir gonderimi ayni `id` ile yeniden kuyruklar."""
    delivery.status = PENDING
    delivery.attempts = 0
    delivery.error = None
    # Onceki denemenin yanit kodu ve teslim ani da onun sonucudur: eskiden
    # kaliyordu ve gecmiste "bekliyor - 404" gibi celiskili satir gorunuyordu.
    delivery.response_status = None
    delivery.delivered_at = None
    await session.flush()
    return delivery


DISK_STATE_KEY = "webhooks:disk_over_threshold"


async def notify_disk_state(disk: dict[str, Any]) -> bool:
    """Disk esigi ASILDIGI anda bir kez bildirir; her olcumde degil.

    Saatlik olcumde her seferinde bildirim, bir saat icinde kanali
    susturulan bir alarma cevirirdi. Durum Redis'te tutulur: esik altina
    inince sifirlanir ve bir sonraki asim yeniden bildirilir.
    """
    from app.services.queue import get_redis

    try:
        redis = await get_redis()
        if not disk.get("over_threshold"):
            await redis.delete(DISK_STATE_KEY)
            return False
        if not await redis.set(DISK_STATE_KEY, "1", nx=True):
            return False
    except Exception as exc:  # bildirim GC'yi bozmamali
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
