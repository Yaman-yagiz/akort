"""Giris guvenligi: hiz siniri (BUG-perf-9), olay dongusu ve zamanlama (BUG-perf-8)."""

from __future__ import annotations

import asyncio
import statistics
import threading
import time
import uuid
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

LOGIN = "/api/v1/auth/login"


def _ip() -> str:
    """Her test kendi istemci adresini kullanir; sayaclar birbirine karismaz."""
    raw = uuid.uuid4().int
    return f"10.{raw % 250}.{(raw >> 8) % 250}.{(raw >> 16) % 250 + 1}"


async def _attempt(client: Any, email: str, password: str, ip: str) -> Any:
    return await client.post(
        LOGIN, json={"email": email, "password": password}, headers={"X-Real-IP": ip}
    )


async def test_repeated_failures_are_limited_with_retry_after(
    client: Any, admin_headers: dict[str, str]
) -> None:
    from app.core.config import settings

    limit = settings.login_rate_limit_per_ip_email
    email = f"yok-{uuid.uuid4().hex[:6]}@example.com"
    ip = _ip()
    statuses = [
        (await _attempt(client, email, "yanlis-parola-1", ip)).status_code for _ in range(limit)
    ]
    assert statuses == [401] * limit

    blocked = await _attempt(client, email, "yanlis-parola-1", ip)
    assert blocked.status_code == 429
    assert blocked.json()["code"] == "login_rate_limited"
    retry_after = int(blocked.headers["Retry-After"])
    assert 0 < retry_after <= settings.login_rate_limit_window_seconds
    # Birkac deneme daha: hep 429, ama denetime pencere basina TEK kayit.
    for _ in range(3):
        assert (await _attempt(client, email, "yanlis-parola-1", ip)).status_code == 429

    audit = await client.get(
        "/api/v1/audit-logs",
        params={"action": "auth.login_rate_limited", "search": email, "limit": 50},
        headers=admin_headers,
    )
    rows = [r for r in audit.json()["items"] if r.get("actor_email") == email]
    assert len(rows) == 1, rows
    assert rows[0]["result"] == "denied"
    # Baska bir adres ayni e-posta icin hala deneyebilir (anahtar adres+e-posta).
    assert (await _attempt(client, email, "yanlis-parola-1", _ip())).status_code == 401


async def test_a_successful_login_resets_the_counter(client: Any) -> None:
    from app.core.config import settings

    ip = _ip()
    email, password = "researcher@example.com", "researcher12345"
    for _ in range(settings.login_rate_limit_per_ip_email - 1):
        assert (await _attempt(client, email, "yanlis-parola-1", ip)).status_code == 401
    assert (await _attempt(client, email, password, ip)).status_code == 200
    # Sayac sifirlandi: yeniden (sinir - 1) hatali deneme hakki var.
    for _ in range(settings.login_rate_limit_per_ip_email - 1):
        assert (await _attempt(client, email, "yanlis-parola-1", ip)).status_code == 401
    assert (await _attempt(client, email, password, ip)).status_code == 200


async def test_a_concurrent_flood_cannot_slip_past_the_limit(client: Any) -> None:
    """Kontrol + sayma atomik: 24 esanli deneme ayni anda "9" gorup gecemez."""
    from app.core.config import settings

    email = f"sel-{uuid.uuid4().hex[:6]}@example.com"
    ip = _ip()
    responses = await asyncio.gather(
        *[_attempt(client, email, "yanlis-parola-1", ip) for _ in range(24)]
    )
    statuses = [r.status_code for r in responses]
    assert statuses.count(401) == settings.login_rate_limit_per_ip_email, statuses
    assert statuses.count(429) == 24 - settings.login_rate_limit_per_ip_email


async def test_changing_address_does_not_bypass_the_per_email_limit(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """X-Real-IP'yi her istekte degistiren saldirgan: e-posta basina sinir yakalar."""
    from app.core.config import settings

    monkeypatch.setattr(settings, "login_rate_limit_per_email", 3)
    email = f"dolasan-{uuid.uuid4().hex[:6]}@example.com"
    statuses = [
        (await _attempt(client, email, "yanlis-parola-1", _ip())).status_code for _ in range(5)
    ]
    assert statuses == [401, 401, 401, 429, 429]


async def test_login_still_works_when_redis_is_down(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sinir uygulanamazsa giris kapanmaz (yerel parola acil durum erisimidir)."""
    from app.services import auth as auth_service
    from redis.exceptions import ConnectionError as RedisConnectionError

    async def broken() -> Any:
        raise RedisConnectionError("redis yok")

    monkeypatch.setattr(auth_service, "_redis", broken)
    ok = await _attempt(client, "researcher@example.com", "researcher12345", _ip())
    assert ok.status_code == 200
    denied = await _attempt(client, "researcher@example.com", "yanlis-parola-1", _ip())
    assert denied.status_code == 401


async def test_unknown_and_known_users_cost_one_argon2_verification(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Zamanlama esitligi, yapisal: iki yolda da TEK argon2 dogrulamasi, hic hash.

    Eskiden olmayan kullanicida `hash + verify` (iki argon2) calisiyordu;
    sure farki e-postanin kayitli olup olmadigini soyluyordu.
    """
    from app.core import security

    security._timing_dummy_hash()  # bir kez uretilen sahte hash hazir olsun
    calls = {"verify": 0, "hash": 0}
    original = security._hasher

    class CountingHasher:
        def verify(self, *args: Any, **kwargs: Any) -> Any:
            calls["verify"] += 1
            return original.verify(*args, **kwargs)

        def hash(self, *args: Any, **kwargs: Any) -> Any:
            calls["hash"] += 1
            return original.hash(*args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(original, name)

    monkeypatch.setattr(security, "_hasher", CountingHasher())

    for email in ("researcher@example.com", f"olmayan-{uuid.uuid4().hex[:6]}@example.com"):
        calls.update(verify=0, hash=0)
        response = await _attempt(client, email, "yanlis-parola", _ip())
        assert response.status_code == 401
        assert calls == {"verify": 1, "hash": 0}, (email, calls)


async def test_unknown_and_known_users_take_similar_time(client: Any) -> None:
    """Zamanlama esitligi, olculen: medyanlar ayni mertebede (gevsek sinir)."""
    from app.core import security

    security._timing_dummy_hash()

    async def median_ms(email: str) -> float:
        samples = []
        for _ in range(7):
            started = time.perf_counter()
            response = await _attempt(client, email, "yanlis-parola", _ip())
            samples.append((time.perf_counter() - started) * 1000)
            assert response.status_code == 401
        return statistics.median(samples)

    await median_ms("viewer@example.com")  # isinma
    known = await median_ms("viewer@example.com")
    unknown = await median_ms(f"olmayan-{uuid.uuid4().hex[:6]}@example.com")
    ratio = max(known, unknown) / max(1e-6, min(known, unknown))
    # Eski kodda ~2x (65 ms / 34 ms). Ayni is yapildigi icin oran 1'e yakin.
    assert ratio < 1.5, {"known_ms": known, "unknown_ms": unknown}


async def test_password_verification_never_runs_on_the_event_loop(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """argon2 ayri havuzda: esanli hatali girisler sirasinda dongu serbest kalir.

    Eskiden dongunun azami gecikmesi olculuyordu (< 100 ms). 2 cekirdekli CI
    makinesinde havuzdaki argon2 is parcaciklari CPU'yu doldurunca dongu
    zamanlayicidan gec pay aldi (165 ms): olcum makinenin yukunu olcuyordu.
    Ozellik zamandan bagimsiz dogrulanir: argon2 hicbir zaman dongunun is
    parcaciginda kosmaz (senkron cagrilsaydi orada kosar, donguyu dondururdu).
    """
    from app.core import security

    real = security._hasher
    calls: list[tuple[int | None, str]] = []

    class Recording:
        def verify(self, password_hash: str, password: str) -> bool:
            current = threading.current_thread()
            calls.append((current.ident, current.name))
            return real.verify(password_hash, password)

        def __getattr__(self, name: str) -> Any:
            return getattr(real, name)

    monkeypatch.setattr(security, "_hasher", Recording())
    loop_thread = threading.get_ident()
    await asyncio.gather(
        *[
            _attempt(client, f"dongu-{uuid.uuid4().hex[:6]}@example.com", "yanlis-parola-1", _ip())
            for _ in range(12)
        ]
    )
    assert len(calls) == 12, calls
    assert all(ident != loop_thread for ident, _ in calls), calls
    assert all(name.startswith("argon2") for _, name in calls), calls
