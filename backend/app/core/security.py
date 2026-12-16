"""Parola hash'leme ve JWT uretimi/dogrulamasi.

Keycloak yerine uygulama ici JWT kullanilir (ADR-0004). Kimlik dogrulama
mantigi `AuthProvider` arayuzu arkasinda soyutlanmistir; bu surumde tek
implementasyon `LocalAuthProvider`'dir (bkz. `app/services/auth_provider.py`).
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from app.core.config import settings
from app.core.errors import AuthenticationError

TokenType = Literal["access", "refresh", "job", "mfa"]

# 8 GB RAM'i olan bir ev makinesi icin makul maliyet parametreleri.
_hasher = PasswordHasher(time_cost=2, memory_cost=64 * 1024, parallelism=2)

# argon2 kasten YAVAS ve bellek yiyen bir islemdir (~30-60 ms, 64 MB).
# Async isleyicide dogrudan cagrilinca olay dongusunu durduruyordu: 40
# esanli hatali giris sirasinda /health 2,1 sn bekledi. Dogrulama bu ayri
# ve KUCUK havuzda kosar: olay dongusu serbest kalir, esanli argon2 sayisi
# (ve bellegi, 4 x 64 MB) sinirli olur; fazlasi havuz kuyrugunda bekler.
_ARGON2_WORKERS = 4
_argon2_pool = ThreadPoolExecutor(max_workers=_ARGON2_WORKERS, thread_name_prefix="argon2")

_dummy_hash: str | None = None
_dummy_lock = threading.Lock()


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        _hasher.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False
    return True


def _timing_dummy_hash() -> str:
    """Olmayan kullanici icin dogrulanacak sabit hash (bir kez uretilir).

    Eskiden her istekte `hash_password + verify` (IKI argon2) calisiyordu;
    var olan kullanicida tek argon2 vardi. Sure farki (65 ms / 34 ms)
    e-postanin kayitli olup olmadigini soyluyordu. Ayni parametrelerle
    uretilmis tek bir hash'e karsi TEK dogrulama, iki yolu esitler.
    """
    global _dummy_hash
    if _dummy_hash is None:
        with _dummy_lock:
            if _dummy_hash is None:
                _dummy_hash = _hasher.hash(uuid.uuid4().hex)
    return _dummy_hash


def verify_dummy_password(password: str) -> bool:
    """Zamanlama esitleyici: gercek bir dogrulama kadar surer, her zaman False."""
    verify_password(password, _timing_dummy_hash())
    return False


async def verify_password_async(password: str, password_hash: str | None) -> bool:
    """`verify_password`'un olay dongusunu bloklamayan hali.

    `password_hash` None ise (kullanici yok, pasif, SSO) sahte hash'e karsi
    ayni maliyetle dogrulanir ve False doner.
    """
    loop = asyncio.get_running_loop()
    if password_hash is None:
        return await loop.run_in_executor(_argon2_pool, verify_dummy_password, password)
    return await loop.run_in_executor(_argon2_pool, verify_password, password, password_hash)


async def hash_password_async(password: str) -> str:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_argon2_pool, hash_password, password)


def needs_rehash(password_hash: str) -> bool:
    try:
        return _hasher.check_needs_rehash(password_hash)
    except InvalidHashError:
        return True


def signing_keys(token_type: str) -> list[str]:
    """Belirtec imza anahtarlari: once guncel (imzalayan), sonra kabul edilenler.

    Oturum ve is belirtecleri `SECRET_KEY`'den HKDF ile turetilen AYRI alt
    anahtarlarla imzalanir; eskiden ikisi de ham `SECRET_KEY`'le imzalaniyordu.
    `SECRET_KEY_PREVIOUS` dondurmede eski oturumlari bir sure gecerli tutar;
    `accept_legacy_token_signatures` gecis sirasinda ham anahtarla imzali
    belirtecleri (calisan islerin belirtecleri dahil) kabul eder.
    """
    from app.core.crypto import hkdf

    kind = "job" if token_type == "job" else "session"  # noqa: S105 - belirtec turu, sir degil
    masters = [
        value
        for value in (
            settings.secret_key.get_secret_value(),
            settings.secret_key_previous.get_secret_value(),
        )
        if value
    ]
    keys = [hkdf(master.encode("utf-8"), f"mtp.jwt.{kind}.v1".encode()).hex() for master in masters]
    if settings.accept_legacy_token_signatures:
        keys += masters
    return keys


def _encode(payload: dict[str, Any]) -> str:
    return jwt.encode(
        payload,
        signing_keys(str(payload.get("type", "")))[0],
        algorithm=settings.jwt_algorithm,
    )


def create_access_token(
    subject: str, *, roles: list[str], extra: dict[str, Any] | None = None
) -> str:
    now = datetime.now(UTC)
    payload: dict[str, Any] = {
        "sub": subject,
        "type": "access",
        "roles": roles,
        "iat": int(now.timestamp()),
        # Milisaniyelik verilis ani: oturumlar kapatildiginda (parola
        # degisikligi) ayni saniyede once ve sonra verilmis belirtecler
        # ayirt edilir (`issued_before`). `iat` saniyedir.
        "iat_ms": int(now.timestamp() * 1000),
        "exp": int((now + timedelta(minutes=settings.access_token_ttl_minutes)).timestamp()),
        "jti": uuid.uuid4().hex,
    }
    if extra:
        payload.update(extra)
    return _encode(payload)


def issued_before(payload: dict[str, Any], moment: datetime) -> bool:
    """Erisim belirteci `moment`'ten once mi verildi.

    `iat_ms` yoksa (eski belirtec) saniyelik `iat` kullanilir ve kesir
    atilmis sayilir: o saniyede verilmis eski belirtec de reddedilir.
    """
    issued_ms = payload.get("iat_ms")
    if issued_ms is None:
        issued_ms = int(payload.get("iat", 0)) * 1000
    return int(issued_ms) < int(moment.timestamp() * 1000)


def create_refresh_token(subject: str) -> tuple[str, str, datetime]:
    """(token, jti, expires_at) dondurur. jti DB'de saklanir, rotasyon icin."""
    now = datetime.now(UTC)
    expires_at = now + timedelta(days=settings.refresh_token_ttl_days)
    jti = uuid.uuid4().hex
    token = _encode(
        {
            "sub": subject,
            "type": "refresh",
            "iat": int(now.timestamp()),
            "exp": int(expires_at.timestamp()),
            "jti": jti,
        }
    )
    return token, jti, expires_at


def create_job_token(job_id: str, run_id: str) -> str:
    """Training container'in yalnizca kendi run'ina olay yazmasini saglayan
    token (Bolum 6.1). Omru en az isin zaman asimi kadardir
    (`settings.job_token_ttl`): konteyner belirtecini yenileyemez."""
    now = datetime.now(UTC)
    return _encode(
        {
            "sub": f"job:{job_id}",
            "type": "job",
            "job_id": job_id,
            "run_id": run_id,
            "iat": int(now.timestamp()),
            "exp": int((now + settings.job_token_ttl).timestamp()),
            "jti": uuid.uuid4().hex,
        }
    )


def create_mfa_token(subject: str, *, purpose: Literal["verify", "setup"]) -> str:
    """Parola dogrulandi, ikinci adim bekleniyor: kisa omurlu ara belirtec.

    Oturum DEGILDIR (erisim belirteci olarak kabul edilmez): yalnizca
    `/auth/mfa/verify` (kod) ya da zorunlu kurulum uclarinda (`setup`)
    gecerlidir.
    """
    now = datetime.now(UTC)
    return _encode(
        {
            "sub": subject,
            "type": "mfa",
            "purpose": purpose,
            "iat": int(now.timestamp()),
            "iat_ms": int(now.timestamp() * 1000),
            "exp": int((now + timedelta(minutes=settings.mfa_challenge_ttl_minutes)).timestamp()),
            "jti": uuid.uuid4().hex,
        }
    )


def decode_token(token: str, *, expected_type: TokenType) -> dict[str, Any]:
    payload: dict[str, Any] | None = None
    for key in signing_keys(expected_type):
        try:
            payload = jwt.decode(token, key, algorithms=[settings.jwt_algorithm])
            break
        except jwt.InvalidSignatureError:
            # Baska bir (onceki ya da gecis) anahtarla imzalanmis olabilir.
            continue
        except jwt.ExpiredSignatureError as exc:
            # Imza dogrulandiktan SONRA atilir: belirtec bizim, suresi dolmus.
            raise AuthenticationError("Oturum suresi doldu.", code="token_expired") from exc
        except jwt.InvalidTokenError as exc:
            raise AuthenticationError("Gecersiz kimlik bilgisi.", code="invalid_token") from exc
    if payload is None:
        raise AuthenticationError("Gecersiz kimlik bilgisi.", code="invalid_token")

    if payload.get("type") != expected_type:
        raise AuthenticationError("Gecersiz token tipi.", code="invalid_token_type")
    return payload
