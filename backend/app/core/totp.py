"""Zamana dayali tek kullanimlik parola (TOTP, RFC 6238 / HOTP, RFC 4226).

Kimlik dogrulayici uygulamalarin (Google Authenticator, Microsoft
Authenticator, 1Password, Bitwarden...) ortak varsayilanlari kullanilir:
HMAC-SHA1, 6 hane, 30 saniye. Baska bir deger secmek bazi uygulamalarda
sessizce yanlis kod uretir.

Saat kaymasi icin bir adim once ve sonrasi kabul edilir (toplam ~90 sn).
Ayni kodun ikinci kez kullanilmasi cagiranin tuttugu son adimla engellenir
(`after_step`): gozetlenen ya da araya girilerek yakalanan bir kod, gecerli
oldugu 30 saniye icinde yeniden kullanilamaz.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import struct
import time
from urllib.parse import quote, urlencode

PERIOD = 30
DIGITS = 6
WINDOW = 1
# 160 bit: RFC 4226'nin onerdigi SHA-1 anahtar uzunlugu.
SECRET_BYTES = 20


def new_secret() -> str:
    """Base32 (dolgusuz) rastgele sir: uygulamaya elle de girilebilir."""
    return base64.b32encode(secrets.token_bytes(SECRET_BYTES)).decode("ascii").rstrip("=")


def _key(secret: str) -> bytes:
    cleaned = secret.strip().replace(" ", "").upper()
    return base64.b32decode(cleaned + "=" * (-len(cleaned) % 8))


def hotp(key: bytes, counter: int, digits: int = DIGITS) -> str:
    mac = hmac.new(key, struct.pack(">Q", counter), hashlib.sha1).digest()
    offset = mac[-1] & 0x0F
    value = struct.unpack(">I", mac[offset : offset + 4])[0] & 0x7FFFFFFF
    return f"{value % 10**digits:0{digits}d}"


def step_at(moment: float | None = None) -> int:
    return int((time.time() if moment is None else moment) // PERIOD)


def code_at(secret: str, moment: float | None = None) -> str:
    return hotp(_key(secret), step_at(moment))


def normalize(code: str) -> str:
    return code.strip().replace(" ", "").replace("-", "")


def match(
    secret: str,
    code: str,
    *,
    at: float | None = None,
    after_step: int | None = None,
    window: int = WINDOW,
) -> int | None:
    """Kod gecerliyse eslesen adimi, degilse None dondurur.

    `after_step` ve oncesindeki adimlar reddedilir (tekrar kullanim).
    Karsilastirma sabit zamanlidir.
    """
    candidate = normalize(code)
    if len(candidate) != DIGITS or not candidate.isdigit():
        return None
    key = _key(secret)
    now = step_at(at)
    matched: int | None = None
    for current in range(now - window, now + window + 1):
        # Erken cikilmaz: her adim denenir (zamanlama sizintisi yok).
        if hmac.compare_digest(hotp(key, current), candidate) and (
            after_step is None or current > after_step
        ):
            matched = current
    return matched


def provisioning_uri(secret: str, account: str, issuer: str) -> str:
    """Kimlik dogrulayici uygulamanin okudugu `otpauth://` adresi (QR icerigi)."""
    label = quote(f"{issuer}:{account}", safe="@:")
    query = urlencode(
        {
            "secret": secret,
            "issuer": issuer,
            "algorithm": "SHA1",
            "digits": DIGITS,
            "period": PERIOD,
        }
    )
    return f"otpauth://totp/{label}?{query}"
