"""Time-based one-time password (TOTP, RFC 6238 / HOTP, RFC 4226).

The common defaults of authenticator apps (Google Authenticator, Microsoft
Authenticator, 1Password, Bitwarden...) are used: HMAC-SHA1, 6 digits,
30 seconds. Choosing another value silently produces wrong codes in some apps.

For clock drift, one step before and after is accepted (~90 s in total).
Reuse of the same code is blocked by the last step the caller keeps
(`after_step`): a code that was observed or intercepted cannot be reused
within the 30 seconds it is valid.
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
# 160 bits: the SHA-1 key length recommended by RFC 4226.
SECRET_BYTES = 20


def new_secret() -> str:
    """Random Base32 (unpadded) secret: can also be typed into the app by hand."""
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
    """Return the matching step if the code is valid, otherwise None.

    `after_step` and earlier steps are rejected (reuse).
    The comparison is constant-time.
    """
    candidate = normalize(code)
    if len(candidate) != DIGITS or not candidate.isdigit():
        return None
    key = _key(secret)
    now = step_at(at)
    matched: int | None = None
    for current in range(now - window, now + window + 1):
        # No early exit: every step is tried (no timing leak).
        if hmac.compare_digest(hotp(key, current), candidate) and (
            after_step is None or current > after_step
        ):
            matched = current
    return matched


def provisioning_uri(secret: str, account: str, issuer: str) -> str:
    """The `otpauth://` URI an authenticator app reads (QR content)."""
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
