"""Encryption of application secrets (Section 13.1).

Credentials the user enters in the UI (such as a Hugging Face token) are not
stored as PLAIN TEXT in the database. The master encryption key is `ENCRYPTION_KEY`
(if empty, `SECRET_KEY` for compatibility with older installs); purpose-specific
subkeys are derived with HKDF. Session signing (`SECRET_KEY`) and secret
encryption use separate keys: rotating one does not affect the other.

Rotation: `ENCRYPTION_KEY_PREVIOUS` (and `SECRET_KEY` if `ENCRYPTION_KEY` was
newly set) are tried only for DECRYPTION; `rotate_ciphertext` moves a record to
the current key (`python -m app.cli rotate-secrets`).

Fernet was chosen because it is a ready-made, proven construction: AES-128-CBC +
HMAC-SHA256, with key rotation support and a timestamp. Writing a scheme that
needs manual nonce/IV handling would be an unnecessary risk for this project.
"""

from __future__ import annotations

import base64

from cryptography.fernet import Fernet, InvalidToken, MultiFernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from app.core.config import settings

# Different subkeys are derived from the same master key for different purposes;
# JWT signing and secret encryption do not share the same bytes.
_INFO = b"mtp.managed-secrets.v1"


def hkdf(master: bytes, info: bytes) -> bytes:
    """Purpose-specific 32-byte subkey from the master key (HKDF-SHA256)."""
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(master)


def encryption_masters() -> list[bytes]:
    """Encryption master keys: the current one first, then decrypt-only ones."""
    current = settings.encryption_key.get_secret_value()
    legacy = settings.secret_key.get_secret_value()
    keys = [current or legacy]
    # The previous key and - if ENCRYPTION_KEY was newly set - the SECRET_KEY
    # that older records were encrypted with.
    for extra in (settings.encryption_key_previous.get_secret_value(), legacy if current else ""):
        if extra and extra not in keys:
            keys.append(extra)
    return [key.encode("utf-8") for key in keys]


def derive_key(info: bytes) -> bytes:
    """Purpose-specific subkey from the current encryption master key."""
    return hkdf(encryption_masters()[0], info)


def derive_keys(info: bytes) -> list[bytes]:
    """The current subkey and all subkeys accepted for verification (current first)."""
    return [hkdf(master, info) for master in encryption_masters()]


def _fernet(info: bytes = _INFO) -> MultiFernet:
    # MultiFernet encrypts with the current key and decrypts with all of them.
    return MultiFernet([Fernet(base64.urlsafe_b64encode(key)) for key in derive_keys(info)])


def rotate_ciphertext(payload: bytes | None, *, purpose: bytes = _INFO) -> bytes | None:
    """Re-encrypt a record with the current key; None if it cannot be decrypted (untouched)."""
    if not payload:
        return None
    try:
        return _fernet(purpose).rotate(payload)
    except InvalidToken:
        return None


def encrypt_secret(value: str, *, purpose: bytes = _INFO) -> bytes:
    """Encrypt plain text. An empty value is not encrypted.

    `purpose`: the purpose of the subkey (e.g. MFA secrets do not share a key
    with organization tokens).
    """
    if not value:
        raise ValueError("An empty secret cannot be encrypted.")
    return _fernet(purpose).encrypt(value.encode("utf-8"))


def decrypt_secret(payload: bytes | None, *, purpose: bytes = _INFO) -> str | None:
    """Decrypt an encrypted value.

    Returns None when `SECRET_KEY` changed or the record is corrupt; the caller
    treats this as "secret not set" and asks the user to enter it again.
    The error itself is not logged: it could leak content.
    """
    if not payload:
        return None
    try:
        return _fernet(purpose).decrypt(payload).decode("utf-8")
    except (InvalidToken, ValueError):
        return None


def secret_hint(value: str, *, visible: int = 4) -> str:
    """Masked hint so the user can tell the right token was entered.

    Only the LAST few characters are shown; that is not enough to rebuild the
    token but answers the question "which token is loaded".
    """
    tail = value[-visible:] if len(value) > visible else ""
    return f"{'•' * 8}{tail}"
