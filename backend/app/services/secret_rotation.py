"""Moving stored secrets to the current encryption key (key rotation).

When `ENCRYPTION_KEY` changes (the old one goes into `ENCRYPTION_KEY_PREVIOUS`)
or is set for the first time (old records are encrypted with `SECRET_KEY`), old
records stay readable; this command re-encrypts them with the current key.
After that the previous key can be removed from the settings.

MFA recovery codes are HASHES and cannot be re-encrypted: they keep working
while the old key stays in the list, and move to the current key as the user
regenerates them.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select

from app.core.crypto import rotate_ciphertext
from app.db.session import session_scope


async def rotate_all() -> dict[str, Any]:
    """Moves all encrypted fields to the current key; returns a count per field.

    A record that cannot be decrypted is left alone and counted as `unreadable`
    (running with the wrong key does not corrupt data).
    """
    from app.models.enterprise import Webhook
    from app.models.identity import SecretReference, User
    from app.services.mfa import SECRET_PURPOSE

    report: dict[str, Any] = {"rotated": {}, "unreadable": {}}

    def count(field: str, ok: bool) -> None:
        bucket = report["rotated" if ok else "unreadable"]
        bucket[field] = bucket.get(field, 0) + 1

    async with session_scope() as session:
        for credential in (await session.execute(select(SecretReference))).scalars():
            if credential.ciphertext:
                rotated = rotate_ciphertext(credential.ciphertext)
                count("credentials", rotated is not None)
                if rotated is not None:
                    credential.ciphertext = rotated
        for hook in (await session.execute(select(Webhook))).scalars():
            for column in ("url_ciphertext", "secret_ciphertext"):
                value = getattr(hook, column)
                rotated = rotate_ciphertext(value.encode("ascii")) if value else None
                count(f"webhooks.{column}", rotated is not None)
                if rotated is not None:
                    setattr(hook, column, rotated.decode("ascii"))
        for user in (await session.execute(select(User))).scalars():
            for column in ("mfa_secret_enc", "mfa_pending_secret_enc"):
                value = getattr(user, column)
                if not value:
                    continue
                rotated = rotate_ciphertext(value, purpose=SECRET_PURPOSE)
                count(f"users.{column}", rotated is not None)
                if rotated is not None:
                    setattr(user, column, rotated)
    return report
