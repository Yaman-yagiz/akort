"""Saklanan sirlarin guncel sifreleme anahtarina tasinmasi (anahtar dondurme).

`ENCRYPTION_KEY` degisince (eskisi `ENCRYPTION_KEY_PREVIOUS`'a yazilir) ya da
ilk kez verilince (eski kayitlar `SECRET_KEY` ile sifrelidir) eski kayitlar
okunmaya devam eder; bu komut onlari guncel anahtarla yeniden sifreler.
Sonra onceki anahtar ayarlardan kaldirilabilir.

MFA kurtarma kodlari OZETTIR, yeniden sifrelenemez: eski anahtar listede
kaldikca calisir, kullanici kodlarini yeniledikce guncel anahtara gecer.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select

from app.core.crypto import rotate_ciphertext
from app.db.session import session_scope


async def rotate_all() -> dict[str, Any]:
    """Butun sifreli alanlari guncel anahtara tasir; alan basina sayi doner.

    Cozulemeyen kayda dokunulmaz ve `unreadable` olarak sayilir (yanlis
    anahtarla calistirmak veriyi bozmaz).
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
