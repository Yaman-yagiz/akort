"""Uygulama sirlarinin sifrelenmesi (Bolum 13.1).

Kullanicinin arayuzden girdigi kimlik bilgileri (Hugging Face token'i gibi)
veritabaninda DUZ METIN olarak durmaz. Sifreleme ana anahtari `ENCRYPTION_KEY`
(bos ise eski kurulumlarla uyum icin `SECRET_KEY`); amaca ozel alt anahtarlar
HKDF ile turetilir. Oturum imzasi (`SECRET_KEY`) ile sir sifrelemesi ayri
anahtarlardir: biri dondurulunca digeri etkilenmez.

Dondurme: `ENCRYPTION_KEY_PREVIOUS` (ve `ENCRYPTION_KEY` yeni verildiyse
`SECRET_KEY`) yalnizca COZMEDE denenir; `rotate_ciphertext` kaydi guncel
anahtara tasir (`python -m app.cli rotate-secrets`).

Fernet secildi cunku: AES-128-CBC + HMAC-SHA256, anahtar dondurme destegi ve
zaman damgasi iceren, hazir ve denenmis bir yapidir. Elle nonce/IV yonetimi
gerektiren bir sema yazmak bu proje icin gereksiz bir risk olurdu.
"""

from __future__ import annotations

import base64

from cryptography.fernet import Fernet, InvalidToken, MultiFernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from app.core.config import settings

# Farkli amaclar icin ayni ana anahtardan farkli alt anahtarlar turetilir;
# JWT imzasiyla sir sifrelemesi ayni baytlari paylasmaz.
_INFO = b"mtp.managed-secrets.v1"


def hkdf(master: bytes, info: bytes) -> bytes:
    """Ana anahtardan amaca ozel 32 baytlik alt anahtar (HKDF-SHA256)."""
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(master)


def encryption_masters() -> list[bytes]:
    """Sifreleme ana anahtarlari: once guncel, sonra yalnizca cozmede denenenler."""
    current = settings.encryption_key.get_secret_value()
    legacy = settings.secret_key.get_secret_value()
    keys = [current or legacy]
    # Onceki anahtar ve - ENCRYPTION_KEY yeni verildiyse - eski kayitlarin
    # sifrelendigi SECRET_KEY.
    for extra in (settings.encryption_key_previous.get_secret_value(), legacy if current else ""):
        if extra and extra not in keys:
            keys.append(extra)
    return [key.encode("utf-8") for key in keys]


def derive_key(info: bytes) -> bytes:
    """Guncel sifreleme ana anahtarindan amaca ozel alt anahtar."""
    return hkdf(encryption_masters()[0], info)


def derive_keys(info: bytes) -> list[bytes]:
    """Guncel ve dogrulamada kabul edilen butun alt anahtarlar (guncel ilk)."""
    return [hkdf(master, info) for master in encryption_masters()]


def _fernet(info: bytes = _INFO) -> MultiFernet:
    # MultiFernet guncel anahtarla sifreler, hepsiyle cozer.
    return MultiFernet([Fernet(base64.urlsafe_b64encode(key)) for key in derive_keys(info)])


def rotate_ciphertext(payload: bytes | None, *, purpose: bytes = _INFO) -> bytes | None:
    """Kaydi guncel anahtarla yeniden sifreler; cozulemiyorsa None (dokunulmaz)."""
    if not payload:
        return None
    try:
        return _fernet(purpose).rotate(payload)
    except InvalidToken:
        return None


def encrypt_secret(value: str, *, purpose: bytes = _INFO) -> bytes:
    """Duz metni sifreler. Bos deger sifrelenmez.

    `purpose`: alt anahtarin amaci (or. MFA sirlari kurum token'lariyla ayni
    anahtari paylasmaz).
    """
    if not value:
        raise ValueError("Bos sir sifrelenemez.")
    return _fernet(purpose).encrypt(value.encode("utf-8"))


def decrypt_secret(payload: bytes | None, *, purpose: bytes = _INFO) -> str | None:
    """Sifreli degeri cozer.

    `SECRET_KEY` degistiginde veya kayit bozuldugunda None doner; cagiran
    taraf bunu "sir tanimli degil" olarak ele alir ve kullaniciyi yeniden
    girmeye yonlendirir. Hatanin kendisi loglanmaz: icerik sizabilir.
    """
    if not payload:
        return None
    try:
        return _fernet(purpose).decrypt(payload).decode("utf-8")
    except (InvalidToken, ValueError):
        return None


def secret_hint(value: str, *, visible: int = 4) -> str:
    """Kullanicinin dogru token'i girdigini anlamasi icin maskeli ipucu.

    Yalnizca SON birkac karakter gosterilir; bu, token'i yeniden olusturmaya
    yetmez ama "hangi token yuklu" sorusunu yanitlar.
    """
    tail = value[-visible:] if len(value) > visible else ""
    return f"{'•' * 8}{tail}"
