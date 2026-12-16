"""Kullanici tarafindan girilen kimlik bilgilerinin yonetimi.

Neden bu modul var: Hugging Face token'i bir KULLANICI sirridir, bir
dagitim sirri degil. Depoda veya image icinde gomulu gelmemelidir; kisiye
ozeldir, doner ve iptal edilir. Bu yuzden arayuzden girilir, sifreli
saklanir (`app.core.crypto`) ve yalnizca egitim/export konteynerine
ortam degiskeni olarak gecirilir.

Sozlesmenin degismeyen kurali burada da gecerlidir (Bolum 0.2): token'in
DUZ METNI hicbir API yanitinda, hicbir log satirinda yer almaz. Disariya
yalnizca "tanimli mi", "ne zaman", "kim tarafindan" ve maskeli bir ipucu
gider.

Oncelik sirasi:
  1. Arayuzden girilmis, veritabanindaki sifreli deger (`managed`).
  2. `HF_TOKEN` ortam degiskeni — CI ve basssiz (headless) kurulumlar icin
     bilincli bir yedek; varsayilan olarak bostur.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.crypto import decrypt_secret, encrypt_secret, secret_hint
from app.core.errors import ValidationError
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.session import session_scope
from app.models.identity import SecretReference

log = get_logger(__name__)

HF_TOKEN_SECRET = "hf_token"  # noqa: S105 - sir adi, sirrin kendisi degil
# Hub'a yayin icin AYRI, yazma yetkili token (P8). Yalnizca HF Hub disa
# aktarim isine verilir; egitim/degerlendirme konteynerleri onu hic gormez.
HF_PUBLISH_TOKEN_SECRET = "hf_publish_token"  # noqa: S105 - sir adi
KAGGLE_TOKEN_SECRET = "kaggle_token"  # noqa: S105 - sir adi, sirrin kendisi degil

# Hugging Face token'lari `hf_` on ekiyle baslar ve en az ~30 karakterdir.
# Bu kontrol yanlis yapistirmayi (ornegin parola veya URL) erken yakalar;
# gecerliligi HF'e sormak icin ag erisimi gerekir, burada yapilmaz.
_HF_PREFIX = "hf_"
_HF_MIN_LENGTH = 20

# Kaggle API token'lari icin ortak bir on ek yoktur (eski `kaggle.json`
# anahtarlari duz hex, yenileri `KGAT_` ile baslar). Bu yuzden yalnizca
# bariz hatalar yakalanir: bos deger ve bosluk karakteri.
_KAGGLE_MIN_LENGTH = 16

CredentialSource = Literal["managed", "env", "none"]


@dataclass(slots=True)
class CredentialStatus:
    """Bir sirrin disariya acilabilir durumu. Deger ASLA burada olmaz."""

    name: str
    configured: bool
    source: CredentialSource
    hint: str | None = None
    description: str | None = None
    env_var: str | None = None
    rotated_at: datetime | None = None
    rotated_by_email: str | None = None
    editable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "configured": self.configured,
            "source": self.source,
            "hint": self.hint,
            "description": self.description,
            "env_var": self.env_var,
            "rotated_at": self.rotated_at,
            "rotated_by_email": self.rotated_by_email,
            "editable": self.editable,
        }


async def _row(session: AsyncSession, name: str) -> SecretReference | None:
    return (
        await session.execute(select(SecretReference).where(SecretReference.name == name))
    ).scalar_one_or_none()


def _env_fallback(name: str) -> str | None:
    if name == HF_TOKEN_SECRET and settings.hf_token is not None:
        value = settings.hf_token.get_secret_value().strip()
        return value or None
    return None


async def read_secret(session: AsyncSession, name: str) -> str | None:
    """Sirrin DUZ METNINI dondurur. Yalnizca sunucu ici kullanim icindir."""
    row = await _row(session, name)
    if row is not None and row.ciphertext:
        value = decrypt_secret(row.ciphertext)
        if value:
            return value
        # SECRET_KEY degismis olabilir: kayit var ama cozulemiyor.
        log.warning("credentials.undecryptable", secret=name)
    return _env_fallback(name)


async def get_hf_token() -> str | None:
    """Egitim/export baslatilirken cagirilir; kendi oturumunu acar."""
    async with session_scope() as session:
        return await read_secret(session, HF_TOKEN_SECRET)


async def get_hf_publish_token() -> str | None:
    """Hub'a yayin isi icin. Indirme token'ina DUSMEZ: yayin acikca ayri bir
    yazma token'i ister (indirme token'i okuma yetkili tutulabilsin)."""
    async with session_scope() as session:
        return await read_secret(session, HF_PUBLISH_TOKEN_SECRET)


async def hf_publish_token_configured() -> bool:
    return await get_hf_publish_token() is not None


async def hf_token_for(access: str) -> str | None:
    """Is surecine verilecek token (`services/hf_access`): none/download/publish."""
    if access == "download":
        return await get_hf_token()
    if access == "publish":
        return await get_hf_publish_token()
    return None


# --- Token yetkisi (Hub'dan okunur, deger gostermeden) ------------------------

TokenScope = Literal["read", "write"]
_SCOPE_TTL_SECONDS = 600.0
_scope_cache: dict[str, tuple[float, TokenScope | None]] = {}


def scope_from_whoami(payload: dict[str, Any]) -> TokenScope | None:
    """`/api/whoami-v2` yanitindan: token depolara yazabiliyor mu.

    Klasik token'da `role` read/write; ince ayarli (fine-grained) token'da
    izinler listelenir, depoya yazma `repo.write` / `repo.content.write`.
    """
    access = ((payload.get("auth") or {}).get("accessToken")) or {}
    role = access.get("role")
    if role == "read":
        return "read"
    if role == "write":
        return "write"
    if role == "fineGrained":
        granted = access.get("fineGrained") or {}
        permissions: list[str] = list(granted.get("global") or [])
        for scoped in granted.get("scoped") or []:
            permissions.extend(scoped.get("permissions") or [])
        writes = any(p.startswith("repo.") and p.endswith(".write") for p in permissions)
        return "write" if writes else "read"
    return None


def remember_token_scope(token: str, scope: TokenScope | None) -> None:
    """Sinamanin taze sonucunu yetki onbellegine yazar (panel rozeti hemen guncellenir)."""
    import hashlib
    import time

    key = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
    _scope_cache[key] = (time.monotonic(), scope)


async def hf_token_scope(token: str | None) -> TokenScope | None:
    """Token'in yetkisi; Hub'a ulasilamazsa None. Sonuc 10 dk tutulur."""
    import asyncio
    import hashlib
    import time

    if not token:
        return None
    key = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
    now = time.monotonic()
    cached = _scope_cache.get(key)
    if cached is not None and now - cached[0] < _SCOPE_TTL_SECONDS:
        return cached[1]

    def _whoami() -> dict[str, Any] | None:
        from huggingface_hub import HfApi

        try:
            return dict(HfApi().whoami(token=token))
        except Exception:  # ag hatasi ya da gecersiz token: yetki bilinmiyor
            return None

    payload = await asyncio.to_thread(_whoami)
    scope = scope_from_whoami(payload) if payload else None
    _scope_cache[key] = (now, scope)
    return scope


async def get_kaggle_token() -> str | None:
    """Kaggle import isi cagirir. Herkese acik veri setleri token'siz iner."""
    async with session_scope() as session:
        return await read_secret(session, KAGGLE_TOKEN_SECRET)


async def hf_token_configured() -> bool:
    return await get_hf_token() is not None


async def status(session: AsyncSession, name: str) -> CredentialStatus:
    row = await _row(session, name)
    description = row.description if row else None
    env_var = row.env_var if row else None

    if row is not None and row.ciphertext and decrypt_secret(row.ciphertext):
        email: str | None = None
        if row.rotated_by_id is not None:
            from app.models.identity import User

            email = (
                await session.execute(select(User.email).where(User.id == row.rotated_by_id))
            ).scalar_one_or_none()
        return CredentialStatus(
            name=name,
            configured=True,
            source="managed",
            hint=row.hint,
            description=description,
            env_var=env_var,
            rotated_at=row.rotated_at,
            rotated_by_email=email,
        )

    env_value = _env_fallback(name)
    if env_value:
        return CredentialStatus(
            name=name,
            configured=True,
            source="env",
            hint=secret_hint(env_value),
            description=description,
            env_var=env_var,
        )

    return CredentialStatus(
        name=name,
        configured=False,
        source="none",
        description=description,
        env_var=env_var,
    )


def validate_kaggle_token(value: str) -> str:
    """Bicim kontrolu. On ek zorunlu tutulmaz; bkz. `_KAGGLE_MIN_LENGTH`."""
    token = value.strip()
    if not token:
        raise ValidationError("Token bos olamaz.", code="empty_token")
    if any(character.isspace() for character in token):
        raise ValidationError("Token bosluk karakteri iceremez.", code="invalid_token_format")
    if len(token) < _KAGGLE_MIN_LENGTH:
        raise ValidationError(
            "Token beklenenden kisa; eksik kopyalanmis olabilir.",
            code="invalid_token_format",
        )
    return token


def validate_hf_token(value: str) -> str:
    """Bicim kontrolu. Gecerliligi dogrulamaz; yalnizca acik hatalari yakalar."""
    token = value.strip()
    if not token:
        raise ValidationError("Token bos olamaz.", code="empty_token")
    if any(character.isspace() for character in token):
        raise ValidationError(
            "Token bosluk karakteri iceremez. Kopyalarken fazladan karakter alinmis olabilir.",
            code="invalid_token_format",
        )
    if len(token) < _HF_MIN_LENGTH:
        raise ValidationError(
            "Token beklenenden kisa; eksik kopyalanmis olabilir.",
            code="invalid_token_format",
        )
    if not token.startswith(_HF_PREFIX):
        raise ValidationError(
            "Hugging Face erisim token'lari 'hf_' ile baslar.",
            code="invalid_token_format",
        )
    return token


async def set_secret(
    session: AsyncSession,
    name: str,
    value: str,
    *,
    actor_id: uuid.UUID | None,
) -> CredentialStatus:
    """Sirrin sifreli halini yazar. Duz metin hicbir yere loglanmaz."""
    validators = {
        HF_TOKEN_SECRET: validate_hf_token,
        HF_PUBLISH_TOKEN_SECRET: validate_hf_token,
        KAGGLE_TOKEN_SECRET: validate_kaggle_token,
    }
    token = validators.get(name, lambda raw: raw.strip())(value)

    row = await _row(session, name)
    if row is None:
        row = SecretReference(
            name=name,
            provider="managed",
            # Ortam degiskeni yedegi yalnizca indirme token'inda var (HF_TOKEN);
            # olmayan bir yedegi gostermek yaniltirdi.
            env_var=name.upper() if name == HF_TOKEN_SECRET else None,
            description=None,
        )
        session.add(row)

    row.provider = "managed"
    row.ciphertext = encrypt_secret(token)
    row.hint = secret_hint(token)
    row.rotated_at = utcnow()
    row.rotated_by_id = actor_id
    await session.flush()
    log.info("credentials.updated", secret=name)
    return await status(session, name)


async def clear_secret(
    session: AsyncSession, name: str, *, actor_id: uuid.UUID | None
) -> CredentialStatus:
    """Saklanan degeri siler. Env yedegi varsa kaynak ona duser."""
    row = await _row(session, name)
    if row is not None:
        row.ciphertext = None
        row.hint = None
        row.provider = "env"
        row.rotated_at = utcnow()
        row.rotated_by_id = actor_id
        await session.flush()
    log.info("credentials.cleared", secret=name)
    return await status(session, name)
