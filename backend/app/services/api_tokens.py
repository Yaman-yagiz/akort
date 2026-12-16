"""Kapsamli API token'lari: CI, betik ve entegrasyonlar icin.

Neden bu modul var
------------------
Tek kimlik bilgisi kullanici JWT'siydi: 30 dakikada dolan, tam yetkili,
bir tarayici oturumuna bagli. Bir CI hattinin "egitimi baslat, sonucu
oku" yapmasi icin ya bir insanin parolasini betige yazmak ya da her 30
dakikada bir token yenilemek gerekiyordu. Ikisi de kotu.

Uc kural
--------
1. **Token saklanmaz.** Yalnizca SHA-256 ozeti tutulur; token
   olusturulurken BIR KEZ gosterilir. Veritabani sizsa bile token'lar
   kullanilamaz.
2. **Kapsam kapali baslar.** Bir token yalnizca acikca verilen isleri
   yapabilir. Kapsami tanimlanmamis bir uca (yeni eklenmis bir router
   dahil) token ile yazma istegi REDDEDILIR: acik birakilan kapi, bu
   depoda tekrar eden hata sinifidir.
3. **Token hicbir zaman yonetici olmaz.** Yonetici bir kullanicinin
   token'i bile yonetici islemi yapamaz; token, kullanici ve sir
   yonetimi token ile yapilamaz. Sizan bir token'in hasari sinirli kalir.
"""

from __future__ import annotations

import hashlib
import secrets
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import AuthenticationError, ForbiddenError, ValidationError
from app.models.enterprise import ApiToken

TOKEN_PREFIX = "akt_"  # noqa: S105 - bicim oneki, sir degil
# Tokens created before the rename (DaVinci -> Akort) start with `dvt_`. They are
# looked up by the hash of the whole token, so they keep working until they expire.
LEGACY_TOKEN_PREFIXES = ("dvt_",)
MAX_LIFETIME_DAYS = 365
DEFAULT_LIFETIME_DAYS = 90
MAX_TOKENS_PER_USER = 25

READ = "read"
DATASETS_WRITE = "datasets:write"
TRAINING_WRITE = "training:write"
MODELS_WRITE = "models:write"

SCOPES: dict[str, str] = {
    READ: "Okuma: projeler, veri setleri, kosular, degerlendirmeler, modeller.",
    DATASETS_WRITE: "Veri seti yukleme, dogrulama, datasheet ve etiketleme.",
    TRAINING_WRITE: (
        "Egitim, tarama, degerlendirme, RAG ve cikarim oturumu islerini baslatma/iptal "
        "etme; oturumla OpenAI uyumlu sohbet."
    ),
    MODELS_WRITE: "Model versiyonu durumu, beyanlar ve disa aktarim.",
}

# Rota etiketine gore YAZMA kapsami. Burada olmayan bir etikette token
# ile yazma YOKTUR (kapali baslar). `tests/test_api_tokens.py` her
# router etiketinin bu uc kumeden birinde oldugunu dogrular: yeni bir
# router eklenip siniflandirilmazsa test duser.
WRITE_SCOPE_BY_TAG: dict[str, str] = {
    "datasets": DATASETS_WRITE,
    "labeling": DATASETS_WRITE,
    "training": TRAINING_WRITE,
    "evaluations": TRAINING_WRITE,
    "rag": TRAINING_WRITE,
    # Oturum baslatma/durdurma ve OpenAI uyumlu sohbet (POST) ayni kapsam.
    "inference": TRAINING_WRITE,
    "models": MODELS_WRITE,
    "exports": MODELS_WRITE,
}

# `read` kapsamiyla OKUNABILEN ama token ile yazilamayan etiketler.
READ_ONLY_TAGS = frozenset(
    {"projects", "dashboard", "base-models", "hardware", "infrastructure", "health", "views"}
)

# Token ile HIC erisilemeyen etiketler: kimlik, kullanici, sir, denetim,
# onay, webhook ve konteyner->platform olay ucu (`internal`, kendi is token'iyla
# korunur). Sizan bir token bunlara dokunamaz.
TOKEN_FORBIDDEN_TAGS = frozenset(
    {
        "auth",
        "users",
        "credentials",
        "audit",
        "stream",
        "approvals",
        "governance",
        "internal",
        "webhooks",
    }
)

READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def looks_like_token(value: str) -> bool:
    return value.startswith((TOKEN_PREFIX, *LEGACY_TOKEN_PREFIXES))


def validate_scopes(scopes: list[str]) -> list[str]:
    unknown = sorted(set(scopes) - set(SCOPES))
    if unknown:
        raise ValidationError(
            f"Bilinmeyen kapsam: {', '.join(unknown)}.",
            code="unknown_token_scope",
            detail={"allowed": sorted(SCOPES)},
        )
    if not scopes:
        raise ValidationError("En az bir kapsam secilmelidir.", code="token_scope_required")
    return sorted(set(scopes))


async def create(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    name: str,
    scopes: list[str],
    lifetime_days: int = DEFAULT_LIFETIME_DAYS,
) -> tuple[ApiToken, str]:
    """Token olusturur. Ikinci deger token'in KENDISIDIR ve bir daha gorulmez."""
    if not 1 <= lifetime_days <= MAX_LIFETIME_DAYS:
        # Suresiz token yok: unutulan bir token sonsuza kadar gecerli kalirdi.
        raise ValidationError(
            f"Omur 1 ile {MAX_LIFETIME_DAYS} gun arasinda olmalidir.",
            code="token_lifetime_invalid",
        )
    active = [
        token
        for token in (
            await session.execute(
                select(ApiToken).where(ApiToken.user_id == user_id, ApiToken.revoked_at.is_(None))
            )
        ).scalars()
        if token.expires_at > datetime.now(UTC)
    ]
    if len(active) >= MAX_TOKENS_PER_USER:
        raise ValidationError(
            f"En fazla {MAX_TOKENS_PER_USER} etkin token olabilir.", code="too_many_tokens"
        )

    secret = secrets.token_urlsafe(32)
    short = secrets.token_hex(4)
    raw = f"{TOKEN_PREFIX}{short}_{secret}"
    token = ApiToken(
        user_id=user_id,
        name=name.strip(),
        prefix=f"{TOKEN_PREFIX}{short}",
        token_hash=_hash(raw),
        scopes=validate_scopes(scopes),
        expires_at=datetime.now(UTC) + timedelta(days=lifetime_days),
    )
    session.add(token)
    await session.flush()
    return token, raw


async def resolve(session: AsyncSession, raw: str) -> ApiToken:
    """Ham token'i kaydina cozer; gecersizse neden gecersiz oldugunu soyler."""
    token = (
        await session.execute(select(ApiToken).where(ApiToken.token_hash == _hash(raw)))
    ).scalar_one_or_none()
    if token is None:
        raise AuthenticationError("Gecersiz API token'i.", code="invalid_api_token")
    if token.revoked_at is not None:
        raise AuthenticationError("Bu API token'i iptal edilmis.", code="api_token_revoked")
    if token.expires_at <= datetime.now(UTC):
        raise AuthenticationError("Bu API token'inin suresi dolmus.", code="api_token_expired")
    token.last_used_at = datetime.now(UTC)
    return token


def required_scope(method: str, tags: list[str]) -> str | None:
    """Bu istek icin gereken kapsam. None = token ile YAPILAMAZ."""
    tag_set = set(tags)
    if tag_set & TOKEN_FORBIDDEN_TAGS:
        return None
    known = tag_set & (set(WRITE_SCOPE_BY_TAG) | READ_ONLY_TAGS)
    if not known:
        # Siniflandirilmamis etiket: kapali baslar.
        return None
    if method.upper() in READ_METHODS:
        return READ
    for tag in tags:
        if tag in WRITE_SCOPE_BY_TAG:
            return WRITE_SCOPE_BY_TAG[tag]
    return None


def authorize(token: ApiToken, *, method: str, tags: list[str]) -> None:
    needed = required_scope(method, tags)
    if needed is None:
        raise ForbiddenError(
            "Bu islem API token'i ile yapilamaz; oturum acarak yapin.",
            code="api_token_not_allowed",
            detail={"tags": sorted(tags)},
        )
    if needed not in (token.scopes or []):
        raise ForbiddenError(
            f"Token'in '{needed}' kapsami yok.",
            code="api_token_scope_missing",
            detail={"required": needed, "granted": list(token.scopes or [])},
        )


# Yetki kaynagi -> token yazma kapsami (RBAC; app/core/permissions.py). Burada
# olmayan kaynagin yazma yetkisi (kullanici, rol, sir, uyelik, proje yonetimi)
# token ile KULLANILAMAZ.
WRITE_SCOPE_BY_RESOURCE: dict[str, str] = {
    "dataset": DATASETS_WRITE,
    "labeling": DATASETS_WRITE,
    "training": TRAINING_WRITE,
    "evaluation": TRAINING_WRITE,
    "rag": TRAINING_WRITE,
    "inference": TRAINING_WRITE,
    "model": MODELS_WRITE,
    "export": MODELS_WRITE,
}


def scope_for_permission(code: str) -> str | None:
    """Bu yetkinin token kapsami. None = token ile kullanilamaz."""
    from app.core.permissions import BY_CODE

    permission = BY_CODE.get(code)
    if permission is None:
        return None
    if permission.read:
        return READ
    return WRITE_SCOPE_BY_RESOURCE.get(code.split(":", 1)[0])


def authorize_permission(scopes: list[str], code: str) -> None:
    """Rota yetkisi token'in kapsaminda mi (tag kontrolune ek, ayni kapali kural)."""
    needed = scope_for_permission(code)
    if needed is None:
        raise ForbiddenError(
            "Bu islem API token'i ile yapilamaz; oturum acarak yapin.",
            code="api_token_not_allowed",
            detail={"permission": code},
        )
    if needed not in scopes:
        raise ForbiddenError(
            f"Token'in '{needed}' kapsami yok.",
            code="api_token_scope_missing",
            detail={"required": needed, "granted": list(scopes), "permission": code},
        )


def describe(token: ApiToken) -> dict[str, Any]:
    """Liste icin: token'in kendisi ASLA donmez."""
    now = datetime.now(UTC)
    return {
        "id": str(token.id),
        "name": token.name,
        "prefix": token.prefix,
        "scopes": list(token.scopes or []),
        "created_at": token.created_at.isoformat() if token.created_at else None,
        "expires_at": token.expires_at.isoformat(),
        "last_used_at": token.last_used_at.isoformat() if token.last_used_at else None,
        "revoked_at": token.revoked_at.isoformat() if token.revoked_at else None,
        "active": token.revoked_at is None and token.expires_at > now,
    }
