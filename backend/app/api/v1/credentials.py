"""Kullanici kimlik bilgileri (Hugging Face token'i vb.).

Sirrin DUZ METNI hicbir kosulda, hicbir role donmez (Bolum 0.2).
Disariya cikan bilgi: tanimli mi, kaynagi nedir, ne zaman ve kim
tarafindan degistirildi, ve maskeli bir ipucu (son 4 karakter).

Yetki AYRIMI kasitlidir ve okuma ile yazma ayni degildir:

- `GET`    : kimlik dogrulamis HER kullanici. Bir arastirmaci kapali bir
             depodan model indirmeye kalkismadan ONCE token'in tanimli
             olup olmadigini gorebilmelidir; goremezse tek ogrenme yolu
             egitimi baslatip dusmesini beklemek olur.
- `PUT`    : yalnizca admin. Sir yazmak bir yetki islemidir.
- `DELETE` : yalnizca admin.
- `POST /{name}/test`: yalnizca admin. Token sunucuda kullanilir; yanita yalnizca
             sonuc (hesap, yetki, erisim) girer.

Belge ile kodun ayrismasi, yanlis kodun kendisi kadar tehlikelidir:
okuyan kisi olmayan bir korumaya guvenir. Bu modulde tam olarak o
olmustu; testi `test_api_credentials.py` icinde.
"""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    client_ip,
)
from app.core.errors import ConflictError, NotFoundError
from app.schemas.credentials import CredentialIn, CredentialStatusOut, CredentialTestOut
from app.services import credential_checks
from app.services import credentials as credential_service
from app.services.audit import AuditAction, record_audit

router = APIRouter(prefix="/credentials", tags=["credentials"])

# Arayuzden yonetilebilen sirlarin allowlist'i. Isletim sirlari (SECRET_KEY,
# veritabani parolasi) burada YOKTUR; onlar yalnizca ortamdan gelir.
MANAGED_SECRETS = {
    credential_service.HF_TOKEN_SECRET: (
        "Hugging Face indirme token'i. Yalnizca kapali (gated) ya da ozel depodan model "
        "indiren ise verilir; okuma yetkisi yeterli ve onerilir."
    ),
    credential_service.HF_PUBLISH_TOKEN_SECRET: (
        "Hugging Face yayin token'i (yazma). Yalnizca Hub'a yayin isine verilir; egitim ve "
        "degerlendirme konteynerleri onu gormez."
    ),
    credential_service.KAGGLE_TOKEN_SECRET: (
        "Kaggle API token'i. Herkese acik veri setleri token'siz iner; ozel veri "
        "setleri icin gerekir. Yarismalar (c/...) iceri aktarilamaz."
    ),
}


HF_SECRETS = {credential_service.HF_TOKEN_SECRET, credential_service.HF_PUBLISH_TOKEN_SECRET}


def _check_name(name: str) -> str:
    if name not in MANAGED_SECRETS:
        raise NotFoundError(
            f"Yonetilebilir bir kimlik bilgisi degil: {name}",
            code="unknown_credential",
            detail={"available": sorted(MANAGED_SECRETS)},
        )
    return name


@router.get(
    "",
    response_model=list[CredentialStatusOut],
    summary="Kimlik bilgisi durumlari",
    dependencies=[Allow("authenticated")],
)
async def list_credentials(session: DbSession, _user: CurrentUser) -> list[CredentialStatusOut]:
    """Durum bilgisi okunabilir; degistirmek admin gerektirir.

    Arastirmaci, token'in tanimli olup olmadigini gormeden neden kapali bir
    modeli secemedigini anlayamaz. Deger yine de gorunmez.
    """
    rows = []
    for name, description in MANAGED_SECRETS.items():
        status = await credential_service.status(session, name)
        payload = {**status.to_dict(), "description": status.description or description}
        if status.configured and name in HF_SECRETS:
            # Yetki Hub'a sorulur; token'in kendisi yanita girmez.
            payload["token_scope"] = await credential_service.hf_token_scope(
                await credential_service.read_secret(session, name)
            )
        rows.append(CredentialStatusOut(**payload))
    return rows


@router.put(
    "/{name}",
    response_model=CredentialStatusOut,
    summary="Kimlik bilgisini kaydet",
    dependencies=[Allow("credentials:manage")],
)
async def set_credential(
    name: str,
    payload: CredentialIn,
    request: Request,
    session: DbSession,
    admin: CurrentUser,
) -> CredentialStatusOut:
    _check_name(name)
    status = await credential_service.set_secret(
        session,
        name,
        payload.token.get_secret_value(),
        actor_id=admin.id,
    )
    await record_audit(
        session,
        action=AuditAction.CREDENTIAL_SET,
        user_id=admin.id,
        actor_email=admin.email,
        object_type="credential",
        object_id=name,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        # Degerin kendisi degil, yalnizca maskeli ipucu kaydedilir.
        detail={"secret": name, "hint": status.hint},
    )
    return CredentialStatusOut(**status.to_dict())


@router.delete(
    "/{name}",
    response_model=CredentialStatusOut,
    summary="Kimlik bilgisini sil",
    dependencies=[Allow("credentials:manage")],
)
async def clear_credential(
    name: str, request: Request, session: DbSession, admin: CurrentUser
) -> CredentialStatusOut:
    _check_name(name)
    status = await credential_service.clear_secret(session, name, actor_id=admin.id)
    await record_audit(
        session,
        action=AuditAction.CREDENTIAL_CLEAR,
        user_id=admin.id,
        actor_email=admin.email,
        object_type="credential",
        object_id=name,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"secret": name},
    )
    return CredentialStatusOut(**status.to_dict())


@router.post(
    "/{name}/test",
    response_model=CredentialTestOut,
    summary="Kayitli token'i servise karsi sina",
    dependencies=[Allow("credentials:manage")],
)
async def test_credential(
    name: str, request: Request, session: DbSession, admin: CurrentUser
) -> CredentialTestOut:
    """Token'i gercek servise sorar (Hugging Face whoami, kapali depo HEAD, Kaggle).

    Hicbir sey yazilmaz ya da yayinlanmaz; agirlik indirilmez. Token degeri
    yanita, loga ve denetim kaydina girmez.
    """
    _check_name(name)
    result = await credential_checks.check_credential(session, name)
    if result is None:
        raise ConflictError(
            "Bu kimlik bilgisi tanimli degil; sinanacak bir token yok.",
            code="credential_not_configured",
            detail={"name": name},
        )
    await record_audit(
        session,
        action=AuditAction.CREDENTIAL_TEST,
        user_id=admin.id,
        actor_email=admin.email,
        object_type="credential",
        object_id=name,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"secret": name, "ok": result.ok, "codes": [c.code for c in result.checks]},
    )
    return CredentialTestOut(**result.to_dict())
