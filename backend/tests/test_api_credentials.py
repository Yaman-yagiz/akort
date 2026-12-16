"""Kimlik bilgisi (Hugging Face token'i) yonetimi testleri.

Sozlesmenin kirmizi cizgisi (Bolum 0.2): "Sir bilgisini frontend'e gonderme.
S3 kimlik bilgileri, model hub token'lari, API anahtarlari hiçbir response'ta
yer almaz." Bu dosyanin asil isi bunu kanitlamaktir; token arayuzden
girilebilir olsa bile geri OKUNAMAZ.
"""

from __future__ import annotations

from typing import Any

import pytest
from app.core.crypto import decrypt_secret, encrypt_secret, secret_hint
from app.core.errors import ValidationError
from app.services import credentials as credential_service

VALID_TOKEN = "hf_abcdefghijklmnopqrstuvwxyz0123"
OTHER_TOKEN = "hf_zyxwvutsrqponmlkjihgfedcba9876"


# --- Sifreleme -------------------------------------------------------------


def test_round_trip() -> None:
    payload = encrypt_secret(VALID_TOKEN)
    assert payload != VALID_TOKEN.encode()
    assert VALID_TOKEN.encode() not in payload
    assert decrypt_secret(payload) == VALID_TOKEN


def test_ciphertext_differs_between_writes() -> None:
    """Fernet zaman damgasi ve rastgele IV kullanir; ayni deger ayni cikmaz."""
    assert encrypt_secret(VALID_TOKEN) != encrypt_secret(VALID_TOKEN)


def test_corrupt_payload_returns_none_instead_of_raising() -> None:
    assert decrypt_secret(b"bozuk-veri") is None
    assert decrypt_secret(None) is None
    assert decrypt_secret(b"") is None


def test_hint_reveals_only_the_tail() -> None:
    hint = secret_hint(VALID_TOKEN)
    assert hint.endswith(VALID_TOKEN[-4:])
    assert VALID_TOKEN[:-4] not in hint
    assert len(hint) < len(VALID_TOKEN)


# --- Bicim dogrulama -------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "kisa",
        "sk-openai-benzeri-bir-anahtar-degil",
        "hf_kisa",
        "hf_bosluk iceren bir token degeri",
    ],
)
def test_malformed_tokens_are_refused(value: str) -> None:
    with pytest.raises(ValidationError):
        credential_service.validate_hf_token(value)


def test_valid_token_is_trimmed() -> None:
    assert credential_service.validate_hf_token(f"  {VALID_TOKEN}\n") == VALID_TOKEN


# --- API -------------------------------------------------------------------


async def test_listing_never_contains_the_token(client: Any, admin_headers: dict[str, str]) -> None:
    await client.put(
        "/api/v1/credentials/hf_token", json={"token": VALID_TOKEN}, headers=admin_headers
    )
    response = await client.get("/api/v1/credentials", headers=admin_headers)
    assert response.status_code == 200
    assert VALID_TOKEN not in response.text
    assert VALID_TOKEN[4:] not in response.text

    row = next(item for item in response.json() if item["name"] == "hf_token")
    assert row["configured"] is True
    assert row["source"] == "managed"
    assert row["hint"].endswith(VALID_TOKEN[-4:])
    assert "token" not in row
    assert "value" not in row


async def test_put_response_never_echoes_the_token(
    client: Any, admin_headers: dict[str, str]
) -> None:
    response = await client.put(
        "/api/v1/credentials/hf_token", json={"token": OTHER_TOKEN}, headers=admin_headers
    )
    assert response.status_code == 200
    assert OTHER_TOKEN not in response.text


async def test_token_survives_a_round_trip_through_the_service(
    client: Any, admin_headers: dict[str, str], session: Any
) -> None:
    """Deger okunamiyor ama SAKLANIYOR: runner onu kullanabilmelidir."""
    await client.put(
        "/api/v1/credentials/hf_token", json={"token": VALID_TOKEN}, headers=admin_headers
    )
    assert await credential_service.read_secret(session, "hf_token") == VALID_TOKEN


async def test_rotation_replaces_the_previous_value(
    client: Any, admin_headers: dict[str, str], session: Any
) -> None:
    await client.put(
        "/api/v1/credentials/hf_token", json={"token": VALID_TOKEN}, headers=admin_headers
    )
    await client.put(
        "/api/v1/credentials/hf_token", json={"token": OTHER_TOKEN}, headers=admin_headers
    )
    assert await credential_service.read_secret(session, "hf_token") == OTHER_TOKEN


async def test_clearing_removes_the_stored_value(
    client: Any, admin_headers: dict[str, str], session: Any
) -> None:
    await client.put(
        "/api/v1/credentials/hf_token", json={"token": VALID_TOKEN}, headers=admin_headers
    )
    response = await client.delete("/api/v1/credentials/hf_token", headers=admin_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["configured"] is False
    assert body["source"] == "none"
    assert body["hint"] is None
    assert await credential_service.read_secret(session, "hf_token") is None


@pytest.mark.parametrize(
    ("name", "token"),
    [("hf_publish_token", VALID_TOKEN), ("kaggle_token", "KGAT_ornektoken1234567890")],
)
async def test_a_secret_without_a_seeded_row_can_be_saved(
    client: Any, admin_headers: dict[str, str], session: Any, name: str, token: str
) -> None:
    """Ilk kayit satiri olusturur; ortam degiskeni yedegi olmayan sirda `env_var` bos.

    Gercek hata (2026-10-03): yayin token'i ilk kez kaydedilirken satir
    `env_var=None` ile olusuyor, NOT NULL kisiti 500 donduruyordu ("beklenmeyen
    bir hata"). Testler yalnizca seed'in olusturdugu `hf_token` satirini
    yaziyordu; yeni satir yolu hic denenmemisti.
    """
    import sqlalchemy as sa
    from app.models.identity import SecretReference

    await session.execute(sa.delete(SecretReference).where(SecretReference.name == name))
    await session.commit()

    saved = await client.put(
        f"/api/v1/credentials/{name}", json={"token": token}, headers=admin_headers
    )
    assert saved.status_code == 200, saved.text
    assert saved.json()["configured"] is True
    assert saved.json()["source"] == "managed"
    # Var olmayan bir yedek degisken adi gosterilmez.
    assert saved.json()["env_var"] is None
    assert token not in saved.text
    assert await credential_service.read_secret(session, name) == token

    listed = await client.get("/api/v1/credentials", headers=admin_headers)
    row = next(item for item in listed.json() if item["name"] == name)
    assert row["configured"] is True and row["env_var"] is None

    cleared = await client.delete(f"/api/v1/credentials/{name}", headers=admin_headers)
    assert cleared.status_code == 200 and cleared.json()["configured"] is False


async def test_malformed_token_is_rejected_by_the_api(
    client: Any, admin_headers: dict[str, str]
) -> None:
    response = await client.put(
        "/api/v1/credentials/hf_token", json={"token": "gecersiz"}, headers=admin_headers
    )
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_token_format"


async def test_only_allowlisted_secrets_can_be_written(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """SECRET_KEY veya veritabani parolasi arayuzden degistirilemez."""
    for name in ("app_secret_key", "postgres_password", "minio_root_password", "uydurma"):
        response = await client.put(
            f"/api/v1/credentials/{name}", json={"token": VALID_TOKEN}, headers=admin_headers
        )
        assert response.status_code == 404, name
        assert response.json()["code"] == "unknown_credential"


async def test_researcher_can_read_status_but_not_write(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    assert (await client.get("/api/v1/credentials", headers=researcher_headers)).status_code == 200
    write = await client.put(
        "/api/v1/credentials/hf_token", json={"token": VALID_TOKEN}, headers=researcher_headers
    )
    assert write.status_code == 403


async def test_viewer_cannot_write(client: Any, viewer_headers: dict[str, str]) -> None:
    response = await client.put(
        "/api/v1/credentials/hf_token", json={"token": VALID_TOKEN}, headers=viewer_headers
    )
    assert response.status_code == 403


async def test_anonymous_cannot_read(client: Any) -> None:
    assert (await client.get("/api/v1/credentials")).status_code == 401


async def test_changes_are_audited_without_the_value(
    client: Any, admin_headers: dict[str, str]
) -> None:
    await client.put(
        "/api/v1/credentials/hf_token", json={"token": VALID_TOKEN}, headers=admin_headers
    )
    logs = await client.get(
        "/api/v1/audit-logs", params={"action": "credential.set"}, headers=admin_headers
    )
    assert logs.status_code == 200
    assert VALID_TOKEN not in logs.text
    entries = logs.json()["items"]
    assert entries, "Kimlik bilgisi degisikligi denetime yazilmalidir"
    assert entries[0]["object_id"] == "hf_token"


# --- Belge ile kodun ayrismasi (B15) ---------------------------------------


async def test_a_viewer_can_read_the_status(client: Any, viewer_headers: dict[str, str]) -> None:
    """Okuma kasitli olarak herkese acik.

    Bir arastirmaci kapali bir depodan model indirmeye kalkismadan ONCE
    token'in tanimli olup olmadigini gorebilmelidir. Goremezse tek
    ogrenme yolu egitimi baslatip dusmesini beklemek olur.
    """
    response = await client.get("/api/v1/credentials", headers=viewer_headers)
    assert response.status_code == 200
    assert VALID_TOKEN not in response.text


def test_the_docstring_does_not_promise_a_guard_that_does_not_exist() -> None:
    """Belge "yalnizca admin" diyordu; GET `CurrentUser` ile korunuyordu.

    Yanlis belge, yanlis kod kadar tehlikelidir: okuyan kisi olmayan bir
    korumaya guvenir ve ona gore karar verir. Bu test ikisini birbirine
    baglar - biri degisirse digeri de degismek zorunda kalir.
    """
    import inspect

    from app.api.v1 import credentials

    doc = inspect.getdoc(credentials) or ""
    assert "yalnizca admin icindir" not in doc
    # Gercek ayrim yazili olmali.
    assert "GET" in doc and "PUT" in doc
    assert "HER kullanici" in doc
