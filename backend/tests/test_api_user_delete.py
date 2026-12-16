"""Kullanici silme ve korumalari.

Silme KALICIDIR: kullanicinin sahiplik alanlari (`created_by_id` vb.)
NULL'a duser. Denetim kaydi yine de okunabilir kalir cunku
`audit_logs.actor_email` ayrica saklanir.

Iki koruma sistemin kendini kilitlemesini onler: kendini silememek ve son
yoneticiyi silememek.
"""

from __future__ import annotations

from typing import Any

import pytest


async def _create_user(
    client: Any, headers: dict[str, str], email: str, roles: list[str]
) -> dict[str, Any]:
    response = await client.post(
        "/api/v1/users",
        json={
            "email": email,
            "display_name": email.split("@")[0],
            "password": "parola12345",
            "roles": roles,
        },
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return response.json()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_delete_requires_the_exact_email(client: Any, admin_headers: dict[str, str]) -> None:
    """Gorunen ad benzersiz degildir; onay E-POSTA ile istenir."""
    created = await _create_user(client, admin_headers, "silinecek@example.com", ["viewer"])

    wrong = await client.request(
        "DELETE",
        f"/api/v1/users/{created['id']}",
        json={"confirm_name": created["display_name"]},
        headers=admin_headers,
    )
    assert wrong.status_code == 422
    assert wrong.json()["code"] == "confirmation_mismatch"

    right = await client.request(
        "DELETE",
        f"/api/v1/users/{created['id']}",
        json={"confirm_name": "silinecek@example.com"},
        headers=admin_headers,
    )
    assert right.status_code == 200, right.text

    gone = await client.get("/api/v1/users?limit=100", headers=admin_headers)
    emails = {row["email"] for row in gone.json()["items"]}
    assert "silinecek@example.com" not in emails


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cannot_delete_yourself(client: Any, admin_headers: dict[str, str]) -> None:
    """Yanlislikla kendi erisimini kaybetmeyi onler."""
    me = await client.get("/api/v1/auth/me", headers=admin_headers)
    my_id, my_email = me.json()["id"], me.json()["email"]

    response = await client.request(
        "DELETE",
        f"/api/v1/users/{my_id}",
        json={"confirm_name": my_email},
        headers=admin_headers,
    )
    assert response.status_code == 409
    assert response.json()["code"] == "cannot_delete_self"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_last_admin_cannot_be_deactivated(client: Any, admin_headers: dict[str, str]) -> None:
    """Asil kilitlenme riski SILME degil, PASIFE ALMA yolundaydi.

    Guncelleme ucunda hicbir kontrol yoktu: bir yonetici son yoneticiyi
    pasife alip kullanici yonetimini herkese kapatabilirdi.
    """
    me = await client.get("/api/v1/auth/me", headers=admin_headers)
    my_id = me.json()["id"]

    response = await client.patch(
        f"/api/v1/users/{my_id}",
        json={"is_active": False},
        headers=admin_headers,
    )
    assert response.status_code == 409
    assert response.json()["code"] == "last_admin"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_last_admin_cannot_drop_the_admin_role(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """Rolu kaldirmak da ayni kapiya cikar."""
    me = await client.get("/api/v1/auth/me", headers=admin_headers)

    response = await client.patch(
        f"/api/v1/users/{me.json()['id']}",
        json={"roles": ["researcher"]},
        headers=admin_headers,
    )
    assert response.status_code == 409
    assert response.json()["code"] == "last_admin"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_a_second_admin_may_be_demoted(client: Any, admin_headers: dict[str, str]) -> None:
    """Koruma, gercekten gerekli oldugunda ENGELLEMEMELI.

    Not: seed yoneticisi DEGIL, bu test icin olusturulan ikinci hesap
    dusurulur. Testler ayni veritabanini paylasir; seed yoneticisinin
    rolunu kalici olarak dusurmek sonraki testlerin hepsini 403 yapardi.
    """
    second = await _create_user(client, admin_headers, "dusurulecek@example.com", ["admin"])

    response = await client.patch(
        f"/api/v1/users/{second['id']}",
        json={"roles": ["researcher"]},
        headers=admin_headers,
    )
    assert response.status_code == 200, response.text
    assert response.json()["roles"] == ["researcher"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_deletion_is_audited_with_a_readable_actor(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """Silinen hesap kayittan okunabilir kalmali."""
    created = await _create_user(client, admin_headers, "denetim@example.com", ["researcher"])
    await client.request(
        "DELETE",
        f"/api/v1/users/{created['id']}",
        json={"confirm_name": "denetim@example.com"},
        headers=admin_headers,
    )

    logs = await client.get("/api/v1/audit-logs?action=user.delete", headers=admin_headers)
    assert logs.status_code == 200, logs.text
    rows = logs.json()["items"]
    assert rows, "silme denetime yazilmadi"
    latest = rows[0]
    assert latest["actor_email"]
    assert latest["detail"]["email"] == "denetim@example.com"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_researcher_cannot_delete_users(
    client: Any, researcher_headers: dict[str, str], admin_headers: dict[str, str]
) -> None:
    created = await _create_user(client, admin_headers, "korunan@example.com", ["viewer"])
    response = await client.request(
        "DELETE",
        f"/api/v1/users/{created['id']}",
        json={"confirm_name": "korunan@example.com"},
        headers=researcher_headers,
    )
    assert response.status_code == 403
