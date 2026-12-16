"""UPDATE sonrasi yanit uretilebilmeli.

Bulunan gercek hata: `TimestampMixin.updated_at` sunucu tarafinda
`onupdate=func.now()` ile hesaplaniyor. SQLAlchemy UPDATE'ten sonra bu
niteligi "expired" isaretler; onu okuyan ilk kod senkron bir veritabani
gidis-donusu tetikler ve async baglamda `MissingGreenlet` firlatir.

Uc uc bu yuzden 500 veriyordu ve UCUNUN DE TESTI YOKTU:
  PATCH /api/v1/projects/{id}
  PATCH /api/v1/datasets/{id}
  PUT   /api/v1/datasets/{id}/card

`PATCH /api/v1/users/{id}` calisiyordu cunku `UserOut` `updated_at`
TASIMIYOR - mekanizmayi bu dogrulamisti.
"""

from __future__ import annotations

import uuid

import pytest
from app.db.base import Base

from .conftest import requires_docker

pytestmark = pytest.mark.integration


def test_the_mapper_fetches_server_generated_values_eagerly() -> None:
    """Duzeltmenin kendisi: sinifin TAMAMI icin gecerli olmali.

    Uc cagri yerine tek tek `session.refresh()` eklemek belirtiyi
    tedavi ederdi; sonraki `updated_at` tasiyan sema yine dusecekti.
    """
    assert Base.__mapper_args__.get("eager_defaults") is True


@requires_docker
@pytest.mark.asyncio
async def test_updating_a_project_returns_a_response(client, admin_headers) -> None:
    name = f"guncelleme-{uuid.uuid4().hex[:8]}"
    created = await client.post(
        "/api/v1/projects",
        json={"name": name, "domain": "general"},
        headers=admin_headers,
    )
    assert created.status_code == 201
    project_id = created.json()["id"]

    updated = await client.patch(
        f"/api/v1/projects/{project_id}",
        json={"description": "guncellendi"},
        headers=admin_headers,
    )
    assert updated.status_code == 200, updated.text
    body = updated.json()
    assert body["description"] == "guncellendi"
    assert body["updated_at"], "updated_at yanitta dolu olmali"


@requires_docker
@pytest.mark.asyncio
async def test_updating_a_dataset_and_its_card_returns_a_response(
    client, admin_headers, seeded
) -> None:
    name = f"veri-{uuid.uuid4().hex[:8]}"
    created = await client.post(
        "/api/v1/datasets",
        json={
            "project_id": str(seeded["project_id"]),
            "name": name,
            "task_type": "text-classification",
            "dataset_format": "text-classification",
        },
        headers=admin_headers,
    )
    assert created.status_code == 201, created.text
    dataset_id = created.json()["id"]

    updated = await client.patch(
        f"/api/v1/datasets/{dataset_id}",
        json={"description": "guncellendi", "tags": ["a", "b"]},
        headers=admin_headers,
    )
    assert updated.status_code == 200, updated.text
    assert updated.json()["tags"] == ["a", "b"]

    card = await client.put(
        f"/api/v1/datasets/{dataset_id}/card",
        json={"edited_markdown": "# Kart\n\nelle yazildi"},
        headers=admin_headers,
    )
    assert card.status_code == 200, card.text
    assert "elle yazildi" in card.json()["edited_markdown"]


@requires_docker
@pytest.mark.asyncio
async def test_the_control_case_still_works(client, admin_headers) -> None:
    """`updated_at` tasimayan yanit zaten calisiyordu; bozulmamali."""
    email = f"guncelleme-{uuid.uuid4().hex[:8]}@example.com"
    created = await client.post(
        "/api/v1/users",
        json={
            "email": email,
            "password": "Kontrol-12345",
            "display_name": "Kontrol",
            "roles": ["viewer"],
        },
        headers=admin_headers,
    )
    assert created.status_code == 201
    updated = await client.patch(
        f"/api/v1/users/{created.json()['id']}",
        json={"display_name": "Kontrol 2"},
        headers=admin_headers,
    )
    assert updated.status_code == 200
    assert updated.json()["display_name"] == "Kontrol 2"
