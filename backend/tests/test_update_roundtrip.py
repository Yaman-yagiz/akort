"""A response must be producible after an UPDATE.

The real bug found: `TimestampMixin.updated_at` is computed on the server side
with `onupdate=func.now()`. After an UPDATE SQLAlchemy marks this
attribute "expired"; the first code that reads it triggers a synchronous database
round-trip and raises `MissingGreenlet` in an async context.

That is why three endpoints returned 500 and NONE OF THE THREE HAD A TEST:
  PATCH /api/v1/projects/{id}
  PATCH /api/v1/datasets/{id}
  PUT   /api/v1/datasets/{id}/card

`PATCH /api/v1/users/{id}` worked because `UserOut` does NOT CARRY
`updated_at` - this confirmed the mechanism.
"""

from __future__ import annotations

import uuid

import pytest
from app.db.base import Base

from .conftest import requires_docker

pytestmark = pytest.mark.integration


def test_the_mapper_fetches_server_generated_values_eagerly() -> None:
    """The fix itself: it must hold for the WHOLE class.

    Adding `session.refresh()` one by one in place of three calls would treat the
    symptom; the next schema carrying `updated_at` would fail again.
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
    assert body["updated_at"], "updated_at must be set in the response"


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
    """A response that does not carry `updated_at` already worked; it must not break."""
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
