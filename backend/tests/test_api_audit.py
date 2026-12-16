"""Denetim kaydi filtreleri ve sayfalamasi.

Gercek sorun: arayuz filtrelenebilir islem listesini ELLE tutuyordu ve
`AuditAction` uzerindeki 38 islemin 19'unu iceriyordu. Kalanlar -
`rag_index.create`, `credential.set`, `model_version.create`, ... -
kayitta vardi ama hicbir sekilde aranamiyordu.
"""

from __future__ import annotations

from typing import Any

from app.services.audit import known_actions


async def test_facets_expose_every_action_defined_in_code(
    client: Any, admin_headers: dict[str, str]
) -> None:
    body = (await client.get("/api/v1/audit-logs/facets", headers=admin_headers)).json()
    exposed = {item["value"] for item in body["actions"]}

    missing = set(known_actions()) - exposed
    assert not missing, f"filtrelenemeyen islem: {sorted(missing)}"


async def test_facets_group_actions_by_domain(client: Any, admin_headers: dict[str, str]) -> None:
    """38 secenegi duz liste olarak gostermek okunmaz; gruplama sart."""
    body = (await client.get("/api/v1/audit-logs/facets", headers=admin_headers)).json()
    groups = {item["group"] for item in body["actions"]}

    assert {"auth", "dataset", "training_job", "model_version", "rag_index"} <= groups
    for item in body["actions"]:
        assert item["group"] == item["value"].split(".", 1)[0]


async def test_facets_report_how_many_records_each_action_has(
    client: Any, admin_headers: dict[str, str], researcher_headers: dict[str, str]
) -> None:
    body = (await client.get("/api/v1/audit-logs/facets", headers=admin_headers)).json()
    counts = {item["value"]: item["count"] for item in body["actions"]}

    # Fixture'lar giris yapti; bu islemin kaydi olmali.
    assert counts["auth.login"] > 0
    # Hic yapilmamis islem gizlenmez, sayisi sifir gorunur.
    assert counts["model_version.delete"] == 0


async def test_facets_require_admin(client: Any, researcher_headers: dict[str, str]) -> None:
    response = await client.get("/api/v1/audit-logs/facets", headers=researcher_headers)
    assert response.status_code == 403


async def test_pagination_is_server_side(client: Any, admin_headers: dict[str, str]) -> None:
    """Sayfalar SUNUCUDAN gelir; istemci tum kaydi cekip dilimlemez."""
    first = (await client.get("/api/v1/audit-logs?limit=2&offset=0", headers=admin_headers)).json()
    second = (await client.get("/api/v1/audit-logs?limit=2&offset=2", headers=admin_headers)).json()

    assert len(first["items"]) <= 2
    assert first["total"] >= len(first["items"])
    if first["items"] and second["items"]:
        assert {row["id"] for row in first["items"]}.isdisjoint(
            {row["id"] for row in second["items"]}
        )


async def test_object_type_filter_narrows_the_result(
    client: Any, admin_headers: dict[str, str]
) -> None:
    facets = (await client.get("/api/v1/audit-logs/facets", headers=admin_headers)).json()
    if not facets["object_types"]:
        return
    target = facets["object_types"][0]["value"]

    page = (
        await client.get(f"/api/v1/audit-logs?object_type={target}", headers=admin_headers)
    ).json()
    assert page["items"], "filtre kayitli bir turde bos donmemeli"
    assert all(row["object_type"] == target for row in page["items"])
