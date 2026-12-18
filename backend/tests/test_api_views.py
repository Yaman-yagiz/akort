"""Saved views: per user, the same name updates."""

from __future__ import annotations

from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


async def test_a_view_is_saved_listed_and_updated_by_name(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    body = {"page": "runs", "name": "Basarisiz SFT", "params": {"status": ["failed"]}}
    created = await client.post("/api/v1/saved-views", json=body, headers=researcher_headers)
    assert created.status_code == 201, created.text

    # The same name is an update, not a second copy.
    body["params"] = {"status": ["failed", "cancelled"]}
    again = await client.post("/api/v1/saved-views", json=body, headers=researcher_headers)
    assert again.json()["id"] == created.json()["id"]

    views = (
        await client.get("/api/v1/saved-views", params={"page": "runs"}, headers=researcher_headers)
    ).json()
    mine = [v for v in views if v["name"] == "Basarisiz SFT"]
    assert len(mine) == 1
    assert mine[0]["params_json"] == {"status": ["failed", "cancelled"]}


async def test_views_are_private_to_their_owner(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    """One team member's filter must not silently change another's screen."""
    created = await client.post(
        "/api/v1/saved-views",
        json={"page": "runs", "name": "Ozel gorunum", "params": {}},
        headers=researcher_headers,
    )
    view_id = created.json()["id"]
    others = (
        await client.get("/api/v1/saved-views", params={"page": "runs"}, headers=admin_headers)
    ).json()
    assert view_id not in {v["id"] for v in others}
    # Someone else's view returns "not found"; not even its existence leaks.
    deleted = await client.delete(f"/api/v1/saved-views/{view_id}", headers=admin_headers)
    assert deleted.status_code == 404
    own = await client.delete(f"/api/v1/saved-views/{view_id}", headers=researcher_headers)
    assert own.status_code == 204


async def test_an_unknown_page_is_refused(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """A view saved with a typo would never show on any screen."""
    response = await client.post(
        "/api/v1/saved-views",
        json={"page": "runz", "name": "x", "params": {}},
        headers=researcher_headers,
    )
    assert response.status_code == 422
    assert response.json()["code"] == "unknown_view_page"


async def test_the_compare_endpoint_refuses_a_single_run(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from .test_api_registry import _make_real_run

    created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    import uuid

    from app.db.session import session_scope
    from app.models.training import TrainingRun
    from sqlalchemy import select

    async with session_scope() as session:
        run = (
            await session.execute(
                select(TrainingRun).where(TrainingRun.id == uuid.UUID(created["run_id"]))
            )
        ).scalar_one()
        job_id = str(run.job_id)
    response = await client.get(
        "/api/v1/runs/compare", params={"jobs": job_id}, headers=researcher_headers
    )
    assert response.status_code == 422
    assert response.json()["code"] == "compare_count_invalid"


async def test_two_runs_without_evaluations_are_reported_as_such(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Without an evaluation the metric row is NOT INVENTED; it comes back empty."""
    import uuid

    from app.db.session import session_scope
    from app.models.training import TrainingRun
    from sqlalchemy import select

    from .test_api_registry import _make_real_run

    job_ids = []
    for value in (0.7, 0.8):
        created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": value})
        async with session_scope() as session:
            run = (
                await session.execute(
                    select(TrainingRun).where(TrainingRun.id == uuid.UUID(created["run_id"]))
                )
            ).scalar_one()
            job_ids.append(str(run.job_id))
    response = await client.get(
        "/api/v1/runs/compare", params={"jobs": ",".join(job_ids)}, headers=researcher_headers
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["metrics"] == []
    assert body["baseline_job_id"] == job_ids[0]
    assert all(run["evaluation"] is None for run in body["runs"])
