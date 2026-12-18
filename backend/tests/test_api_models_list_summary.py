"""The model list carries the latest version's summary and the version count (BUG-ui-11).

The Models page called `/models/{id}/versions` for every card (21 requests for 20
models), showed only the first five versions and silently cut the rest. The list
now comes with the summary; the query count does NOT GROW with the model count.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


async def _project(client: Any, headers: dict[str, str]) -> str:
    response = await client.post(
        "/api/v1/projects",
        json={"name": f"model-liste-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


async def _model_with_versions(project_id: str, count: int) -> str:
    from app.db.session import session_scope
    from app.models.model import FineTunedModel, ModelVersion

    async with session_scope() as session:
        model = FineTunedModel(
            project_id=uuid.UUID(project_id),
            name=f"liste-{uuid.uuid4().hex[:6]}",
            task_type="text-classification",
            modality="text",
        )
        session.add(model)
        await session.flush()
        for number in range(1, count + 1):
            session.add(
                ModelVersion(
                    fine_tuned_model_id=model.id,
                    version_no=number,
                    status="draft",
                    metrics_snapshot_json={"eval/loss": 0.5, "eval/f1_macro": 0.6 + number / 100},
                    is_mock=False,
                )
            )
        return str(model.id)


class _QueryCounter:
    def __init__(self) -> None:
        self.count = 0

    def __call__(self, *_args: Any, **_kwargs: Any) -> None:
        self.count += 1


async def _count_queries(client: Any, headers: dict[str, str], project_id: str) -> int:
    from app.db.session import get_engine
    from sqlalchemy import event

    counter = _QueryCounter()
    engine = get_engine().sync_engine
    event.listen(engine, "before_cursor_execute", counter)
    try:
        response = await client.get(
            "/api/v1/models", params={"project_id": project_id}, headers=headers
        )
    finally:
        event.remove(engine, "before_cursor_execute", counter)
    assert response.status_code == 200, response.text
    return counter.count


async def test_list_carries_latest_version_and_count(
    client: Any, admin_headers: dict[str, str]
) -> None:
    project_id = await _project(client, admin_headers)
    many = await _model_with_versions(project_id, 7)
    none = await _model_with_versions(project_id, 0)

    response = await client.get(
        "/api/v1/models", params={"project_id": project_id}, headers=admin_headers
    )
    assert response.status_code == 200, response.text
    items = {item["id"]: item for item in response.json()["items"]}

    # Nothing is cut after five versions: the count comes from the server.
    assert items[many]["version_count"] == 7
    latest = items[many]["latest_version"]
    assert latest["version_no"] == 7
    # The primary metric is decided on the server (not eval/loss for a classifier).
    assert latest["primary_metric"]["key"] == "eval/f1_macro"

    assert items[none]["version_count"] == 0
    assert items[none]["latest_version"] is None


async def test_query_count_does_not_grow_with_the_number_of_models(
    client: Any, admin_headers: dict[str, str]
) -> None:
    project_id = await _project(client, admin_headers)
    await _model_with_versions(project_id, 3)
    few = await _count_queries(client, admin_headers, project_id)

    for _ in range(4):
        await _model_with_versions(project_id, 2)
    more = await _count_queries(client, admin_headers, project_id)

    # The counter must really see the request's queries (an empty counter makes the test pointless).
    assert few > 0
    assert more == few


async def test_version_list_is_bounded_and_pages_newest_first(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """BUG-perf-2: the version list was unbounded. limit/offset, newest first."""
    project_id = await _project(client, admin_headers)
    model_id = await _model_with_versions(project_id, 5)
    path = f"/api/v1/models/{model_id}/versions"

    first = (await client.get(path, params={"limit": 2}, headers=admin_headers)).json()
    rest = (await client.get(path, params={"limit": 2, "offset": 2}, headers=admin_headers)).json()
    assert [v["version_no"] for v in first] == [5, 4]
    assert [v["version_no"] for v in rest] == [3, 2]
    assert len((await client.get(path, headers=admin_headers)).json()) == 5
    too_many = await client.get(path, params={"limit": 501}, headers=admin_headers)
    assert too_many.status_code == 422
