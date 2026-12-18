"""The route a request matched, with its full template (app/core/routes.py).

FastAPI 0.137 started including routers lazily: `scope["route"]` is the route as
declared on its own router, without the prefixes of the routers that include it.
The Prometheus `path` label read it and turned `/api/v1/runs/{run_id}` into
`/runs/{run_id}`. The label must be the full template, and never the raw path
(one time series per ID would grow API memory without bound).
"""

from __future__ import annotations

import uuid
from pathlib import Path

import httpx
from app.core.metrics import UNMATCHED_PATH_LABEL
from app.core.middleware import RequestContextMiddleware
from fastapi import APIRouter, FastAPI
from fastapi.staticfiles import StaticFiles
from prometheus_client import REGISTRY


def _count(method: str, path: str, status: int) -> float:
    labels = {"method": method, "path": path, "status": str(status)}
    return REGISTRY.get_sample_value("akort_http_requests_total", labels) or 0.0


def _path_labels() -> set[str]:
    return {
        sample.labels["path"]
        for metric in REGISTRY.collect()
        if metric.name == "akort_http_requests"
        for sample in metric.samples
    }


async def _get(app: FastAPI, method: str, path: str) -> int:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return (await client.request(method, path)).status_code


async def test_metric_path_label_is_the_full_route_template_of_an_included_router(
    tmp_path: Path,
) -> None:
    items = APIRouter(prefix="/items")

    @items.get("/{item_id}")
    async def item(item_id: str) -> dict[str, str]:
        return {"id": item_id}

    api = APIRouter()
    api.include_router(items)
    app = FastAPI()
    app.include_router(api, prefix="/probe/v1")
    # The same routes under a second prefix: each request gets its own prefix.
    app.include_router(api, prefix="/probe/v2")
    (tmp_path / "note.txt").write_text("x", encoding="utf-8")
    app.mount("/probe/static", StaticFiles(directory=tmp_path), name="probe-static")
    app.add_middleware(RequestContextMiddleware)

    raw_id = f"id-{uuid.uuid4().hex[:8]}"
    cases = [
        ("GET", f"/probe/v1/items/{raw_id}", 200, "/probe/v1/items/{item_id}"),
        ("GET", f"/probe/v2/items/{raw_id}", 200, "/probe/v2/items/{item_id}"),
        # Another method on a known path (405): still the template.
        ("POST", f"/probe/v1/items/{raw_id}", 405, "/probe/v1/items/{item_id}"),
        ("GET", "/probe/static/note.txt", 200, "/probe/static"),
        ("GET", f"/probe/v1/{raw_id}", 404, UNMATCHED_PATH_LABEL),
    ]
    for method, path, status, label in cases:
        before = _count(method, label, status)
        assert await _get(app, method, path) == status, path
        assert _count(method, label, status) == before + 1, (path, label)
    assert not any(raw_id in label for label in _path_labels())


async def test_the_app_labels_its_endpoints_with_the_full_template() -> None:
    """The real app: every API route sits two routers deep under `/api/v1`."""
    from app.main import create_app

    app = create_app()
    run_id = uuid.uuid4()
    before = _count("GET", "/api/v1/runs/{run_id}", 401)
    # No credentials: rejected with 401, after routing.
    assert await _get(app, "GET", f"/api/v1/runs/{run_id}") == 401
    assert _count("GET", "/api/v1/runs/{run_id}", 401) == before + 1
    assert not any(str(run_id) in label for label in _path_labels())


async def test_a_route_added_after_the_first_request_gets_its_template() -> None:
    """The route index is built on the first request; a later route is still found."""
    late = APIRouter(prefix="/late")

    @late.get("/first")
    async def first() -> dict[str, str]:
        return {}

    app = FastAPI()
    app.include_router(late, prefix="/probe")
    app.add_middleware(RequestContextMiddleware)
    before = _count("GET", "/probe/late/first", 200)
    assert await _get(app, "GET", "/probe/late/first") == 200
    assert _count("GET", "/probe/late/first", 200) == before + 1

    # FastAPI 0.137+ serves a route added to an already included router.
    @late.get("/second/{part}")
    async def second(part: str) -> dict[str, str]:
        return {}

    before = _count("GET", "/probe/late/second/{part}", 200)
    assert await _get(app, "GET", "/probe/late/second/x") == 200
    assert _count("GET", "/probe/late/second/{part}", 200) == before + 1
