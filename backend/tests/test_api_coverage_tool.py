"""Does endpoint coverage measurement (scripts/api_coverage.py, tests/api_hits.py) count right.

If the measurement counts wrong, the claim "every endpoint is tested" is hollow: a
record must keep the route TEMPLATE, a live test's concrete path must map to the
right template, and an endpoint that only got errors must not count as "successful".
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import httpx
from app.core.routes import api_routes
from fastapi import APIRouter, FastAPI, HTTPException

from . import api_hits

REPO = Path(__file__).resolve().parents[2]


def _tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_api_coverage", REPO / "scripts" / "api_coverage.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _app() -> FastAPI:
    """Routes on nested, prefixed routers, as in the real app (`app/api/v1/router.py`).

    Since FastAPI 0.137 a route there knows only its own router's prefix; the
    records and the report must still carry the full template.
    """
    runs = APIRouter(prefix="/runs", tags=["training"])

    @runs.get("/{run_id}/logs")
    async def logs(run_id: str) -> list[str]:
        return [run_id]

    @runs.delete("/{run_id}")
    async def remove(run_id: str) -> None:
        raise HTTPException(status_code=409)

    misc = APIRouter(tags=["misc"])

    @misc.post("/never")
    async def never() -> None:
        return None

    api = APIRouter()
    api.include_router(runs)
    api.include_router(misc)
    app = FastAPI()
    app.include_router(api, prefix="/api/v1")
    return app


async def test_the_recorder_keeps_the_route_template_and_the_status() -> None:
    # The session's measurement is saved and put back. It used to be only cleared:
    # in the measurement run the records of tests that ran BEFORE this file
    # (test_api_audit, test_api_auth, ...) were deleted, and endpoints such as
    # facets, change-password and /health showed as "never called".
    saved = {key: set(codes) for key, codes in api_hits.HITS.items()}
    api_hits.HITS.clear()
    try:
        app = _app()
        app.add_middleware(api_hits.RouteRecorder)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/api/v1/runs/a/logs")).status_code == 200
            assert (await client.get("/api/v1/runs/b/logs")).status_code == 200
            assert (await client.delete("/api/v1/runs/a")).status_code == 409

        assert {
            ("GET", "/api/v1/runs/{run_id}/logs"): {200},
            ("DELETE", "/api/v1/runs/{run_id}"): {409},
        } == api_hits.HITS
    finally:
        api_hits.HITS.clear()
        api_hits.HITS.update(saved)


async def test_the_recorder_test_keeps_what_the_session_measured_so_far() -> None:
    api_hits.HITS[("GET", "/onceki/test")] = {200}
    try:
        await test_the_recorder_keeps_the_route_template_and_the_status()
        assert api_hits.HITS[("GET", "/onceki/test")] == {200}
        assert ("GET", "/api/v1/runs/{run_id}/logs") not in api_hits.HITS
    finally:
        api_hits.HITS.pop(("GET", "/onceki/test"), None)


def test_the_report_maps_live_paths_and_flags_error_only_endpoints() -> None:
    tool = _tool()
    routes = [
        {
            "method": method,
            "path": route.path,
            "regex": route.path_regex,
            "tag": route.tags[0],
            "summary": route.name,
        }
        for route in api_routes(_app())
        for method in route.methods
    ]
    hits = {
        "in_process": {"DELETE /api/v1/runs/{run_id}": [409]},
        "live": {"GET /api/v1/runs/7f0c/logs": [200]},
    }

    rows = {(row["method"], row["path"]): row for row in tool.classify(routes, hits)}

    logs = rows[("GET", "/api/v1/runs/{run_id}/logs")]
    assert logs["live"] == [200] and logs["in_process"] == [] and logs["succeeded"]
    remove = rows[("DELETE", "/api/v1/runs/{run_id}")]
    assert remove["covered"] and not remove["succeeded"]
    assert not rows[("POST", "/api/v1/never")]["covered"]
    text = tool.report(list(rows.values()))
    assert "POST   /api/v1/never" in text
    assert "Endpoints that only got error codes" in text and "[409]" in text


def test_the_frontend_report_lists_handlers_that_never_ran() -> None:
    spec = importlib.util.spec_from_file_location(
        "_frontend_untested", REPO / "scripts" / "frontend_untested.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    coverage = {
        "/repo/frontend/src/pages/RunsPage.tsx": {
            "fnMap": {
                "0": {"name": "RunsPage", "loc": {"start": {"line": 10}}},
                "1": {"name": "cancelRun", "loc": {"start": {"line": 42}}},
            },
            "f": {"0": 3, "1": 0},
        },
        "/repo/frontend/src/pages/RunsPage.test.tsx": {
            "fnMap": {"0": {"name": "x", "loc": {"start": {"line": 1}}}},
            "f": {"0": 0},
        },
        "/repo/frontend/src/lib/format.ts": {
            "fnMap": {"0": {"name": "unused", "loc": {"start": {"line": 1}}}},
            "f": {"0": 0},
        },
    }
    assert module.untested(coverage) == {
        "src/pages/RunsPage.tsx": [{"name": "cancelRun", "line": 42}]
    }
