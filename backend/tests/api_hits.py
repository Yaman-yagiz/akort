"""API endpoints called by the tests (endpoint coverage, scripts/api_coverage.py).

When `AKORT_API_HITS=<file>` is set, an ASGI middleware is added to the test
app: after each HTTP request finishes, the matched route's method and path
TEMPLATE (`/api/v1/runs/{run_id}/logs`) are recorded and written to the file at
session end. Product code is not touched; without the variable nothing is added.

A record holds the template, not the path: calling the same endpoint with
different IDs is one record. The response code is kept too, so "the endpoint was
never called successfully" and "the endpoint was never called" are told apart.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from app.core.routes import matched_route

HITS: dict[tuple[str, str], set[int]] = {}


def enabled() -> bool:
    return bool(os.environ.get("AKORT_API_HITS", "").strip())


class RouteRecorder:
    """Pure ASGI middleware; does not change the response, only listens to the status code."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        status: list[int] = []

        async def capture(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                status.append(int(message.get("status", 0)))
            await send(message)

        try:
            await self.app(scope, receive, capture)
        finally:
            # The full template: `scope["route"]` lacks the include_router prefixes.
            route = matched_route(scope)
            path = route.path if route is not None else None
            if path:
                HITS.setdefault((str(scope.get("method", "GET")), path), set()).update(status)


def write(source: str) -> None:
    """Appends the records to the file (several sessions grow the same file)."""
    target = Path(os.environ["AKORT_API_HITS"]).expanduser()
    existing: dict[str, Any] = {}
    if target.is_file():
        existing = json.loads(target.read_text(encoding="utf-8") or "{}")
    bucket = existing.setdefault(source, {})
    for (method, path), codes in HITS.items():
        key = f"{method} {path}"
        bucket[key] = sorted(set(bucket.get(key, [])) | codes)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(existing, indent=1, sort_keys=True), encoding="utf-8")
