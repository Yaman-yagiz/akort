"""HTTP middleware: request_id correlation, access log, Prometheus metrics."""

from __future__ import annotations

import time
import uuid
from collections.abc import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.core.logging import get_logger, request_id_var, user_id_var
from app.core.metrics import (
    UNMATCHED_PATH_LABEL,
    http_request_duration_seconds,
    http_requests_total,
)
from app.core.routes import matched_route

log = get_logger("http")

_REQUEST_ID_HEADER = "x-request-id"


def _route_template(request: Request) -> str:
    """Use the route template instead of the path to keep cardinality low.

    The template is the FULL one (`/api/v1/projects/{project_id}`), with the
    prefixes of the routers that include the route (`matched_route`).
    For a request that matches no route (404) the RAW path is not recorded:
    random URL scans created a new time series (counter + histogram buckets)
    for every path and grew API memory without bound.
    """
    route = matched_route(request.scope)
    path = route.path if route is not None else None
    return str(path) if path else UNMATCHED_PATH_LABEL


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get(_REQUEST_ID_HEADER) or uuid.uuid4().hex
        token = request_id_var.set(request_id)
        user_token = user_id_var.set(None)
        request.state.request_id = request_id
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers[_REQUEST_ID_HEADER] = request_id
            return response
        finally:
            duration = time.perf_counter() - started
            path = _route_template(request)
            if not path.startswith("/metrics"):
                http_requests_total.labels(
                    method=request.method, path=path, status=str(status_code)
                ).inc()
                http_request_duration_seconds.labels(method=request.method, path=path).observe(
                    duration
                )
                log.info(
                    "http.request",
                    method=request.method,
                    path=request.url.path,
                    status=status_code,
                    duration_ms=round(duration * 1000, 2),
                )
            request_id_var.reset(token)
            user_id_var.reset(user_token)
