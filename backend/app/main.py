"""FastAPI application entry point.

NOTE: Training does NOT RUN in this process. Training runs only in the separate
worker container, through the allowlisted templates (Section 0.2).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api import docs_pages
from app.api.deps import (
    Allow,
)
from app.api.internal import router as internal_router
from app.api.v1.health import router as health_router
from app.api.v1.router import api_router
from app.core.config import settings
from app.core.errors import AppError
from app.core.logging import configure_logging, get_logger
from app.core.metrics import require_metrics_access
from app.core.middleware import RequestContextMiddleware
from app.db.session import dispose_engine
from app.services.queue import close_connections

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    log.info(
        "app.startup",
        environment=settings.environment,
        compute_provider=settings.compute_provider,
    )
    # On startup, mark jobs with a stale heartbeat as `orphaned` (Section 15.1).
    try:
        from app.services.orphan import sweep_orphaned_jobs

        swept = await sweep_orphaned_jobs()
        if swept:
            log.warning("app.startup_orphans_detected", count=swept)
    except Exception as exc:  # pragma: no cover - the DB may not be ready at startup
        log.warning("app.startup_orphan_sweep_failed", error=str(exc))
    # Buckets: these used to be created by a one-off `minio-init` (mc) container;
    # that image can no longer be pulled and the service was removed. They are
    # created in the background, with retries: if S3 is unreachable, the API
    # still starts; the failure is logged.
    from app.services.storage import ensure_buckets_with_retry

    buckets_task = asyncio.create_task(ensure_buckets_with_retry())
    _app.state.buckets_task = buckets_task
    try:
        yield
    finally:
        buckets_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await buckets_task
        await close_connections()
        await dispose_engine()
        from app.core import telemetry

        telemetry.shutdown()
        log.info("app.shutdown")


def create_app() -> FastAPI:
    configure_logging()
    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description=(
            "Ofis ici model egitim platformu; egitim yalnizca versiyonlanmis "
            "sablonlar uzerinden tetiklenir ve ayri is konteynerlerinde kosar."
        ),
        # Schema and docs pages use our own routes (app/api/docs_pages.py): FastAPI's
        # built-in pages depended on a CDN and an inline script; the schema
        # (`/api/openapi.json`) is served there too, so that it can be off in prod.
        openapi_url=None,
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )

    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["x-request-id"],
    )

    app.include_router(health_router)
    app.include_router(internal_router)
    docs_pages.mount(app)
    app.include_router(api_router, prefix=settings.api_v1_prefix)

    @app.get(
        "/metrics",
        include_in_schema=False,
        dependencies=[Depends(require_metrics_access), Allow("public")],
    )
    async def metrics() -> PlainTextResponse:
        from app.services.telemetry_export import refresh_gauges

        await refresh_gauges()
        return PlainTextResponse(generate_latest().decode(), media_type=CONTENT_TYPE_LATEST)

    _register_exception_handlers(app)

    from app.core import telemetry

    telemetry.setup(app=app)
    return app


def _error_body(
    request: Request, code: str, message: str, detail: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "code": code,
        "message": message,
        # Types such as UUID/datetime are safely converted to JSON.
        "detail": json.loads(json.dumps(detail or {}, default=str, ensure_ascii=False)),
        "request_id": getattr(request.state, "request_id", None),
    }


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(request: Request, exc: AppError) -> JSONResponse:
        log.warning("app.error", code=exc.code, message=exc.message, status=exc.status_code)
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(request, exc.code, exc.message, exc.detail),
            headers=exc.headers or None,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=_error_body(
                request,
                "validation_error",
                "Gonderilen veri gecerli degil.",
                {"errors": _safe_errors(exc.errors())},
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(request, f"http_{exc.status_code}", str(exc.detail)),
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("app.unhandled_error", error=str(exc))
        return JSONResponse(
            status_code=500,
            content=_error_body(request, "internal_error", "Beklenmeyen bir hata olustu."),
        )


def _safe_errors(errors: Sequence[Any]) -> list[dict[str, Any]]:
    """Make the Pydantic error list serializable and free of secrets."""
    out: list[dict[str, Any]] = []
    for err in errors:
        out.append(
            {
                "loc": [str(part) for part in err.get("loc", [])],
                "msg": str(err.get("msg", "")),
                "type": str(err.get("type", "")),
            }
        )
    return out


app = create_app()
