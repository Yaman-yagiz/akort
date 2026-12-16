"""API belgeleri (Swagger UI, ReDoc): dosyalar imajin icinde, satir ici betik yok.

FastAPI'nin hazir sayfalari betik ve stili jsDelivr'dan, baslatmayi satir ici
yukluyordu: internetsiz tarayicida sayfa bos aciliyor, uygulamanin CSP'si
(`script-src 'self'`) de onlari engelliyordu. Dosyalar API imaji derlenirken
sabit surum ve sha256 ile indirilir (`scripts/fetch_docs_assets.sh`) ve
`/api/docs-assets/` altindan sunulur.

Prod'da (ENVIRONMENT=prod) varsayilan olarak kapalidir (`API_DOCS_ENABLED`):
sayfalar, OpenAPI semasi ve dosyalari 404 `api_docs_disabled` doner. Denetim
istek aninda yapilir; ayar degisince uygulama yeniden kurulmadan uyar.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.types import Receive, Scope, Send

from app.api.deps import Allow
from app.core.config import settings
from app.core.errors import NotFoundError

ASSETS_DIR = Path(__file__).resolve().parents[1] / "static" / "docs"
ASSETS_URL = "/api/docs-assets"
REQUIRED = ("swagger-ui-bundle.js", "swagger-ui.css", "redoc.standalone.js", "swagger-init.js")

router = APIRouter(include_in_schema=False)

DISABLED_MESSAGE = (
    "API belgeleri bu kurulumda kapali. Acmak icin .env'de API_DOCS_ENABLED=true yapin."
)


def _require_docs() -> None:
    if not settings.api_docs_active:
        raise NotFoundError(DISABLED_MESSAGE, code="api_docs_disabled")


class _DocsAssets(StaticFiles):
    """Belge dosyalari: belgeler kapaliyken sayfalar gibi 404 doner."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and not settings.api_docs_active:
            response = JSONResponse(
                {"code": "api_docs_disabled", "message": DISABLED_MESSAGE, "detail": {}},
                status_code=404,
            )
            await response(scope, receive, send)
            return
        await super().__call__(scope, receive, send)


def assets_ready(directory: Path | None = None) -> bool:
    base = directory or ASSETS_DIR
    return all((base / name).is_file() for name in REQUIRED)


def _missing_page(title: str) -> HTMLResponse:
    # Dosyalar yoksa CDN'e dusulmez: yabanci betik yuklemek bu sayfanin
    # kaldirdigi sorunun kendisidir.
    body = (
        f"<!doctype html><html lang='tr'><head><meta charset='utf-8'><title>{title}</title>"
        "</head><body><p>API belge dosyalari bu kurulumda yok. Imaji yeniden derleyin ya da "
        "gelistirmede <code>make docs-assets</code> calistirin.</p>"
        "<p>OpenAPI semasi: <a href='/api/openapi.json'>/api/openapi.json</a></p></body></html>"
    )
    return HTMLResponse(body, status_code=503)


@router.get("/api/openapi.json", dependencies=[Allow("public")])
async def openapi_schema(request: Request) -> dict[str, Any]:
    _require_docs()
    return request.app.openapi()


@router.get("/api/docs", dependencies=[Allow("public")])
async def swagger_ui() -> HTMLResponse:
    _require_docs()
    if not assets_ready():
        return _missing_page("Akort API")
    return HTMLResponse(
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>Akort API</title>"
        f"<link rel='stylesheet' href='{ASSETS_URL}/swagger-ui.css'></head>"
        "<body><div id='swagger-ui'></div>"
        f"<script src='{ASSETS_URL}/swagger-ui-bundle.js'></script>"
        f"<script src='{ASSETS_URL}/swagger-init.js'></script></body></html>"
    )


@router.get("/api/redoc", dependencies=[Allow("public")])
async def redoc() -> HTMLResponse:
    _require_docs()
    if not assets_ready():
        return _missing_page("Akort API - ReDoc")
    return HTMLResponse(
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>Akort API - ReDoc</title></head>"
        "<body><redoc spec-url='/api/openapi.json'></redoc>"
        f"<script src='{ASSETS_URL}/redoc.standalone.js'></script></body></html>"
    )


def mount(app: FastAPI) -> None:
    app.include_router(router)
    # `check_dir=False`: dosyasiz gelistirme kurulumunda da uygulama acilir.
    app.mount(ASSETS_URL, _DocsAssets(directory=ASSETS_DIR, check_dir=False), name="docs-assets")
