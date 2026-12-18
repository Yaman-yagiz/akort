"""Health endpoints and API documentation pages.

`/health` liveness: does not check dependencies, says `ok` while the process is up.
`/health/ready` readiness: database, Redis and MinIO; MLflow only when
`MLFLOW_TRACKING_URI` is set (ADR-0019). If any one fails: 503 and
`degraded`. Check functions stand in for the external dependency; the response
shows by name which check failed.

The documentation pages are public and only load files from the image; they are
not turned off based on the environment mode (docs/security.md "Production mode").
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


async def _false() -> bool:
    return False


async def _true() -> bool:
    return True


# --- GET /health ----------------------------------------------------------------------


async def test_liveness_is_public_and_names_the_app(client: Any) -> None:
    from app.core.config import settings

    response = await client.get("/health")
    assert response.status_code == 200
    # The test environment is dev: docs are on; the UI shows its link accordingly.
    assert response.json() == {"status": "ok", "app": settings.app_name, "api_docs": True}


async def test_liveness_does_not_depend_on_the_dependencies(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The process must not be restarted just because Redis or MinIO is down."""
    from app.api.v1 import health

    monkeypatch.setattr(health, "redis_healthy", _false)
    monkeypatch.setattr(health, "storage_healthy", _false)
    response = await client.get("/health")
    assert response.status_code == 200 and response.json()["status"] == "ok"
    assert (await client.get("/health/ready")).status_code == 503


# --- GET /health/ready ----------------------------------------------------------------


async def test_readiness_checks_exactly_database_redis_and_minio_without_mlflow(
    client: Any,
) -> None:
    from app.core.config import settings

    assert not settings.mlflow_enabled
    response = await client.get("/health/ready")
    assert response.status_code == 200, response.text
    assert response.json() == {
        "status": "ready",
        "checks": {"database": True, "redis": True, "minio": True},
    }


@pytest.mark.parametrize("failing", ["redis_healthy", "storage_healthy"])
async def test_a_failing_dependency_makes_readiness_degraded(
    client: Any, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    from app.api.v1 import health

    monkeypatch.setattr(health, failing, _false)
    response = await client.get("/health/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    name = {"redis_healthy": "redis", "storage_healthy": "minio"}[failing]
    assert body["checks"][name] is False
    assert all(ok for check, ok in body["checks"].items() if check != name)


async def test_an_unreachable_database_is_reported_not_raised(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check swallows the exception and reports `database: false`; no 500."""
    from app.api.v1 import health

    def broken_sessionmaker() -> Any:
        raise OSError("connection refused")

    monkeypatch.setattr(health, "get_sessionmaker", broken_sessionmaker)
    response = await client.get("/health/ready")
    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "checks": {"database": False, "redis": True, "minio": True},
    }


async def test_mlflow_is_checked_only_when_it_is_configured(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.api.v1 import health
    from app.core.config import settings

    monkeypatch.setattr(settings, "mlflow_tracking_uri", "http://mlflow.test:5000")
    monkeypatch.setattr(health, "_mlflow_healthy", _true)
    ready = await client.get("/health/ready")
    assert ready.status_code == 200
    assert ready.json()["checks"] == {
        "database": True,
        "redis": True,
        "minio": True,
        "mlflow": True,
    }

    monkeypatch.setattr(health, "_mlflow_healthy", _false)
    degraded = await client.get("/health/ready")
    assert degraded.status_code == 503
    assert degraded.json()["status"] == "degraded"
    assert degraded.json()["checks"]["mlflow"] is False

    # Whitespace counts as "not set": the MLflow check is absent from the response.
    monkeypatch.setattr(settings, "mlflow_tracking_uri", "   ")
    off = await client.get("/health/ready")
    assert off.status_code == 200 and "mlflow" not in off.json()["checks"]


async def test_the_mlflow_probe_treats_only_server_errors_and_no_answer_as_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MLflow's `/health` endpoint: 5xx or a connection error is down; 2xx-4xx is up."""
    from app.api.v1 import health
    from app.core.config import settings

    seen: list[str] = []
    status = {"code": 200}
    real_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if status["code"] == 0:
            raise httpx.ConnectError("unreachable", request=request)
        return httpx.Response(status["code"])

    def fake_client(**kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(settings, "mlflow_tracking_uri", "http://mlflow.test:5000")
    monkeypatch.setattr(health.httpx, "AsyncClient", fake_client)
    for code, expected in ((200, True), (404, True), (500, False), (503, False), (0, False)):
        status["code"] = code
        assert await health._mlflow_healthy() is expected, code
    assert seen[0] == "http://mlflow.test:5000/health"


# --- GET /api/docs, GET /api/redoc ----------------------------------------------------


@pytest.fixture
def docs_assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stands in empty copies for the files downloaded during the image build."""
    from app.api import docs_pages

    for name in docs_pages.REQUIRED:
        (tmp_path / name).write_text("// test", encoding="utf-8")
    monkeypatch.setattr(docs_pages, "ASSETS_DIR", tmp_path)
    return tmp_path


async def test_the_swagger_page_is_public_and_points_at_local_files(
    client: Any, docs_assets: Path
) -> None:
    response = await client.get("/api/docs")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    html = response.text
    for asset in ("swagger-ui.css", "swagger-ui-bundle.js", "swagger-init.js"):
        assert f"/api/docs-assets/{asset}" in html
    assert "https://" not in html


async def test_the_redoc_page_is_public_and_reads_the_live_schema(
    client: Any, docs_assets: Path
) -> None:
    response = await client.get("/api/redoc")
    assert response.status_code == 200
    html = response.text
    assert "spec-url='/api/openapi.json'" in html
    assert "/api/docs-assets/redoc.standalone.js" in html
    assert "https://" not in html


async def test_the_documented_schema_is_public_and_covers_the_api(client: Any) -> None:
    """The schema both pages read opens without a session and documents the real endpoints."""
    from app.main import app

    response = await client.get("/api/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]
    for path in ("/api/v1/auth/change-password", "/health/ready", "/api/v1/exports/targets"):
        assert path in paths, path
    # Documentation pages are not in the schema (`include_in_schema=False`).
    assert "/api/docs" not in paths and "/api/redoc" not in paths
    assert set(paths) == set(app.openapi()["paths"])


async def test_the_swagger_init_script_is_served_from_the_image(client: Any) -> None:
    """The init script in the repo is really served and shows the schema."""
    response = await client.get("/api/docs-assets/swagger-init.js")
    assert response.status_code == 200
    assert "javascript" in response.headers["content-type"]
    assert "url: '/api/openapi.json'" in response.text
    assert "validatorUrl: null" in response.text


async def test_without_the_assets_the_pages_say_so_with_503(
    client: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.api import docs_pages

    monkeypatch.setattr(docs_pages, "ASSETS_DIR", tmp_path)
    for path in ("/api/docs", "/api/redoc"):
        response = await client.get(path)
        assert response.status_code == 503, path
        assert "/api/openapi.json" in response.text
        assert "make docs-assets" in response.text


# --- API docs in prod ------------------------------------------------------------------

DOC_PATHS = ("/api/docs", "/api/redoc", "/api/openapi.json", "/api/docs-assets/swagger-init.js")


@pytest.mark.parametrize(
    ("environment", "enabled", "open_"),
    [
        ("prod", None, False),  # default on the office server: off
        ("prod", True, True),  # turned on deliberately for a developer
        ("dev", None, True),
        ("dev", False, False),
    ],
)
async def test_api_docs_follow_the_environment_and_the_switch(
    client: Any, monkeypatch: pytest.MonkeyPatch, environment: str, enabled: Any, open_: bool
) -> None:
    """The docs give the full map of the API without auth; they start off in prod.

    Previously `/api/docs`, `/api/redoc` and `/api/openapi.json` were open in every
    environment and nginx exposed them to the network (docs/security.md: production mode).
    """
    from app.core.config import settings

    monkeypatch.setattr(settings, "environment", environment)
    monkeypatch.setattr(settings, "api_docs_enabled", enabled)
    for path in DOC_PATHS:
        response = await client.get(path)
        if open_:
            assert response.status_code in (200, 503), (path, response.status_code)
        else:
            assert response.status_code == 404, (path, response.status_code)
            assert response.json()["code"] == "api_docs_disabled"
            assert "API_DOCS_ENABLED" in response.json()["message"]
    health = await client.get("/health")
    assert health.json()["api_docs"] is open_


def test_a_blank_switch_means_the_environment_decides() -> None:
    from app.core.config import Settings

    assert Settings(api_docs_enabled="").api_docs_enabled is None
