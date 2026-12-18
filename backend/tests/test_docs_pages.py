"""API docs: files are inside the image, the page loads no CDN and no inline script."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def client() -> TestClient:
    from app.main import app

    return TestClient(app)


def _scripts(html: str) -> list[str]:
    return re.findall(r"<script[^>]*>", html)


def test_the_pages_load_only_local_assets(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.api import docs_pages

    for name in docs_pages.REQUIRED:
        (tmp_path / name).write_text("// test")
    monkeypatch.setattr(docs_pages, "ASSETS_DIR", tmp_path)
    for path in ("/api/docs", "/api/redoc"):
        response = client.get(path)
        assert response.status_code == 200, path
        html = response.text
        assert "cdn." not in html and "https://" not in html, path
        # Every script comes from a file: a strict CSP (`script-src 'self'`) blocks inline scripts.
        assert all("src=" in tag for tag in _scripts(html)), path
        assert "/api/docs-assets/" in html


def test_without_assets_the_page_says_so_instead_of_using_a_cdn(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.api import docs_pages

    monkeypatch.setattr(docs_pages, "ASSETS_DIR", tmp_path)
    response = client.get("/api/docs")
    assert response.status_code == 503
    assert "make docs-assets" in response.text and "cdn." not in response.text


def test_the_init_script_never_calls_out() -> None:
    init = (REPO / "backend/app/static/docs/swagger-init.js").read_text(encoding="utf-8")
    assert "validatorUrl: null" in init
    assert "http" not in init.replace("// ", "").split("validator.swagger.io")[-1]


def test_the_image_fetches_pinned_and_verified_assets() -> None:
    script = (REPO / "scripts/fetch_docs_assets.sh").read_text(encoding="utf-8")
    lines = re.findall(r"^([0-9a-f]{64}) (\S+) (https://\S+)$", script, re.M)
    assert {name for _, name, _ in lines} == {
        "swagger-ui-bundle.js",
        "swagger-ui.css",
        "redoc.standalone.js",
    }
    # The version is pinned: no floating tag like `@5`.
    assert all(re.search(r"@\d+\.\d+\.\d+/", url) for _, _, url in lines)
    assert "sha256sum -c" in script
    # ReDoc's only external address (the Redocly logo) is emptied after verification.
    assert "s#https://cdn.redoc.ly/redoc/logo-mini.svg#data:,#" in script
    dockerfile = (REPO / "backend/Dockerfile").read_text(encoding="utf-8")
    assert "fetch_docs_assets.sh /srv/app/static/docs" in dockerfile
    # Locally downloaded copies do not overwrite the ones in the image.
    ignore = (REPO / ".dockerignore").read_text(encoding="utf-8")
    for name in ("swagger-ui-bundle.js", "swagger-ui.css", "redoc.standalone.js"):
        assert f"backend/app/static/docs/{name}" in ignore, name
