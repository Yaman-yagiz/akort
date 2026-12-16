"""Integration test altyapisi.

Varsayilan: `testcontainers` ile gercek PostgreSQL + Redis + MinIO ayaga kalkar
(Bolum 16). Zaten calisan servisler varsa `AKORT_TEST_*` ortam degiskenleriyle
onlar kullanilir.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest

pytest_plugins = ["pytest_asyncio"]


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Uc kapsama kayitlari (AKORT_API_HITS) oturum sonunda dosyaya yazilir."""
    from . import api_hits

    if api_hits.enabled() and api_hits.HITS:
        api_hits.write("in_process")


def _has_docker() -> bool:
    import shutil
    import subprocess

    if shutil.which("docker") is None:
        return False
    try:
        return (
            subprocess.run(
                ["docker", "info"],  # noqa: S607
                capture_output=True,
                timeout=15,
                check=False,
            ).returncode
            == 0
        )
    except Exception:
        return False


# CI'da Docker zorunludur: yoksa paketin tamami sessizce atlanip yesil
# gecerdi (konteyner icinde Docker CLI'siz kosuda 2266 testin hepsi atlandi).
DOCKER_REQUIRED = os.environ.get("AKORT_TEST_REQUIRE_DOCKER") == "1"

requires_docker = pytest.mark.skipif(
    not DOCKER_REQUIRED and not _has_docker(),
    reason="Docker yok; integration testleri atlaniyor.",
)

# `quay.io/minio/minio` 2025-10'dan beri anonim cekilemiyor (BUG-DEPLOY-1).
# Onbellekte kalmis kopyasi olan makineler onu kullanmaya devam edebilir;
# yoksa compose'un kullandigi imaj (tek kaynak) cekilir.
LEGACY_MINIO_IMAGE = "quay.io/minio/minio:RELEASE.2024-12-18T13-15-44Z"


def compose_minio_image() -> str:
    """infra/docker-compose.yml'deki MinIO imaji (MINIO_IMAGE varsayilani)."""
    import re
    from pathlib import Path

    compose = Path(__file__).resolve().parents[2] / "infra" / "docker-compose.yml"
    match = re.search(r"\$\{MINIO_IMAGE:-([^}]+)\}", compose.read_text(encoding="utf-8"))
    assert match, "infra/docker-compose.yml'de MINIO_IMAGE varsayilani bulunamadi"
    return match.group(1)


def _image_present(image: str) -> bool:
    import subprocess

    try:
        return (
            subprocess.run(
                ["docker", "image", "inspect", image],  # noqa: S607
                capture_output=True,
                timeout=15,
                check=False,
            ).returncode
            == 0
        )
    except Exception:
        return False


def minio_test_image() -> str:
    explicit = os.environ.get("AKORT_TEST_MINIO_IMAGE")
    if explicit:
        return explicit
    preferred = compose_minio_image()
    for candidate in (preferred, LEGACY_MINIO_IMAGE):
        if _image_present(candidate):
            return candidate
    return preferred


@pytest.fixture(scope="session")
def event_loop() -> Iterator[asyncio.AbstractEventLoop]:
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session")
def services() -> Iterator[dict[str, str]]:
    """PostgreSQL, Redis ve MinIO baglanti bilgileri."""
    override = {
        "database_url": os.environ.get("AKORT_TEST_DATABASE_URL"),
        "redis_host": os.environ.get("AKORT_TEST_REDIS_HOST"),
        "redis_port": os.environ.get("AKORT_TEST_REDIS_PORT"),
        "s3_endpoint": os.environ.get("AKORT_TEST_S3_ENDPOINT"),
        "s3_user": os.environ.get("AKORT_TEST_S3_USER", "minioadmin"),
        "s3_password": os.environ.get("AKORT_TEST_S3_PASSWORD", "minioadmin"),
    }
    if override["database_url"] and override["redis_host"] and override["s3_endpoint"]:
        yield {k: str(v) for k, v in override.items()}
        return

    if not _has_docker():
        if DOCKER_REQUIRED:
            pytest.fail("AKORT_TEST_REQUIRE_DOCKER=1 ama Docker'a ulasilamiyor.", pytrace=False)
        pytest.skip("Docker yok ve AKORT_TEST_* degiskenleri tanimli degil.")

    from testcontainers.minio import MinioContainer
    from testcontainers.postgres import PostgresContainer
    from testcontainers.redis import RedisContainer

    with (
        # pgvector kurulu image: retrieval degerlendirmesi vektor kolonu
        # kullanir (ADR-0012). Uretimdeki image ile ayni olmali.
        PostgresContainer("pgvector/pgvector:pg16") as postgres,
        RedisContainer("valkey/valkey:8.1-alpine") as redis,
        MinioContainer(minio_test_image()) as minio,
    ):
        yield {
            "database_url": postgres.get_connection_url().replace(
                "postgresql+psycopg2", "postgresql+asyncpg"
            ),
            "redis_host": redis.get_container_host_ip(),
            "redis_port": str(redis.get_exposed_port(6379)),
            "s3_endpoint": f"http://{minio.get_config()['endpoint']}",
            "s3_user": minio.access_key,
            "s3_password": minio.secret_key,
        }


@pytest.fixture(scope="session", autouse=True)
def configure_settings(services: dict[str, str]) -> Iterator[None]:
    """Ayarlari test servislerine yonlendirir (import'lardan once)."""
    from app.core.config import settings
    from pydantic import SecretStr

    settings.database_url_override = services["database_url"]
    settings.redis_host = services["redis_host"]
    settings.redis_port = int(services["redis_port"])
    # Test Redis'i parolasizdir; depodaki .env'in REDIS_PASSWORD'u uygulanmaz.
    settings.redis_password = SecretStr("")
    settings.s3_endpoint = services["s3_endpoint"]
    settings.s3_public_endpoint = services["s3_endpoint"]
    settings.minio_root_user = services["s3_user"]
    settings.minio_root_password = SecretStr(services["s3_password"])
    settings.compute_provider = "mock"
    settings.environment = "test"
    # Testler bilinen parolali demo hesaplarla (researcher@, viewer@) girer.
    settings.seed_demo_users = True
    settings.mlflow_tracking_uri = ""  # MLflow istege bagli (ADR-0019); testlerde kapali
    settings.platform_api_url = "http://127.0.0.1:1"
    yield


@pytest.fixture(scope="session", autouse=True)
def migrate(configure_settings: None) -> Iterator[None]:
    """Semayi Alembic ile olusturur (create_all KULLANILMAZ - Bolum 0.2)."""
    import subprocess
    import sys
    from pathlib import Path

    from app.core.config import settings

    backend_root = Path(__file__).resolve().parents[1]
    environment = {
        **os.environ,
        "DATABASE_URL_OVERRIDE": settings.database_url,
        "PYTHONPATH": str(backend_root),
    }
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=backend_root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    yield


@pytest.fixture(scope="session", autouse=True)
async def buckets(migrate: None) -> AsyncIterator[None]:
    from app.services.storage import ensure_buckets

    await ensure_buckets()
    yield


@pytest.fixture
async def session() -> AsyncIterator[Any]:
    from app.db.session import get_sessionmaker

    async with get_sessionmaker()() as db_session:
        yield db_session
        await db_session.rollback()


@pytest.fixture(scope="session")
async def seeded(buckets: None) -> dict[str, Any]:
    """Roller, organizasyon, kullanicilar, sablonlar ve base model katalogu."""
    from app.db.session import session_scope
    from app.models.identity import User
    from app.seed.core import (
        seed_compute,
        seed_organization,
        seed_project,
        seed_roles,
        seed_users,
    )
    from app.seed.models_catalog import seed_base_models
    from app.seed.templates import seed_templates
    from sqlalchemy import select

    async with session_scope() as db_session:
        roles = await seed_roles(db_session)
        org = await seed_organization(db_session)
        admin = await seed_users(db_session, roles)
        project = await seed_project(db_session, org, admin)
        await seed_compute(db_session)
        await seed_base_models(db_session)
        await seed_templates(db_session)
        admin_id = admin.id
        project_id = project.id

    async with session_scope() as db_session:
        researcher = (
            await db_session.execute(select(User).where(User.email == "researcher@example.com"))
        ).scalar_one()
        viewer = (
            await db_session.execute(select(User).where(User.email == "viewer@example.com"))
        ).scalar_one()
        base_model = (
            (
                await db_session.execute(
                    select(
                        __import__(
                            "app.models.model", fromlist=["BaseModelCatalog"]
                        ).BaseModelCatalog
                    )
                )
            )
            .scalars()
            .first()
        )
        return {
            "admin_id": admin_id,
            "project_id": project_id,
            "researcher_id": researcher.id,
            "viewer_id": viewer.id,
            "base_model_id": base_model.id if base_model else None,
        }


@pytest.fixture(scope="session")
def asgi_app(seeded: dict[str, Any]) -> Any:
    """Oturum boyunca tek uygulama nesnesi.

    `create_app()` 500'u askin rotayi ve pydantic dogrulayicilarini kurar: yerelde
    ~0,4 s, GitHub runner'inda ~2 s. Her testte yeniden kurmak backend CI'ini 30
    dakikayi asirdi. Uygulamanin kendisi durumsuzdur (durum DB, Valkey ve modul
    duzeyindedir); acilis/kapanis (lifespan) yine her testte ayrica calisir.
    """
    from app.main import create_app

    from . import api_hits

    app = create_app()
    # Uc kapsama olcumu (AKORT_API_HITS): istek basina rota sablonu kaydedilir.
    if api_hits.enabled():
        app.add_middleware(api_hits.RouteRecorder)
    return app


@pytest.fixture
async def client(asgi_app: Any) -> AsyncIterator[Any]:
    """HTTP istemcisi (ASGI transport; gercek ag kullanilmaz)."""
    import httpx
    from asgi_lifespan import LifespanManager

    app = asgi_app
    async with LifespanManager(app, startup_timeout=60):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http_client:
            yield http_client


async def login(client: Any, email: str, password: str) -> dict[str, str]:
    response = await client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert response.status_code == 200, response.text
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
async def admin_headers(client: Any) -> dict[str, str]:
    from app.core.config import settings

    return await login(
        client, settings.seed_admin_email, settings.seed_admin_password.get_secret_value()
    )


@pytest.fixture
async def researcher_headers(client: Any) -> dict[str, str]:
    return await login(client, "researcher@example.com", "researcher12345")


@pytest.fixture
async def viewer_headers(client: Any) -> dict[str, str]:
    return await login(client, "viewer@example.com", "viewer12345")


@pytest.fixture
def unique_name() -> str:
    return f"test-{uuid.uuid4().hex[:8]}"


def _free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="session")
def live_server(buckets: None) -> Iterator[str]:
    """Gercek HTTP sunucusu.

    Mock runner, gercek konteynerle AYNI sozlesmeyi kullanir ve olaylari
    `POST /internal/runs/{run_id}/events` uzerinden gonderir; bu yuzden
    testlerde de gercek bir sunucu gerekir.
    """
    import threading
    import time

    import uvicorn
    from app.core.config import settings
    from app.main import create_app

    port = _free_port()
    # `loop="asyncio"`: uvicorn[standard] uvloop'u da kurar ve varsayilan
    # ayarla `uvloop.install()` cagirarak SURECIN GENELINDE olay dongusu
    # politikasini degistirir. Politika uvloop'a gectiginde pytest-asyncio'nun
    # `asyncio.get_event_loop()` cagrisi "no current event loop" ile duser ve
    # bu fixture'dan SONRA kosan her async test, alakasiz dosyalarda bile
    # kirilir. Sunucu ayri bir thread'de kosuyor; burada uvloop'un hiz
    # kazanimina ihtiyac yok.
    config = uvicorn.Config(
        create_app(),
        host="127.0.0.1",
        port=port,
        log_level="warning",
        lifespan="on",
        loop="asyncio",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(150):
        if server.started:
            break
        time.sleep(0.1)
    assert server.started, "Test sunucusu baslamadi"

    previous = settings.platform_api_url
    settings.platform_api_url = f"http://127.0.0.1:{port}"
    yield settings.platform_api_url
    settings.platform_api_url = previous
    server.should_exit = True
    thread.join(timeout=10)
