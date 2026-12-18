"""Buckets are created at API startup; there is no `minio-init` container.

`minio-init` was a one-shot `mc` container; `quay.io/minio/mc` can no longer
be pulled. Bucket creation moved to API startup (in the background, with
retries); an unreachable S3 does not stop startup, it is logged.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

import pytest

from .conftest import requires_docker

REPO = Path(__file__).resolve().parents[2]


# --- startup (unit) -----------------------------------------------------------


async def test_the_api_lifespan_creates_the_buckets(monkeypatch: pytest.MonkeyPatch) -> None:
    from app import main
    from app.core import telemetry
    from app.services import orphan, storage

    calls: list[str] = []

    async def fake_ensure() -> None:
        calls.append("ensure_buckets")

    async def no_sweep() -> int:
        return 0

    async def noop() -> None:
        return None

    monkeypatch.setattr(storage, "ensure_buckets", fake_ensure)
    monkeypatch.setattr(orphan, "sweep_orphaned_jobs", no_sweep)
    # The shared test engine and connections must not be closed.
    monkeypatch.setattr(main, "dispose_engine", noop)
    monkeypatch.setattr(main, "close_connections", noop)
    monkeypatch.setattr(telemetry, "shutdown", lambda: None)

    app = main.FastAPI()
    async with main.lifespan(app):
        assert await asyncio.wait_for(app.state.buckets_task, timeout=5) is True
    assert calls == ["ensure_buckets"]


async def test_startup_keeps_trying_until_storage_is_up(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services import storage

    attempts: list[int] = []

    async def flaky() -> None:
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("MinIO henuz ayakta degil")

    monkeypatch.setattr(storage, "ensure_buckets", flaky)
    assert await storage.ensure_buckets_with_retry(attempts=5, base_delay=0.01) is True
    assert len(attempts) == 3


async def test_unreachable_storage_is_logged_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services import storage

    async def down() -> None:
        raise ConnectionError("baglanti reddedildi")

    errors: list[dict[str, Any]] = []
    monkeypatch.setattr(storage, "ensure_buckets", down)
    monkeypatch.setattr(
        storage.log, "error", lambda event, **fields: errors.append({"event": event, **fields})
    )
    assert await storage.ensure_buckets_with_retry(attempts=3, base_delay=0.01) is False
    assert errors and errors[0]["event"] == "s3.buckets_unavailable"
    assert "baglanti reddedildi" in errors[0]["error"]


async def test_a_slow_start_does_not_block_serving(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bucket attempt runs in the background: lifespan yields at once, cancelled on shutdown."""
    from app import main
    from app.core import telemetry
    from app.services import orphan, storage

    started = asyncio.Event()

    async def hangs() -> None:
        started.set()
        await asyncio.sleep(3600)

    async def no_sweep() -> int:
        return 0

    async def noop() -> None:
        return None

    monkeypatch.setattr(storage, "ensure_buckets", hangs)
    monkeypatch.setattr(orphan, "sweep_orphaned_jobs", no_sweep)
    monkeypatch.setattr(main, "dispose_engine", noop)
    monkeypatch.setattr(main, "close_connections", noop)
    monkeypatch.setattr(telemetry, "shutdown", lambda: None)

    app = main.FastAPI()
    async with asyncio.timeout(5):
        async with main.lifespan(app):
            await started.wait()
        assert app.state.buckets_task.cancelled()


# --- real MinIO (testcontainers) ------------------------------------------------


@pytest.mark.integration
@requires_docker
async def test_missing_buckets_are_created_idempotently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import settings
    from app.services import storage

    token = uuid.uuid4().hex[:8]
    names = {
        "s3_bucket_datasets": f"ds-{token}",
        "s3_bucket_artifacts": f"art-{token}",
        "s3_bucket_exports": f"exp-{token}",
        "s3_bucket_cache": f"cache-{token}",
    }
    for field, name in names.items():
        monkeypatch.setattr(settings, field, name)

    async with storage.s3_client() as client:
        before = {b["Name"] for b in (await client.list_buckets())["Buckets"]}
    assert not set(names.values()) & before

    # The API and the CPU worker can start at once: the side that loses the race does not fail.
    await asyncio.gather(storage.ensure_buckets(), storage.ensure_buckets())
    await storage.ensure_buckets()

    async with storage.s3_client() as client:
        after = {b["Name"] for b in (await client.list_buckets())["Buckets"]}
        assert set(names.values()) <= after
        for name in names.values():
            await client.delete_bucket(Bucket=name)


# --- compose ---------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker CLI yok")
def test_compose_has_no_init_container_and_waits_for_healthy_storage() -> None:
    env = {k: v for k, v in os.environ.items() if k != "COMPOSE_PROJECT_NAME"}
    env["SECRET_KEY"] = "test"
    env["REDIS_PASSWORD"] = "test"
    result = subprocess.run(
        ["docker", "compose", "-f", "infra/docker-compose.yml", "config", "--format", "json"],  # noqa: S607
        cwd=REPO,
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    services = json.loads(result.stdout)["services"]
    assert "minio-init" not in services
    # MLflow is optional (`mlflow` profile); the default config has only the API.
    for name in ("api",):
        depends = services[name]["depends_on"]
        assert depends["minio"]["condition"] == "service_healthy", name
        assert "minio-init" not in depends
    assert not (REPO / "infra/minio/init-buckets.sh").exists()
