"""What the job and the worker do when a container cannot start (M4, launch error).

- BUG-DEPLOY-4: a worker that cannot reach the Docker socket says so BEFORE THE FIRST
  JOB, with the cause and the fix.
- If a training container cannot start (no image, allowlist, socket, memory
  gate) the job does NOT HANG in `preparing`: it becomes `failed` + `infrastructure`.
"""

from __future__ import annotations

import types
from typing import Any

import pytest
from app.core.config import settings

from .conftest import requires_docker


def test_socket_check_is_skipped_for_other_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.workers import guards

    monkeypatch.setattr(settings, "compute_provider", "mock")
    assert guards.docker_access_error() is None


def test_an_unreadable_socket_is_reported_with_the_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    import docker
    from app.workers import guards

    def denied(**_: Any) -> Any:
        raise PermissionError(13, "Permission denied: '/var/run/docker.sock'")

    monkeypatch.setattr(settings, "compute_provider", "local-docker")
    monkeypatch.setattr(docker, "from_env", denied)
    error = guards.docker_access_error()
    assert error is not None and "Permission denied" in error

    logged: list[dict[str, Any]] = []
    monkeypatch.setattr(
        guards.log, "error", lambda event, **fields: logged.append({"event": event, **fields})
    )
    assert guards.warn_if_docker_unreachable("gpu") is False
    assert logged[0]["event"] == "worker.docker_unreachable"
    assert "docker-proxy" in logged[0]["hint"]


def test_a_reachable_daemon_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    import docker
    from app.workers import guards

    closed: list[bool] = []
    client = types.SimpleNamespace(ping=lambda: True, close=lambda: closed.append(True))
    monkeypatch.setattr(settings, "compute_provider", "local-docker")
    monkeypatch.setattr(docker, "from_env", lambda **_: client)
    assert guards.warn_if_docker_unreachable("cpu") is True
    assert closed == [True]


def test_both_workers_check_the_socket_at_startup() -> None:
    import inspect

    from app.workers import cpu_worker, gpu_worker

    for module in (gpu_worker, cpu_worker):
        assert "warn_if_docker_unreachable" in inspect.getsource(module.startup), module.__name__


@pytest.mark.integration
@requires_docker
async def test_a_launch_failure_fails_the_job_instead_of_leaving_it_preparing(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    from app.compute.mock import MockProvider
    from app.workers import runner

    from .test_api_training import _create_job, _ready_dataset

    class CannotLaunch(MockProvider):
        async def launch(self, spec: Any) -> Any:
            raise RuntimeError("Image not found on this machine: akort/training-llm-sft-lora:1")

    monkeypatch.setattr(runner, "get_provider", lambda: CannotLaunch())
    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    job = await _create_job(
        client, researcher_headers, project_id, version_id, str(seeded["base_model_id"])
    )

    outcome = await runner.run_training_job({}, job["id"])

    assert outcome == {"status": "failed", "stage": "launch"}
    detail = (
        await client.get(f"/api/v1/training/jobs/{job['id']}", headers=researcher_headers)
    ).json()
    assert detail["status"] == "failed"
    assert detail["error_code"] == "infrastructure"
    assert "Image not found on this machine" in detail["error_message"]
