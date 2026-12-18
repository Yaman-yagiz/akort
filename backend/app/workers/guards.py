"""Worker startup checks."""

from __future__ import annotations

from pathlib import Path

from app.core.config import settings
from app.core.logging import get_logger

log = get_logger("worker.guard")


HOST_PROVIDER_HINT = (
    "Stop the container workers (make up-hostworker) and run the worker "
    "on the host: make worker-host"
)


def host_provider_misconfigured() -> bool:
    """Is `local-process` selected while the worker runs inside a container?

    With this combination every job fails at launch: the provider explicitly
    refuses to run inside a container.
    """
    return settings.compute_provider == "local-process" and Path("/.dockerenv").exists()


DOCKER_ACCESS_HINT = (
    "The worker reaches Docker through the `docker-proxy` service (DOCKER_HOST="
    "tcp://docker-proxy:2375). Check that the proxy is running: "
    "./scripts/compose.sh ps docker-proxy; if it is not, ./scripts/compose.sh "
    "up -d docker-proxy worker-gpu worker-cpu. A worker running on the host "
    "(make worker-host) uses the socket directly; on Linux the user must be in the "
    "docker group."
)


def docker_access_error() -> str | None:
    """If `local-docker` is selected, is the Docker daemon reachable?

    If not, returns the reason. BUG-DEPLOY-4: without `group_add` in compose the
    worker on Linux could not open the socket, and this only showed up as a
    `PermissionError` at the first training launch.
    """
    if settings.compute_provider != "local-docker":
        return None
    try:
        import docker

        client = docker.from_env(timeout=10)
        try:
            client.ping()
        finally:
            client.close()
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"[:300]
    return None


def warn_if_docker_unreachable(queue: str) -> bool:
    """Says so BEFORE THE FIRST JOB if Docker is unreachable. True if reachable."""
    error = docker_access_error()
    if error is None:
        return True
    log.error(
        "worker.docker_unreachable",
        queue=queue,
        provider=settings.compute_provider,
        error=error,
        hint=DOCKER_ACCESS_HINT,
    )
    return False


def warn_if_provider_requires_host(queue: str) -> None:
    """Reports a wrong setup BEFORE THE FIRST JOB.

    Without a warning the user first queues training, waits, then sees the
    error; saying it at startup shortens that round trip.
    """
    if not host_provider_misconfigured():
        return
    log.error(
        "worker.provider_requires_host",
        queue=queue,
        provider=settings.compute_provider,
        hint=HOST_PROVIDER_HINT,
    )
