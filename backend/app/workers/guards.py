"""Worker baslangic kontrolleri."""

from __future__ import annotations

from pathlib import Path

from app.core.config import settings
from app.core.logging import get_logger

log = get_logger("worker.guard")


HOST_PROVIDER_HINT = (
    "Konteyner worker'larini durdurun (make up-hostworker) ve worker'i "
    "host uzerinde calistirin: make worker-host"
)


def host_provider_misconfigured() -> bool:
    """`local-process` secili ama worker konteyner icinde mi?

    Bu kombinasyonda her job launch aninda duser: saglayici konteyner
    icinde calismayi acikca reddeder.
    """
    return settings.compute_provider == "local-process" and Path("/.dockerenv").exists()


DOCKER_ACCESS_HINT = (
    "Worker Docker'a `docker-proxy` hizmeti uzerinden erisir (DOCKER_HOST="
    "tcp://docker-proxy:2375). Vekilin calistigini dogrulayin: "
    "./scripts/compose.sh ps docker-proxy; calismiyorsa ./scripts/compose.sh "
    "up -d docker-proxy worker-gpu worker-cpu. Host'ta calisan worker "
    "(make worker-host) soketi dogrudan kullanir; Linux'ta kullanicinin docker "
    "grubunda olmasi gerekir."
)


def docker_access_error() -> str | None:
    """`local-docker` seciliyse Docker daemon'ina erisilebiliyor mu.

    Erisilemiyorsa nedeni doner. BUG-DEPLOY-4: compose'ta `group_add` yokken
    worker Linux'ta soketi acamiyor, bu da ancak ilk egitim launch aninda
    `PermissionError` olarak gorunuyordu.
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
    """Docker'a erisilemiyorsa ILK ISTEN ONCE soyler. Erisilebiliyorsa True."""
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
    """Yanlis kurulumu ILK ISTEN ONCE soyler.

    Uyari olmadan kullanici once egitimi kuyruga alir, bekler, sonra
    hatayi gorur; baslangicta soylemek o turu kisaltir.
    """
    if not host_provider_misconfigured():
        return
    log.error(
        "worker.provider_requires_host",
        queue=queue,
        provider=settings.compute_provider,
        hint=HOST_PROVIDER_HINT,
    )
