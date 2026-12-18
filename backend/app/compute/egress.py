"""`allow_egress=false`: internet egress of the job process (BUG-DEPLOY-17).

`allow_egress` used to be only a container LABEL; nothing was enforced at the
network level. Now:

- local-docker: the job runs on an `internal: true` Docker network
  (`TRAINING_ISOLATED_NETWORK`, `isolated` in compose). That network holds only the
  services the job needs (MinIO, MLflow, the API for event reporting); it has no
  default gateway, so there is no internet egress. If the network is missing or
  not internal, the job is NOT STARTED (safe side).
- local-process (macOS host worker): network-level isolation is NOT POSSIBLE. The
  process is put into Hugging Face offline mode and the preflight says so plainly.

On both providers model download is off: the model must be in the shared HF
cache. The preflight says so before the job is queued (`preflight_findings`).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Literal

# With these variables the Hugging Face libraries make NO network requests; models and
# data are read only from the local cache. A model missing from the cache fails with a
# clear "offline mode" error (no connection timeout to wait for).
OFFLINE_ENV: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
}

PROCESS_NOT_ENFORCED_MESSAGE = (
    "This provider cannot restrict the network at the network level; only Hugging Face "
    "offline mode is enabled."
)


class IsolatedNetworkError(RuntimeError):
    """No safe network for an egress-disabled job; the job is not started."""


def offline_environment(allow_egress: bool) -> dict[str, str]:
    return {} if allow_egress else dict(OFFLINE_ENV)


def require_isolated_network(client: Any, name: str) -> None:
    """Does the network exist and is it `internal: true`? If not, the job is NOT STARTED.

    The worker does NOT CREATE the network: a network not attached to MinIO/MLflow/API
    cuts internet egress but also cuts the job off from the platform; the error would
    come much later and misleadingly, as "could not connect to S3".
    """
    import docker.errors

    try:
        network = client.networks.get(name)
    except docker.errors.NotFound as exc:
        raise IsolatedNetworkError(
            f"No isolated network for an egress-disabled job: {name} "
            "(TRAINING_ISOLATED_NETWORK). Compose creates it (infra/docker-compose.yml, "
            "`isolated`, internal: true): restart the stack with the current compose "
            "file (make up / make up-gpu)."
        ) from exc
    attrs = getattr(network, "attrs", None) or {}
    if attrs.get("Internal") is not True:
        raise IsolatedNetworkError(
            f"The {name} network is NOT internal; egress cannot be blocked and the job was "
            "not started. Recreate the network with `internal: true` (docker network rm + "
            "make up)."
        )


# Services that must NOT be attached to the network of an egress-ENABLED job (compose
# service names). Database and queue: if code in the job container (trust_remote_code,
# pickle weights) reaches them, it can write jobs to the queue or read the data.
FORBIDDEN_ON_EGRESS = ("postgres", "redis")


def require_egress_network(client: Any, name: str) -> None:
    """Does the egress-enabled job network exist, with the database/queue kept off it?

    These jobs used to attach to the worker's own network (`akort_internal`);
    Postgres and password-less Redis were there. If the network is misconfigured (the
    old TRAINING_NETWORK), the job is NOT STARTED.
    """
    import docker.errors

    try:
        client.networks.get(name)
    except docker.errors.NotFound as exc:
        raise IsolatedNetworkError(
            f"No network for an egress-enabled job: {name} (TRAINING_NETWORK). Compose "
            "creates it (infra/docker-compose.yml, `egress`): restart the stack with the "
            "current compose file (make up)."
        ) from exc
    for service in FORBIDDEN_ON_EGRESS:
        attached = client.containers.list(
            filters={"network": name, "label": f"com.docker.compose.service={service}"}
        )
        if attached:
            raise IsolatedNetworkError(
                f"{service} is attached to the {name} network; the job container could reach "
                "the database or the queue, so it was not started. Set TRAINING_NETWORK to "
                "the `egress` network from compose (akort_egress)."
            )


# --- Preflight -----------------------------------------------------------------


@dataclasses.dataclass(slots=True)
class EgressFinding:
    code: str
    severity: Literal["error", "warning"]
    message: str
    field: str | None = None
    detail: dict[str, Any] = dataclasses.field(default_factory=dict)


def hf_cache_model_dir(hf_home: str | Path, repo_id: str) -> Path:
    """Directory of a model in the HF hub cache (`hub/models--org--name`)."""
    return Path(hf_home) / "hub" / f"models--{repo_id.replace('/', '--')}"


def model_cached(hf_home: str | Path, repo_id: str) -> bool | None:
    """Is the model in the shared cache? None: this process CANNOT SEE the cache.

    If the cache root (HF_HOME) does not exist in this process, no verdict is given; if
    it exists and holds no populated snapshot of the model, the model is ABSENT.
    """
    root = Path(hf_home)
    try:
        if not root.is_dir():
            return None
        snapshots = hf_cache_model_dir(root, repo_id) / "snapshots"
        if not snapshots.is_dir():
            return False
        return any(entry.is_dir() and any(entry.iterdir()) for entry in snapshots.iterdir())
    except OSError:
        return None


def preflight_findings(
    *,
    provider: str,
    allow_egress: bool,
    hf_home: str,
    shared_cache: str,
    model_ref: str | None,
    local_path: str | None = None,
) -> list[EgressFinding]:
    """Can the job run with egress disabled? If it cannot, say so EARLY.

    Makes blocking file system calls; async code runs it in a worker thread.
    """
    if allow_egress:
        return []
    if provider == "local-process":
        return [
            EgressFinding(
                code="egress_not_enforced",
                severity="warning",
                message=(
                    f"{PROCESS_NOT_ENFORCED_MESSAGE} If the model is not in the host's HF "
                    "cache (HOST_WORKSPACE_ROOT/hf-cache), the job fails at the download step."
                ),
                detail={"provider": provider, "offline_env": sorted(OFFLINE_ENV)},
            )
        ]
    if provider != "local-docker" or not model_ref or local_path:
        # A model at a local path is not downloaded; a template that takes no model
        # (tabular) has no cache question.
        return []
    if not shared_cache.strip():
        return [
            EgressFinding(
                code="egress_model_cache_missing",
                severity="error",
                message=(
                    "Network egress is off (ALLOW_TRAINING_EGRESS=false) and no shared HF "
                    "cache is configured (TRAINING_HF_CACHE_VOLUME); the model cannot be "
                    "downloaded."
                ),
                field="base_model_id",
                detail={"model": model_ref},
            )
        ]
    cached = model_cached(hf_home, model_ref)
    if cached is False:
        return [
            EgressFinding(
                code="egress_model_not_cached",
                severity="error",
                message=(
                    f"Network egress is off and model '{model_ref}' is not in the shared HF "
                    "cache; the job will fail at the model download step. Put the model in "
                    "the cache or set ALLOW_TRAINING_EGRESS=true."
                ),
                field="base_model_id",
                detail={"model": model_ref, "hf_home": hf_home},
            )
        ]
    if cached is None:
        return [
            EgressFinding(
                code="egress_model_cache_unknown",
                severity="warning",
                message=(
                    f"Network egress is off; this server could not check whether model "
                    f"'{model_ref}' is in the shared HF cache (HF_HOME={hf_home} is not "
                    "readable). If the model is not cached, the job fails at the download step."
                ),
                field="base_model_id",
                detail={"model": model_ref, "hf_home": hf_home},
            )
        ]
    return []
