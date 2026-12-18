"""`local-docker` ComputeProvider.

Runs the training container on the local Docker daemon. The Docker socket is
mounted ONLY into the worker container; the API container has no Docker access.

Security: the container command does not come from the user. `image_ref` and
`entrypoint` are read from the template registry versioned in the repo and validated
here against an allowlist. The image is NEVER pulled: the names on the allowlist
are local tags (built here, or pulled by the install from the project's release
registry and retagged: scripts/images.sh), and an image with the same name in a
registry may belong to someone else.

Docker-out-of-Docker: the worker is itself a container and writes the job directory
to its own file system; the daemon that starts the training container, however, sees
the HOST file system. If the bind path differs between the two sides, the daemon
silently mounts an EMPTY, root-owned directory (BUG-DEPLOY-2). How the job directory
is mounted is explained in `_workspace_mounts`.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from collections import deque
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any

from app.compute import egress
from app.compute.base import (
    CANCEL_CRASH_MESSAGE,
    CANCEL_SIGNAL_MESSAGE,
    EXIT_CANCELLED,
    EXIT_CODE_TO_ERROR,
    EXIT_SUCCESS,
    ComputeProvider,
    GpuSample,
    LaunchResult,
    LineAssembler,
    NodeInfo,
    RunOutcome,
    RunSpec,
    Workload,
    cancel_signal_reason,
)
from app.core import build_info
from app.core.config import settings
from app.core.logging import get_logger
from app.services import gpu_devices, nvml_telemetry, scoped_credentials, training_backend
from app.services.credentials import hf_token_for

log = get_logger(__name__)

# Long requests to Docker are re-established now and then. The worker reaches Docker
# through a socket proxy (docker-proxy, HAProxy `timeout client/server 10m`): a
# request with no data flowing is cut at the 10th minute. Live (2026-10-09): during a
# reranker training run over 10 minutes, `container.wait` broke with "Response ended
# prematurely" and the running job was counted as `orphaned`.
WAIT_POLL_SECONDS = 240
# If the log stream breaks (while the container is still running), it reconnects from a
# little before the last line; overlapping lines are compared with the last lines and skipped.
LOG_RECONNECT_OVERLAP_SECONDS = 2.0
LOG_DEDUPE_LINES = 200
LOG_RECONNECT_PAUSE_SECONDS = 1.0

CONTAINER_WORKSPACE = "/workspace"
# Location of the shared HF cache in the training container.
CONTAINER_HF_HOME = "/cache/hf"
# Without a shared cache: the run's own job directory (writable by uid 1000).
RUN_LOCAL_HF_HOME = f"{CONTAINER_WORKSPACE}/cache/hf"

# The named volume subdirectory (VolumeOptions.Subpath) arrived with Docker Engine 26 / API
# 1.45. An older daemon silently IGNORES the field and mounts the WHOLE volume:
# training cannot find `/workspace/config.json` and, worse, sees other runs'
# directories. That is why the version is checked at launch.
MIN_SUBPATH_API_VERSION = (1, 45)

# Poll interval of the memory gate (s).
MEMORY_POLL_SECONDS = 5.0


class MemoryHeadroomError(RuntimeError):
    """Not enough free memory on the host to start a container."""


def allowed_images() -> set[str]:
    """The ONLY list of runnable images (M5, BUG-DEPLOY-5).

    Export images used to be written here by hand and two were missing: the
    Hugging Face Hub export and RAG indexing were rejected as "not on the
    allowlist". The list is now collected from the places that USE the image: the
    template registry, the export targets and RAG indexing.
    """
    from app.services.exports import EXPORT_IMAGES
    from app.templates import all_templates
    from app.workers.rag_runner import RAG_INDEX_IMAGE

    images = {t.image_ref for t in all_templates()}
    # Images of the Unsloth backend (same script, accelerated dependencies).
    images.update(training_backend.unsloth_images())
    images.update(EXPORT_IMAGES.values())
    images.add(RAG_INDEX_IMAGE)
    # Inference session (vLLM): the same build as export-vllm-check, a second tag.
    images.add(settings.inference_vllm_image)
    # Optional second engine (TensorRT-LLM).
    images.add(settings.inference_trtllm_image)
    # GGUF engine (llama.cpp; local models).
    images.add(settings.inference_llamacpp_image)
    return images


def _run_subpath(workspace_path: str) -> str:
    """Relative path of the job directory under `host_workspace_root`."""
    root = os.path.abspath(settings.host_workspace_root)
    relative = os.path.relpath(os.path.abspath(workspace_path), root)
    if relative in {".", ".."} or relative.startswith(".." + os.sep):
        raise ValueError(f"Job directory is not under {root}: {workspace_path}")
    return relative.replace(os.sep, "/")


def _hf_cache_mount() -> Any | None:
    """Model cache shared between runs (M3, BUG-DEPLOY-3).

    `training_hf_cache_volume` is a named volume name or an absolute host
    path. `HF_HOME=/cache/hf` used to be passed to the training container, but
    that path was NOT MOUNTED: uid 1000 could not create `/cache`, so model
    download failed with `PermissionError`.
    """
    from docker.types import Mount

    source = settings.training_hf_cache_volume.strip()
    if not source:
        return None
    if source.startswith("/"):
        return Mount(target=CONTAINER_HF_HOME, source=source, type="bind")
    return Mount(target=CONTAINER_HF_HOME, source=source, type="volume")


# Directory of the kernels the engines compile at run time (Dockerfile.trtllm and
# Dockerfile.vllm create this directory owned by uid 1000).
ENGINE_CACHE_DIR = "/cache/engine"
# Label saying the image carries the cache directory (uid 1000) (Dockerfile.vllm,
# Dockerfile.trtllm).
ENGINE_CACHE_LABEL = "org.akort.engine-cache"
# Images built before the rename (DaVinci -> Akort) carry the old label. They keep
# the cache until they are rebuilt.
LEGACY_ENGINE_CACHE_LABELS = ("org.davinci.engine-cache",)
TRTLLM_TEMPLATE = "inference-tensorrt-llm"
VLLM_TEMPLATE = "inference-vllm"
ENGINE_CACHE_TEMPLATES = frozenset({TRTLLM_TEMPLATE, VLLM_TEMPLATE})
# Where the compilers write while the cache is mounted (otherwise the $HOME tmpfs on
# the read-only root: every session compiles from scratch).
ENGINE_CACHE_ENV = {
    "VLLM_CACHE_ROOT": f"{ENGINE_CACHE_DIR}/vllm",
    "TRITON_CACHE_DIR": f"{ENGINE_CACHE_DIR}/triton",
    "TORCHINDUCTOR_CACHE_DIR": f"{ENGINE_CACHE_DIR}/inductor",
    "FLASHINFER_WORKSPACE_BASE": ENGINE_CACHE_DIR,
    # Kernels the CUDA driver compiles from PTX (default ~/.nv, tmpfs).
    "CUDA_CACHE_PATH": f"{ENGINE_CACHE_DIR}/nv",
    "CUDA_CACHE_MAXSIZE": str(4 * 2**30),
}


def _engine_cache_mounts(spec: RunSpec, image_labels: dict[str, str] | None) -> list[Any]:
    """A persistent kernel cache for the inference session; nothing for other jobs.

    The empty volume takes the ownership (uid 1000) of the directory in the image.
    Without the cache every session compiles again: TensorRT-LLM its FlashInfer
    kernels, vLLM its torch.compile and Triton kernels, the CUDA driver its PTX. Live
    (2026-10-14, Spark): a Qwen2.5-0.5B vLLM session was ready in 135 s with compilation;
    with torch.compile from the cache, 120 s (CUDA graph capture: 60 s of driver
    compilation); with a persistent driver cache as well, plain vLLM 114 -> 39 s.

    The volume is mounted only on an image whose label (`ENGINE_CACHE_LABEL`) says it
    carries the directory. On an old image without the directory Docker creates the
    new volume owned by root and the engine fails with `PermissionError` on its first
    compilation (live, 2026-10-15, Arch: a vLLM image built on 13 October). The session
    then opens without the cache; the cache comes once the image is rebuilt.
    """
    from docker.types import Mount

    volume = settings.inference_engine_cache_volume.strip()
    if spec.template_key not in ENGINE_CACHE_TEMPLATES or not volume:
        return []
    labels = image_labels or {}
    declared = {labels.get(key) for key in (ENGINE_CACHE_LABEL, *LEGACY_ENGINE_CACHE_LABELS)}
    if ENGINE_CACHE_DIR not in declared:
        log.warning(
            "local_docker.engine_cache_skipped",
            image=spec.image_ref,
            reason="the image has no engine cache directory; rebuild it (make build-export)",
        )
        return []
    return [Mount(target=ENGINE_CACHE_DIR, source=volume, type="volume")]


def _workspace_mounts(workspace_path: str) -> list[Any]:
    """Mounts for the job directory and (if any) the HF cache (M2, BUG-DEPLOY-2).

    Two modes:

    1. `training_workspace_volume` set (compose default): the worker writes the job
       directory into this named volume; the training container gets the run's
       subdirectory of the SAME volume (VolumeOptions.Subpath, Docker Engine >= 26).
       The container sees only its own run.
    2. Empty: `host_workspace_root` is at the same absolute path on the host too (the
       worker runs on the host, or is mounted at the same path with
       infra/docker-compose.datadir.yml). The path is bind-mounted directly. The Mount
       API is used: a source missing on the host is NOT SILENTLY created; launch fails
       with a clear error.
    """
    from docker.types import Mount

    volume = settings.training_workspace_volume.strip()
    if volume:
        mount = Mount(target=CONTAINER_WORKSPACE, source=volume, type="volume")
        # docker-py 7.1 does not know the Subpath parameter; the field goes straight to the API.
        mount["VolumeOptions"] = {"Subpath": _run_subpath(workspace_path)}
        mounts = [mount]
    else:
        mounts = [Mount(target=CONTAINER_WORKSPACE, source=workspace_path, type="bind")]
    cache = _hf_cache_mount()
    if cache is not None:
        mounts.append(cache)
    return mounts


def local_model_mounts() -> list[Any]:
    """Local model directories (GitHub #4): at the SAME path as on the host, read-only.

    The catalog's `local_path` is a host path; the API and workers see the directory at
    the same path (infra/docker-compose.localmodels.yml). When the job container sees
    it at the same path too, the path is valid everywhere. Read-only: training,
    sessions and evaluation cannot change the user's model. A directory that does not
    exist is not mounted (Docker would create it owned by root).
    """
    from docker.types import Mount

    mounts = []
    for raw in (settings.local_models_dir, settings.ollama_models_dir):
        path = (raw or "").strip()
        if path.startswith("/") and os.path.isdir(path):
            mounts.append(Mount(target=path, source=path, type="bind", read_only=True))
    return mounts


def _uses_subpath(mounts: list[Any]) -> bool:
    return any((mount.get("VolumeOptions") or {}).get("Subpath") for mount in mounts)


def _api_version_tuple(raw: Any) -> tuple[int, ...] | None:
    try:
        return tuple(int(part) for part in str(raw).split("."))
    except (TypeError, ValueError):
        return None


# All job images run as uid 1000 `trainer` (training/docker/ensure_trainer_user.sh).
TRAINER_UID = 1000
TRAINER_HOME = "/home/trainer"


def job_log_config() -> dict[str, Any]:
    """Log rotation of the job container: at most `job_log_max_size` x `job_log_max_file`.

    The daemon default (json-file, unlimited) piles up on disk the log of a long
    training run or of an inference session open for days. The runner reads the log as
    a stream and archives it; rotation does not touch that.
    """
    return {
        "type": "json-file",
        "config": {
            "max-size": settings.job_log_max_size,
            "max-file": str(settings.job_log_max_file),
        },
    }


def job_container_hardening() -> dict[str, Any]:
    """Docker options that narrow the escape surface of the job container (P7).

    - Private IPC: the container does not see the host's shared memory space (or other
      containers sharing it via host IPC); /dev/shm is `job_shm_size`.
    - All Linux capabilities are dropped. Images run without root; GPU
      access is a device mount, not a capability.
    - `no-new-privileges`: privileges cannot be escalated through setuid binaries.
    - Process/thread cap: a fork bomb cannot take down the host.
    - Read-only root: malicious code cannot write anything to the image or libraries;
      the writable places are the mounted job directory, the HF cache, /tmp and $HOME
      (tmpfs). The tmpfs mounts use `exec`: without `exec` Docker adds `noexec` on its
      own and Triton cannot load the module it compiled (~/.triton/cache/*.so). Live
      (Arch, RTX 4060): the vLLM session would not open, failing with "failed to map
      segment from shared object".
    """
    options: dict[str, Any] = {
        "ipc_mode": "private",
        "shm_size": settings.job_shm_size,
        "cap_drop": ["ALL"],
        "security_opt": ["no-new-privileges:true"],
        "pids_limit": settings.job_pids_limit,
    }
    if settings.job_read_only_rootfs:
        size = settings.job_tmpfs_size
        options["read_only"] = True
        options["tmpfs"] = {
            # The container's own /tmp (tmpfs); not a host directory.
            "/tmp": f"rw,exec,nosuid,nodev,size={size},mode=1777",  # noqa: S108
            TRAINER_HOME: (
                f"rw,exec,nosuid,nodev,size={size},uid={TRAINER_UID},gid={TRAINER_UID},mode=0755"
            ),
        }
    return options


def container_hf_home() -> str:
    """HF_HOME of the training container: the shared cache or the run directory."""
    return CONTAINER_HF_HOME if settings.training_hf_cache_volume.strip() else RUN_LOCAL_HF_HOME


def job_resource_env(
    spec: RunSpec, *, unified_memory: bool, cuda_fraction: float | None = None
) -> dict[str, str]:
    """Memory safety settings of the job container (training/common/memory_guard.py).

    On unified memory (DGX Spark) CUDA allocations are not counted in the cgroup; the
    limit is set in the process itself, through torch. If the setting is off (0) the
    cap variable is not passed and the script's behaviour does not change.

    `cuda_fraction`: the cap computed while inference sessions are open
    (`services/inference.job_memory_cap`); if not given, the cap from settings.
    """
    env: dict[str, str] = {
        "MTP_VLLM_GPU_MEMORY_UTILIZATION": f"{settings.vllm_gpu_memory_utilization:g}",
        "MTP_HOST_MEMORY_RESERVE_MB": str(settings.training_host_memory_reserve_mb),
        "MTP_UNIFIED_MEMORY": "1" if unified_memory else "0",
    }
    if settings.training_job_malloc_mmap_threshold > 0:
        # Large freed buffers are given back immediately (see the setting's comment).
        env["MALLOC_MMAP_THRESHOLD_"] = str(settings.training_job_malloc_mmap_threshold)
    if unified_memory:
        # hf_xet derives its download buffers from the machine's memory; on unified
        # memory the GPU job and the session get no cgroup limit, so the buffer is
        # sized for 128 GB. Live (2026-10-14, Spark): anon 10.6 GB while downloading
        # Qwen3-8B; with the setting, Qwen2.5-3B 4.8 -> 2.9 GB, same duration.
        env["HF_XET_DISABLE_MEMORY_DERIVED_DOWNLOAD_BUFFERS"] = "1"
    fraction = settings.training_cuda_memory_fraction if cuda_fraction is None else cuda_fraction
    if spec.gpu_required and fraction > 0:
        env["MTP_CUDA_MEMORY_FRACTION"] = f"{fraction:g}"
    return env


INFERENCE_TEMPLATE_PREFIX = "inference-"
# Host RAM of a vLLM session (cgroup anon + shmem): engine, compile jobs, CUDA
# graph capture. Measured (2026-10-13, RTX 4060, Qwen2.5-1.5B + LoRA): load
# peak 2958 MB, 2960 MB while running. If the automatic limit (free memory - margin)
# is below this, the engine is OOMKilled while loading; the session is not started.
VLLM_SESSION_HOST_MIN_MB = 3200
VLLM_IMAGE_PREFIX = "akort/inference-vllm"
# A vLLM-ready export opens and validates the model with the same engine, needing the
# same host RAM. Live (Arch, 2026-10-25, desktop open): free memory 3399 MB, automatic
# limit 2048 MB; validation failed for lack of memory. The rule covered only sessions.
VLLM_EXPORT_CHECK_IMAGE_PREFIX = "akort/export-vllm-check"


class HostMemoryTooLow(RuntimeError):
    """The session's host RAM need exceeds the automatic limit; container not started."""


def session_host_min_mb(spec: RunSpec) -> int | None:
    """Host RAM (MB) the session engine (or the vLLM-ready validation) asks for while
    loading; None if unknown.

    If the executor could compute it for the model it gives `host_memory_min_mb`
    (TensorRT-LLM first loads the weights into CPU memory); for vLLM a measured constant.
    """
    if spec.image_ref.startswith(VLLM_EXPORT_CHECK_IMAGE_PREFIX):
        return VLLM_SESSION_HOST_MIN_MB
    if not spec.template_key.startswith(INFERENCE_TEMPLATE_PREFIX):
        return None
    explicit = (spec.config or {}).get("host_memory_min_mb")
    if isinstance(explicit, int | float) and not isinstance(explicit, bool) and explicit > 0:
        return int(explicit)
    if spec.image_ref.startswith(VLLM_IMAGE_PREFIX):
        return VLLM_SESSION_HOST_MIN_MB
    return None


def assert_session_host_memory(
    spec: RunSpec, memory_limit: int | None, limit_source: str, available_mb: int | None
) -> None:
    """`HostMemoryTooLow` if the session engine cannot load under the automatic limit.

    A fixed limit (an admin's decision) and a disabled limit are not checked; training
    and pooling sessions are outside this rule.
    """
    required = session_host_min_mb(spec)
    if (
        memory_limit is None
        or limit_source != "otomatik"
        or required is None
        or memory_limit >= required
    ):
        return
    if spec.template_key == TRTLLM_TEMPLATE:
        subject = "The TensorRT-LLM session"
    elif spec.image_ref.startswith(VLLM_EXPORT_CHECK_IMAGE_PREFIX):
        subject = "The vLLM-ready check"
    else:
        subject = "The vLLM session"
    raise HostMemoryTooLow(
        f"{subject} needs ~{required} MB host RAM; free memory available to the job "
        f"is {memory_limit} MB (free {available_mb} MB, headroom "
        f"{settings.training_job_memory_headroom_mb} MB). Close other applications and "
        "try again, or set a fixed limit with TRAINING_JOB_MEMORY_LIMIT_MB."
    )


# Margin added on top of the reservation for the CUDA cap: the estimate does not cover
# every case (Spark, 2026-10-14: the peak measured at packed 32k tokens was 1.25x it).
RESERVATION_CAP_HEADROOM = 1.3
# The training script raises any cap below this up to this value (memory_guard
# MIN_FRACTION); the cap the platform records should match what the script applies.
RESERVATION_CAP_FLOOR = 0.05


async def reserved_cuda_fraction(spec: RunSpec, *, unified_memory: bool) -> float | None:
    """CUDA cap of this job: open sessions and (with multiple slots) its own reservation.

    A session holds a share of memory PERMANENTLY; the next job starts with that much
    less memory and is rejected with the reason if there is no room. If the memory
    ledger is active (more than one job at a time), the job gets a cap a little above
    its own reservation: a job that exceeds its estimate is the only one to fail with
    OOM and does not eat its neighbours' memory. If neither applies, None (the cap from
    settings).
    """
    if not spec.gpu_required or spec.template_key.startswith(INFERENCE_TEMPLATE_PREFIX):
        return None
    from app.db.session import session_scope
    from app.services import admission, inference

    async with session_scope() as session:
        # Session shares and the reservation relative to the memory of the job's own card.
        reserved = await inference.resident_fraction(session, device_index=spec.device_index)
        total_mb = (
            await admission.device_total_mb(session, spec.device_index)
            if spec.memory_reservation_mb
            else 0
        )
    caps: list[float] = []
    if reserved > 0:
        session_cap = inference.job_memory_cap(
            settings.training_cuda_memory_fraction, reserved, unified_memory=unified_memory
        )
        if session_cap is not None:
            caps.append(session_cap)
    if spec.memory_reservation_mb and total_mb > 0:
        own = min(
            0.95,
            max(
                RESERVATION_CAP_FLOOR,
                spec.memory_reservation_mb * RESERVATION_CAP_HEADROOM / total_mb,
            ),
        )
        configured = settings.training_cuda_memory_fraction
        caps.append(round(min(configured, own) if configured > 0 else own, 4))
    return min(caps) if caps else None


# Floor of the automatic host RAM limit (MB). Even when free memory is below this, the
# container starts with this much: small jobs (tabular, short embedding) still run.
JOB_MEMORY_LIMIT_FLOOR_MB = 2048


def job_memory_limit_mb(
    spec: RunSpec, *, unified_memory: bool, available_mb: int | None
) -> tuple[int | None, str]:
    """Host RAM limit of the job container (MB, cgroup) and where it comes from.

    Order: the own limit of a job that needs no GPU (48 GB for GGUF on Spark) ->
    a GPU job on unified memory (no limit: the cgroup does not limit CUDA allocations,
    `MTP_CUDA_MEMORY_FRACTION` applies) -> `training_job_memory_limit_mb`
    (0 off, >0 fixed, -1 automatic). The automatic limit is the free memory seen when
    the container starts, minus a margin: a job that wants more is stopped in its own
    cgroup without putting the host (MinIO, PostgreSQL, desktop) under memory
    pressure.
    """
    cpu_limit = settings.training_cpu_job_memory_limit_mb
    if not spec.gpu_required and cpu_limit > 0:
        return cpu_limit, "cpu-isi"
    if spec.gpu_required and unified_memory:
        return None, "birlesik-bellek"
    return configured_job_memory_limit_mb(available_mb)


def configured_job_memory_limit_mb(available_mb: int | None) -> tuple[int | None, str]:
    """Limit from the `training_job_memory_limit_mb` setting (not on unified memory).

    The pre-check compares against the same limit (Unsloth's host RAM).
    """
    configured = settings.training_job_memory_limit_mb
    if configured == 0:
        return None, "kapali"
    if configured > 0:
        return configured, "sabit"
    if available_mb is None:
        return None, "olculemedi"
    room = available_mb - settings.training_job_memory_headroom_mb
    return max(JOB_MEMORY_LIMIT_FLOOR_MB, room), "otomatik"


def available_memory_mb() -> int:
    """Free memory of the host (MemAvailable). Inside a container it is the host value too."""
    import psutil

    return int(psutil.virtual_memory().available / (1024 * 1024))


def job_memory_mb(stats: dict[str, Any]) -> int | None:
    """Anon + shmem memory of the container (MB) from `docker stats` output.

    `usage` also counts the reclaimable file cache (dataset and checkpoint
    reads); a job pressing against the limit drains it, so it is left out of the
    measurement. cgroup v2 uses the name `anon`, v1 `rss`. None if the field is missing.
    """
    values = (stats.get("memory_stats") or {}).get("stats") or {}
    anon = values.get("anon", values.get("rss"))
    if not isinstance(anon, int | float):
        return None
    shmem = values.get("shmem")
    total = anon + (shmem if isinstance(shmem, int | float) else 0)
    return int(total // (1024 * 1024))


async def wait_for_memory_headroom(
    *,
    needed_mb: int | None = None,
    timeout_seconds: int | None = None,
    poll_seconds: float = MEMORY_POLL_SECONDS,
) -> int | None:
    """MemAvailable threshold (S6). None if disabled; if enabled, the free memory seen.

    On unified memory a GGUF conversion (the full fp16 model in CPU memory) or a
    RAG embedding uses the same pool as training; a second job that starts with too
    little memory may lock up the host instead of getting a Python OOM. Below the
    threshold the container is NOT STARTED: it waits until the threshold is met; on
    timeout a clear error is returned and the job becomes `failed`.
    """
    threshold = settings.training_min_mem_available_mb if needed_mb is None else needed_mb
    if threshold <= 0:
        return None
    limit = settings.training_memory_wait_seconds if timeout_seconds is None else timeout_seconds
    deadline = time.monotonic() + max(0, limit)
    while True:
        available = await asyncio.to_thread(available_memory_mb)
        if available >= threshold:
            return available
        if time.monotonic() >= deadline:
            raise MemoryHeadroomError(
                f"Free host memory is {available} MB; starting a container needs at least "
                f"{threshold} MB (TRAINING_MIN_MEM_AVAILABLE_MB). Try again when the other "
                "job on unified memory (training, GGUF, RAG) finishes."
            )
        log.info("local_docker.waiting_for_memory", available_mb=available, needed_mb=threshold)
        await asyncio.sleep(poll_seconds)


# Docker reports the code of a process killed by a signal as 128 + the signal.
_SIGNAL_EXIT_BASE = 128
_SIGKILL = 9
_SIGTERM = 15


def cancelled_outcome(
    exit_code: int, *, grace_seconds: int, detail: dict[str, Any]
) -> RunOutcome | None:
    """End of a container with a cancel request; None if the cancel rule does not apply.

    The same rule as `local_process.outcome_for_exit` (BUG-27). If the container
    does not answer SIGTERM in time, Docker sends SIGKILL and the code becomes 137;
    this used to be recorded as a `runtime` error and the cancelled job showed as
    "failed". Code 0 or 3: whatever the process said; an exit with any other
    code during cancellation is a crash and is recorded as such.
    """
    if exit_code in {EXIT_SUCCESS, EXIT_CANCELLED}:
        return None
    signal_number = exit_code - _SIGNAL_EXIT_BASE
    if signal_number in {_SIGKILL, _SIGTERM}:
        forced = signal_number == _SIGKILL
        cancelled_code, _ = EXIT_CODE_TO_ERROR[EXIT_CANCELLED]
        reason = cancel_signal_reason(
            forced=forced, grace_seconds=grace_seconds, signal_number=signal_number
        )
        return RunOutcome(
            exit_code=EXIT_CANCELLED,
            error_code=cancelled_code,
            error_message=CANCEL_SIGNAL_MESSAGE.format(reason=reason),
            detail={
                **detail,
                "raw_exit_code": exit_code,
                "forced_kill": forced,
                "signal": signal_number,
            },
        )
    error_code, _ = EXIT_CODE_TO_ERROR.get(exit_code, (None, None))
    return RunOutcome(
        exit_code=exit_code,
        error_code=error_code or "runtime",
        error_message=CANCEL_CRASH_MESSAGE.format(code=exit_code),
        detail={**detail, "raw_exit_code": exit_code, "during_cancel": True},
    )


def _still_running(container: Any) -> bool:
    """Is the container still running (state refreshed)? No if it was removed."""
    try:
        container.reload()
    except Exception as exc:
        import docker.errors

        if isinstance(exc, docker.errors.NotFound):
            return False
        raise
    return str(getattr(container, "status", "")) in {"created", "running", "restarting", "paused"}


class LocalDockerProvider(ComputeProvider):
    kind = "local-docker"

    def __init__(self) -> None:
        self._client: Any | None = None
        self._nvml_ready = False
        # Whether memory was unified at the last node measurement (GB10). Passed to the
        # container; the vLLM fraction is computed from it.
        self._unified_memory = False
        # Containers with a cancel request -> stop timeout (s). `wait` uses this to
        # count a death by signal as "cancelled".
        self._cancel_grace: dict[str, int] = {}

    # --- Docker client -----------------------------------------------------

    def _docker(self) -> Any:
        if self._client is None:
            import docker

            self._client = docker.from_env()
        return self._client

    async def _run_sync(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        return await asyncio.to_thread(fn, *args, **kwargs)

    # --- Node info ---------------------------------------------------------

    async def describe_node(self) -> NodeInfo:
        import psutil

        hostname = os.environ.get("NODE_HOSTNAME", "local-docker-node-0")
        gpu_model: str | None = settings.gpu_name or None
        vram_total = settings.gpu_vram_total_mb
        driver_version: str | None = None
        cuda_version: str | None = None
        # Without NVML the GPU count is NOT MADE UP (BUG-DEPLOY-16: `or 1` used to make
        # a container without a GPU show "1 GPU").
        gpu_count = 0
        meta: dict[str, Any] = {"docker": True}

        nvml = self._nvml()
        found = await asyncio.to_thread(nvml_telemetry.snapshot, nvml) if nvml else None
        if found is not None:
            driver_version = found.driver_version
            cuda_version = found.cuda_version
            gpu_count = len(found.devices)
            if found.devices:
                device = found.devices[0]
                gpu_model = gpu_devices.model_name(found.devices)
                # One job runs on one card: the node's memory is the largest card's.
                # Each card is listed separately in the inventory (`devices`).
                sizes = [d.memory_total_mb for d in found.devices if d.memory_total_mb]
                if sizes:
                    vram_total = max(sizes)
                self._unified_memory = device.unified_memory
                meta.update(
                    {
                        "backend": "cuda",
                        "unified_memory": device.unified_memory,
                        "memory_source": device.memory_source,
                        "compute_capability": device.compute_capability,
                        "devices": gpu_devices.inventory(found.devices),
                    }
                )

        # Ready Unsloth images: the training backend choice (auto/unsloth) reads
        # this. Without the image Unsloth is not chosen or the job is not queued,
        # instead of failing with "no image" when the container starts.
        meta["unsloth_images"] = await self._present_images(training_backend.unsloth_images())
        # Ready inference engines: the TensorRT-LLM option is offered only if its image
        # exists (services/inference_engines.py).
        meta["inference_images"] = await self._present_images(
            {
                settings.inference_vllm_image,
                settings.inference_trtllm_image,
                settings.inference_llamacpp_image,
            }
        )

        memory_info = psutil.virtual_memory()
        return NodeInfo(
            hostname=hostname,
            gpu_model=gpu_model,
            gpu_count=gpu_count,
            vram_total_mb=vram_total,
            cpu_cores=psutil.cpu_count(logical=True),
            ram_total_mb=int(memory_info.total / (1024 * 1024)),
            driver_version=driver_version,
            cuda_version=cuda_version,
            meta=meta,
        )

    # --- Execution ---------------------------------------------------------

    async def launch(self, spec: RunSpec) -> LaunchResult:
        if spec.image_ref not in allowed_images():
            raise PermissionError(
                f"Image is not on the allowlist: {spec.image_ref}. "
                "Only template images versioned in the repository can run."
            )

        client = self._docker()
        image_labels = await self._require_local_image(client, spec.image_ref)
        # If an inference session is open, this job's memory cap; stops here if no room.
        cuda_fraction = await reserved_cuda_fraction(spec, unified_memory=self._unified_memory)

        environment = {
            "RUN_ID": str(spec.run_id),
            "JOB_ID": str(spec.job_id),
            "MLFLOW_TRACKING_URI": settings.mlflow_tracking_uri,
            "MLFLOW_RUN_ID": spec.mlflow_run_id or "",
            # Left empty for a run that reports no events: Reporter sends NO request
            # when it sees an empty `api_url` (see Reporter._send).
            "PLATFORM_API_URL": settings.platform_api_url if spec.reports_events else "",
            "PLATFORM_JOB_TOKEN": spec.job_token if spec.reports_events else "",
            "S3_ENDPOINT": settings.s3_endpoint,
            "S3_BUCKET": settings.s3_bucket_artifacts,
            "S3_BUCKET_DATASETS": settings.s3_bucket_datasets,
            "S3_BUCKET_EXPORTS": settings.s3_bucket_exports,
            "S3_BUCKET_CACHE": settings.s3_bucket_cache,
            "AWS_DEFAULT_REGION": settings.s3_region,
            # The API's HF_HOME (/cache/hf) is NOT MOUNTED in the training
            # container; the path is chosen here from the mounted cache.
            "HF_HOME": container_hf_home(),
            "WORKSPACE": CONTAINER_WORKSPACE,
            "PYTHONUNBUFFERED": "1",
            **job_resource_env(
                spec, unified_memory=self._unified_memory, cuda_fraction=cuda_fraction
            ),
            **spec.env,
            # Credentials and offline mode are written AFTER spec.env: no
            # caller can pass root credentials or network access to the job.
            # The credentials are job-scoped and temporary (services/scoped_credentials.py);
            # in `scoped` mode a spec without credentials is rejected here.
            **scoped_credentials.process_environment(spec.s3_credentials),
            **egress.offline_environment(spec.allow_egress),
        }
        # P8: the token goes only to a job that needs it (downloads a gated/private model or
        # publishes to the Hub); the publish token only to the publish job.
        hf_token = await hf_token_for(spec.hf_access)
        if hf_token:
            environment["HF_TOKEN"] = hf_token

        # Computing the absolute path is a blocking file system call; do it first.
        workspace_path = await asyncio.to_thread(os.path.abspath, spec.workspace_path)
        engine_cache = _engine_cache_mounts(spec, image_labels)
        models = await asyncio.to_thread(local_model_mounts)
        mounts = _workspace_mounts(workspace_path) + engine_cache + models
        if engine_cache:
            environment.update(ENGINE_CACHE_ENV)
        if _uses_subpath(mounts):
            self._require_subpath_support(client)

        device_requests = []
        if spec.gpu_required:
            import docker.types

            if spec.device_index is None:
                device_requests.append(docker.types.DeviceRequest(count=-1, capabilities=[["gpu"]]))
            else:
                # The container sees only its own card (services/gpu_devices).
                device_id = await asyncio.to_thread(self._device_id, spec.device_index)
                device_requests.append(
                    docker.types.DeviceRequest(device_ids=[device_id], capabilities=[["gpu"]])
                )
                environment["MTP_GPU_DEVICE_INDEX"] = str(spec.device_index)

        extra: dict[str, Any] = {}

        # Network (BUG-DEPLOY-17): `allow_egress` used to be just a label.
        # If off, the job runs on an `internal: true` network (only MinIO, MLflow,
        # API; no internet egress). If on, on the `egress` network (egress for model
        # download; NO Postgres or Redis). If the network is missing or does not meet
        # the conditions, the job is NOT STARTED. Checked BEFORE the memory gate:
        # waiting for minutes and then failing on the network would make no sense.
        if spec.allow_egress:
            network = settings.training_network
            await self._run_sync(egress.require_egress_network, client, network)
        else:
            network = settings.training_isolated_network
            await self._run_sync(egress.require_isolated_network, client, network)

        # On unified memory, do not start if free memory is not enough (S6).
        seen_available = await wait_for_memory_headroom()

        # The host RAM limit is computed AFTER the gate: if the gate waited, free memory
        # has grown in the meantime.
        available = None
        if settings.training_job_memory_limit_mb < 0:
            available = seen_available or await asyncio.to_thread(available_memory_mb)
        memory_limit, limit_source = job_memory_limit_mb(
            spec, unified_memory=self._unified_memory, available_mb=available
        )
        # Stop now with the reason instead of loading the engine for 50 s and being OOMKilled.
        assert_session_host_memory(spec, memory_limit, limit_source, available)
        if memory_limit is not None:
            # Same limit including swap: an overrun does not drag on in swap, it is OOMKilled.
            extra["mem_limit"] = f"{memory_limit}m"
            extra["memswap_limit"] = f"{memory_limit}m"
            # The script writes its limit into the job log (common/memory_guard.py).
            environment["MTP_HOST_MEMORY_LIMIT_MB"] = str(memory_limit)

        # `containers.run` PULLS the image from the registry if it is not local.
        # `create` does not pull: it raises ImageNotFound if the image is missing.
        container = await self._run_sync(
            client.containers.create,
            spec.image_ref,
            command=spec.entrypoint,
            detach=True,
            environment=environment,
            mounts=mounts,
            working_dir=CONTAINER_WORKSPACE,
            device_requests=device_requests or None,
            network=network,
            labels={
                "akort.job_id": str(spec.job_id),
                "akort.run_id": str(spec.run_id),
                "akort.template": spec.template_key,
                "akort.egress": "allow" if spec.allow_egress else "deny",
                "akort.memory_limit_mb": str(memory_limit or 0),
            },
            name=f"akort-run-{spec.run_id}",
            auto_remove=False,
            log_config=job_log_config(),
            **job_container_hardening(),
            **extra,
        )
        try:
            await self._run_sync(container.start)
        except Exception:
            # A container that failed to start must not leave a name clash behind.
            await self._run_sync(container.remove, force=True)
            raise
        log.info(
            "local_docker.launched",
            container_id=container.id[:12],
            image=spec.image_ref,
            gpu=spec.gpu_required,
            egress=spec.allow_egress,
            network=network,
            s3_identity="scoped" if spec.s3_credentials is not None else "root",
            workspace_mode="volume-subpath" if _uses_subpath(mounts) else "bind",
            memory_limit_mb=memory_limit,
            memory_limit_source=limit_source,
            available_mb=available,
        )
        return LaunchResult(container_id=container.id, started=True)

    async def _present_images(self, image_refs: set[str]) -> list[str]:
        """Images available locally. Empty if Docker is unreachable (no assumptions)."""
        import docker.errors

        try:
            client = self._docker()
        except Exception as exc:  # without a Docker socket the node is still reported
            log.warning("local_docker.images_unavailable", error=str(exc)[:200])
            return []
        present: list[str] = []
        for image_ref in sorted(image_refs):
            try:
                await self._run_sync(client.images.get, image_ref)
            except docker.errors.ImageNotFound:
                continue
            except Exception as exc:
                log.warning(
                    "local_docker.image_check_failed", image=image_ref, error=str(exc)[:200]
                )
                continue
            present.append(image_ref)
        return present

    async def _require_local_image(self, client: Any, image_ref: str) -> dict[str, str]:
        """The image must be local; it is NOT PULLED. Returns: the image's tags."""
        import docker.errors

        try:
            image = await self._run_sync(client.images.get, image_ref)
        except docker.errors.ImageNotFound as exc:
            raise RuntimeError(
                f"Image not found on this machine: {image_ref}. The worker never pulls "
                "images: on the host, ./run.sh pulls this version's prebuilt images or "
                "builds them (by hand: make build-training-all build-export; DGX Spark: "
                "make build-training-spark)."
            ) from exc
        attrs = getattr(image, "attrs", None) or {}
        return dict((attrs.get("Config") or {}).get("Labels") or {})

    def _require_subpath_support(self, client: Any) -> None:
        """For a named volume subdirectory the daemon must be at least API 1.45."""
        raw = getattr(getattr(client, "api", None), "api_version", None)
        version = _api_version_tuple(raw)
        if version is None or version < MIN_SUBPATH_API_VERSION:
            wanted = ".".join(map(str, MIN_SUBPATH_API_VERSION))
            raise RuntimeError(
                f"Docker API {raw or 'unknown'}: a named volume subdirectory (subpath) "
                f"needs at least API {wanted} (Docker Engine 26). Update Docker or move "
                "the job directory to a host directory (infra/docker-compose.datadir.yml)."
            )

    async def image_fingerprint(self, image_ref: str) -> dict[str, Any]:
        """Asks Docker for the content identity of the image.

        There are two separate identities, and both are recorded:

        - `image_id`: sha256 of the image configuration. It also exists for
          locally built images, where it is the only immutable identity at hand.
        - `repo_digest`: the digest in the registry. Present only if the image
          was pushed/pulled (the prebuilt release images: scripts/images.sh).
        """
        try:
            client = self._docker()
            image = await self._run_sync(client.images.get, image_ref)
        except Exception as exc:
            return {
                "ref": image_ref,
                "resolved": False,
                "reason": f"{type(exc).__name__}: {exc}"[:200],
            }
        attrs = getattr(image, "attrs", {}) or {}
        digests = attrs.get("RepoDigests") or []
        labels = (attrs.get("Config") or {}).get("Labels") or {}
        revision = build_info.parse_revision(labels.get(build_info.REVISION_LABEL))
        return {
            "ref": image_ref,
            "resolved": True,
            "image_id": getattr(image, "id", None),
            "repo_digest": digests[0] if digests else None,
            "created": attrs.get("Created"),
            # The commit the image was built from (scripts/git_revision.sh).
            "revision": revision["commit"],
            "revision_dirty": revision["dirty"],
        }

    async def stream_logs(self, container_id: str) -> AsyncIterator[str]:
        client = self._docker()
        container = await self._run_sync(client.containers.get, container_id)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=1000)

        def _put(item: str | None) -> None:
            asyncio.run_coroutine_threadsafe(queue.put(item), loop).result()

        def _pump() -> None:
            recent: deque[str] = deque(maxlen=LOG_DEDUPE_LINES)
            since: float | None = None
            try:
                while True:
                    skipping = since is not None
                    seen = set(recent)
                    last_line_at = time.time()
                    extra = {"since": since} if since is not None else {}
                    assembler = LineAssembler()
                    try:
                        stream = container.logs(
                            stream=True, follow=True, stdout=True, stderr=True, **extra
                        )
                        for chunk in stream:
                            for line in assembler.feed(chunk):
                                last_line_at = time.time()
                                # On reconnect, the overlapping leading lines are skipped.
                                if skipping and line in seen:
                                    continue
                                skipping = False
                                recent.append(line)
                                _put(line)
                        for line in assembler.close():
                            recent.append(line)
                            _put(line)
                    except Exception as exc:  # proxy/network drop: check the container
                        log.info(
                            "local_docker.log_stream_broken",
                            container_id=container_id[:12],
                            error=type(exc).__name__,
                        )
                    if not _still_running(container):
                        return
                    since = max(0.0, last_line_at - LOG_RECONNECT_OVERLAP_SECONDS)
                    log.info("local_docker.log_stream_reconnect", container_id=container_id[:12])
                    time.sleep(LOG_RECONNECT_PAUSE_SECONDS)
            finally:
                _put(None)

        task = asyncio.create_task(asyncio.to_thread(_pump))
        try:
            while True:
                line = await queue.get()
                if line is None:
                    break
                yield line
        finally:
            task.cancel()

    async def wait(self, container_id: str) -> RunOutcome:
        client = self._docker()
        container = await self._run_sync(client.containers.get, container_id)
        result = await self._wait_exit(container, container_id)
        exit_code = int(result.get("StatusCode", 1))

        # Detect OOM from Docker's own flag too, not only from the exit code.
        # `OOMKilled` means host RAM (the cgroup limit or the host's OOM);
        # the script catches a CUDA OOM and exits with 2.
        await self._run_sync(container.reload)
        state = container.attrs.get("State", {})
        detail: dict[str, Any] = {
            "state": {k: state.get(k) for k in ("OOMKilled", "Error", "FinishedAt")}
        }
        grace_seconds = self._cancel_grace.pop(container_id, None)
        if state.get("OOMKilled"):
            exit_code = 2
            limit_bytes = int((container.attrs.get("HostConfig") or {}).get("Memory") or 0)
            detail["host_oom"] = True
            detail["memory_limit_mb"] = limit_bytes // (1024 * 1024) or None
        elif grace_seconds is not None:
            cancelled = cancelled_outcome(exit_code, grace_seconds=grace_seconds, detail=detail)
            if cancelled is not None:
                return cancelled

        error_code, message = EXIT_CODE_TO_ERROR.get(exit_code, (None, None))
        return RunOutcome(
            exit_code=exit_code,
            error_code=error_code,
            error_message=message,
            detail=detail,
        )

    async def _wait_exit(self, container: Any, container_id: str) -> dict[str, Any]:
        """Waits until the container finishes; a dropped or timed-out request is renewed.

        A single, unbounded `wait` request was cut at the proxy's idle limit.
        The request is renewed every `WAIT_POLL_SECONDS`; a dropped connection (e.g.
        ChunkedEncodingError) is handled the same way: if the container has finished,
        the exit code is read from its state.
        """
        while True:
            try:
                return dict(await self._run_sync(container.wait, timeout=WAIT_POLL_SECONDS))
            except Exception as exc:
                import requests

                if not isinstance(exc, requests.exceptions.RequestException):
                    raise
                if not await self._run_sync(_still_running, container):
                    state = container.attrs.get("State", {})
                    return {"StatusCode": state.get("ExitCode", 1)}
                if not isinstance(exc, requests.exceptions.ReadTimeout):
                    log.info(
                        "local_docker.wait_reconnect",
                        container_id=container_id[:12],
                        error=type(exc).__name__,
                    )

    async def cancel(self, container_id: str, *, grace_seconds: int) -> None:
        client = self._docker()
        container = await self._run_sync(client.containers.get, container_id)
        log.info("local_docker.sigterm", container_id=container_id[:12])
        self._cancel_grace[container_id] = grace_seconds
        # Docker `stop` sends SIGTERM first and SIGKILL when the timeout ends.
        await self._run_sync(container.stop, timeout=grace_seconds)

    async def cleanup(self, container_id: str) -> None:
        client = self._docker()
        try:
            container = await self._run_sync(client.containers.get, container_id)
            await self._run_sync(container.remove, force=True)
        except Exception as exc:
            log.warning("local_docker.cleanup_failed", error=str(exc))

    # --- Supervision ---------------------------------------------------------

    async def list_workloads(self) -> list[Workload]:
        """All containers started (labelled) by the platform, stopped ones included."""
        client = self._docker()
        containers = await self._run_sync(
            client.containers.list, all=True, filters={"label": "akort.run_id"}
        )
        return [_workload(container) for container in containers]

    async def tail_logs(self, handle: str, *, lines: int = 200) -> str:
        import docker.errors

        client = self._docker()
        try:
            container = await self._run_sync(client.containers.get, handle)
            raw = await self._run_sync(container.logs, tail=lines)
        except docker.errors.NotFound:
            return ""
        return bytes(raw).decode("utf-8", "replace")

    async def terminate(self, handle: str, *, grace_seconds: int) -> None:
        """Stops and removes the container; passes silently if it is gone (another
        supervisor may have acted first)."""
        import docker.errors

        client = self._docker()
        try:
            container = await self._run_sync(client.containers.get, handle)
        except docker.errors.NotFound:
            return
        log.warning("local_docker.terminate", container_id=handle[:12], grace=grace_seconds)
        try:
            await self._run_sync(container.stop, timeout=grace_seconds)
            await self._run_sync(container.remove, force=True)
        except docker.errors.NotFound:
            return

    # --- Telemetry ---------------------------------------------------------

    async def sample_job_memory(self, container_id: str) -> int | None:
        try:
            container = await self._run_sync(self._docker().containers.get, container_id)
            stats = await self._run_sync(container.stats, stream=False, one_shot=True)
        except Exception as exc:  # container finished or the daemon did not answer
            log.debug("local_docker.memory_sample_failed", error=str(exc))
            return None
        return job_memory_mb(stats)

    def _nvml(self) -> Any | None:
        try:
            import pynvml
        except ImportError:
            return None
        if not self._nvml_ready:
            try:
                pynvml.nvmlInit()
                self._nvml_ready = True
            except Exception as exc:  # pragma: no cover - depends on the driver
                log.warning("local_docker.nvml_init_failed", error=str(exc))
                return None
        return pynvml

    def _device_id(self, index: int) -> str:
        """Card id to give Docker: the UUID (persistent), or the index if unreadable."""
        nvml = self._nvml()
        if nvml is not None:
            try:
                handle = nvml.nvmlDeviceGetHandleByIndex(index)
                value = nvml.nvmlDeviceGetUUID(handle)
                text = value.decode() if isinstance(value, bytes) else str(value)
                if text:
                    return text
            except Exception as exc:  # pragma: no cover - depends on the driver
                log.warning("local_docker.gpu_uuid_unreadable", index=index, error=str(exc))
        return str(index)

    async def sample_gpu(self, device_index: int | None = None) -> GpuSample | None:
        """REAL measurement. None if memory cannot be read (no made-up values).

        On unified memory (GB10) the NVML memory query is not supported; memory is
        read from the system pool (see services/nvml_telemetry.py). Utilization,
        temperature and power are reported INDEPENDENTLY of memory. `device_index`:
        the job's card (empty = card 0).
        """
        nvml = self._nvml()
        if nvml is None:
            return None
        try:
            device = await asyncio.to_thread(nvml_telemetry.read_device, nvml, device_index or 0)
        except Exception as exc:  # pragma: no cover - depends on the driver
            log.warning("local_docker.gpu_sample_failed", error=str(exc))
            return None
        if device.memory_total_mb is None or device.memory_used_mb is None:
            return None
        return GpuSample(
            vram_used_mb=device.memory_used_mb,
            vram_total_mb=device.memory_total_mb,
            # Utilization that cannot be read stays None; writing 0.0 would be a made-up metric.
            utilization_percent=device.utilization_percent,
            temperature_c=device.temperature_c,
            power_watts=device.power_watts,
            throttling=device.throttling,
            memory_source=device.memory_source,
        )


def _docker_time(value: str | None) -> datetime | None:
    """Docker's RFC 3339 time (with nanoseconds); None for an empty or zero value."""
    if not value or value.startswith("0001-"):
        return None
    # Python does not parse nanoseconds; fractions of a second are not needed for supervision.
    trimmed = re.sub(r"\.\d+", "", value).replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(trimmed)
    except ValueError:
        return None


def _workload(container: Any) -> Workload:
    labels = container.labels or {}
    state = (container.attrs or {}).get("State", {})
    started = _docker_time(state.get("StartedAt")) or _docker_time(
        (container.attrs or {}).get("Created")
    )
    return Workload(
        handle=container.id,
        job_id=labels.get("akort.job_id"),
        run_id=labels.get("akort.run_id"),
        template_key=labels.get("akort.template"),
        running=container.status in {"running", "restarting", "paused", "created"},
        started_at=started,
        oom_killed=bool(state.get("OOMKilled")),
        memory_limit_mb=_int_label(labels.get("akort.memory_limit_mb")),
    )


def _int_label(value: Any) -> int | None:
    try:
        number = int(str(value))
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None
