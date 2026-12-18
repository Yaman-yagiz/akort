"""Real hardware measurements and the SOURCE of the measurement.

Values read from inside a container may not reflect the host's real hardware:
on macOS and Windows Docker is a separate Linux VM. So the measurement is tried
in this order and each result is returned together with its source:

1. `host-agent`  — an agent running on the host (correct on every operating system)
2. `host-mount`  — on Linux, a read-only mounted /proc and host root
3. `container`   — last resort; the values belong to the container/VM and are labelled AS SUCH

The UI shows the source next to each value; the "container" source produces an
explicit warning (Section 15.2 observability principle).
"""

from __future__ import annotations

import asyncio
import copy
import os
import shutil
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

import httpx

from app.core.config import settings
from app.core.logging import get_logger

log = get_logger(__name__)

AGENT_TIMEOUT_SECONDS = 4.0
_agent_failure_logged = False

# Measurement cache (in-process). The UI polls the /dashboard/pulse, /infrastructure,
# /hardware/* and /queue endpoints every 10-20 s in every open tab; every request
# went to the agent and the agent waited 200 ms with `cpu_percent(interval=0.2)`
# (/infrastructure TWICE in the same request). A measurement a few seconds old is
# fresh enough for these screens; a caller that wants a fresher measurement
# (e.g. disk before/after cleanup) passes `max_age=0`.
HOST_METRICS_TTL_SECONDS = 4.0
# Up to this age it is returned without waiting for a measurement; refresh happens
# in the background.
HOST_METRICS_MAX_STALE_SECONDS = 60.0


@dataclass(slots=True)
class _Cache:
    value: HostMetrics | None = None
    measured_at: float = 0.0
    inflight: asyncio.Task[HostMetrics] | None = None


_cache = _Cache()


class MetricsSource(StrEnum):
    HOST_AGENT = "host-agent"
    HOST_MOUNT = "host-mount"
    CONTAINER = "container"
    UNKNOWN = "unknown"


SOURCE_TRUST = {
    MetricsSource.HOST_AGENT: "Measured by the agent running on the host.",
    MetricsSource.HOST_MOUNT: "Read from the host file system mounted into the container.",
    MetricsSource.CONTAINER: (
        "Read inside the container. On macOS/Windows these values belong to the Docker "
        "VM, not the real machine."
    ),
    MetricsSource.UNKNOWN: "No measurement could be made.",
}


@dataclass(slots=True)
class HostMetrics:
    source: MetricsSource
    hostname: str | None = None
    platform: str | None = None
    machine: str | None = None
    cpu_logical: int | None = None
    cpu_physical: int | None = None
    cpu_usage_percent: float | None = None
    cpu_model: str | None = None
    load_average: list[float] | None = None
    ram_total_mb: int | None = None
    ram_used_mb: int | None = None
    ram_used_percent: float | None = None
    swap_used_mb: int | None = None
    disks: list[dict[str, Any]] = field(default_factory=list)
    gpus: list[dict[str, Any]] = field(default_factory=list)
    memory_bandwidth_gbps: float | None = None
    suggested_profile: dict[str, Any] | None = None
    agent_version: str | None = None
    # The moment the measurement was made (UTC). For a measurement returned from the
    # cache, how old it is is read from here.
    measured_at: datetime | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def is_trustworthy(self) -> bool:
        return self.source in {MetricsSource.HOST_AGENT, MetricsSource.HOST_MOUNT}

    def primary_disk(self) -> dict[str, Any] | None:
        if not self.disks:
            return None
        return max(self.disks, key=lambda d: d.get("total_bytes", 0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": str(self.source),
            "source_description": SOURCE_TRUST[self.source],
            "trustworthy": self.is_trustworthy,
            "hostname": self.hostname,
            "platform": self.platform,
            "machine": self.machine,
            "cpu": {
                "logical_cores": self.cpu_logical,
                "physical_cores": self.cpu_physical,
                "usage_percent": self.cpu_usage_percent,
                "model": self.cpu_model,
                "load_average": self.load_average,
            },
            "memory": {
                "total_mb": self.ram_total_mb,
                "used_mb": self.ram_used_mb,
                "used_percent": self.ram_used_percent,
                "swap_used_mb": self.swap_used_mb,
                "bandwidth_gbps": self.memory_bandwidth_gbps,
            },
            "disks": self.disks,
            "gpus": self.gpus,
            "suggested_profile": self.suggested_profile,
            "agent_version": self.agent_version,
            "measured_at": self.measured_at.isoformat() if self.measured_at else None,
            "warnings": self.warnings,
        }


# --- 1) Host agent -----------------------------------------------------------


async def _from_agent() -> HostMetrics | None:
    global _agent_failure_logged
    if not settings.host_agent_url:
        return None
    headers = {}
    if settings.host_agent_token:
        headers["Authorization"] = f"Bearer {settings.host_agent_token.get_secret_value()}"
    try:
        async with httpx.AsyncClient(timeout=AGENT_TIMEOUT_SECONDS) as client:
            response = await client.get(
                f"{settings.host_agent_url.rstrip('/')}/metrics", headers=headers
            )
            response.raise_for_status()
            payload = response.json()
    except Exception as exc:
        if not _agent_failure_logged:
            log.warning("host_metrics.agent_unreachable", error=str(exc))
            _agent_failure_logged = True
        return None

    _agent_failure_logged = False
    cpu = payload.get("cpu") or {}
    memory = payload.get("memory") or {}
    host = payload.get("host") or {}
    bandwidth = payload.get("memory_bandwidth") or {}
    return HostMetrics(
        source=MetricsSource.HOST_AGENT,
        hostname=host.get("hostname"),
        platform=host.get("platform"),
        machine=host.get("machine"),
        cpu_logical=cpu.get("logical_cores"),
        cpu_physical=cpu.get("physical_cores"),
        cpu_usage_percent=cpu.get("usage_percent"),
        cpu_model=cpu.get("model"),
        load_average=cpu.get("load_average"),
        ram_total_mb=memory.get("total_mb"),
        ram_used_mb=memory.get("used_mb"),
        ram_used_percent=memory.get("used_percent"),
        swap_used_mb=memory.get("swap_used_mb"),
        disks=payload.get("disks") or [],
        gpus=payload.get("gpus") or [],
        memory_bandwidth_gbps=bandwidth.get("measured_gbps"),
        suggested_profile=payload.get("suggested_profile"),
        agent_version=payload.get("agent_version"),
    )


# --- 2) Host mount (Linux) ---------------------------------------------------


def _host_mount_available() -> bool:
    return bool(settings.host_proc_path) and os.path.isdir(settings.host_proc_path)


def _from_host_mount() -> HostMetrics | None:
    """Reads from the read-only mounted /proc and host root on Linux."""
    if not _host_mount_available():
        return None
    try:
        import psutil

        original = psutil.PROCFS_PATH
        psutil.PROCFS_PATH = settings.host_proc_path
        try:
            memory = psutil.virtual_memory()
            swap = psutil.swap_memory()
            metrics = HostMetrics(
                source=MetricsSource.HOST_MOUNT,
                cpu_logical=psutil.cpu_count(logical=True),
                cpu_physical=psutil.cpu_count(logical=False),
                cpu_usage_percent=psutil.cpu_percent(interval=0.1),
                ram_total_mb=int(memory.total / (1024 * 1024)),
                ram_used_mb=int((memory.total - memory.available) / (1024 * 1024)),
                ram_used_percent=round(memory.percent, 2),
                swap_used_mb=int(swap.used / (1024 * 1024)),
            )
        finally:
            psutil.PROCFS_PATH = original

        root = settings.host_root_path or "/"
        if os.path.isdir(root):
            usage = shutil.disk_usage(root)
            metrics.disks = [
                {
                    "path": "/",
                    "total_bytes": usage.total,
                    "used_bytes": usage.used,
                    "free_bytes": usage.free,
                    "used_percent": round(usage.used / usage.total * 100, 2)
                    if usage.total
                    else 0.0,
                }
            ]
        metrics.hostname = _read_first_line(f"{settings.host_proc_path}/sys/kernel/hostname")
        metrics.cpu_model = _read_cpu_model(f"{settings.host_proc_path}/cpuinfo")
        return metrics
    except Exception as exc:
        log.warning("host_metrics.host_mount_failed", error=str(exc))
        return None


def _read_first_line(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.readline().strip() or None
    except OSError:
        return None


# ARM core ids (`CPU part`, implementer 0x41). /proc/cpuinfo on ARM does not carry a
# "model name" line; the model used to show up as "aarch64".
# Source: Arm Ltd. MIDR values (the same table as lscpu).
ARM_CPU_PARTS = {
    "0xd0c": "Neoverse-N1",
    "0xd40": "Neoverse-V1",
    "0xd49": "Neoverse-N2",
    "0xd4f": "Neoverse-V2",
    "0xd80": "Cortex-A520",
    "0xd81": "Cortex-A720",
    "0xd82": "Cortex-X4",
    "0xd84": "Neoverse-V3",
    "0xd85": "Cortex-X925",
    "0xd87": "Cortex-A725",
    "0xd8e": "Neoverse-N3",
}


def parse_cpu_model(text: str) -> str | None:
    """/proc/cpuinfo content -> processor model; None if it cannot be read.

    x86: "model name". ARM: by counting core types ("10 x Cortex-X925 +
    10 x Cortex-A725"; DGX Spark GB10).
    """
    parts: dict[str, int] = {}
    implementer = None
    for line in text.splitlines():
        key, _, value = line.partition(":")
        key, value = key.strip().lower(), value.strip()
        if key == "model name" and value:
            return value
        if key == "cpu implementer":
            implementer = value
        elif key == "cpu part" and value:
            name = ARM_CPU_PARTS.get(value.lower()) if implementer == "0x41" else None
            label = name or f"ARM {value}"
            parts[label] = parts.get(label, 0) + 1
    if not parts:
        return None
    ordered = sorted(parts.items(), key=lambda item: (-item[1], item[0]))
    return " + ".join(f"{count} x {name}" for name, count in ordered)


def _read_cpu_model(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as handle:
            return parse_cpu_model(handle.read())
    except OSError:
        return None


# --- 3) Container (last resort) ----------------------------------------------


def container_warning(system: str, release: str) -> str:
    """Warning for the container measurement; the right guidance for the operating system.

    Docker Desktop (macOS, Windows) is a separate Linux VM: the kernel version
    carries `linuxkit` or WSL and the values belong to that VM. On native Linux
    (Arch, DGX Spark) the kernel, RAM and disk the container reads are the machine
    itself; the host mount is enabled for a verified source.
    """
    lowered = release.lower()
    if system == "Linux" and "linuxkit" not in lowered and "microsoft" not in lowered:
        return (
            "Hardware values were read inside the container (native Linux: mostly the "
            "machine itself). For a verified measurement add AKORT_HOST_METRICS=1 to .env "
            "and restart, or run the host agent: make agent"
        )
    return (
        "Hardware values were read inside the container; they may not match the real "
        "machine. Run the host agent: make agent"
    )


def _from_container() -> HostMetrics:
    import platform as platform_module

    import psutil

    memory = psutil.virtual_memory()
    swap = psutil.swap_memory()
    metrics = HostMetrics(
        source=MetricsSource.CONTAINER,
        hostname=platform_module.node(),
        platform=platform_module.platform(),
        machine=platform_module.machine(),
        cpu_logical=psutil.cpu_count(logical=True),
        cpu_physical=psutil.cpu_count(logical=False),
        cpu_usage_percent=psutil.cpu_percent(interval=0.1),
        # /proc/cpuinfo is the host's in the container too (no namespace); the
        # architecture name ("x86_64") is not shown as the model.
        cpu_model=_read_cpu_model("/proc/cpuinfo") or platform_module.processor() or None,
        ram_total_mb=int(memory.total / (1024 * 1024)),
        ram_used_mb=int((memory.total - memory.available) / (1024 * 1024)),
        ram_used_percent=round(memory.percent, 2),
        swap_used_mb=int(swap.used / (1024 * 1024)),
        warnings=[container_warning(platform_module.system(), platform_module.release())],
    )
    try:
        usage = shutil.disk_usage(settings.checkpoint_root_path)
        metrics.disks = [
            {
                "path": settings.checkpoint_root_path,
                "total_bytes": usage.total,
                "used_bytes": usage.used,
                "free_bytes": usage.free,
                "used_percent": round(usage.used / usage.total * 100, 2) if usage.total else 0.0,
            }
        ]
    except OSError:
        pass
    return metrics


# --- Collector ----------------------------------------------------------------


async def _measure() -> HostMetrics:
    """Takes the measurement from the most reliable source (no cache)."""
    metrics = await _from_agent()
    if metrics is not None:
        return metrics

    metrics = _from_host_mount()
    if metrics is not None:
        if not settings.host_agent_url:
            metrics.warnings.append("The host agent is recommended for GPU telemetry: make agent")
        return metrics

    # `cpu_percent(interval=0.1)` sleeps 100 ms; when it ran on the event loop the
    # rest of the API waited for that long as well.
    return await asyncio.to_thread(_from_container)


async def _measure_and_store() -> HostMetrics:
    metrics = await _measure()
    metrics.measured_at = datetime.now(UTC)
    _cache.value = metrics
    _cache.measured_at = time.monotonic()
    return metrics


def reset_host_metrics_cache() -> None:
    """Clears the cache (for tests and configuration changes)."""
    _cache.value = None
    _cache.measured_at = 0.0
    _cache.inflight = None


def _refresh_task() -> asyncio.Task[HostMetrics]:
    """Returns the refresh in progress if there is one, else a new one (single flight)."""
    loop = asyncio.get_running_loop()
    task = _cache.inflight
    if task is None or task.done() or task.get_loop() is not loop:
        task = loop.create_task(_measure_and_store())
        _cache.inflight = task
    return task


async def collect_host_metrics(
    *,
    max_age: float = HOST_METRICS_TTL_SECONDS,
    max_stale: float = HOST_METRICS_MAX_STALE_SECONDS,
) -> HostMetrics:
    """Takes the measurement from the most reliable source; a fresh one is reused.

    - If the measurement is newer than `max_age` seconds it is returned as is.
    - If it is newer than `max_stale` seconds it is returned WITHOUT WAITING and
      refreshed in the background (stale-while-revalidate). Since the UI polls
      every 10-20 s, a short TTL alone would be useless for a single user: every
      poll would still wait for the agent. The measurement time is carried in the
      response as `measured_at`.
    - If it is older (or there is none) the measurement is awaited.

    Single flight: requests arriving at the same time share ONE measurement. The
    returned object is a copy; the caller's changes do not leak into the cache.
    `max_age=0` always makes a new measurement and does not join one started by
    another caller.
    """
    if max_age <= 0:
        return copy.deepcopy(await _measure_and_store())

    cached = _cache.value
    age = time.monotonic() - _cache.measured_at
    if cached is not None and age <= max_age:
        return copy.deepcopy(cached)

    task = _refresh_task()
    if cached is not None and age <= max(max_stale, max_age):
        return copy.deepcopy(cached)
    # shield: if a waiting request is cancelled (the client disconnected) the
    # measurement continues for the others.
    return copy.deepcopy(await asyncio.shield(task))


# Source used while the host measurement is not reliable (no agent).
WORKER_MEASUREMENT_SOURCE = "worker"


async def worker_gpus() -> list[dict[str, Any]]:
    """The card(s) the GPU worker measured with NVML; the API container cannot see a GPU.

    The measured hardware tab shows the API container's reading, and there is no GPU
    there: the list used to stay empty (Arch 4060, Spark GB10).
    """
    from app.core.config import settings

    if settings.compute_provider == "mock":
        return []
    from app.db.session import session_scope
    from app.services.nodes import current_node

    try:
        async with session_scope() as session:
            node = await current_node(session)
    except Exception as exc:
        log.warning("host_metrics.worker_gpus_unavailable", error=str(exc)[:200])
        return []
    if node is None or not node.gpu_model or not node.gpu_count:
        return []
    meta = node.meta_json or {}
    return [
        {
            "name": node.gpu_model,
            "count": node.gpu_count,
            "memory_total_mb": node.accelerator_memory_mb or node.vram_total_mb,
            "unified_memory": bool(node.unified_memory),
            "driver_version": node.driver_version,
            "cuda_version": node.cuda_version,
            "compute_capability": meta.get("compute_capability"),
            "source": WORKER_MEASUREMENT_SOURCE,
            "node": node.hostname,
        }
    ]


async def worker_measured_profile() -> dict[str, Any] | None:
    """The accelerator measured by the GPU worker; used when there is no host agent.

    The API container has no GPU, and its own reading (CPU, RAM) on macOS belongs
    to the Docker VM; so it is considered unreliable. The GPU worker, however, runs
    with `--gpus all` and reads the card with NVML: it is a measurement of the
    physical card. On Arch (RTX 4060, 2026-10-07) without an agent the Hardware page
    said "Olculemeyen donanim (varsayim: 8 GB)" (unmeasured hardware), while the
    training preflight ran with the same node's measurement. The mock provider's
    node does not count (it is made up).
    """
    from app.core.config import settings

    if settings.compute_provider == "mock":
        return None
    from app.db.session import session_scope
    from app.services.nodes import current_node

    try:
        async with session_scope() as session:
            node = await current_node(session)
    except Exception as exc:  # no database means no measurement; the page does not fail
        log.warning("host_metrics.worker_profile_unavailable", error=str(exc)[:200])
        return None
    if node is None or not node.gpu_model or not node.gpu_count:
        return None
    memory = node.accelerator_memory_mb or node.vram_total_mb
    if not memory:
        return None
    meta = node.meta_json or {}
    return {
        "name": node.gpu_model,
        "backend": node.backend or "cuda",
        "accelerator_memory_mb": int(memory),
        "unified_memory": bool(node.unified_memory),
        "compute_capability": meta.get("compute_capability"),
        "cpu_cores": node.cpu_cores,
        "system_ram_mb": node.ram_total_mb,
        "memory_bandwidth_gbps": None,
        "source": WORKER_MEASUREMENT_SOURCE,
    }


async def detected_profile() -> dict[str, Any] | None:
    """Capacity profile derived from the measured hardware.

    Order: the host agent's suggestion -> (if the host measurement is unreliable) the
    GPU worker's measurement -> the reliable host measurement (CPU only).
    """
    metrics = await collect_host_metrics()
    if metrics.suggested_profile:
        return {
            **metrics.suggested_profile,
            "cpu_cores": metrics.cpu_logical,
            "system_ram_mb": metrics.ram_total_mb,
            "source": str(metrics.source),
        }
    if not metrics.is_trustworthy:
        return await worker_measured_profile()
    return {
        "backend": "cpu",
        "name": metrics.cpu_model or "Measured hardware",
        "accelerator_memory_mb": metrics.ram_total_mb,
        "unified_memory": False,
        "cpu_cores": metrics.cpu_logical,
        "system_ram_mb": metrics.ram_total_mb,
        "memory_bandwidth_gbps": metrics.memory_bandwidth_gbps,
        "source": str(metrics.source),
    }
