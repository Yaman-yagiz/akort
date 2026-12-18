"""GPU measurement from NVML: each field tried SEPARATELY, explicit fallback on unified memory.

Why a separate module: the NVML query was done in two places (`local_docker`
node info and the telemetry sample) and both made all calls inside a SINGLE
`try`. On NVIDIA DGX Spark (GB10) the GPU has no separate
framebuffer; `nvmlDeviceGetMemoryInfo` raises "Not Supported".
Because of the single `try` this one error took everything down (BUG-DEPLOY-9):

- node VRAM stayed at the configuration default (8188), the driver/CUDA
  version looked empty;
- every telemetry sample returned `None`: utilization, temperature, power and peak
  memory were never measured.

Rule: if the memory query EXPLICITLY says "not supported" (NVML_ERROR_NOT_SUPPORTED),
that is a UNIFIED MEMORY signal. The total is the system memory the operating
system sees (`/proc/meminfo` MemTotal; it is the host value inside a container too)
and used is the pool's usage (MemTotal - MemAvailable).
The source is always written in the `memory_source` field; "measured" and "derived
from the system pool" are not mixed up. Any other error (driver, lost GPU) does NOT
COUNT as unified memory: memory stays unknown, it is not made up. Per-process
GPU memory (the only memory info NVML reports on GB10) is carried separately as
`process_memory_mb`.

This module belongs to the backend. The host agent (`agent/host_agent.py`) is a
standalone single-file script, so it applies the same rule internally; that the two
sides behave the same is checked by `tests/test_gb10_nvml_fallback.py`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.core.logging import get_logger

log = get_logger(__name__)

MB = 1024 * 1024

# NVML "no value" marker (unsigned long long max). In the process list
# `usedGpuMemory` may arrive with this value; it is left out of the sum.
NVML_VALUE_NOT_AVAILABLE = 2**64 - 1
# nvml.h: NVML_ERROR_NOT_SUPPORTED = 3
NVML_ERROR_NOT_SUPPORTED = 3

MEMORY_SOURCE_NVML = "nvml"
MEMORY_SOURCE_UNIFIED = "unified-system-memory"


@dataclass(slots=True)
class NvmlDevice:
    index: int
    name: str
    memory_total_mb: int | None
    memory_used_mb: int | None
    unified_memory: bool
    memory_source: str | None
    process_memory_mb: int | None
    utilization_percent: float | None
    temperature_c: float | None
    power_watts: float | None
    compute_capability: str | None
    throttling: bool
    # Persistent id of the card ("GPU-..."). The card is given to a container by this: the
    # index number may point to another card when the driver or PCI order changes.
    uuid: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "uuid": self.uuid,
            "name": self.name,
            "memory_total_mb": self.memory_total_mb,
            "memory_used_mb": self.memory_used_mb,
            "unified_memory": self.unified_memory,
            "memory_source": self.memory_source,
            "process_memory_mb": self.process_memory_mb,
            "utilization_percent": self.utilization_percent,
            "temperature_c": self.temperature_c,
            "power_watts": self.power_watts,
            "compute_capability": self.compute_capability,
            "throttling": self.throttling,
        }


@dataclass(slots=True)
class NvmlSnapshot:
    driver_version: str | None
    cuda_version: str | None
    devices: list[NvmlDevice]


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def host_memory_mb() -> tuple[int, int]:
    """(total, used) MB. Used = MemTotal - MemAvailable."""
    import psutil

    memory = psutil.virtual_memory()
    return int(memory.total / MB), int((memory.total - memory.available) / MB)


def is_not_supported(nvml: Any, exc: BaseException) -> bool:
    """Is the error NVML's "not supported on this device" reply.

    pynvml errors carry the NVML return code in the `value` field; versions
    also define the `NVMLError_NotSupported` subclass.
    """
    not_supported_class = getattr(nvml, "NVMLError_NotSupported", None)
    if isinstance(not_supported_class, type) and isinstance(exc, not_supported_class):
        return True
    code = getattr(nvml, "NVML_ERROR_NOT_SUPPORTED", NVML_ERROR_NOT_SUPPORTED)
    return getattr(exc, "value", None) == code


def format_cuda_version(raw: Any) -> str | None:
    """NVML driver CUDA version (e.g. 13000) -> "13.0". None if unreadable."""
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    if value <= 0:
        return None
    return f"{value // 1000}.{(value % 1000) // 10}"


def _process_memory_mb(nvml: Any, handle: Any) -> int | None:
    """Memory total of compute processes on the GPU. None if unreadable."""
    try:
        processes = list(nvml.nvmlDeviceGetComputeRunningProcesses(handle) or [])
    except Exception:
        return None
    if not processes:
        return 0
    total = 0
    seen = False
    for process in processes:
        used = getattr(process, "usedGpuMemory", None)
        if used is None or used == NVML_VALUE_NOT_AVAILABLE:
            continue
        total += int(used)
        seen = True
    # Processes exist but none of their memory could be read: writing zero would be made up.
    return int(total / MB) if seen else None


def read_device(
    nvml: Any,
    index: int,
    *,
    host_memory: Callable[[], tuple[int, int]] | None = None,
) -> NvmlDevice:
    """Reads a single device. No field is lost because of another's error."""
    handle = nvml.nvmlDeviceGetHandleByIndex(index)
    try:
        name = _text(nvml.nvmlDeviceGetName(handle))
    except Exception:
        name = f"NVIDIA GPU {index}"
    try:
        uuid: str | None = _text(nvml.nvmlDeviceGetUUID(handle)) or None
    except Exception:
        uuid = None

    total_mb: int | None = None
    used_mb: int | None = None
    unified = False
    source: str | None = None
    try:
        memory = nvml.nvmlDeviceGetMemoryInfo(handle)
        total_mb = int(memory.total / MB)
        used_mb = int(memory.used / MB)
        source = MEMORY_SOURCE_NVML
    except Exception as exc:
        if is_not_supported(nvml, exc):
            # GB10 (DGX Spark): no separate framebuffer. Memory is shared with the
            # system; it is measured from the system pool and its source is written.
            unified = True
            try:
                total_mb, used_mb = (host_memory or host_memory_mb)()
                source = MEMORY_SOURCE_UNIFIED
            except Exception:
                total_mb, used_mb, source = None, None, None
        else:
            log.warning("nvml.memory_unreadable", index=index, error=str(exc))

    try:
        utilization: float | None = float(nvml.nvmlDeviceGetUtilizationRates(handle).gpu)
    except Exception:
        utilization = None
    try:
        temperature: float | None = float(
            nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU)
        )
    except Exception:
        temperature = None
    try:
        power: float | None = nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
    except Exception:
        power = None
    try:
        major, minor = nvml.nvmlDeviceGetCudaComputeCapability(handle)
        capability: str | None = f"{major}.{minor}"
    except Exception:
        capability = None
    try:
        reasons = nvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle)
        throttling = bool(reasons & ~nvml.nvmlClocksThrottleReasonGpuIdle)
    except Exception:
        throttling = False

    return NvmlDevice(
        index=index,
        name=name,
        memory_total_mb=total_mb,
        memory_used_mb=used_mb,
        unified_memory=unified,
        memory_source=source,
        process_memory_mb=_process_memory_mb(nvml, handle),
        utilization_percent=utilization,
        temperature_c=temperature,
        power_watts=power,
        compute_capability=capability,
        throttling=throttling,
        uuid=uuid,
    )


def snapshot(
    nvml: Any,
    *,
    host_memory: Callable[[], tuple[int, int]] | None = None,
) -> NvmlSnapshot | None:
    """All devices + driver info. None if NVML cannot count devices."""
    try:
        count = int(nvml.nvmlDeviceGetCount())
    except Exception:
        return None
    try:
        driver: str | None = _text(nvml.nvmlSystemGetDriverVersion())
    except Exception:
        driver = None
    try:
        cuda = format_cuda_version(nvml.nvmlSystemGetCudaDriverVersion())
    except Exception:
        cuda = None
    devices: list[NvmlDevice] = []
    for index in range(count):
        try:
            devices.append(read_device(nvml, index, host_memory=host_memory))
        except Exception as exc:
            # A device whose handle cannot be obtained is skipped; the others are not lost.
            log.warning("nvml.device_unreadable", index=index, error=str(exc))
    return NvmlSnapshot(driver_version=driver, cuda_version=cuda, devices=devices)
