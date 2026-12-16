"""NVML'den GPU olcumu: her alan AYRI denenir, birlesik bellekte acik yedek.

Neden ayri bir modul: NVML sorgusu iki yerde yapiliyordu (`local_docker`
dugum bilgisi ve telemetri ornegi) ve ikisi de tum cagrilari TEK bir
`try` icinde yapiyordu. NVIDIA DGX Spark'ta (GB10) GPU'nun ayri bir
framebuffer'i yoktur; `nvmlDeviceGetMemoryInfo` "Not Supported" atar.
Tek `try` yuzunden bu tek hata her seyi dusuruyordu (BUG-DEPLOY-9):

- dugum VRAM'i yapilandirma varsayilaninda (8188) kaliyor, surucu/CUDA
  surumu bos gorunuyordu;
- her telemetri ornegi `None` donuyordu: kullanim, sicaklik, guc ve tepe
  bellek hic olculmuyordu.

Kural: bellek sorgusu ACIKCA "desteklenmiyor" (NVML_ERROR_NOT_SUPPORTED)
derse bu bir BIRLESIK BELLEK isaretidir. Toplam, isletim sisteminin gordugu
sistem bellegidir (`/proc/meminfo` MemTotal; konteyner icinde de host
degeridir) ve kullanilan, havuzun kullanimidir (MemTotal - MemAvailable).
Kaynak her zaman `memory_source` alaninda yazilir; "olculdu" ile "sistem
havuzundan turetildi" karismaz. Baska bir hata (surucu, kayip GPU) birlesik
bellek SAYILMAZ: bellek bilinmiyor olarak kalir, uydurulmaz. Surec basina
GPU bellegi (NVML'in GB10'da raporladigi tek bellek bilgisi) ayrica
`process_memory_mb` olarak tasinir.

Bu modul backend'e aittir. Host ajani (`agent/host_agent.py`) tek dosyalik
bagimsiz bir betik oldugu icin ayni kurali kendi icinde uygular; iki
tarafin ayni davrandigi `tests/test_gb10_nvml_fallback.py` ile denetlenir.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.core.logging import get_logger

log = get_logger(__name__)

MB = 1024 * 1024

# NVML "deger yok" isareti (unsigned long long max). Surec listesinde
# `usedGpuMemory` bu degerle gelebilir; toplama katilmaz.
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
    # Kartin kalici kimligi ("GPU-..."). Konteynere kart bununla verilir: dizin
    # numarasi surucu ya da PCI sirasi degisince baska karti gosterebilir.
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
    """(toplam, kullanilan) MB. Kullanilan = MemTotal - MemAvailable."""
    import psutil

    memory = psutil.virtual_memory()
    return int(memory.total / MB), int((memory.total - memory.available) / MB)


def is_not_supported(nvml: Any, exc: BaseException) -> bool:
    """Hata NVML'in "bu cihazda desteklenmiyor" yaniti mi.

    pynvml hatalari `value` alaninda NVML donus kodunu tasir; surumler
    ayrica `NVMLError_NotSupported` alt sinifini tanimlar.
    """
    not_supported_class = getattr(nvml, "NVMLError_NotSupported", None)
    if isinstance(not_supported_class, type) and isinstance(exc, not_supported_class):
        return True
    code = getattr(nvml, "NVML_ERROR_NOT_SUPPORTED", NVML_ERROR_NOT_SUPPORTED)
    return getattr(exc, "value", None) == code


def format_cuda_version(raw: Any) -> str | None:
    """NVML surucu CUDA surumu (or. 13000) -> "13.0". Okunamazsa None."""
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    if value <= 0:
        return None
    return f"{value // 1000}.{(value % 1000) // 10}"


def _process_memory_mb(nvml: Any, handle: Any) -> int | None:
    """GPU uzerindeki hesap sureclerinin bellek toplami. Okunamazsa None."""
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
    # Surec var ama hicbirinin bellegi okunamadi: sifir yazmak uydurma olur.
    return int(total / MB) if seen else None


def read_device(
    nvml: Any,
    index: int,
    *,
    host_memory: Callable[[], tuple[int, int]] | None = None,
) -> NvmlDevice:
    """Tek cihazi okur. Hicbir alan digerinin hatasiyla kaybolmaz."""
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
            # GB10 (DGX Spark): ayrik framebuffer yok. Bellek sistemle
            # paylasilir; olcum sistem havuzundan yapilir ve kaynagi yazilir.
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
    """Tum cihazlar + surucu bilgisi. NVML cihaz sayamiyorsa None."""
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
            # Handle alinamayan cihaz atlanir; digerleri kaybolmaz.
            log.warning("nvml.device_unreadable", index=index, error=str(exc))
    return NvmlSnapshot(driver_version=driver, cuda_version=cuda, devices=devices)
