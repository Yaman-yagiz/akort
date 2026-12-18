#!/usr/bin/env python3
"""Akort Host Agent — serves the machine's REAL hardware measurements.

Why it is needed: a Docker container cannot see the host's hardware. On macOS and
Windows Docker is a separate Linux VM; the CPU, RAM and disk values read inside a
container belong to that VM, not to the real machine. This agent runs directly
on the host and serves the measurements to the platform.

Dependencies: `psutil` (required), `pynvml` (optional, when NVIDIA is present).

Usage:
    export AKORT_AGENT_TOKEN="<AGENT_TOKEN from .env>"
    python3 agent/host_agent.py --port 9109 --disk-path /

Security: by default it binds only to 127.0.0.1 and requires a Bearer token.
It REFUSES to bind to a non-loopback address (the docker0 bridge address on
Linux) without a token. It only READS; it runs no commands.

NVIDIA DGX Spark (GB10): NVML does not report GPU memory ("Not Supported");
the GPU counts as unified memory and memory is read from the system (see _nvidia_device).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

AGENT_VERSION = "1.0.0"

try:
    import psutil
except ImportError:  # pragma: no cover
    print(
        "psutil gerekli: pip install psutil",
        file=sys.stderr,
    )
    raise SystemExit(2) from None


# --- GPU detection -----------------------------------------------------------


# NVML "no value" marker; process memory may come with this value.
NVML_VALUE_NOT_AVAILABLE = 2**64 - 1
# nvml.h: NVML_ERROR_NOT_SUPPORTED
NVML_ERROR_NOT_SUPPORTED = 3


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _nvml_not_supported(pynvml: Any, exc: BaseException) -> bool:
    """Whether the error is NVML's "not supported on this device" answer."""
    not_supported = getattr(pynvml, "NVMLError_NotSupported", None)
    if isinstance(not_supported, type) and isinstance(exc, not_supported):
        return True
    code = getattr(pynvml, "NVML_ERROR_NOT_SUPPORTED", NVML_ERROR_NOT_SUPPORTED)
    return getattr(exc, "value", None) == code


def _process_memory_mb(pynvml: Any, handle: Any) -> int | None:
    """Total memory of the compute processes on the GPU (the only memory figure on GB10)."""
    try:
        processes = list(pynvml.nvmlDeviceGetComputeRunningProcesses(handle) or [])
    except Exception:
        return None
    if not processes:
        return 0
    values = [
        int(p.usedGpuMemory)
        for p in processes
        if getattr(p, "usedGpuMemory", None) not in (None, NVML_VALUE_NOT_AVAILABLE)
    ]
    return int(sum(values) / (1024 * 1024)) if values else None


def _nvidia_device(pynvml: Any, index: int, driver: str | None) -> dict[str, Any]:
    """A single device. Each field is tried SEPARATELY: if one is not supported the others stay.

    NVIDIA DGX Spark (GB10) has no discrete framebuffer;
    `nvmlDeviceGetMemoryInfo` raises "Not Supported". The whole loop used to be in
    one `try`, and this single error made the GPU disappear COMPLETELY: the profile
    came out as "Yalnizca CPU" and 4-bit training was blocked (BUG-DEPLOY-8).
    If the memory query is not supported, the GPU counts as unified memory; total
    and used are system memory (MemTotal / MemTotal - MemAvailable) and the
    source is stated explicitly in the `memory_source` field. Any other error does
    NOT count as unified memory; the memory stays unknown.
    The same rule in the backend: backend/app/services/nvml_telemetry.py.
    """
    handle = pynvml.nvmlDeviceGetHandleByIndex(index)
    try:
        name = _text(pynvml.nvmlDeviceGetName(handle))
    except Exception:
        name = f"NVIDIA GPU {index}"

    unified = False
    total_mb: int | None = None
    used_mb: int | None = None
    source: str | None = None
    try:
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        total_mb = int(memory.total / (1024 * 1024))
        used_mb = int(memory.used / (1024 * 1024))
        source = "nvml"
    except Exception as exc:
        if _nvml_not_supported(pynvml, exc):
            unified = True
            system = psutil.virtual_memory()
            total_mb = int(system.total / (1024 * 1024))
            used_mb = int((system.total - system.available) / (1024 * 1024))
            source = "unified-system-memory"

    try:
        utilization = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
    except Exception:
        utilization = None
    try:
        temperature = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
    except Exception:
        temperature = None
    try:
        power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
    except Exception:
        power = None
    try:
        major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
        capability = f"{major}.{minor}"
    except Exception:
        capability = None
    try:
        reasons = pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle)
        throttling = bool(reasons & ~pynvml.nvmlClocksThrottleReasonGpuIdle)
    except Exception:
        throttling = False

    device: dict[str, Any] = {
        "index": index,
        "name": name,
        "vendor": "NVIDIA",
        "backend": "cuda",
        "memory_total_mb": total_mb,
        "memory_used_mb": used_mb,
        "memory_source": source,
        "process_memory_mb": _process_memory_mb(pynvml, handle),
        "utilization_percent": utilization,
        "temperature_c": temperature,
        "power_watts": power,
        "compute_capability": capability,
        "throttling": throttling,
        "driver_version": driver,
        "unified_memory": unified,
    }
    if unified:
        device["note"] = (
            "Birlesik bellek (or. DGX Spark GB10): NVML GPU bellegini raporlamaz; "
            "toplam ve kullanim sistem bellegidir. Surec basina GPU bellegi "
            "process_memory_mb alanindadir."
        )
    return device


def _nvidia_gpus() -> list[dict[str, Any]]:
    try:
        import pynvml
    except ImportError:
        return []
    try:
        pynvml.nvmlInit()
    except Exception:
        return []

    try:
        driver: str | None = _text(pynvml.nvmlSystemGetDriverVersion())
    except Exception:
        driver = None
    try:
        count = int(pynvml.nvmlDeviceGetCount())
    except Exception:
        return []

    gpus: list[dict[str, Any]] = []
    for index in range(count):
        try:
            gpus.append(_nvidia_device(pynvml, index, driver))
        except Exception as exc:
            # A device whose handle cannot be obtained is skipped; the others are kept.
            print(f"UYARI: GPU {index} okunamadi: {exc}", file=sys.stderr)
    return gpus


@lru_cache(maxsize=1)
def _apple_gpu_static() -> dict[str, Any] | None:
    """Apple Silicon GPU info (the static part, read once)."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    try:
        raw = subprocess.run(
            # Full path: resolving via PATH would mean picking an executable
            # that depends on the environment.
            ["/usr/sbin/system_profiler", "-json", "SPDisplaysDataType"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        ).stdout
        data = json.loads(raw)
        displays = data.get("SPDisplaysDataType") or []
        if not displays:
            return None
        entry = displays[0]
        cores = entry.get("sppci_cores")
        return {
            "name": entry.get("sppci_model") or entry.get("_name") or "Apple GPU",
            "vendor": "Apple",
            "backend": "mps",
            "core_count": int(cores) if cores and str(cores).isdigit() else None,
        }
    except Exception:
        return {
            "name": "Apple Silicon GPU",
            "vendor": "Apple",
            "backend": "mps",
            "core_count": None,
        }


def _apple_gpu() -> list[dict[str, Any]]:
    static = _apple_gpu_static()
    if static is None:
        return []
    memory = psutil.virtual_memory()
    # Unified memory: the share that can be given to the GPU is limited by the
    # operating system (Apple default ~75%).
    return [
        {
            "index": 0,
            "name": static["name"],
            "vendor": "Apple",
            "backend": "mps",
            "core_count": static.get("core_count"),
            "memory_total_mb": int(memory.total / (1024 * 1024)),
            "memory_used_mb": int((memory.total - memory.available) / (1024 * 1024)),
            "utilization_percent": None,
            "temperature_c": None,
            "power_watts": None,
            "compute_capability": None,
            "throttling": False,
            "driver_version": platform.mac_ver()[0] or None,
            "unified_memory": True,
            "note": (
                "Birlesik bellek: GPU ve CPU ayni havuzu paylasir. Kullanim "
                "yuzdesi macOS tarafindan ayricalik olmadan raporlanmaz."
            ),
        }
    ]


def detect_gpus() -> list[dict[str, Any]]:
    gpus = _nvidia_gpus()
    if gpus:
        return gpus
    return _apple_gpu()


# --- Memory bandwidth measurement ------------------------------------------


def measure_memory_bandwidth(size_mb: int = 256, repeats: int = 5) -> dict[str, Any] | None:
    """MEASURES system memory bandwidth (does not estimate it).

    A STREAM-like copy test. It gives the achievable bandwidth, which is below
    the peak value in the vendor's catalog. On unified-memory machines (Apple
    Silicon) the GPU uses the same pool, so it is a reasonable proxy for the
    tokens/s estimate; on discrete GPUs the VRAM bandwidth is much higher than
    this and this measurement is not used.
    """
    try:
        import numpy as np
    except ImportError:
        return None

    elements = (size_mb * 1024 * 1024) // 8
    source = np.ones(elements, dtype=np.float64)
    destination = np.empty_like(source)

    # Warm-up
    np.copyto(destination, source)

    best_seconds = float("inf")
    for _ in range(repeats):
        started = time.perf_counter()
        np.copyto(destination, source)
        elapsed = time.perf_counter() - started
        best_seconds = min(best_seconds, elapsed)

    if best_seconds <= 0:
        return None
    # Copy: 1 read + 1 write
    moved_bytes = source.nbytes * 2
    gbps = moved_bytes / best_seconds / 1e9
    return {
        "measured_gbps": round(gbps, 1),
        "method": "stream-copy",
        "size_mb": size_mb,
        "repeats": repeats,
        "note": (
            "Ulasilabilir sistem bellek bant genisligi (CPU tarafindan olculdu). "
            "Birlesik bellekli makinelerde token/sn tahmini icin kullanilir."
        ),
    }


# --- System measurements -----------------------------------------------------


def cpu_info() -> dict[str, Any]:
    frequency = None
    try:
        current = psutil.cpu_freq()
        frequency = round(current.current, 1) if current else None
    except Exception:
        frequency = None
    return {
        "logical_cores": psutil.cpu_count(logical=True),
        "physical_cores": psutil.cpu_count(logical=False),
        "usage_percent": psutil.cpu_percent(interval=0.2),
        "per_core_percent": psutil.cpu_percent(interval=None, percpu=True),
        "frequency_mhz": frequency,
        "load_average": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        "model": cpu_model(),
    }


# ARM core IDs (`CPU part`, implementer 0x41); the same table in the backend:
# backend/app/services/host_metrics.py ARM_CPU_PARTS.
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


def cpu_model() -> str | None:
    """CPU model: /proc/cpuinfo on Linux (core types on ARM), sysctl on macOS."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            text = handle.read()
    except OSError:
        text = ""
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
    if parts:
        ordered = sorted(parts.items(), key=lambda item: (-item[1], item[0]))
        return " + ".join(f"{count} x {name}" for name, count in ordered)
    if platform.system() == "Darwin":
        try:
            import subprocess

            out = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if out.stdout.strip():
                return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or None


def memory_info() -> dict[str, Any]:
    memory = psutil.virtual_memory()
    swap = psutil.swap_memory()
    return {
        "total_mb": int(memory.total / (1024 * 1024)),
        "available_mb": int(memory.available / (1024 * 1024)),
        "used_mb": int((memory.total - memory.available) / (1024 * 1024)),
        "used_percent": round(memory.percent, 2),
        "swap_total_mb": int(swap.total / (1024 * 1024)),
        "swap_used_mb": int(swap.used / (1024 * 1024)),
    }


def disk_info(paths: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for path in paths:
        try:
            usage = shutil.disk_usage(path)
        except OSError:
            continue
        out.append(
            {
                "path": path,
                "total_bytes": usage.total,
                "used_bytes": usage.used,
                "free_bytes": usage.free,
                "used_percent": round(usage.used / usage.total * 100, 2) if usage.total else 0.0,
            }
        )
    return out


def host_info() -> dict[str, Any]:
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "boot_time": psutil.boot_time(),
        "uptime_seconds": int(time.time() - psutil.boot_time()),
    }


def suggest_profile(
    gpus: list[dict[str, Any]],
    memory: dict[str, Any],
    bandwidth: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Suggest a capacity profile from the measured hardware."""
    if not gpus:
        return {
            "backend": "cpu",
            "accelerator_memory_mb": memory["total_mb"],
            "unified_memory": False,
            "name": f"Yalnizca CPU ({memory['total_mb'] // 1024} GB RAM)",
            "memory_bandwidth_gbps": bandwidth["measured_gbps"] if bandwidth else None,
        }
    gpu = gpus[0]
    unified = bool(gpu.get("unified_memory"))
    return {
        "backend": gpu["backend"],
        "accelerator_memory_mb": gpu.get("memory_total_mb") or memory["total_mb"],
        "unified_memory": unified,
        "name": gpu["name"],
        "compute_capability": gpu.get("compute_capability"),
        # On a discrete GPU the VRAM bandwidth differs from system memory's;
        # the measured value only means something on unified memory.
        "memory_bandwidth_gbps": (bandwidth["measured_gbps"] if (bandwidth and unified) else None),
    }


def collect(disk_paths: list[str], *, benchmark: bool = False) -> dict[str, Any]:
    gpus = detect_gpus()
    memory = memory_info()
    bandwidth = measure_memory_bandwidth() if benchmark else None
    return {
        "agent_version": AGENT_VERSION,
        "collected_at": time.time(),
        "source": "host-agent",
        "host": host_info(),
        "cpu": cpu_info(),
        "memory": memory,
        "disks": disk_info(disk_paths),
        "gpus": gpus,
        "memory_bandwidth": bandwidth,
        "suggested_profile": suggest_profile(gpus, memory, bandwidth),
    }


# --- HTTP server -------------------------------------------------------------


class AgentHandler(BaseHTTPRequestHandler):
    token: str = ""
    disk_paths: list[str] = ["/"]
    benchmark_on_start: bool = False
    _bandwidth_cache: dict[str, Any] | None = None

    def _unauthorized(self) -> None:
        self.send_response(401)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"error":"unauthorized"}')

    def _json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._json({"status": "ok", "agent_version": AGENT_VERSION})
            return
        if self.path not in {"/metrics", "/metrics/"}:
            self._json({"error": "not_found"}, status=404)
            return
        if self.token:
            header = self.headers.get("Authorization", "")
            if header != f"Bearer {self.token}":
                self._unauthorized()
                return
        try:
            payload = collect(self.disk_paths)
            # Measuring bandwidth is expensive: it is measured once and cached.
            if AgentHandler.benchmark_on_start:
                if AgentHandler._bandwidth_cache is None:
                    AgentHandler._bandwidth_cache = measure_memory_bandwidth()
                payload["memory_bandwidth"] = AgentHandler._bandwidth_cache
                payload["suggested_profile"] = suggest_profile(
                    payload["gpus"], payload["memory"], AgentHandler._bandwidth_cache
                )
            self._json(payload)
        except Exception as exc:  # pragma: no cover
            self._json({"error": "collect_failed", "detail": str(exc)}, status=500)

    def log_message(self, fmt: str, *args: Any) -> None:
        return  # suppress access logs


def is_loopback(host: str) -> bool:
    """Whether the address is reachable only from this machine (127.0.0.0/8, ::1, localhost)."""
    import ipaddress

    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Akort host donanim olcum ajani")
    # Linux + Docker: the container reaches the agent through `host.docker.internal`
    # (the docker0 bridge address, e.g. 172.17.0.1); a request to 127.0.0.1
    # comes only from the host (BUG-DEPLOY-10). `make agent` picks the docker0
    # address on Linux. On macOS/Windows Docker Desktop forwards to loopback.
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9109)
    parser.add_argument(
        "--disk-path",
        action="append",
        default=None,
        help="Izlenecek disk yolu (birden fazla kez verilebilir)",
    )
    parser.add_argument("--once", action="store_true", help="Bir kez olc ve yazdir")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Bellek bant genisligini olc (ilk calistirmada onerilir, ~2 sn)",
    )
    args = parser.parse_args()

    disk_paths = args.disk_path or [os.path.expanduser("~"), "/"]
    disk_paths = list(dict.fromkeys(disk_paths))

    if args.once:
        print(
            json.dumps(collect(disk_paths, benchmark=args.benchmark), indent=2, ensure_ascii=False)
        )
        return 0

    AgentHandler.token = os.environ.get("AKORT_AGENT_TOKEN", "")
    AgentHandler.disk_paths = disk_paths
    AgentHandler.benchmark_on_start = args.benchmark
    if not AgentHandler.token:
        if not is_loopback(args.host):
            # The docker0 address is open to every container on the same machine;
            # listening without a token would expose the hardware info to everyone.
            print(
                f"HATA: {args.host} geri donus (loopback) adresi degil; "
                "AKORT_AGENT_TOKEN (.env HOST_AGENT_TOKEN) tanimlanmadan dinlenmez.",
                file=sys.stderr,
            )
            return 2
        print(
            "UYARI: AKORT_AGENT_TOKEN tanimli degil; ajan kimlik dogrulamasi yapmayacak.",
            file=sys.stderr,
        )

    server = ThreadingHTTPServer((args.host, args.port), AgentHandler)
    print(
        f"Akort host agent {AGENT_VERSION} — http://{args.host}:{args.port}/metrics "
        f"(disk: {', '.join(disk_paths)})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nkapatiliyor...", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
