"""Per-process CUDA memory cap (unified memory safety).

Why: on NVIDIA DGX Spark (GB10) the GPU and CPU share the same ~119.7 GiB
pool. There `cudaMalloc` succeeds until the driver runs out of room; the cgroup
(`docker --memory`) does NOT count CUDA allocations. A training run that
overflows memory can lock up the host instead of raising a Python
`OutOfMemoryError` (everything including SSH freezes, a power cycle is needed)
and the platform's OOM detection / automatic downsizing loop never fires.

`torch.cuda.set_per_process_memory_fraction` puts a cap on torch's own
allocator: going over it becomes `torch.OutOfMemoryError` before reaching the
driver. Training scripts already catch this and exit with code 2 (OOM), and the
platform closes the job as `oom` and retries with a smaller configuration.

Scope limit: the cap covers ONLY the torch allocator. cuBLAS/cuDNN
workspaces, NCCL and allocations of non-torch libraries (e.g. vLLM's separate
engine process) stay outside; that is why the fraction is not set close to
100%. vLLM has its own calculation (export/vllm_export.py).

The value comes from the platform via an environment variable (`local-docker`
provider, TRAINING_CUDA_MEMORY_FRACTION). If the variable is absent nothing is
done and torch is NOT IMPORTED: torch-free templates (tabular) and the macOS
host path are unaffected.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ENV_FRACTION = "MTP_CUDA_MEMORY_FRACTION"

# A cap below this fraction is meaningless (not even the model can load); this
# prevents a mistyped value (e.g. "5" instead of "0.05") from being applied silently.
MIN_FRACTION = 0.05


def parse_fraction(raw: str | None) -> float | None:
    """Validate the environment variable. None if invalid, empty or off (0)."""
    if raw is None or not str(raw).strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if value <= 0 or value > 1:
        return None
    return max(value, MIN_FRACTION)


def apply_cuda_memory_limit(
    env: Mapping[str, str] | None = None, *, torch_module: Any | None = None
) -> float | None:
    """Apply the cap; return the applied fraction (or None). Never raises."""
    source = os.environ if env is None else env
    fraction = parse_fraction(source.get(ENV_FRACTION))
    if fraction is None:
        return None
    torch = torch_module
    if torch is None:
        try:
            import torch
        except ImportError:
            return None
    try:
        if not torch.cuda.is_available():
            return None
        device = torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(fraction, device)
        total_mb = torch.cuda.get_device_properties(device).total_memory / (1024 * 1024)
    except Exception as exc:  # a safety measure does not stop training
        print(f"[memory_guard] Could not apply the CUDA memory cap: {exc}", flush=True)
        return None
    print(
        f"[memory_guard] CUDA memory cap: fraction {fraction:g} "
        f"(~{int(total_mb * fraction)} / {int(total_mb)} MB). Exceeding it is an OOM (exit 2).",
        flush=True,
    )
    return fraction


def prefer_pread_loading(
    env: Mapping[str, str] | None = None, *, modeling_utils: Any | None = None
) -> bool:
    """On unified memory, switch transformers' safetensors reads to `pread`.

    transformers 5 opens every shard with `safe_open(..., backend="mmap")` and
    does not close the handles until loading finishes. On the mmap path the pages
    of every tensor read stay in anon memory while the handle is open: as model
    weights move to the GPU, a copy also accumulates on the CPU. On a discrete GPU
    this is host RAM and is released at the end of loading; on unified memory it
    is in the same pool as the GPU copy and the peak is twice the model (Spark,
    2026-10-14: loading Qwen2.5-7B, anon 15 GB, device usage 30 GB; for 32B
    ~130 GB, pool 121 GB). On the `pread` path the peak is the largest single
    tensor (1.5B: mmap +2,946 MB, pread +890 MB). Only `backend="mmap"`
    requests change.
    """
    source = os.environ if env is None else env
    if str(source.get("MTP_UNIFIED_MEMORY") or "") != "1":
        return False
    module = modeling_utils
    if module is None:
        try:
            from transformers import modeling_utils as module
        except Exception:  # template without transformers (tabular) or an old version
            return False
    original = getattr(module, "safe_open", None)
    if original is None or getattr(original, "_mtp_pread", False):
        return False

    def safe_open(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("backend") == "mmap":
            kwargs["backend"] = "pread"
        return original(*args, **kwargs)

    safe_open._mtp_pread = True  # type: ignore[attr-defined]
    module.safe_open = safe_open
    print(
        "[memory_guard] Unified memory: weights are read from safetensors with pread "
        "(the mmap path keeps a copy of the model on the CPU during loading).",
        flush=True,
    )
    return True


def report_host_memory_limit(env: Mapping[str, str] | None = None) -> int | None:
    """Write the host RAM limit (cgroup) set by the platform to the job log.

    The limit lives in the platform (`training_job_memory_limit_mb`); here it is
    only made visible: for a job that ends with OOMKilled, the user sees in the
    log what they exceeded. Writes nothing if the variable is absent or invalid.
    """
    source = os.environ if env is None else env
    try:
        limit = int(str(source.get("MTP_HOST_MEMORY_LIMIT_MB") or "0"))
    except ValueError:
        return None
    if limit <= 0:
        return None
    print(
        f"[memory_guard] Host RAM limit: {limit} MB (cgroup). Exceeding it stops the "
        "container (OOMKilled).",
        flush=True,
    )
    return limit


# --- vLLM (vllm-ready export verification) --------------------------------

# Old fixed value. Reasonable on a discrete GPU; on unified memory (DGX Spark) the
# fraction applies to ALL system memory and leaves no share for the operating
# system -> host lockup (BUG-DEPLOY-12). The platform passes the upper limit
# from the VLLM_GPU_MEMORY_UTILIZATION setting.
DEFAULT_GPU_MEMORY_UTILIZATION = 0.85
MIN_UTILIZATION = 0.05
MAX_UTILIZATION = 0.95
DEFAULT_HOST_RESERVE_MB = 8192
# On a discrete GPU, vLLM refuses to start if the share requested at startup
# (fraction x total) is larger than the currently FREE memory. The desktop and
# other processes share the card (Arch, RTX 4060: 5.87 of 7.7 GiB free, 0.85 ->
# 6.54 GiB requested). The reserve is for the engine process's own CUDA context
# (the measurement is taken BEFORE it).
DEFAULT_GPU_RESERVE_MB = 768


def read_gpu_memory() -> dict[str, int]:
    """Free/total memory (MB) of the first visible GPU, via NVML; {} if unreadable.

    Not read with torch: that opens a CUDA context in the parent process and
    shrinks the memory left to the vLLM engine process by ~300 MB. On a single
    GPU, NVML and CUDA ordering are the same; the first numeric entry of
    CUDA_VISIBLE_DEVICES is honoured.
    """
    try:
        import pynvml  # type: ignore[import-not-found]

        pynvml.nvmlInit()
        try:
            first = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0].strip()
            index = int(first) if first.isdigit() else 0
            info = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(index))
            return {
                "free": int(info.free) // (1024 * 1024),
                "total": int(info.total) // (1024 * 1024),
            }
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return {}


def process_memory_peak(env: Mapping[str, str] | None = None) -> dict[str, Any] | None:
    """This process's own memory peak (MB); None if torch is not loaded or no CUDA.

    The platform measures a job's peak as the difference in device usage from
    the value before the job. When several jobs run at once this difference also
    includes the other jobs' memory; the peak and the memory estimate learned
    from it get inflated and wrong. The process's own measurement covers only
    itself: the peak reserved by the torch allocator and the process's RSS peak.
    On unified memory both draw from the same pool (the cgroup does not count
    CUDA), so the sum is the job's share; on a discrete GPU only the allocator
    counts.

    torch is NOT IMPORTED: if it is not loaded (torch-free template) there is no
    measurement.
    """
    import sys

    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        if not torch.cuda.is_available() or not torch.cuda.is_initialized():
            return None
        cuda_mb = int(torch.cuda.max_memory_reserved()) // (1024 * 1024)
    except Exception:
        return None
    try:
        import resource

        # On Linux ru_maxrss is in kB.
        rss_mb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) // 1024
    except Exception:
        rss_mb = 0
    source = os.environ if env is None else env
    return {
        "cuda_reserved_peak_mb": cuda_mb,
        "rss_peak_mb": rss_mb,
        "unified_memory": str(source.get("MTP_UNIFIED_MEMORY") or "") == "1",
    }


def read_meminfo(path: str = "/proc/meminfo") -> dict[str, int]:
    """/proc/meminfo -> {field: MB}. Inside a container these are host values too."""
    values: dict[str, int] = {}
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return values
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            # Values are in kB.
            values[name.strip()] = int(parts[0]) // 1024
    return values


def _float(source: Mapping[str, str], key: str) -> float | None:
    try:
        return float(source.get(key) or "")
    except ValueError:
        return None


def vllm_gpu_memory_utilization(
    env: Mapping[str, str] | None = None,
    meminfo: Mapping[str, int] | None = None,
    gpu_memory: Mapping[str, int] | None = None,
) -> tuple[float, str]:
    """vLLM `gpu_memory_utilization` and how it was found.

    1. Upper limit: MTP_VLLM_GPU_MEMORY_UTILIZATION (platform setting), 0.85
       if invalid. A value outside [0.05, 0.95] falls back to the default.
    2. If a per-process CUDA cap is set (MTP_CUDA_MEMORY_FRACTION), the
       fraction cannot exceed it.
    3. On unified memory (MTP_UNIFIED_MEMORY=1) the fraction applies to the
       WHOLE pool; so it is COMPUTED from the current free memory minus the
       operating system's share: (MemAvailable - reserve) / MemTotal. If a
       training run or another job holds memory, the fraction shrinks by itself.
    4. On a discrete GPU the fraction cannot exceed the card's current free
       memory: (free - MTP_GPU_MEMORY_RESERVE_MB) / total. If GPU info cannot
       be read (no NVML) this step is skipped.
    """
    source = os.environ if env is None else env
    value = _float(source, "MTP_VLLM_GPU_MEMORY_UTILIZATION")
    if value is None or not MIN_UTILIZATION <= value <= MAX_UTILIZATION:
        value = DEFAULT_GPU_MEMORY_UTILIZATION
    basis = "ayar"
    cap = _float(source, "MTP_CUDA_MEMORY_FRACTION")
    if cap is not None and 0.0 < cap < value:
        value, basis = cap, "surec-tavani"
    if str(source.get("MTP_UNIFIED_MEMORY") or "") == "1":
        info = read_meminfo() if meminfo is None else meminfo
        total = info.get("MemTotal") or 0
        available = info.get("MemAvailable")
        reserve = _float(source, "MTP_HOST_MEMORY_RESERVE_MB")
        reserve_mb = DEFAULT_HOST_RESERVE_MB
        if reserve is not None and reserve >= 0:
            reserve_mb = int(reserve)
        if total > 0 and available is not None:
            computed = (available - reserve_mb) / total
            if computed < value:
                value, basis = computed, "birlesik-bellek-bos-alan"
    else:
        gpu = read_gpu_memory() if gpu_memory is None else gpu_memory
        gpu_total, gpu_free = gpu.get("total") or 0, gpu.get("free")
        gpu_reserve = _float(source, "MTP_GPU_MEMORY_RESERVE_MB")
        reserve_gpu_mb = DEFAULT_GPU_RESERVE_MB
        if gpu_reserve is not None and gpu_reserve >= 0:
            reserve_gpu_mb = int(gpu_reserve)
        if gpu_total > 0 and gpu_free is not None:
            computed = (gpu_free - reserve_gpu_mb) / gpu_total
            if computed < value:
                value, basis = computed, "ayrik-gpu-bos-alan"
    if value < MIN_UTILIZATION:
        where = "unified memory" if basis == "birlesik-bellek-bos-alan" else "GPU"
        raise RuntimeError(
            f"Not enough free memory for the vLLM check ({where}). "
            "Wait for the running training or session to finish, or turn off "
            "the check (verify_load)."
        )
    return round(value, 3), basis


# How much of MemFree vLLM's startup check may use (measurement margin).
STARTUP_FREE_MARGIN = 0.9


def unified_startup_utilization(
    utilization: float, meminfo: Mapping[str, int] | None = None
) -> float:
    """Fraction to give vLLM's startup check on unified memory.

    At startup vLLM compares the free memory from `torch.cuda.mem_get_info()`
    with `total x fraction` and does not start if it is less. On GB10 this free
    memory is MemFree; the (reclaimable) file cache is not included. Live
    (2026-10-14, DGX Spark): with MemAvailable at 115 GB, CUDA showed 26.7 GB of
    121.6 GB free; allocating 20 GB more than free succeeded as the kernel
    dropped its cache.

    When the KV cache is given in bytes (`--kv-cache-memory-bytes`), the fraction
    is used only for this check; it is lowered enough to fit the current
    MemFree. The KV size is the platform's calculation and does not depend on
    the fraction.
    """
    info = read_meminfo() if meminfo is None else meminfo
    total, free = info.get("MemTotal") or 0, info.get("MemFree")
    if total <= 0 or free is None:
        return utilization
    fits = free * STARTUP_FREE_MARGIN / total
    return round(max(0.01, min(utilization, fits)), 3)
