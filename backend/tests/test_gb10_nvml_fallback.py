"""NVIDIA DGX Spark (GB10): the NVML memory query returns "Not Supported" (S3).

This machine has no NVIDIA; the behaviour is exercised with a fake `pynvml`. The fake
module carries both error forms of the real pynvml: the `NVMLError.value` return code
and the `NVMLError_NotSupported` subclass.

Proven: BUG-DEPLOY-8 (the host agent lost the GPU), BUG-DEPLOY-9
(local-docker telemetry None on every sample, node VRAM 8188), BUG-DEPLOY-16
(GPU-less node shown as "1 GPU"), M6 (preflight capacity from a single source).
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
MB = 1024 * 1024
# MemTotal of GB10 on DGX OS 7.6 (measured 2026-10-15; same as the GB10 profile).
HOST_TOTAL_MB = 124_542
HOST_USED_MB = 20_000


class NVMLError(Exception):
    def __init__(self, value: int) -> None:
        super().__init__(f"NVML error code {value}")
        self.value = value


class NVMLError_NotSupported(NVMLError):  # noqa: N801 - pynvml's name
    def __init__(self) -> None:
        super().__init__(3)


class _Memory:
    def __init__(self, total_mb: int, used_mb: int) -> None:
        self.total = total_mb * MB
        self.used = used_mb * MB


class _Process:
    def __init__(self, used_mb: int | None) -> None:
        self.usedGpuMemory = None if used_mb is None else used_mb * MB


def fake_nvml(
    *,
    name: str = "NVIDIA GB10",
    memory: _Memory | Exception | None = None,
    processes: list[_Process] | None = None,
    capability: tuple[int, int] = (12, 1),
    count: int = 1,
) -> types.SimpleNamespace:
    """GB10 default: the memory query is unsupported, the rest works."""
    memory_result = NVMLError_NotSupported() if memory is None else memory

    def get_memory(_handle: Any) -> _Memory:
        if isinstance(memory_result, Exception):
            raise memory_result
        return memory_result

    return types.SimpleNamespace(
        NVML_ERROR_NOT_SUPPORTED=3,
        NVMLError=NVMLError,
        NVMLError_NotSupported=NVMLError_NotSupported,
        NVML_TEMPERATURE_GPU=0,
        nvmlClocksThrottleReasonGpuIdle=1,
        nvmlInit=lambda: None,
        nvmlDeviceGetCount=lambda: count,
        nvmlDeviceGetHandleByIndex=lambda index: f"handle-{index}",
        nvmlDeviceGetName=lambda _h: name.encode(),
        nvmlDeviceGetMemoryInfo=get_memory,
        nvmlDeviceGetUtilizationRates=lambda _h: types.SimpleNamespace(gpu=87),
        nvmlDeviceGetTemperature=lambda _h, _kind: 61,
        nvmlDeviceGetPowerUsage=lambda _h: 95_500,
        nvmlDeviceGetCudaComputeCapability=lambda _h: capability,
        nvmlDeviceGetCurrentClocksThrottleReasons=lambda _h: 0,
        nvmlDeviceGetComputeRunningProcesses=lambda _h: list(processes or []),
        nvmlSystemGetDriverVersion=lambda: b"580.159.03",
        nvmlSystemGetCudaDriverVersion=lambda: 13000,
    )


def _host_memory() -> tuple[int, int]:
    return HOST_TOTAL_MB, HOST_USED_MB


# --- backend: services/nvml_telemetry ---------------------------------------


def test_gb10_memory_comes_from_the_unified_pool() -> None:
    from app.services import nvml_telemetry

    nvml = fake_nvml(processes=[_Process(4096), _Process(1024)])
    device = nvml_telemetry.read_device(nvml, 0, host_memory=_host_memory)

    assert device.unified_memory is True
    assert device.memory_source == nvml_telemetry.MEMORY_SOURCE_UNIFIED
    assert (device.memory_total_mb, device.memory_used_mb) == (HOST_TOTAL_MB, HOST_USED_MB)
    # A memory error does NOT DROP the other fields (it used to be a single try).
    assert device.utilization_percent == 87.0
    assert device.temperature_c == 61.0
    assert device.power_watts == pytest.approx(95.5)
    assert device.compute_capability == "12.1"
    # The only memory figure NVML reports on GB10: process memory.
    assert device.process_memory_mb == 5120


def test_the_not_supported_subclass_is_recognised_too() -> None:
    from app.services import nvml_telemetry

    class OnlySubclass(Exception):
        pass

    nvml = fake_nvml(memory=OnlySubclass())
    nvml.NVMLError_NotSupported = OnlySubclass
    device = nvml_telemetry.read_device(nvml, 0, host_memory=_host_memory)
    assert device.unified_memory is True


def test_a_discrete_gpu_reports_nvml_memory() -> None:
    from app.services import nvml_telemetry

    nvml = fake_nvml(name="NVIDIA GeForce RTX 5090", memory=_Memory(32_607, 1_200))
    device = nvml_telemetry.read_device(nvml, 0, host_memory=_host_memory)
    assert device.unified_memory is False
    assert device.memory_source == nvml_telemetry.MEMORY_SOURCE_NVML
    assert (device.memory_total_mb, device.memory_used_mb) == (32_607, 1_200)


def test_other_memory_errors_are_not_mistaken_for_unified_memory() -> None:
    """A lost GPU (NVML_ERROR_GPU_IS_LOST=15) is NOT unified memory; nothing is made up."""
    from app.services import nvml_telemetry

    nvml = fake_nvml(memory=NVMLError(15))
    device = nvml_telemetry.read_device(nvml, 0, host_memory=_host_memory)
    assert device.unified_memory is False
    assert device.memory_total_mb is None and device.memory_used_mb is None
    assert device.memory_source is None
    assert device.utilization_percent == 87.0


def test_unreadable_process_memory_is_unknown_not_zero() -> None:
    from app.services import nvml_telemetry

    nvml = fake_nvml(processes=[_Process(None)])
    device = nvml_telemetry.read_device(nvml, 0, host_memory=_host_memory)
    assert device.process_memory_mb is None
    idle = nvml_telemetry.read_device(fake_nvml(processes=[]), 0, host_memory=_host_memory)
    assert idle.process_memory_mb == 0


def test_snapshot_formats_the_cuda_version_and_keeps_readable_devices() -> None:
    from app.services import nvml_telemetry

    nvml = fake_nvml(count=2)
    original = nvml.nvmlDeviceGetHandleByIndex

    def handle(index: int) -> str:
        if index == 1:
            raise NVMLError(15)
        return original(index)

    nvml.nvmlDeviceGetHandleByIndex = handle
    found = nvml_telemetry.snapshot(nvml, host_memory=_host_memory)
    assert found is not None
    assert found.driver_version == "580.159.03"
    assert found.cuda_version == "13.0"
    assert [d.index for d in found.devices] == [0]
    assert nvml_telemetry.format_cuda_version(12040) == "12.4"
    assert nvml_telemetry.format_cuda_version("bozuk") is None


# --- backend: local-docker node definition and telemetry ---------------------


@pytest.fixture
def gb10_provider(monkeypatch: pytest.MonkeyPatch) -> Any:
    from app.compute.local_docker import LocalDockerProvider
    from app.services import nvml_telemetry

    provider = LocalDockerProvider()
    nvml = fake_nvml(processes=[_Process(2048)])
    monkeypatch.setattr(provider, "_nvml", lambda: nvml)
    monkeypatch.setattr(nvml_telemetry, "host_memory_mb", _host_memory)
    return provider


async def test_describe_node_on_gb10(gb10_provider: Any) -> None:
    node = await gb10_provider.describe_node()
    assert node.gpu_model == "NVIDIA GB10"
    assert node.gpu_count == 1
    # It used to stay at GPU_VRAM_TOTAL_MB (8188).
    assert node.vram_total_mb == HOST_TOTAL_MB
    assert node.driver_version == "580.159.03"
    assert node.cuda_version == "13.0"
    assert node.meta["backend"] == "cuda"
    assert node.meta["unified_memory"] is True
    assert node.meta["compute_capability"] == "12.1"
    assert node.meta["memory_source"] == "unified-system-memory"


async def test_sample_gpu_on_gb10_is_measured_not_none(gb10_provider: Any) -> None:
    sample = await gb10_provider.sample_gpu()
    assert sample is not None
    assert (sample.vram_total_mb, sample.vram_used_mb) == (HOST_TOTAL_MB, HOST_USED_MB)
    assert sample.utilization_percent == 87.0
    assert sample.temperature_c == 61.0


async def test_a_node_without_nvml_does_not_claim_a_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """BUG-DEPLOY-16: `gpu_count or 1` showed a GPU-less container as "1 GPU"."""
    from app.compute.local_docker import LocalDockerProvider

    provider = LocalDockerProvider()
    monkeypatch.setattr(provider, "_nvml", lambda: None)
    node = await provider.describe_node()
    assert node.gpu_count == 0
    assert "unified_memory" not in node.meta
    assert await provider.sample_gpu() is None


async def test_the_node_record_learns_unified_memory(gb10_provider: Any) -> None:
    from app.models.infra import ComputeNode
    from app.services.nodes import apply_node_info

    record = ComputeNode(hostname="spark-0", backend="cpu", unified_memory=False)
    apply_node_info(record, await gb10_provider.describe_node())
    assert record.backend == "cuda"
    assert record.unified_memory is True
    assert record.vram_total_mb == HOST_TOTAL_MB


# --- M6: preflight capacity from a single source -----------------------------


async def test_preflight_capacity_uses_the_single_usable_fraction() -> None:
    from app.services import hardware
    from app.services.training_jobs import _node_capacity_mb

    gb10 = types.SimpleNamespace(vram_total_mb=HOST_TOTAL_MB, unified_memory=True)
    capacity, source = await _node_capacity_mb(gb10)
    assert source == "node_unified_memory"
    assert capacity == int(HOST_TOTAL_MB * hardware.UNIFIED_USABLE_FRACTION)
    # The SAME value as the GB10 profile on the hardware page.
    profile = hardware.get_profile("dgx-spark-gb10-128gb")
    assert profile is not None and profile.usable_memory_mb == capacity

    discrete = types.SimpleNamespace(vram_total_mb=24_564, unified_memory=False)
    capacity, source = await _node_capacity_mb(discrete)
    assert source == "node"
    assert capacity == hardware.usable_memory_mb(24_564, unified_memory=False)


async def test_preflight_without_a_node_uses_the_active_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It used to fall back to GPU_VRAM_TOTAL_MB (8188); now the active profile (with source)."""
    from app.services import hardware
    from app.services.training_jobs import _node_capacity_mb

    async def active(key: str | None = None) -> tuple[Any, str]:
        return hardware.get_profile("dgx-spark-gb10-128gb"), "configured"

    monkeypatch.setattr(hardware, "resolve_active_profile", active)
    capacity, source = await _node_capacity_mb(None)
    assert source == "profile:configured"
    assert capacity == int(124_542 * 0.75)


def test_every_profile_uses_the_shared_fractions() -> None:
    from app.services import hardware

    for profile in hardware.PROFILES:
        if profile.backend == hardware.ComputeBackend.CPU:
            continue
        expected = hardware.usable_fraction(unified_memory=profile.unified_memory)
        assert profile.usable_memory_fraction == expected, profile.key


def test_the_measured_compute_capability_reaches_the_profile() -> None:
    """BUG-DEPLOY-15: custom_profile lost the measured compute_capability."""
    import inspect

    from app.services import hardware

    source = inspect.getsource(hardware.measured_profile)
    assert 'compute_capability=detected.get("compute_capability")' in source
    profile = hardware.measured_profile(
        {
            "name": "NVIDIA GB10",
            "backend": "cuda",
            "accelerator_memory_mb": 124_542,
            "unified_memory": True,
            "compute_capability": "12.1",
        }
    )
    assert profile is not None and profile.compute_capability == "12.1"


# --- host agent: same rule (BUG-DEPLOY-8) ------------------------------------


@pytest.fixture
def host_agent(monkeypatch: pytest.MonkeyPatch) -> Any:
    spec = importlib.util.spec_from_file_location(
        "host_agent_under_test", REPO / "agent/host_agent.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _patch_psutil_memory(monkeypatch: pytest.MonkeyPatch, module: Any) -> None:
    memory = types.SimpleNamespace(
        total=HOST_TOTAL_MB * MB,
        available=(HOST_TOTAL_MB - HOST_USED_MB) * MB,
        percent=16.3,
    )
    monkeypatch.setattr(module.psutil, "virtual_memory", lambda: memory)


def test_host_agent_keeps_the_gb10_gpu(host_agent: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml(processes=[_Process(3072)]))
    _patch_psutil_memory(monkeypatch, host_agent)

    gpus = host_agent._nvidia_gpus()
    assert len(gpus) == 1, "GB10 disappeared: the profile came out as 'CPU only'"
    gpu = gpus[0]
    assert gpu["unified_memory"] is True
    assert gpu["memory_source"] == "unified-system-memory"
    assert gpu["memory_total_mb"] == HOST_TOTAL_MB
    assert gpu["process_memory_mb"] == 3072
    assert gpu["compute_capability"] == "12.1"

    profile = host_agent.suggest_profile(gpus, host_agent.memory_info())
    assert profile["backend"] == "cuda"
    assert profile["unified_memory"] is True
    assert profile["accelerator_memory_mb"] == HOST_TOTAL_MB


def test_host_agent_and_backend_agree(host_agent: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two sides are separate code but share one rule: same fake hardware, same result."""
    from app.services import nvml_telemetry

    nvml = fake_nvml()
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    _patch_psutil_memory(monkeypatch, host_agent)
    agent_gpu = host_agent._nvidia_gpus()[0]
    backend_gpu = nvml_telemetry.read_device(nvml, 0, host_memory=_host_memory).as_dict()
    for key in (
        "memory_total_mb",
        "memory_used_mb",
        "unified_memory",
        "memory_source",
        "compute_capability",
    ):
        assert agent_gpu[key] == backend_gpu[key], key


def test_host_agent_refuses_a_lost_gpu_as_unified(
    host_agent: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml(memory=NVMLError(15)))
    _patch_psutil_memory(monkeypatch, host_agent)
    gpu = host_agent._nvidia_gpus()[0]
    assert gpu["unified_memory"] is False
    assert gpu["memory_total_mb"] is None


def test_host_agent_will_not_listen_beyond_loopback_without_a_token(
    host_agent: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BUG-DEPLOY-10: on Linux the agent connects to the docker0 address; that requires a token."""
    assert host_agent.is_loopback("127.0.0.1")
    assert host_agent.is_loopback("::1")
    assert host_agent.is_loopback("localhost")
    assert not host_agent.is_loopback("172.17.0.1")

    monkeypatch.delenv("AKORT_AGENT_TOKEN", raising=False)
    monkeypatch.setattr(sys, "argv", ["host_agent.py", "--host", "172.17.0.1", "--port", "0"])
    assert host_agent.main() == 2
