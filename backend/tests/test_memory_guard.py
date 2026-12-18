"""Unified memory safety, container side (S4, S2 / BUG-DEPLOY-12).

`training/common/memory_guard.py` can be loaded without torch; a fake module
is given instead of torch (there is no CUDA on this machine).
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def guard() -> Any:
    spec = importlib.util.spec_from_file_location(
        "memory_guard_under_test", REPO / "training/common/memory_guard.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


class FakeCuda:
    def __init__(self, *, available: bool = True, total_mb: int = 122_570) -> None:
        self._available = available
        self.total_memory = total_mb * 1024 * 1024
        self.calls: list[tuple[float, int]] = []

    def is_available(self) -> bool:
        return self._available

    def current_device(self) -> int:
        return 0

    def set_per_process_memory_fraction(self, fraction: float, device: int) -> None:
        self.calls.append((fraction, device))

    def get_device_properties(self, _device: int) -> Any:
        return types.SimpleNamespace(total_memory=self.total_memory)


def _torch(cuda: FakeCuda) -> Any:
    return types.SimpleNamespace(cuda=cuda)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", None),
        ("0", None),
        ("-0.2", None),
        ("1.5", None),
        ("bozuk", None),
        ("0.75", 0.75),
        ("1", 1.0),
        # A mistyped small value would not even load a model; it is raised to the lower bound.
        ("0.001", 0.05),
    ],
)
def test_parse_fraction(guard: Any, raw: str | None, expected: float | None) -> None:
    assert guard.parse_fraction(raw) == expected


def test_the_cap_is_applied_before_the_model_loads(guard: Any) -> None:
    cuda = FakeCuda()
    applied = guard.apply_cuda_memory_limit(
        {"MTP_CUDA_MEMORY_FRACTION": "0.75"}, torch_module=_torch(cuda)
    )
    assert applied == 0.75
    assert cuda.calls == [(0.75, 0)]


def test_without_the_variable_nothing_is_touched(guard: Any) -> None:
    """Tabular templates and the macOS host path are not affected: torch is not touched."""
    cuda = FakeCuda()
    assert guard.apply_cuda_memory_limit({}, torch_module=_torch(cuda)) is None
    assert cuda.calls == []


def test_no_cuda_no_cap(guard: Any) -> None:
    cuda = FakeCuda(available=False)
    env = {"MTP_CUDA_MEMORY_FRACTION": "0.5"}
    assert guard.apply_cuda_memory_limit(env, torch_module=_torch(cuda)) is None
    assert cuda.calls == []


def test_a_failing_cap_never_stops_training(guard: Any) -> None:
    cuda = FakeCuda()

    def broken(*_: Any) -> None:
        raise RuntimeError("the driver refused")

    cuda.set_per_process_memory_fraction = broken  # type: ignore[method-assign]
    env = {"MTP_CUDA_MEMORY_FRACTION": "0.5"}
    assert guard.apply_cuda_memory_limit(env, torch_module=_torch(cuda)) is None


def test_the_reporter_and_the_export_entrypoint_apply_the_cap() -> None:
    """The cap is applied at the start of every training (Reporter) and export process."""
    reporter = (REPO / "training/common/reporter.py").read_text(encoding="utf-8")
    export = (REPO / "training/export/export.py").read_text(encoding="utf-8")
    assert "apply_cuda_memory_limit()" in reporter
    assert "apply_cuda_memory_limit()" in export


def test_on_unified_memory_weights_are_read_with_pread(guard: Any) -> None:
    """The mmap path keeps a copy of the model on the CPU during loading (Spark: 15 GB for 7B)."""
    calls: list[dict[str, Any]] = []

    def safe_open(*args: Any, **kwargs: Any) -> str:
        calls.append(kwargs)
        return "tutamak"

    module = types.SimpleNamespace(safe_open=safe_open)
    env = {"MTP_UNIFIED_MEMORY": "1"}
    assert guard.prefer_pread_loading(env, modeling_utils=module) is True
    assert module.safe_open("a", framework="pt", device="cpu", backend="mmap") == "tutamak"
    assert calls[-1]["backend"] == "pread"
    # MPS and Windows choose for themselves; calls that pass no backend are unchanged.
    module.safe_open("a", framework="pt")
    assert "backend" not in calls[-1]
    # It is not wrapped a second time.
    assert guard.prefer_pread_loading(env, modeling_utils=module) is False


def test_on_a_discrete_gpu_loading_is_untouched(guard: Any) -> None:
    def safe_open(*args: Any, **kwargs: Any) -> None:
        return None

    module = types.SimpleNamespace(safe_open=safe_open)
    assert guard.prefer_pread_loading({}, modeling_utils=module) is False
    assert guard.prefer_pread_loading({"MTP_UNIFIED_MEMORY": "0"}, modeling_utils=module) is False
    assert module.safe_open is safe_open


def test_every_training_and_export_process_prefers_pread() -> None:
    reporter = (REPO / "training/common/reporter.py").read_text(encoding="utf-8")
    export = (REPO / "training/export/export.py").read_text(encoding="utf-8")
    assert "prefer_pread_loading()" in reporter
    assert "prefer_pread_loading()" in export


# --- vLLM gpu_memory_utilization (BUG-DEPLOY-12) -----------------------------


def test_vllm_defaults_to_the_old_value_on_discrete_gpus(guard: Any) -> None:
    assert guard.vllm_gpu_memory_utilization({}, meminfo={}, gpu_memory={}) == (0.85, "ayar")
    assert guard.vllm_gpu_memory_utilization(
        {"MTP_VLLM_GPU_MEMORY_UTILIZATION": "0.6"}, meminfo={}, gpu_memory={}
    ) == (0.6, "ayar")
    # An out-of-range value falls back to the default.
    assert guard.vllm_gpu_memory_utilization(
        {"MTP_VLLM_GPU_MEMORY_UTILIZATION": "0.99"}, meminfo={}, gpu_memory={}
    ) == (0.85, "ayar")


def test_vllm_never_exceeds_the_process_cap(guard: Any) -> None:
    env = {"MTP_VLLM_GPU_MEMORY_UTILIZATION": "0.85", "MTP_CUDA_MEMORY_FRACTION": "0.4"}
    assert guard.vllm_gpu_memory_utilization(env, meminfo={}, gpu_memory={}) == (
        0.4,
        "surec-tavani",
    )


def test_vllm_on_unified_memory_is_computed_from_free_memory(guard: Any) -> None:
    """GB10: the ratio applies to the WHOLE pool; the OS share is taken off the free memory."""
    env = {
        "MTP_UNIFIED_MEMORY": "1",
        "MTP_VLLM_GPU_MEMORY_UTILIZATION": "0.5",
        "MTP_HOST_MEMORY_RESERVE_MB": "12288",
    }
    # While a training runs: 40 GB free.
    busy = {"MemTotal": 122_570, "MemAvailable": 40_960}
    value, basis = guard.vllm_gpu_memory_utilization(env, meminfo=busy)
    assert basis == "birlesik-bellek-bos-alan"
    assert value == round((40_960 - 12_288) / 122_570, 3)
    # On an idle machine the upper bound (0.5) still applies.
    idle = {"MemTotal": 122_570, "MemAvailable": 118_000}
    assert guard.vllm_gpu_memory_utilization(env, meminfo=idle) == (0.5, "ayar")


def test_vllm_refuses_to_start_without_room(guard: Any) -> None:
    env = {"MTP_UNIFIED_MEMORY": "1", "MTP_HOST_MEMORY_RESERVE_MB": "12288"}
    with pytest.raises(RuntimeError, match="Not enough free memory"):
        guard.vllm_gpu_memory_utilization(
            env, meminfo={"MemTotal": 122_570, "MemAvailable": 13_000}
        )


def test_vllm_on_a_discrete_gpu_fits_the_free_memory(guard: Any) -> None:
    """Arch (RTX 4060): 5.87 of 7.7 GiB free; 0.85 (6.54 GiB) did not start vLLM."""
    busy = {"total": 7_884, "free": 6_010}
    value, basis = guard.vllm_gpu_memory_utilization({}, meminfo={}, gpu_memory=busy)
    assert basis == "ayrik-gpu-bos-alan"
    assert value == round((6_010 - guard.DEFAULT_GPU_RESERVE_MB) / 7_884, 3)
    assert value * 7_884 <= 6_010
    # On an idle card the upper bound still applies; the share is adjustable.
    idle = {"total": 7_884, "free": 7_800}
    assert guard.vllm_gpu_memory_utilization({}, meminfo={}, gpu_memory=idle) == (0.85, "ayar")
    env = {"MTP_GPU_MEMORY_RESERVE_MB": "2048"}
    value, _ = guard.vllm_gpu_memory_utilization(env, meminfo={}, gpu_memory=busy)
    assert value == round((6_010 - 2_048) / 7_884, 3)


def test_vllm_on_a_full_discrete_gpu_refuses_with_a_reason(guard: Any) -> None:
    with pytest.raises(RuntimeError, match=r"Not enough free memory for the vLLM check \(GPU\)"):
        guard.vllm_gpu_memory_utilization({}, meminfo={}, gpu_memory={"total": 7_884, "free": 900})


def test_meminfo_is_read_in_megabytes(guard: Any, tmp_path: Path) -> None:
    path = tmp_path / "meminfo"
    path.write_text(
        "MemTotal:       125511680 kB\nMemAvailable:   104857600 kB\nHugePages_Total: 0\n"
    )
    info = guard.read_meminfo(str(path))
    assert info["MemTotal"] == 122_570
    assert info["MemAvailable"] == 102_400
    assert guard.read_meminfo(str(tmp_path / "yok")) == {}


def test_the_vllm_export_uses_the_computed_value() -> None:
    source = (REPO / "training/export/vllm_export.py").read_text(encoding="utf-8")
    assert "gpu_memory_utilization=0.85" not in source
    assert "vllm_gpu_memory_utilization()" in source


# --- host RAM limit in the log -------------------------------------------------


def test_the_host_ram_limit_is_written_to_the_job_log(
    guard: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """For a job ended by OOMKilled the user sees in the log which limit was exceeded."""
    assert guard.report_host_memory_limit({"MTP_HOST_MEMORY_LIMIT_MB": "7464"}) == 7464
    assert "Host RAM limit: 7464 MB" in capsys.readouterr().out
    for missing in ({}, {"MTP_HOST_MEMORY_LIMIT_MB": "0"}, {"MTP_HOST_MEMORY_LIMIT_MB": "x"}):
        assert guard.report_host_memory_limit(missing) is None
    assert capsys.readouterr().out == ""


def test_the_vllm_startup_check_fits_the_free_memory_on_unified_memory(guard: Any) -> None:
    """GB10: CUDA's free memory is MemFree; the file cache does not count (live 2026-10-14)."""
    # 121 GB total, 28 GB free (88 GB file cache): a 0.5 share could not start up.
    cached = {"MemTotal": 124_542, "MemFree": 27_850, "MemAvailable": 118_000}
    startup = guard.unified_startup_utilization(0.5, cached)
    assert startup == round(27_850 * guard.STARTUP_FREE_MARGIN / 124_542, 3)
    assert startup * 124_542 <= 27_850
    # If free memory is enough, the requested share stays as it is.
    assert guard.unified_startup_utilization(0.4, {"MemTotal": 124_542, "MemFree": 110_000}) == 0.4
    # Unreadable info leaves the ratio unchanged; it stays positive even with very little free RAM.
    assert guard.unified_startup_utilization(0.4, {}) == 0.4
    assert guard.unified_startup_utilization(0.4, {"MemTotal": 124_542, "MemFree": 10}) == 0.01
