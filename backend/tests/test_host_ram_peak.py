"""Host RAM peak of a run: the job container's cgroup memory (anon + shmem).

Unsloth checkpointing moves layer boundaries to host RAM; with long context the
limit is host RAM, not the GPU. The peak used to go unrecorded: the preflight host
RAM estimate was never compared against a measurement or calibrated.
"""

from __future__ import annotations

import asyncio
import types
import uuid
from typing import Any

import pytest

from .conftest import requires_docker


class _Provider:
    """No GPU sample (CPU node); the job's memory is given in order."""

    kind = "mock"

    def __init__(self, values: list[int | None], gpu: Any = None) -> None:
        self._values = list(values)
        self._gpu = gpu
        self.containers: list[str] = []
        self.done = asyncio.Event()

    async def sample_gpu(self, device_index: int | None = None) -> Any:
        return self._gpu

    async def sample_job_memory(self, container_id: str) -> int | None:
        self.containers.append(container_id)
        if not self._values:
            self.done.set()
            await asyncio.sleep(3600)
        return self._values.pop(0)


async def _make_run(project_id: uuid.UUID) -> tuple[uuid.UUID, uuid.UUID]:
    from app.db.session import session_scope
    from app.models.enums import JobStatus
    from app.models.training import TrainingJob, TrainingRun

    async with session_scope() as session:
        job = TrainingJob(
            project_id=project_id,
            name=f"host-ram-{uuid.uuid4().hex[:6]}",
            template_key="llm-sft-lora",
            config_json={"seed": 42},
            status=str(JobStatus.RUNNING),
            stage="training",
            provider_kind="mock",
        )
        session.add(job)
        await session.flush()
        run = TrainingRun(job_id=job.id, project_id=project_id, seed=42)
        session.add(run)
        await session.flush()
        return job.id, run.id


async def _pump(provider: _Provider, job_id: uuid.UUID, run_id: uuid.UUID) -> int | None:
    from app.db.session import session_scope
    from app.models.training import TrainingRun
    from app.workers import runner
    from sqlalchemy import select

    task = asyncio.create_task(
        runner._pump_telemetry(provider, run_id, job_id, uuid.uuid4(), "c0ffee")  # type: ignore[arg-type]
    )
    await asyncio.wait_for(provider.done.wait(), timeout=10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    async with session_scope() as session:
        run = (
            await session.execute(select(TrainingRun).where(TrainingRun.id == run_id))
        ).scalar_one()
        return run.peak_host_ram_mb


@pytest.fixture
def fast_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.workers import runner

    monkeypatch.setattr(runner, "TELEMETRY_INTERVAL_SECONDS", 0)


@pytest.mark.integration
@requires_docker
async def test_the_run_keeps_the_highest_job_memory_without_a_gpu(
    seeded: dict[str, Any], fast_telemetry: None
) -> None:
    job_id, run_id = await _make_run(seeded["project_id"])
    provider = _Provider([1800, 3100, None, 2400])

    assert await _pump(provider, job_id, run_id) == 3100
    assert set(provider.containers) == {"c0ffee"}


@pytest.mark.integration
@requires_docker
async def test_the_peak_is_also_kept_next_to_gpu_telemetry(
    seeded: dict[str, Any], fast_telemetry: None
) -> None:
    from app.compute.base import GpuSample

    job_id, run_id = await _make_run(seeded["project_id"])
    gpu = GpuSample(vram_used_mb=2000, vram_total_mb=8188, utilization_percent=90.0)
    provider = _Provider([2200, 2900, 2600], gpu=gpu)

    assert await _pump(provider, job_id, run_id) == 2900


# --- Profile record ------------------------------------------------------------


class _Session:
    def __init__(self, base_model: Any) -> None:
        self._base_model = base_model

    async def execute(self, statement: Any) -> Any:
        return types.SimpleNamespace(scalar_one_or_none=lambda: self._base_model)


def _job_and_run(peak_host_ram_mb: int | None) -> tuple[Any, Any]:
    job = types.SimpleNamespace(
        base_model_id=uuid.uuid4(),
        config_json={
            "quantization": "4bit-nf4",
            "max_seq_length": 4096,
            "per_device_batch_size": 1,
        },
        training_backend="unsloth",
        template_key="llm-sft-lora",
    )
    run = types.SimpleNamespace(
        id=uuid.uuid4(), peak_vram_mb=3500, peak_host_ram_mb=peak_host_ram_mb
    )
    return job, run


@pytest.mark.parametrize("peak", [3400, None])
async def test_the_measured_profile_carries_the_host_peak(
    monkeypatch: pytest.MonkeyPatch, peak: int | None
) -> None:
    from app.workers import runner

    async def cuda(session: Any) -> str:
        return "cuda"

    monkeypatch.setattr(runner, "_training_device", cuda)
    base_model = types.SimpleNamespace(key="qwen3-1.7b", vram_profile_json={})
    job, run = _job_and_run(peak)

    await runner._write_back_vram_profile(_Session(base_model), job, run)  # type: ignore[arg-type]

    (entry,) = base_model.vram_profile_json["measured_peaks"]
    assert entry["peak_mb"] == 3500
    assert entry["backend"] == "unsloth"
    # Unsloth uses its own fused loss: it gets no chunked-loss label.
    assert entry["loss"] == "nll"
    if peak is None:
        # An unmeasured value is not recorded; None is not written.
        assert "host_ram_peak_mb" not in entry
    else:
        assert entry["host_ram_peak_mb"] == peak


def test_the_usage_summary_carries_the_host_peak() -> None:
    from app.services.resources import summarize

    usage = summarize(duration_seconds=60, throughput={}, final_metrics={}, peak_host_ram_mb=2900)
    assert usage["peak_host_ram_mb"] == 2900
    assert (
        summarize(duration_seconds=60, throughput={}, final_metrics={})["peak_host_ram_mb"] is None
    )
