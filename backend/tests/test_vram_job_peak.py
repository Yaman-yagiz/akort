"""Kosunun tepe VRAM'i isin kendi payidir; kalibrasyon kayip yontemine gore ayrilir.

Kiyaslama (2026-10-13, RTX 4060): tepe cihazin TOPLAM kullanimiydi. Masaustunun
~870 MB'i (ya da acik bir cikarim oturumunun payi) kosuya sayiliyordu ve bu
sayi VRAM tahminini kalibre ediyordu (oran yalnizca yukseltir). Ayni gun
SFT/CPT'nin HF yolu parcali kayba gecti: tam logitli eski olcumler yeni
tahmini kalibre etmemeli.
"""

from __future__ import annotations

import asyncio
import types
import uuid
from typing import Any

import pytest
from app.services.vram import ModelShape, estimate_vram

from .conftest import requires_docker
from .test_host_ram_peak import _make_run, _Provider, _Session

QWEN_15B = ModelShape(1_540_000_000, 1536, 28, 151936, 12, 2, 32768)
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@pytest.fixture
def fast_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.workers import runner

    monkeypatch.setattr(runner, "TELEMETRY_INTERVAL_SECONDS", 0)


async def _node_for(job_id: Any) -> uuid.UUID:
    """Telemetri yalnizca bir dugume bagli iste yazilir."""
    from app.core.config import settings
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.infra import ComputeNode, ComputeProviderRecord
    from app.models.training import TrainingJob
    from sqlalchemy import select

    async with session_scope() as session:
        record = (
            await session.execute(
                select(ComputeProviderRecord).where(
                    ComputeProviderRecord.kind == settings.compute_provider
                )
            )
        ).scalar_one_or_none()
        if record is None:
            record = ComputeProviderRecord(
                kind=settings.compute_provider, name=settings.compute_provider
            )
            session.add(record)
            await session.flush()
        node = ComputeNode(
            provider_id=record.id,
            hostname=f"peak-node-{uuid.uuid4().hex[:8]}",
            vram_total_mb=8188,
            last_heartbeat_at=utcnow(),
        )
        session.add(node)
        await session.flush()
        job = await session.get(TrainingJob, job_id)
        assert job is not None
        job.node_id = node.id
        return node.id


async def _peak(provider: _Provider, job_id: Any, run_id: Any, baseline: int | None) -> int:
    from app.db.session import session_scope
    from app.models.training import TrainingRun
    from app.workers import runner

    node_id = await _node_for(job_id)
    task = asyncio.create_task(
        runner._pump_telemetry(  # type: ignore[arg-type]
            provider, run_id, job_id, node_id, "c0ffee", vram_baseline_mb=baseline
        )
    )
    await asyncio.wait_for(provider.done.wait(), timeout=10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    async with session_scope() as session:
        run = await session.get(TrainingRun, run_id)
        assert run is not None
        return int(run.peak_vram_mb or 0)


@pytest.mark.integration
@requires_docker
@pytest.mark.parametrize(("baseline", "expected"), [(870, 5750), (None, 6620)])
async def test_the_run_peak_excludes_what_was_on_the_gpu_before_the_job(
    seeded: dict[str, Any], fast_telemetry: None, baseline: int | None, expected: int
) -> None:
    from app.compute.base import GpuSample

    job_id, run_id = await _make_run(seeded["project_id"])
    gpu = GpuSample(vram_used_mb=6620, vram_total_mb=8188, utilization_percent=95.0)
    provider = _Provider([2000, 2100], gpu=gpu)
    assert await _peak(provider, job_id, run_id, baseline) == expected


def _estimate(profile: dict[str, Any], *, chunked: bool) -> Any:
    return estimate_vram(
        shape=QWEN_15B,
        quantization="none",
        lora_r=16,
        target_modules=TARGETS,
        batch_size=1,
        seq_len=1024,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        capacity_mb=7700,
        profile=profile,
        chunked_logits=chunked,
    )


def test_a_full_logit_measurement_does_not_calibrate_the_chunked_estimate() -> None:
    old = {"quantization": "none", "seq": 1024, "batch": 1, "peak_mb": 6943}
    chunked = _estimate({"measured_peaks": [old]}, chunked=True)
    assert chunked.method == "analytic"
    # Eski yontemin tahmini eski olcumle kalibre edilmeye devam eder.
    assert _estimate({"measured_peaks": [old]}, chunked=False).method == "calibrated"
    tagged = {**old, "peak_mb": 6500, "loss": "chunked_nll"}
    assert _estimate({"measured_peaks": [tagged]}, chunked=True).method == "calibrated"


def test_the_chunked_estimate_is_far_below_the_full_logit_one() -> None:
    """Olculdu: tam uzunlukta 2048 x 2 SFT isin payi 4.848 MB; eski formul 13,4 GB."""
    full = _estimate({}, chunked=False)
    chunked = _estimate({}, chunked=True)
    assert chunked.breakdown.activations_mb < full.breakdown.activations_mb / 2
    assert chunked.total_mb < full.total_mb


@pytest.mark.integration
@requires_docker
async def test_an_hf_sft_measurement_is_tagged_with_the_chunked_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.workers import runner

    async def cuda(session: Any) -> str:
        return "cuda"

    monkeypatch.setattr(runner, "_training_device", cuda)
    base_model = types.SimpleNamespace(key="qwen2.5-1.5b-instruct", vram_profile_json={})
    job = types.SimpleNamespace(
        base_model_id=uuid.uuid4(),
        config_json={"quantization": "none", "max_seq_length": 1024, "per_device_batch_size": 1},
        training_backend="hf",
        template_key="llm-sft-lora",
    )
    run = types.SimpleNamespace(id=uuid.uuid4(), peak_vram_mb=4340, peak_host_ram_mb=None)
    await runner._write_back_vram_profile(_Session(base_model), job, run)  # type: ignore[arg-type]
    (entry,) = base_model.vram_profile_json["measured_peaks"]
    assert entry["loss"] == "chunked_nll"
