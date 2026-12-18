"""The memory estimate is device-aware; memory of open sessions is subtracted from capacity.

docs/security.md (guide audit): on a Mac the model is loaded in fp32, yet the estimate
counted 2 bytes per parameter (an underestimate); the preflight check did not subtract
the memory held by open inference sessions.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from app.services.vram import ModelShape, estimate_vram

from .conftest import requires_docker
from .test_api_training import _ready_dataset

QWEN_1_5B = ModelShape(1_540_000_000, 1536, 28, 151936, 12)
ATTENTION_MLP = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _estimate(**kwargs: Any) -> Any:
    params: dict[str, Any] = {
        "shape": QWEN_1_5B,
        "quantization": "none",
        "lora_r": 16,
        "target_modules": ATTENTION_MLP,
        "batch_size": 1,
        "seq_len": 512,
        "gradient_checkpointing": True,
        "optim": "adamw_torch",
        "capacity_mb": 49152,
    }
    params.update(kwargs)
    return estimate_vram(**params)


def test_training_off_cuda_is_counted_in_fp32() -> None:
    """training/common/device.model_dtype: always fp32 outside CUDA."""
    cuda = _estimate(device="cuda")
    mps = _estimate(device="mps")
    assert mps.breakdown.model_weights_mb == pytest.approx(2 * cuda.breakdown.model_weights_mb)
    assert mps.breakdown.gradients_mb == pytest.approx(2 * cuda.breakdown.gradients_mb)
    assert mps.breakdown.activations_mb > cuda.breakdown.activations_mb
    assert _estimate(device="cpu").total_mb == pytest.approx(mps.total_mb)
    # The default is CUDA (old callers do not change).
    assert _estimate().total_mb == pytest.approx(cuda.total_mb)


def test_a_measurement_only_calibrates_its_own_device() -> None:
    peak = {"quantization": "none", "seq": 512, "batch": 1, "peak_mb": 9000}
    on_mac = {"measured_peaks": [{**peak, "device": "mps"}]}
    assert _estimate(device="mps", profile=on_mac).method == "calibrated"
    assert _estimate(device="cuda", profile=on_mac).method == "analytic"
    # An old measurement without a device is counted as CUDA (catalog measurements are RTX 4060).
    legacy = {"measured_peaks": [peak]}
    assert _estimate(device="cuda", profile=legacy).method == "calibrated"
    assert _estimate(device="mps", profile=legacy).method == "analytic"


@pytest.mark.integration
@requires_docker
async def test_preflight_subtracts_memory_held_by_open_sessions(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.inference import InferenceSession
    from app.models.model import BaseModelCatalog
    from app.schemas.inference import SessionConfig
    from sqlalchemy import select

    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    async with session_scope() as db:
        qwen = (
            await db.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.hf_id.like("Qwen/Qwen2.5-0.5B%"))
            )
        ).scalar_one()
        base_id = str(qwen.id)

    body = {
        "project_id": project_id,
        "template_key": "llm-sft-lora",
        "config": {"quantization": "none", "max_seq_length": 512, "optim": "adamw_torch"},
        "dataset_version_id": version_id,
        "base_model_id": base_id,
    }
    before = (
        await client.post("/api/v1/training/preflight", json=body, headers=researcher_headers)
    ).json()
    assert before["vram"]["reserved_by_sessions_mb"] == 0
    assert "inference_sessions_reserve_memory" not in {i["code"] for i in before["issues"]}

    async with session_scope() as db:
        record = InferenceSession(
            project_id=uuid.UUID(project_id),
            name="acik oturum",
            source_json={"kind": "base_model", "label": "Qwen", "param_count": 1_540_000_000},
            engine="transformers",
            provider_kind="local-process",
            config_json=SessionConfig(max_model_len=2048).model_dump(),
            served_model_name="qwen",
            status="ready",
            ttl_minutes=60,
            ready_at=utcnow(),
            endpoint_port=1,
            container_id="process-1",
        )
        db.add(record)
        await db.flush()
        session_id = record.id
    try:
        after = (
            await client.post("/api/v1/training/preflight", json=body, headers=researcher_headers)
        ).json()
        reserved = after["vram"]["reserved_by_sessions_mb"]
        assert reserved > 0
        issue = next(i for i in after["issues"] if i["code"] == "inference_sessions_reserve_memory")
        assert issue["severity"] == "info" and issue["detail"]["reserved_mb"] == reserved
        assert after["vram"]["capacity_mb"] == before["vram"]["capacity_mb"] - reserved
    finally:
        async with session_scope() as db:
            row = await db.get(InferenceSession, session_id)
            if row is not None:
                row.status = "stopped"
