"""Session preparation: Mac memory admission, re-preparing with the same settings, queue order.

Live (2026-10-04): on a Mac (transformers) sessions reserve no share, so they were never
checked; three 1.5B sessions pushed swap to 18.5 GB of 19.5 GB. A stopped session
could not be restarted (form from scratch). A queued session said "kuyrukta" but
did not show WHAT it was waiting for.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest

from .conftest import requires_docker
from .test_inference import _base_model_id, local_process  # noqa: F401 - fixture

pytestmark = [pytest.mark.integration, requires_docker]


async def _measured_node(available_mb: int, *, age_seconds: int = 0) -> uuid.UUID:
    """A Mac node with a fresh heartbeat that reports its free memory."""
    from datetime import timedelta

    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.infra import ComputeNode, ComputeProviderRecord
    from sqlalchemy import select

    async with session_scope() as session:
        provider = (
            await session.execute(
                select(ComputeProviderRecord).where(ComputeProviderRecord.kind == "local-process")
            )
        ).scalar_one_or_none()
        if provider is None:
            provider = ComputeProviderRecord(kind="local-process", name="local-process")
            session.add(provider)
            await session.flush()
        node = ComputeNode(
            provider_id=provider.id,
            hostname=f"mac-{uuid.uuid4().hex[:8]}",
            backend="mps",
            unified_memory=True,
            ram_total_mb=49152,
            vram_total_mb=49152,
            last_heartbeat_at=utcnow() - timedelta(seconds=age_seconds),
            status="online",
            meta_json={"memory_available_mb": available_mb, "swap_used_mb": 18000},
        )
        session.add(node)
        await session.flush()
        return node.id


async def _drop_node(node_id: uuid.UUID) -> None:
    from app.db.session import session_scope
    from app.models.infra import ComputeNode

    async with session_scope() as session:
        node = await session.get(ComputeNode, node_id)
        if node is not None:
            await session.delete(node)


def test_a_session_estimate_follows_parameters_and_dtype() -> None:
    from app.services.inference_capacity import estimate_session_mb

    qwen_15b = estimate_session_mb({"param_count": 1_540_000_000}, {"dtype": "auto"})
    assert qwen_15b is not None and 4000 < qwen_15b < 5000  # ~2.9 GB weights + overhead
    fp32 = estimate_session_mb({"param_count": 1_540_000_000}, {"dtype": "float32"})
    assert fp32 is not None and fp32 > 1.9 * qwen_15b - 800
    assert estimate_session_mb({}, {}) is None, "no estimate is invented without a parameter count"


async def test_a_mac_session_that_does_not_fit_is_refused_with_its_numbers(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    local_process: list[tuple[str, tuple[Any, ...]]],  # noqa: F811
) -> None:
    payload = {
        "project_id": str(seeded["project_id"]),
        "name": "sigmayan",
        "base_model_id": str(await _base_model_id()),
    }
    # 6 GB free, system reserve 4.9 GB (10% of total): the ~2 GB of 0.5B does not fit.
    node = await _measured_node(6000)
    try:
        refused = await client.post(
            "/api/v1/inference/sessions", json=payload, headers=researcher_headers
        )
        assert refused.status_code == 409, refused.text
        body = refused.json()
        assert body["code"] == "inference_memory_insufficient"
        assert body["detail"]["available_mb"] == 6000 and body["detail"]["reserve_mb"] == 4915
        assert not local_process, "a refused session is not queued"
    finally:
        await _drop_node(node)

    node = await _measured_node(20000)
    try:
        # Queued sessions are NOT YET loaded: invisible in measured memory but counted.
        # ALL waiting sessions on the same host are counted (other projects' too);
        # the expected number is computed from this initial state.
        from app.services.inference_capacity import estimate_session_mb

        summary = (
            await client.get("/api/v1/inference/capacity", headers=researcher_headers)
        ).json()
        baseline = sum(
            item["estimate_mb"] or 0
            for item in summary["sessions"]
            # The admission rule counts all host engines that reserve no share (chat + embedding).
            if item["engine"] in ("transformers", "pooling")
            and item["status"] in ("queued", "starting")
        )
        each = estimate_session_mb({"param_count": 494_000_000}, {"dtype": "auto"})
        assert each is not None
        fits = max(0, (20000 - 4915 - baseline) // each)
        statuses = []
        for _ in range(fits + 1):
            response = await client.post(
                "/api/v1/inference/sessions", json=payload, headers=researcher_headers
            )
            statuses.append(response.status_code)
        assert statuses == [201] * fits + [409], (statuses, baseline, each)
    finally:
        await _drop_node(node)
        await _close_queued(seeded["project_id"])


async def _close_queued(project_id: Any) -> None:
    from app.db.session import session_scope
    from app.models.inference import InferenceSession
    from sqlalchemy import update

    async with session_scope() as session:
        await session.execute(
            update(InferenceSession)
            .where(
                InferenceSession.project_id == project_id,
                InferenceSession.status.in_(["queued", "starting"]),
            )
            .values(status="stopped")
        )


async def test_a_stale_measurement_does_not_decide(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    local_process: list[tuple[str, tuple[Any, ...]]],  # noqa: F811
) -> None:
    node = await _measured_node(100, age_seconds=600)
    try:
        created = await client.post(
            "/api/v1/inference/sessions",
            json={
                "project_id": str(seeded["project_id"]),
                "name": "bayat-olcum",
                "base_model_id": str(await _base_model_id()),
            },
            headers=researcher_headers,
        )
        assert created.status_code == 201, "no decision on a 10-minute-old measurement"
    finally:
        await _drop_node(node)
        await _close_queued(seeded["project_id"])


async def test_a_stopped_session_is_relaunched_with_the_same_settings(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    local_process: list[tuple[str, tuple[Any, ...]]],  # noqa: F811
) -> None:
    from app.db.session import session_scope
    from app.models.inference import InferenceSession

    created = await client.post(
        "/api/v1/inference/sessions",
        json={
            "project_id": str(seeded["project_id"]),
            "name": "hukuk",
            "base_model_id": str(await _base_model_id()),
            "ttl_minutes": 45,
            "config": {"max_model_len": 2048},
        },
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    old = created.json()
    path = f"/api/v1/inference/sessions/{old['id']}/relaunch"
    active = await client.post(path, headers=researcher_headers)
    assert active.status_code == 409 and active.json()["code"] == "inference_session_active"

    async with session_scope() as session:
        record = await session.get(InferenceSession, uuid.UUID(old["id"]))
        assert record is not None
        record.status = "stopped"
    local_process.clear()
    relaunched = await client.post(path, headers=researcher_headers)
    assert relaunched.status_code == 201, relaunched.text
    new = relaunched.json()
    assert new["id"] != old["id"] and new["status"] == "queued"
    assert new["name"] == "hukuk" and new["ttl_minutes"] == 45
    assert new["base_model_id"] == old["base_model_id"]
    assert new["config_json"]["max_model_len"] == 2048
    assert local_process == [("start_inference_session", (new["id"],))]
    await _close_queued(seeded["project_id"])


async def test_a_queued_session_says_what_it_is_waiting_for(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    local_process: list[tuple[str, tuple[Any, ...]]],  # noqa: F811
) -> None:
    """Live: a session opened after training stayed 'kuyrukta' for 20 min without a reason."""
    from app.db.session import session_scope
    from app.models.training import TrainingJob
    from app.services.inference import start_job_id
    from app.services.queue import QUEUE_GPU, get_redis

    async with session_scope() as session:
        job = TrainingJob(
            project_id=seeded["project_id"],
            name="hukuk veri seti egitim",
            template_key="llm-sft-lora",
            config_json={},
            status="running",
            stage="training",
            provider_kind="local-process",
        )
        session.add(job)
        await session.flush()
        job_id = str(job.id)

    created = await client.post(
        "/api/v1/inference/sessions",
        json={
            "project_id": str(seeded["project_id"]),
            "name": "bekleyen",
            "base_model_id": str(await _base_model_id()),
        },
        headers=researcher_headers,
    )
    session_id = created.json()["id"]
    assert local_process[-1] == ("start_inference_session", (session_id,))

    redis = await get_redis()
    ours = start_job_id(session_id)
    await redis.delete(QUEUE_GPU)
    try:
        await redis.zadd(
            QUEUE_GPU,
            {"egitim-1": 1.0, "cron:node_heartbeat:1": 1.5, "baska-is": 2.0, ours: 3.0},
        )
        await redis.set("arq:in-progress:egitim-1", "1")
        await redis.set(
            "arq:job:egitim-1", json.dumps({"f": "run_training_job", "a": [job_id], "k": {}})
        )
        detail = (
            await client.get(f"/api/v1/inference/sessions/{session_id}", headers=researcher_headers)
        ).json()
        assert detail["queue"] == {
            "position": 2,
            "ahead": 1,
            "running": [{"kind": "training", "label": "hukuk veri seti egitim"}],
        }
        listed = (
            await client.get(
                "/api/v1/inference/sessions",
                params={"project_id": str(seeded["project_id"])},
                headers=researcher_headers,
            )
        ).json()["items"]
        assert next(item for item in listed if item["id"] == session_id)["queue"]["position"] == 2
    finally:
        await redis.delete(QUEUE_GPU, "arq:in-progress:egitim-1", "arq:job:egitim-1")
        await _close_queued(seeded["project_id"])


async def test_the_capacity_summary_separates_measured_and_estimated(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    local_process: list[tuple[str, tuple[Any, ...]]],  # noqa: F811
) -> None:
    node = await _measured_node(30000)
    try:
        await client.post(
            "/api/v1/inference/sessions",
            json={
                "project_id": str(seeded["project_id"]),
                "name": "kapasite",
                "base_model_id": str(await _base_model_id()),
            },
            headers=researcher_headers,
        )
        summary = (
            await client.get("/api/v1/inference/capacity", headers=researcher_headers)
        ).json()
        assert summary["engine"] == "transformers"
        assert summary["counts"]["queued"] >= 1
        assert summary["host"]["available_mb"] == 30000 and summary["host"]["swap_used_mb"] == 18000
        mine = next(item for item in summary["sessions"] if item["name"] == "kapasite")
        assert mine["estimate_mb"] and summary["estimated_mb"] >= mine["estimate_mb"]
    finally:
        await _drop_node(node)
        await _close_queued(seeded["project_id"])


# --- vLLM: does the requested share fit the model --------------------------------------
#
# Live (2026-10-08, RTX 4060 8 GB): Qwen2.5-1.5B with the default 0.4 share loaded for
# ~70 s and failed ("No available memory for the cache blocks"); the share was never
# checked against the model. Weights 2.98 GiB, -0.87 GiB left for KV; it opened with 0.8.

RTX_4060_MB = 8188


def _shape(key: str) -> Any:
    from types import SimpleNamespace

    from app.seed.models_catalog import CATALOG

    entry = next(item for item in CATALOG if item["key"] == key)
    return SimpleNamespace(
        param_count=entry["param_count"],
        num_layers=entry.get("num_layers"),
        hidden_size=entry.get("hidden_size"),
        num_attention_heads=entry.get("num_attention_heads"),
        num_key_value_heads=entry.get("num_key_value_heads"),
    )


def test_the_vllm_estimate_matches_the_measured_sessions() -> None:
    """Measured sessions: 0.5B opened at 0.3; 1.5B failed at 0.4, opened at 0.8."""
    from app.services.inference_capacity import estimate_vllm_session

    config = {"dtype": "auto", "kv_cache_dtype": "auto", "max_model_len": 2048}
    small = estimate_vllm_session(_shape("qwen2.5-0.5b-instruct"), config, total_mb=RTX_4060_MB)
    medium = estimate_vllm_session(_shape("qwen2.5-1.5b-instruct"), config, total_mb=RTX_4060_MB)
    large = estimate_vllm_session(_shape("qwen2.5-3b-instruct"), config, total_mb=RTX_4060_MB)
    assert small is not None and medium is not None and large is not None
    assert small.fraction <= 0.3
    assert 0.4 < medium.fraction <= 0.8
    # Weights on the same scale as "Model loading took 2.98 GiB" in the log.
    assert 2900 < medium.weights_mb < 3100
    # Qwen2.5-1.5B: 28 layers x 2 KV heads x 128 x 2 bytes x 2 (K, V) = 28 KB/token.
    assert medium.kv_cache_mb == 56
    assert large.fraction > 0.9, "bf16 3B cannot be served in a session on 8 GB"


def test_the_vllm_estimate_follows_context_cache_dtype_and_card() -> None:
    from app.services.inference_capacity import estimate_vllm_session

    shape = _shape("phi-3.5-mini-instruct")  # no GQA: large KV
    short = estimate_vllm_session(shape, {"max_model_len": 2048}, total_mb=RTX_4060_MB)
    long = estimate_vllm_session(shape, {"max_model_len": 8192}, total_mb=RTX_4060_MB)
    fp8 = estimate_vllm_session(
        shape, {"max_model_len": 8192, "kv_cache_dtype": "fp8"}, total_mb=RTX_4060_MB
    )
    assert short is not None and long is not None and fp8 is not None
    assert long.kv_cache_mb == 4 * short.kv_cache_mb
    assert fp8.kv_cache_mb * 2 == long.kv_cache_mb
    spark = estimate_vllm_session(shape, {"max_model_len": 8192}, total_mb=122_570)
    assert spark is not None and spark.needed_mb == long.needed_mb
    assert spark.fraction < long.fraction
    # Unknown architecture or card: no estimate is made up, the share is not checked.
    unknown = _shape("qwen3.6-35b-a3b-nvfp4")
    assert estimate_vllm_session(unknown, {"max_model_len": 2048}, total_mb=122_570) is None
    assert estimate_vllm_session(shape, {"max_model_len": 2048}, total_mb=None) is None
    assert estimate_vllm_session(None, {"max_model_len": 2048}, total_mb=RTX_4060_MB) is None


def test_the_required_fraction_rounds_up_to_the_slider_step() -> None:
    from app.services.inference_capacity import VllmEstimate

    def fraction(needed_mb: int) -> float:
        return VllmEstimate(1, 1, 1, needed_mb=needed_mb, total_mb=1000).fraction

    assert fraction(500) == 0.5, "an exact step is not rounded up"
    assert fraction(501) == 0.55
    assert fraction(10) == 0.05


def test_a_fraction_is_raised_refused_or_kept() -> None:
    from app.core.errors import ValidationError
    from app.services.inference_capacity import VllmEstimate, assert_vllm_fraction

    estimate = VllmEstimate(
        weights_mb=2937, kv_cache_mb=56, runtime_mb=1163, needed_mb=4573, total_mb=RTX_4060_MB
    )
    assert estimate.fraction == 0.6
    kwargs = {"cap": 0.9, "label": "Qwen2.5 1.5B"}
    # A share not given rises to the required share; sufficient ones stay as they are.
    assert assert_vllm_fraction(estimate, requested=0.4, explicit=False, **kwargs) == 0.6
    assert assert_vllm_fraction(estimate, requested=0.8, explicit=True, **kwargs) == 0.8
    assert assert_vllm_fraction(estimate, requested=0.6, explicit=True, **kwargs) == 0.6
    # A hand-set, insufficient share: refused with the required value.
    with pytest.raises(ValidationError) as small:
        assert_vllm_fraction(estimate, requested=0.4, explicit=True, **kwargs)
    assert small.value.code == "inference_fraction_too_small"
    assert small.value.detail["required_percent"] == 60
    assert small.value.detail["requested_percent"] == 40
    # A model that does not fit even the cap: refused whatever the share.
    huge = VllmEstimate(5886, 72, 1753, needed_mb=8483, total_mb=RTX_4060_MB)
    for explicit in (False, True):
        with pytest.raises(ValidationError) as too_large:
            assert_vllm_fraction(huge, requested=0.9, explicit=explicit, **kwargs)
        assert too_large.value.code == "inference_model_too_large"
        assert too_large.value.detail["cap_mb"] == int(0.9 * RTX_4060_MB)


async def _close_active() -> None:
    from app.db.session import session_scope
    from app.models.inference import InferenceSession
    from app.services.inference import ACTIVE
    from sqlalchemy import update

    async with session_scope() as session:
        await session.execute(
            update(InferenceSession)
            .where(InferenceSession.status.in_(ACTIVE))
            .values(status="stopped")
        )


async def test_a_vllm_session_gets_the_share_its_model_needs(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from app.api.v1 import inference as api
    from app.core.config import settings
    from app.services import nodes

    monkeypatch.setattr(settings, "compute_provider", "local-docker")
    queued: list[tuple[Any, ...]] = []

    async def fake_enqueue(*args: Any, **kwargs: Any) -> str:
        queued.append(args)
        return "test"

    async def rtx_4060(_session: Any) -> Any:
        return SimpleNamespace(
            accelerator_memory_mb=None, vram_total_mb=RTX_4060_MB, unified_memory=False
        )

    monkeypatch.setattr(api, "enqueue", fake_enqueue)
    monkeypatch.setattr(nodes, "current_node", rtx_4060)
    await _close_active()

    async def open_session(key: str, **extra: Any) -> Any:
        return await client.post(
            "/api/v1/inference/sessions",
            json={
                "project_id": str(seeded["project_id"]),
                "name": f"pay {key}",
                "base_model_id": str(await _base_model_id(key)),
                **extra,
            },
            headers=researcher_headers,
        )

    try:
        # Hand-set, insufficient share: refused with the required share before queueing.
        small = await open_session(
            "qwen2.5-1.5b-instruct",
            config={"max_model_len": 2048, "gpu_memory_utilization": 0.4},
        )
        assert small.status_code == 422, small.text
        assert small.json()["code"] == "inference_fraction_too_small"
        assert small.json()["detail"]["required_percent"] == 60
        # bf16 3B on 8 GB: does not fit even the cap share.
        large = await open_session("qwen2.5-3b-instruct")
        assert large.status_code == 422 and large.json()["code"] == "inference_model_too_large"
        assert not queued, "a refused session is not queued"

        # A sufficient hand-set share stays as it is.
        kept = await open_session(
            "qwen2.5-0.5b-instruct",
            config={"max_model_len": 2048, "gpu_memory_utilization": 0.3},
        )
        assert kept.status_code == 201, kept.text
        assert kept.json()["memory_fraction"] == 0.3
        # If no share was given (no field in the settings) it rises to the model's need;
        # the settings sent to the engine carry the same share.
        raised = await open_session("qwen2.5-1.5b-instruct", config={"max_model_len": 2048})
        assert raised.status_code == 201, raised.text
        assert raised.json()["memory_fraction"] == 0.6
        assert raised.json()["config_json"]["gpu_memory_utilization"] == 0.6
        # Total 0.9: if the share the model needs exceeds the cap, that is reported.
        over = await open_session("qwen2.5-1.5b-instruct")
        assert over.status_code == 409 and over.json()["code"] == "inference_memory_cap"
        assert over.json()["detail"]["raised_for_model"] is True
        assert len(queued) == 2
    finally:
        await _close_active()

    # A preset (share not set by hand) also rises: default 0.5 -> 0.6.
    try:
        preset = await open_session("qwen2.5-1.5b-instruct", preset="default")
        assert preset.status_code == 201, preset.text
        assert preset.json()["memory_fraction"] == 0.6
    finally:
        await _close_active()
