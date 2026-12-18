"""Card choice and placement on a machine with multiple GPUs (services/gpu_devices).

Why: the job container got every card and training pinned the model to card 0;
the memory ledger, telemetry and preflight assumed a single card. On a two-card
machine the second card stayed idle, and two jobs running at once landed on the
same card and failed with OOM (2026-10-15).

These machines (RTX 4060, GB10) have one card; two cards are tried with a fake
`pynvml` (RTX 4090 24 GB + RTX 3060 12 GB, different cards).
"""

from __future__ import annotations

import asyncio
import types
import uuid
from pathlib import Path
from typing import Any

import pytest

from .test_local_docker_paths import FakeDocker, _provider, _spec

MB = 1024 * 1024
CARDS = [
    ("NVIDIA GeForce RTX 4090", 24_564, "GPU-aaaa-4090"),
    ("NVIDIA GeForce RTX 3060", 12_288, "GPU-bbbb-3060"),
]


def two_card_nvml() -> types.SimpleNamespace:
    def card(handle: str) -> tuple[str, int, str]:
        return CARDS[int(handle.split("-")[1])]

    return types.SimpleNamespace(
        NVML_ERROR_NOT_SUPPORTED=3,
        NVMLError=Exception,
        NVML_TEMPERATURE_GPU=0,
        nvmlClocksThrottleReasonGpuIdle=1,
        nvmlDeviceGetCount=lambda: len(CARDS),
        nvmlDeviceGetHandleByIndex=lambda index: f"handle-{index}",
        nvmlDeviceGetName=lambda h: card(h)[0].encode(),
        nvmlDeviceGetUUID=lambda h: card(h)[2].encode(),
        nvmlDeviceGetMemoryInfo=lambda h: types.SimpleNamespace(
            total=card(h)[1] * MB, used=(1000 + 500 * int(h.split("-")[1])) * MB
        ),
        nvmlDeviceGetUtilizationRates=lambda h: types.SimpleNamespace(
            gpu=10 * (1 + int(h.split("-")[1]))
        ),
        nvmlDeviceGetTemperature=lambda _h, _kind: 55,
        nvmlDeviceGetPowerUsage=lambda h: 100_000 + 50_000 * int(h.split("-")[1]),
        nvmlDeviceGetCudaComputeCapability=lambda h: (8, 9) if h.endswith("0") else (8, 6),
        nvmlDeviceGetCurrentClocksThrottleReasons=lambda _h: 0,
        nvmlDeviceGetComputeRunningProcesses=lambda _h: [],
        nvmlSystemGetDriverVersion=lambda: b"580.95.05",
        nvmlSystemGetCudaDriverVersion=lambda: 13000,
    )


def two_card_node(**extra: Any) -> types.SimpleNamespace:
    from app.services import gpu_devices, nvml_telemetry

    nvml = two_card_nvml()
    devices = [nvml_telemetry.read_device(nvml, i) for i in range(len(CARDS))]
    return types.SimpleNamespace(
        hostname="iki-kart",
        gpu_model=gpu_devices.model_name(devices),
        gpu_count=len(CARDS),
        vram_total_mb=24_564,
        accelerator_memory_mb=None,
        unified_memory=False,
        backend="cuda",
        meta_json={"devices": gpu_devices.inventory(devices)},
        **extra,
    )


# --- inventory ------------------------------------------------------------------------


async def test_the_node_lists_every_card(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.compute import local_docker

    provider = local_docker.LocalDockerProvider()
    monkeypatch.setattr(provider, "_nvml", two_card_nvml)

    async def no_images(_refs: Any) -> list[str]:
        return []

    monkeypatch.setattr(provider, "_present_images", no_images)
    info = await provider.describe_node()

    assert info.gpu_count == 2
    # One job runs on one card: the node memory is that of the largest card, not the total.
    assert info.vram_total_mb == 24_564
    assert info.gpu_model == "NVIDIA GeForce RTX 4090 + NVIDIA GeForce RTX 3060"
    devices = info.meta["devices"]
    assert [d["index"] for d in devices] == [0, 1]
    assert [d["uuid"] for d in devices] == ["GPU-aaaa-4090", "GPU-bbbb-3060"]
    assert [d["memory_total_mb"] for d in devices] == [24_564, 12_288]
    assert devices[1]["memory_used_mb"] == 1500 and devices[1]["power_watts"] == 150.0


def test_the_inventory_survives_the_heartbeat_and_old_records_count_as_one_card() -> None:
    from app.compute.base import NodeInfo
    from app.models.infra import ComputeNode
    from app.services import gpu_devices
    from app.services.nodes import apply_node_info

    node = ComputeNode(hostname="x", meta_json={})
    apply_node_info(
        node,
        NodeInfo(
            hostname="x",
            gpu_model="a",
            gpu_count=2,
            vram_total_mb=24_564,
            meta=two_card_node().meta_json,
        ),
    )
    found = gpu_devices.node_devices(node)
    assert [d.label for d in found] == [
        "GPU 0 · NVIDIA GeForce RTX 4090",
        "GPU 1 · NVIDIA GeForce RTX 3060",
    ]
    assert gpu_devices.is_multi_gpu(node)

    # An old record with no inventory written: a single card with the node's values;
    # the second card's memory is unknown and is not made up.
    old = types.SimpleNamespace(
        gpu_count=2,
        gpu_model="NVIDIA GeForce RTX 4060",
        vram_total_mb=8188,
        accelerator_memory_mb=None,
        unified_memory=False,
        meta_json={},
    )
    (only,) = gpu_devices.node_devices(old)
    assert only.index == 0 and only.memory_total_mb == 8188
    assert gpu_devices.node_devices(types.SimpleNamespace(gpu_count=0, meta_json={})) == []


def test_an_unknown_card_is_refused_with_the_cards_named() -> None:
    from app.core.errors import ValidationError
    from app.services import gpu_devices

    node = two_card_node()
    assert gpu_devices.validate_request(node, None) is None
    assert gpu_devices.validate_request(node, 1).name == "NVIDIA GeForce RTX 3060"
    with pytest.raises(ValidationError) as caught:
        gpu_devices.validate_request(node, 3)
    assert caught.value.code == "gpu_device_unknown"
    assert "GPU 1 · NVIDIA GeForce RTX 3060" in caught.value.message
    with pytest.raises(ValidationError):
        gpu_devices.validate_request(None, 0)


def test_auto_picks_the_card_with_the_most_room() -> None:
    from app.services import gpu_devices

    assert gpu_devices.choose([(0, 4000), (1, 9000)], 3000) == 1
    # Only cards that fit are candidates; on a tie the lower index.
    assert gpu_devices.choose([(0, 4000), (1, 9000)], 5000) == 1
    assert gpu_devices.choose([(0, 9000), (1, 9000)], 5000) == 0
    assert gpu_devices.choose([(0, 4000), (1, 3000)], 5000) is None


# --- container and telemetry ----------------------------------------------------------


@pytest.fixture
def job_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Job directory setup from `test_local_docker_paths`: caps and gates off."""
    from app.core.config import settings

    root = tmp_path / "workspaces"
    root.mkdir()
    monkeypatch.setattr(settings, "host_workspace_root", str(root))
    monkeypatch.setattr(settings, "training_workspace_volume", "akort_workspaces")
    monkeypatch.setattr(settings, "training_hf_cache_volume", "akort_hf-cache")
    monkeypatch.setattr(settings, "training_cuda_memory_fraction", 0.0)
    monkeypatch.setattr(settings, "training_cpu_job_memory_limit_mb", 0)
    monkeypatch.setattr(settings, "training_job_memory_limit_mb", 0)
    monkeypatch.setattr(settings, "training_min_mem_available_mb", 0)
    return root


async def test_a_placed_job_sees_only_its_card(
    job_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = job_root / "run-gpu1"
    workspace.mkdir()
    spec = _spec(workspace)
    spec.device_index = 1
    client = FakeDocker(images={spec.image_ref})
    provider = _provider(monkeypatch, client)
    monkeypatch.setattr(provider, "_nvml", two_card_nvml)

    await provider.launch(spec)
    (created,) = client.created
    (request,) = created["device_requests"]
    # The card is passed by its persistent ID; inside, the card becomes `cuda:0`.
    assert request["DeviceIDs"] == ["GPU-bbbb-3060"]
    assert request["Count"] in (None, 0)
    assert created["environment"]["MTP_GPU_DEVICE_INDEX"] == "1"


async def test_an_unplaced_job_keeps_every_card(
    job_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the card is unknown (no NVML), the old behaviour: all cards."""
    workspace = job_root / "run-all"
    workspace.mkdir()
    spec = _spec(workspace)
    client = FakeDocker(images={spec.image_ref})
    provider = _provider(monkeypatch, client)

    await provider.launch(spec)
    (request,) = client.created[0]["device_requests"]
    assert request["Count"] == -1 and not request.get("DeviceIDs")
    assert "MTP_GPU_DEVICE_INDEX" not in client.created[0]["environment"]


def test_the_card_id_falls_back_to_the_index_without_nvml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.compute import local_docker

    provider = local_docker.LocalDockerProvider()
    monkeypatch.setattr(provider, "_nvml", lambda: None)
    assert provider._device_id(1) == "1"
    monkeypatch.setattr(provider, "_nvml", two_card_nvml)
    assert provider._device_id(0) == "GPU-aaaa-4090"


async def test_telemetry_reads_the_jobs_own_card(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.compute import local_docker

    provider = local_docker.LocalDockerProvider()
    monkeypatch.setattr(provider, "_nvml", two_card_nvml)
    second = await provider.sample_gpu(1)
    first = await provider.sample_gpu()
    assert second is not None and first is not None
    assert second.vram_total_mb == 12_288 and second.vram_used_mb == 1500
    assert second.utilization_percent == 20.0
    assert first.vram_total_mb == 24_564


async def test_the_telemetry_row_keeps_its_card() -> None:
    from app.services.events import _device_index

    assert _device_index(1) == 1
    assert _device_index(None) is None and _device_index(True) is None
    assert _device_index(-1) is None and _device_index("1") is None


# --- memory ledger (budget per card) --------------------------------------------------

GPU0_MB = 24_000
GPU1_MB = 12_000


@pytest.fixture
def two_cards(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Ledger enabled, a node with two discrete cards, fast polling."""
    from app.core.config import settings
    from app.services import admission

    monkeypatch.setattr(settings, "gpu_worker_max_jobs", 4)
    monkeypatch.setattr(admission, "POLL_SECONDS", 0.05)

    async def pools(_session: Any) -> list[admission.DevicePool]:
        return [
            admission.DevicePool(0, GPU0_MB, False, "NVIDIA GeForce RTX 4090"),
            admission.DevicePool(1, GPU1_MB, False, "NVIDIA GeForce RTX 3060"),
        ]

    monkeypatch.setattr(admission, "device_pools", pools)
    return admission


def _budget(total_mb: int) -> int:
    from app.services import admission

    return admission.budget_mb(total_mb, unified_memory=False)


async def _clear() -> None:
    from .test_memory_admission import _clear as clear

    await clear()


async def test_auto_jobs_spread_over_the_cards(two_cards: Any) -> None:
    await _clear()
    admission = two_cards
    big = await admission.reserve(
        kind=admission.TRAINING, ref_id=uuid.uuid4(), label="buyuk", memory_mb=15_000
    )
    # Fits only on the 24 GB card.
    assert big.device_index == 0
    small = await admission.reserve(
        kind=admission.TRAINING, ref_id=uuid.uuid4(), label="kucuk", memory_mb=4_000
    )
    # ~7.5 GB free on card 0, ~11 GB on card 1: the card with the most room.
    assert small.device_index == 1
    budgets = {b.device_index: b for b in await _snapshots(admission)}
    assert budgets[0].held_mb == 15_000 and budgets[1].held_mb == 4_000
    assert budgets[0].budget_mb == _budget(GPU0_MB)
    await admission.release(big.reservation_id)
    await admission.release(small.reservation_id)


async def test_a_pinned_job_waits_for_its_own_card(two_cards: Any) -> None:
    await _clear()
    admission = two_cards
    holder = await admission.reserve(
        kind=admission.TRAINING,
        ref_id=uuid.uuid4(),
        label="1. kartta",
        memory_mb=8_000,
        device_index=1,
    )
    assert holder.device_index == 1
    ref = uuid.uuid4()
    waiter = asyncio.create_task(
        admission.reserve(
            kind=admission.TRAINING, ref_id=ref, label="yine 1", memory_mb=6_000, device_index=1
        )
    )
    from .test_memory_admission import _waiting_for

    row = await _waiting_for(ref)
    # Even if card 0 is free, the job waits on the card it asked for.
    assert row.detail_json["device_index"] == 1
    assert row.requested_device_index == 1 and row.device_index is None
    await admission.release(holder.reservation_id)
    placed = await asyncio.wait_for(waiter, timeout=5)
    assert placed.device_index == 1
    await admission.release(placed.reservation_id)


async def test_a_job_too_big_for_every_card_is_refused(two_cards: Any) -> None:
    await _clear()
    admission = two_cards
    with pytest.raises(admission.AdmissionImpossible) as caught:
        await admission.reserve(
            kind=admission.TRAINING, ref_id=uuid.uuid4(), label="dev", memory_mb=30_000
        )
    assert "GPU 0" in caught.value.message
    # If the small card is requested, its budget is the limit.
    with pytest.raises(admission.AdmissionImpossible):
        await admission.reserve(
            kind=admission.TRAINING,
            ref_id=uuid.uuid4(),
            label="kucuk kartta buyuk",
            memory_mb=15_000,
            device_index=1,
        )
    with pytest.raises(admission.AdmissionImpossible) as unknown:
        await admission.reserve(
            kind=admission.TRAINING,
            ref_id=uuid.uuid4(),
            label="olmayan kart",
            memory_mb=2_000,
            device_index=4,
        )
    assert unknown.value.code == "gpu_device_unknown"


async def test_sessions_count_only_on_their_own_card(
    two_cards: Any, seeded: dict[str, Any]
) -> None:
    await _clear()
    admission = two_cards
    session_id = await _ready_session(seeded["project_id"], device_index=1, fraction=0.5)
    try:
        budgets = {b.device_index: b for b in await _snapshots(admission)}
        assert budgets[1].sessions_mb == GPU1_MB // 2
        assert budgets[0].sessions_mb == 0
        # If the session's card is full, an Automatic job goes to the other card.
        placed = await admission.reserve(
            kind=admission.TRAINING, ref_id=uuid.uuid4(), label="oto", memory_mb=5_000
        )
        assert placed.device_index == 0
        await admission.release(placed.reservation_id)

        from app.db.session import session_scope
        from app.services import inference

        async with session_scope() as session:
            assert await inference.resident_fraction(session, device_index=1) == 0.5
            assert await inference.resident_fraction(session, device_index=0) == 0.0
            ledger = await admission.ledger(session)
        assert [d["device_index"] for d in ledger["devices"]] == [0, 1]
        assert ledger["budget_mb"] == _budget(GPU0_MB) + _budget(GPU1_MB)
    finally:
        await _stop_session(session_id)


async def test_without_the_ledger_the_least_loaded_card_is_used(
    monkeypatch: pytest.MonkeyPatch, seeded: dict[str, Any]
) -> None:
    from app.core.config import settings
    from app.services import admission, nodes

    await _clear()
    monkeypatch.setattr(settings, "gpu_worker_max_jobs", 1)
    node = two_card_node()

    async def current(_session: Any) -> Any:
        return node

    monkeypatch.setattr(nodes, "current_node", current)
    session_id = await _ready_session(seeded["project_id"], device_index=0, fraction=0.4)
    try:
        auto = await admission.reserve(
            kind=admission.TRAINING, ref_id=uuid.uuid4(), label="oto", memory_mb=2_000
        )
        assert auto.reservation_id is None and auto.device_index == 1
        pinned = await admission.reserve(
            kind=admission.TRAINING,
            ref_id=uuid.uuid4(),
            label="0",
            memory_mb=2_000,
            device_index=0,
        )
        assert pinned.device_index == 0
        cpu = await admission.reserve(
            kind=admission.EXPORT, ref_id=uuid.uuid4(), label="cpu", memory_mb=2_000, gpu=False
        )
        assert cpu.device_index is None
        with pytest.raises(admission.AdmissionImpossible):
            await admission.reserve(
                kind=admission.TRAINING,
                ref_id=uuid.uuid4(),
                label="yok",
                memory_mb=2_000,
                device_index=2,
            )
    finally:
        await _stop_session(session_id)


async def test_a_single_card_machine_is_placed_on_its_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Arch (RTX 4060) and Spark (GB10): one card; the job is on that card, ledger as before."""
    from app.core.config import settings
    from app.services import admission, nodes

    monkeypatch.setattr(settings, "gpu_worker_max_jobs", 1)
    single = types.SimpleNamespace(
        gpu_count=1,
        gpu_model="NVIDIA GeForce RTX 4060",
        vram_total_mb=8188,
        accelerator_memory_mb=None,
        unified_memory=False,
        meta_json={},
    )

    async def current(_session: Any) -> Any:
        return single

    monkeypatch.setattr(nodes, "current_node", current)
    placed = await admission.reserve(
        kind=admission.TRAINING, ref_id=uuid.uuid4(), label="tek", memory_mb=2_000
    )
    assert placed.device_index == 0


# --- preflight and API ----------------------------------------------------------------


async def test_preflight_capacity_is_the_chosen_cards(seeded: dict[str, Any]) -> None:
    from app.db.session import session_scope
    from app.services import hardware, training_jobs

    await _clear()
    node = two_card_node()
    session_id = await _ready_session(seeded["project_id"], device_index=0, fraction=0.9)
    try:
        async with session_scope() as session:
            usable0 = hardware.usable_memory_mb(24_564, unified_memory=False)
            usable1 = hardware.usable_memory_mb(12_288, unified_memory=False)
            pinned = await training_jobs._device_capacity(session, node, 1)
            assert pinned[0] == usable1 and pinned[4] == 1 and pinned[2] == 0
            # Automatic: card 1 instead of card 0, which the session filled.
            auto = await training_jobs._device_capacity(session, node, None)
            assert auto[4] == 1
            first = await training_jobs._device_capacity(session, node, 0)
            assert first[0] == usable0 and first[2] == round(0.9 * 24_564)
    finally:
        await _stop_session(session_id)


async def test_the_devices_endpoint_feeds_the_card_picker(
    client: Any, researcher_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.services import nodes

    node = two_card_node()

    async def current(_session: Any) -> Any:
        return node

    monkeypatch.setattr(nodes, "current_node", current)
    response = await client.get("/api/v1/infrastructure/devices", headers=researcher_headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["multi_gpu"] is True
    assert [d["name"] for d in body["devices"]] == [c[0] for c in CARDS]
    assert body["devices"][1]["memory_total_mb"] == 12_288


async def test_a_training_job_for_a_missing_card_is_not_queued(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services import nodes

    node = two_card_node()

    async def current(_session: Any) -> Any:
        return node

    monkeypatch.setattr(nodes, "current_node", current)
    project_id = str(seeded["project_id"])
    response = await client.post(
        "/api/v1/training/preflight",
        headers=researcher_headers,
        json={
            "project_id": project_id,
            "template_key": "llm-sft-lora",
            "config": {},
            "device_index": 5,
        },
    )
    assert response.status_code == 200, response.text
    codes = {i["code"]: i for i in response.json()["issues"]}
    assert codes["gpu_device_unknown"]["severity"] == "error"
    assert codes["gpu_device_unknown"]["field"] == "device_index"
    assert response.json()["can_queue"] is False


# --- helpers --------------------------------------------------------------------------


async def _snapshots(admission: Any) -> list[Any]:
    from app.db.session import session_scope

    async with session_scope() as session:
        return await admission.snapshots(session)


async def _ready_session(project_id: uuid.UUID, *, device_index: int, fraction: float) -> uuid.UUID:
    """A session record that holds memory (`ready`); no engine is started."""
    from app.db.session import session_scope
    from app.models.inference import InferenceSession

    async with session_scope() as session:
        record = InferenceSession(
            project_id=project_id,
            name=f"kart-{device_index}",
            source_json={},
            engine="vllm",
            provider_kind="local-docker",
            config_json={},
            served_model_name="kart",
            status="ready",
            ttl_minutes=30,
            memory_fraction=fraction,
            device_index=device_index,
        )
        session.add(record)
        await session.flush()
        return record.id


async def _stop_session(session_id: uuid.UUID) -> None:
    from app.db.session import session_scope
    from app.models.inference import InferenceSession

    async with session_scope() as session:
        record = await session.get(InferenceSession, session_id)
        if record is not None:
            record.status = "stopped"
