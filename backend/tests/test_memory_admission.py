"""Memory ledger: GPU jobs admitted against the memory budget with multiple slots.

Why: the GPU worker had a single slot; while one training ran, a second training,
evaluation or export could not start. Raising the slot count alone is dangerous
on unified memory (Spark): each job takes a CUDA cap of up to 75% of the pool,
and if two jobs ask for that at once the machine locks up. The ledger reserves
each job's estimate, holds back the one that does not fit and records why
(2026-10-14).
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import timedelta
from typing import Any

import pytest

from .conftest import requires_docker

TOTAL_MB = 100_000
# Budget = 100 000 - 10 000 (operating system) - 10 000 (platform) = 80 000 MB.
BUDGET_MB = 80_000


@pytest.fixture
def ledger(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Ledger enabled, a 100 GB unified-memory node, fast polling."""
    from app.core.config import settings
    from app.services import admission

    monkeypatch.setattr(settings, "gpu_worker_max_jobs", 4)
    monkeypatch.setattr(settings, "training_host_memory_reserve_mb", 10_000)
    monkeypatch.setattr(settings, "admission_platform_base_mb", 10_000)
    monkeypatch.setattr(admission, "POLL_SECONDS", 0.05)

    async def node_memory(_session: Any) -> tuple[int, bool]:
        return TOTAL_MB, True

    monkeypatch.setattr(admission, "node_memory", node_memory)
    return admission


async def _clear() -> None:
    """Open reservations and sessions of earlier tests must not fill the budget."""
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.inference import InferenceSession
    from app.models.infra import MemoryReservation
    from app.services import admission
    from app.services.inference import ACTIVE
    from sqlalchemy import update

    async with session_scope() as session:
        await session.execute(
            update(MemoryReservation)
            .where(MemoryReservation.status.in_(admission.OPEN))
            .values(status=admission.RELEASED, released_at=utcnow())
        )
        await session.execute(
            update(InferenceSession)
            .where(InferenceSession.status.in_(ACTIVE))
            .values(status="stopped")
        )


async def _row(reservation_id: uuid.UUID | None) -> Any:
    from app.db.session import session_scope
    from app.models.infra import MemoryReservation

    assert reservation_id is not None
    async with session_scope() as session:
        return await session.get(MemoryReservation, reservation_id)


async def _waiting_for(ref_id: uuid.UUID) -> Any:
    """The pending reservation of `ref_id` (polled until the first decision is written)."""
    from app.db.session import session_scope
    from app.models.infra import MemoryReservation
    from sqlalchemy import select

    for _ in range(100):
        async with session_scope() as session:
            row = (
                await session.execute(
                    select(MemoryReservation).where(
                        MemoryReservation.ref_id == ref_id, MemoryReservation.status == "waiting"
                    )
                )
            ).scalar_one_or_none()
            if row is not None and row.detail_json:
                return row
        await asyncio.sleep(0.02)
    raise AssertionError("the reservation did not switch to waiting")


def test_the_budget_leaves_the_os_and_the_platform_out(ledger: Any) -> None:
    assert ledger.budget_mb(TOTAL_MB, unified_memory=True) == BUDGET_MB
    assert ledger.reservation_mb(10_000) == 11_000
    # Even small jobs reserve at least the base amount (CUDA context, Python, data).
    assert ledger.reservation_mb(300) == ledger.MIN_RESERVATION_MB
    assert ledger.reservation_mb(None) == ledger.MIN_RESERVATION_MB


async def test_a_single_slot_worker_keeps_the_old_behaviour(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import settings
    from app.services import admission

    monkeypatch.setattr(settings, "gpu_worker_max_jobs", 1)
    assert not admission.enabled()
    reservation = await admission.acquire(
        kind=admission.TRAINING, ref_id=uuid.uuid4(), label="tek yuva", memory_mb=10**9
    )
    assert reservation is None


@pytest.mark.integration
@requires_docker
async def test_a_job_that_does_not_fit_waits_until_memory_is_released(ledger: Any) -> None:
    await _clear()
    first = await ledger.acquire(
        kind=ledger.TRAINING, ref_id=uuid.uuid4(), label="large training", memory_mb=50_000
    )
    assert (await _row(first)).status == "held"

    waits: list[dict[str, Any]] = []

    async def on_wait(detail: dict[str, Any]) -> None:
        waits.append(detail)

    second_ref = uuid.uuid4()
    second = asyncio.create_task(
        ledger.acquire(
            kind=ledger.EVALUATION,
            ref_id=second_ref,
            label="degerlendirme",
            memory_mb=40_000,
            on_wait=on_wait,
        )
    )
    try:
        waiting = await _waiting_for(second_ref)
        # The reason is recorded: needed, budget, used part.
        assert waiting.detail_json["needed_mb"] == 40_000
        assert waiting.detail_json["held_mb"] == 50_000
        assert waiting.detail_json["free_mb"] == BUDGET_MB - 50_000
        assert not second.done()
        assert waits and waits[0]["needed_mb"] == 40_000

        await ledger.release(first)
        admitted = await asyncio.wait_for(second, timeout=5)
        row = await _row(admitted)
        assert row.status == "held" and row.admitted_at is not None
    finally:
        if not second.done():
            second.cancel()
        await _clear()


@pytest.mark.integration
@requires_docker
async def test_a_job_larger_than_the_budget_is_refused_at_once(ledger: Any) -> None:
    await _clear()
    with pytest.raises(ledger.AdmissionImpossible) as refused:
        await ledger.acquire(
            kind=ledger.TRAINING, ref_id=uuid.uuid4(), label="72B bf16", memory_mb=95_000
        )
    assert refused.value.code == "memory_budget_too_small"
    assert refused.value.detail["budget_mb"] == BUDGET_MB

    # The estimate fits, only the share overflows: the whole budget is reserved, the job runs alone.
    whole = await ledger.acquire(
        kind=ledger.TRAINING, ref_id=uuid.uuid4(), label="sinirda", memory_mb=85_000
    )
    try:
        assert (await _row(whole)).memory_mb == BUDGET_MB
    finally:
        await _clear()


@pytest.mark.integration
@requires_docker
async def test_a_job_cancelled_while_waiting_gives_its_place_back(ledger: Any) -> None:
    await _clear()
    holder = await ledger.acquire(
        kind=ledger.TRAINING, ref_id=uuid.uuid4(), label="kosan", memory_mb=70_000
    )
    cancelled = False

    async def should_stop() -> bool:
        return cancelled

    ref = uuid.uuid4()
    waiter = asyncio.create_task(
        ledger.acquire(
            kind=ledger.EXPORT,
            ref_id=ref,
            label="disa aktarim",
            memory_mb=20_000,
            should_stop=should_stop,
        )
    )
    try:
        row = await _waiting_for(ref)
        cancelled = True
        with pytest.raises(ledger.AdmissionCancelled):
            await asyncio.wait_for(waiter, timeout=5)
        assert (await _row(row.id)).status == "released"
        assert (await _row(holder)).status == "held"
    finally:
        await _clear()


@pytest.mark.integration
@requires_docker
async def test_a_long_waiting_job_is_not_overtaken_by_small_ones(ledger: Any) -> None:
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.infra import MemoryReservation

    await _clear()
    await ledger.acquire(kind=ledger.TRAINING, ref_id=uuid.uuid4(), label="kosan", memory_mb=50_000)
    async with session_scope() as session:
        old = MemoryReservation(
            kind=ledger.TRAINING,
            ref_id=uuid.uuid4(),
            label="uzun bekleyen 32B",
            memory_mb=60_000,
            status="waiting",
            priority=100,
            requested_at=utcnow() - timedelta(seconds=ledger.AGING_SECONDS + 60),
        )
        session.add(old)

    small_ref = uuid.uuid4()
    small = asyncio.create_task(
        ledger.acquire(kind=ledger.RAG, ref_id=small_ref, label="RAG", memory_mb=10_000)
    )
    try:
        row = await _waiting_for(small_ref)
        # The small job would fit; it waits because of the long-waiting one ahead of it.
        assert row.detail_json["free_mb"] >= 10_000
        assert row.detail_json["blocked_by"] == "uzun bekleyen 32B"
        assert not small.done()
    finally:
        small.cancel()
        with pytest.raises(asyncio.CancelledError):
            await small
        await _clear()


@pytest.mark.integration
@requires_docker
async def test_open_sessions_count_against_jobs_and_jobs_against_sessions(
    ledger: Any, seeded: dict[str, Any]
) -> None:
    from app.core.errors import ConflictError
    from app.db.session import session_scope
    from app.models.inference import InferenceSession

    from .test_inference import _ready_session

    await _clear()
    session_id = await _ready_session(seeded["project_id"], 45201, name="acik oturum")
    async with session_scope() as session:
        record = await session.get(InferenceSession, session_id)
        assert record is not None
        record.memory_fraction = 0.3
    try:
        async with session_scope() as session:
            budget = await ledger.snapshot(session)
        assert budget.sessions_mb == 30_000 and budget.free_mb == BUDGET_MB - 30_000

        held = await ledger.acquire(
            kind=ledger.TRAINING, ref_id=uuid.uuid4(), label="training", memory_mb=40_000
        )
        assert (await _row(held)).status == "held"
        # 30 000 session + 40 000 job: 10 000 left; a 20% (20 000) session does not fit.
        async with session_scope() as session:
            with pytest.raises(ConflictError) as full:
                await ledger.assert_session_fits(session, fraction=0.2, label="ikinci")
        assert full.value.code == "memory_budget_full"
        assert full.value.detail["held_mb"] == 40_000
        async with session_scope() as session:
            await ledger.assert_session_fits(session, fraction=0.1, label="kucuk")
    finally:
        await _clear()


@pytest.mark.integration
@requires_docker
async def test_the_sweeper_frees_reservations_whose_job_is_gone(ledger: Any) -> None:
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.infra import MemoryReservation

    await _clear()
    gone = await ledger.acquire(
        kind=ledger.TRAINING, ref_id=uuid.uuid4(), label="cokmus kosucu", memory_mb=8_000
    )
    async with session_scope() as session:
        expired = MemoryReservation(
            kind="unknown",
            ref_id=uuid.uuid4(),
            label="old",
            memory_mb=4_000,
            status="held",
            priority=100,
            requested_at=utcnow() - timedelta(hours=48),
        )
        session.add(expired)
        await session.flush()
        expired_id = expired.id
    try:
        async with session_scope() as session:
            released = await ledger.sweep_stale(session)
        assert released == 2
        assert (await _row(gone)).status == "released"
        assert (await _row(expired_id)).status == "released"
    finally:
        await _clear()


@pytest.mark.integration
@requires_docker
async def test_a_retried_job_does_not_hold_two_reservations(ledger: Any) -> None:
    await _clear()
    ref = uuid.uuid4()
    first = await ledger.acquire(kind=ledger.TRAINING, ref_id=ref, label="ilk", memory_mb=30_000)
    second = await ledger.acquire(
        kind=ledger.TRAINING, ref_id=ref, label="yeniden", memory_mb=30_000
    )
    try:
        assert (await _row(first)).status == "released"
        assert (await _row(second)).status == "held"
    finally:
        await _clear()


def test_the_process_reported_peak_is_used_only_with_the_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import settings
    from app.services.events import process_peak_mb

    memory = {"cuda_reserved_peak_mb": 20_000, "rss_peak_mb": 6_000, "unified_memory": True}
    monkeypatch.setattr(settings, "gpu_worker_max_jobs", 1)
    assert process_peak_mb(memory) is None
    monkeypatch.setattr(settings, "gpu_worker_max_jobs", 4)
    # On unified memory the process RSS is from the same pool; on a discrete GPU it is not counted.
    assert process_peak_mb(memory) == 26_000
    assert process_peak_mb({**memory, "unified_memory": False}) == 20_000
    assert process_peak_mb({"cuda_reserved_peak_mb": 0}) is None
    assert process_peak_mb(None) is None


def test_export_reservations_follow_the_target() -> None:
    from app.models.enums import ExportTarget
    from app.workers.export_runner import SMALL_EXPORT_MB, export_memory_need_mb

    seven_b = {"base_model": {"param_count": 7_615_616_512}}
    weights = int(7_615_616_512 * 2 / 2**20)
    assert (
        export_memory_need_mb(ExportTarget.MERGED_SAFETENSORS, seven_b, requires_gpu=True)
        == weights * 2 + 4096
    )
    gguf = export_memory_need_mb(ExportTarget.GGUF, seven_b, requires_gpu=False)
    assert gguf <= max(weights * 3, 4096)
    # The Ollama package does the same GGUF conversion; it does not take the small-job share.
    assert export_memory_need_mb(ExportTarget.OLLAMA_MODELFILE, seven_b, requires_gpu=False) == gguf
    assert export_memory_need_mb(ExportTarget.ADAPTER_ONLY, seven_b, requires_gpu=False) == (
        SMALL_EXPORT_MB
    )
    # GGUF from a base model (no training): no merge, the weights are read once.
    base = {"source": "base_model", **seven_b}
    assert export_memory_need_mb(ExportTarget.GGUF, base, requires_gpu=False) == max(4096, weights)


async def test_a_job_gets_a_cuda_cap_from_its_own_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.compute import local_docker
    from app.compute.base import RunSpec
    from app.core.config import settings
    from app.services import admission, inference

    async def no_sessions(_session: Any, **_kwargs: Any) -> float:
        return 0.0

    async def node_memory(_session: Any) -> tuple[int, bool]:
        return TOTAL_MB, True

    monkeypatch.setattr(inference, "resident_fraction", no_sessions)
    monkeypatch.setattr(admission, "node_memory", node_memory)
    monkeypatch.setattr(settings, "training_cuda_memory_fraction", 0.75)

    def spec(reservation: int | None) -> RunSpec:
        return RunSpec(
            job_id=uuid.uuid4(),
            run_id=uuid.uuid4(),
            template_key="llm-sft",
            image_ref="akort/train-sft:1",
            entrypoint="python -u /app/train.py",
            config={},
            workspace_path="workspace",
            job_token="t",
            gpu_required=True,
            memory_reservation_mb=reservation,
        )

    # Single slot (no reservation), no session: the configured cap applies (None).
    assert await local_docker.reserved_cuda_fraction(spec(None), unified_memory=True) is None
    # 20 GB reservation: cap 20 000 x 1.3 / 100 000 = 0.26.
    assert await local_docker.reserved_cuda_fraction(spec(20_000), unified_memory=True) == 0.26
    # With a large reservation the configured cap (0.75) is not exceeded.
    assert await local_docker.reserved_cuda_fraction(spec(70_000), unified_memory=True) == 0.75
    # A small job's cap does not drop below the threshold the script rounds up to (0.05).
    assert await local_docker.reserved_cuda_fraction(spec(2_048), unified_memory=True) == 0.05


def test_the_training_process_reports_its_own_peak(monkeypatch: pytest.MonkeyPatch) -> None:
    """The training process reports its own peak; without torch loaded there is no measurement."""
    import importlib.util
    import sys
    import types
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "training/common/memory_guard.py"
    spec = importlib.util.spec_from_file_location("memory_guard_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        max_memory_reserved=lambda: 3 * 2**30,
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    peak = module.process_memory_peak({"MTP_UNIFIED_MEMORY": "1"})
    assert peak is not None
    assert peak["cuda_reserved_peak_mb"] == 3072
    assert peak["unified_memory"] is True and peak["rss_peak_mb"] > 0
    assert module.process_memory_peak({})["unified_memory"] is False

    monkeypatch.delitem(sys.modules, "torch")
    assert module.process_memory_peak({"MTP_UNIFIED_MEMORY": "1"}) is None


async def test_a_job_without_an_estimate_reserves_its_old_single_slot_cap(
    ledger: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no estimate a job reserves the base (2 GB), not squeezed into a small CUDA cap."""
    from app.core.config import settings

    monkeypatch.setattr(settings, "training_cuda_memory_fraction", 0.75)
    assert await ledger.unknown_estimate_mb() == 75_000
    # If the cap is off, the whole budget.
    monkeypatch.setattr(settings, "training_cuda_memory_fraction", 0.0)
    assert await ledger.unknown_estimate_mb() == BUDGET_MB


async def test_an_evaluation_reserves_for_its_model_even_without_a_precision_estimate(
    ledger: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.core.config import settings
    from app.workers.evaluation_runner import EVALUATION_BASE_MB, _memory_need_mb

    monkeypatch.setattr(settings, "training_cuda_memory_fraction", 0.75)
    seven_b = 7_615_616_512
    weights = round(seven_b * 2 / 2**20 * 1.2 + 1024)
    # Explicit quantization: precision does not give the memory need; computed from the param count.
    assert await _memory_need_mb({"memory_param_count": seven_b}) == weights + EVALUATION_BASE_MB
    # If predictions come from a session, the container runs only the client and metrics.
    assert await _memory_need_mb({"endpoint": {"base_url": "x"}}) == EVALUATION_BASE_MB
    # If the model size is not known at all, the single-slot cap.
    assert await _memory_need_mb({}) == 75_000
