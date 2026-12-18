"""Memory ledger: reserving memory while several GPU jobs run at the same time.

Why
---
The GPU worker had a single slot (`max_jobs=1`): training, evaluation, export and
session start ran one after another; while a training job ran, not even a new
session could be opened. On unified memory (DGX Spark, 121.6 GB) raising the slot
count on its own is dangerous: each training job takes a CUDA cap of up to 75% of
the pool; if two jobs ask for that at the same time the machine locks up.

How
---
Every job that starts a container (training, evaluation, GPU export, RAG, GGUF)
asks for its estimated memory before it starts (`acquire`). Under a PostgreSQL
advisory lock, the reservations of running jobs (`held`) and the shares of open
or opening sessions are summed; if the new job fits the budget it becomes `held`,
otherwise it stays `waiting` and the reason (needed, budget, used part) is
recorded. When the job ends the reservation is released (`release`). A job that
has waited long (AGING) is not starved by small jobs constantly jumping ahead of
it: no new job may jump ahead of it.

Each job's CUDA cap is set from its own reservation (compute/local_docker): a job
that exceeds its estimate only fails itself with OOM; it does not affect the
others or the machine.

Multiple cards (services/gpu_devices): each card has its own budget; a job is
placed on one card. A job that asks for a card is admitted only on that card; an
"Automatic" job is admitted on the card with the most free space among those it
fits on. The card is written to the reservation and the container sees only that
card. A single-card machine (and unified memory) has a single budget; behaviour
is the same as before.

Scope: active only while the GPU worker runs with more than one slot
(`GPU_WORKER_MAX_JOBS` > 1); with a single slot the old behaviour applies.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from typing import Any

from sqlalchemy import select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import ConflictError
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.session import session_scope
from app.models.infra import MemoryReservation

log = get_logger(__name__)

WAITING = "waiting"
HELD = "held"
RELEASED = "released"
OPEN = (WAITING, HELD)

TRAINING = "training"
EVALUATION = "evaluation"
EXPORT = "export"
RAG = "rag"

# Key of the PostgreSQL advisory lock ("DAVC"): budget decisions are made one at a time.
ADVISORY_LOCK_KEY = 0x44415643
POLL_SECONDS = 5.0
# No new job may jump ahead of a job waiting this long (so small jobs do not starve a big one).
AGING_SECONDS = 600
# Margin added on top of the estimate, and the minimum reservation.
RESERVATION_MARGIN = 1.10
MIN_RESERVATION_MB = 2048


class AdmissionImpossible(ConflictError):
    """The job never fits the machine's job budget; waiting is pointless."""


class AdmissionCancelled(Exception):
    """The job was cancelled while waiting for memory."""


def enabled() -> bool:
    return settings.gpu_worker_max_jobs > 1


def reservation_mb(estimate_mb: int | float | None) -> int:
    """Reservation from an estimate: whole MB with margin and floor added."""
    value = float(estimate_mb or 0) * RESERVATION_MARGIN
    return int(max(MIN_RESERVATION_MB, value))


async def unknown_estimate_mb(device_index: int | None = None) -> int:
    """Reservation for a job with no known estimate: as much as its single-slot cap.

    Without an estimate (old record, template that cannot produce an estimate), if
    the job were assumed small and reserved only the floor, its CUDA cap would be
    just as small. As before, the job takes `TRAINING_CUDA_MEMORY_FRACTION` (the
    whole budget if the cap is off): only small jobs that fit can run beside it.
    Based on the requested card's memory if a card was requested, else the largest card's.
    """
    async with session_scope() as session:
        pools = await device_pools(session)
    chosen = [p for p in pools if p.index == device_index] or pools
    pool = max(chosen, key=lambda p: p.total_mb)
    total, unified = pool.total_mb, pool.unified_memory
    limit = budget_mb(total, unified_memory=unified)
    fraction = float(settings.training_cuda_memory_fraction or 0)
    return min(limit, int(total * fraction)) if fraction > 0 else limit


@dataclass
class Budget:
    total_mb: int
    budget_mb: int
    held_mb: int
    sessions_mb: int
    unified_memory: bool
    held: list[dict[str, Any]] = field(default_factory=list)
    waiting: list[dict[str, Any]] = field(default_factory=list)
    # The budget's card (services/gpu_devices); 0 on a single-card machine.
    device_index: int = 0
    device_name: str | None = None

    @property
    def free_mb(self) -> int:
        return self.budget_mb - self.held_mb - self.sessions_mb

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "free_mb": self.free_mb}


@dataclass(slots=True)
class DevicePool:
    """Memory of one card: its budget is computed from it."""

    index: int
    total_mb: int
    unified_memory: bool
    name: str | None = None


async def node_memory(session: AsyncSession) -> tuple[int, bool]:
    from app.services import inference, nodes

    node = await nodes.current_node(session)
    total = int(getattr(node, "vram_total_mb", 0) or 0) or int(settings.gpu_vram_total_mb)
    return total, await inference.unified_memory(session)


async def device_pools(session: AsyncSession) -> list[DevicePool]:
    """The node's cards; a single pool on a single-card node (or one with unknown cards)."""
    from app.services import gpu_devices, nodes

    devices = gpu_devices.node_devices(await nodes.current_node(session))
    if len(devices) > 1:
        return [
            DevicePool(
                index=d.index,
                total_mb=int(d.memory_total_mb or 0),
                unified_memory=d.unified_memory,
                name=d.name,
            )
            for d in devices
        ]
    total, unified = await node_memory(session)
    first = devices[0] if devices else None
    return [
        DevicePool(
            index=first.index if first else 0,
            total_mb=total,
            unified_memory=unified,
            name=first.name if first else None,
        )
    ]


async def device_total_mb(session: AsyncSession, device_index: int | None) -> int:
    """Total memory of the card; the first pool's if the card is unknown."""
    pools = await device_pools(session)
    match = next((p for p in pools if p.index == device_index), None)
    return (match or pools[0]).total_mb


def budget_mb(total_mb: int, *, unified_memory: bool) -> int:
    """Memory that can be reserved for jobs.

    On unified memory, not the whole pool: the operating system and control plane
    share (`TRAINING_HOST_MEMORY_RESERVE_MB`) and the idle baseline of platform
    services (`ADMISSION_PLATFORM_BASE_MB`: PostgreSQL, MinIO, API, workers) are
    subtracted. On a discrete GPU, the usable part of the card.
    """
    if unified_memory:
        return max(
            0,
            total_mb
            - int(settings.training_host_memory_reserve_mb)
            - int(settings.admission_platform_base_mb),
        )
    from app.services import hardware

    return int(hardware.usable_memory_mb(total_mb, unified_memory=False))


async def snapshots(session: AsyncSession, *, exclude: uuid.UUID | None = None) -> list[Budget]:
    """Per-card budget and usage: reservations and session shares.

    Reservations and sessions without card info (old records) count on card 0.
    A waiting reservation appears in the list of the card it asked for (every card if Automatic).
    """
    from app.services import gpu_devices, inference

    pools = await device_pools(session)
    rows = list(
        (
            await session.execute(
                select(MemoryReservation)
                .where(MemoryReservation.status.in_(OPEN))
                .order_by(MemoryReservation.priority, MemoryReservation.requested_at)
            )
        ).scalars()
    )
    fractions = await gpu_devices.session_fractions(session, statuses=inference.ACTIVE)
    single = len(pools) == 1
    budgets: list[Budget] = []
    for pool in pools:
        held = [
            r
            for r in rows
            if r.status == HELD
            and r.id != exclude
            and (single or (r.device_index or 0) == pool.index)
        ]
        waiting = [
            r
            for r in rows
            if r.status == WAITING and (single or r.requested_device_index in (None, pool.index))
        ]
        # On a single card all sessions belong to that card, old records without card info included.
        fraction = sum(fractions.values()) if single else fractions.get(pool.index, 0.0)
        budgets.append(
            Budget(
                total_mb=pool.total_mb,
                budget_mb=budget_mb(pool.total_mb, unified_memory=pool.unified_memory),
                held_mb=sum(r.memory_mb for r in held),
                sessions_mb=round(fraction * pool.total_mb),
                unified_memory=pool.unified_memory,
                held=[_row(r) for r in held],
                waiting=[_row(r) for r in waiting],
                device_index=pool.index,
                device_name=pool.name,
            )
        )
    return budgets


async def snapshot(
    session: AsyncSession,
    *,
    exclude: uuid.UUID | None = None,
    device_index: int | None = None,
) -> Budget:
    """Budget of one card. If no card is given, the card with the most free space."""
    budgets = await snapshots(session, exclude=exclude)
    if device_index is not None:
        match = next((b for b in budgets if b.device_index == device_index), None)
        if match is not None:
            return match
    return min(budgets, key=lambda b: (-b.free_mb, b.device_index))


async def ledger(session: AsyncSession) -> dict[str, Any]:
    """Ledger for the infrastructure page: per-card budgets and all reservations.

    On a single card the top-level fields are that card's budget (as before). With
    several cards the top-level fields are totals; since a job is placed on a single
    card, the real limit is the card budgets under `devices`.
    """
    budgets = await snapshots(session)
    devices = [
        {key: value for key, value in b.to_dict().items() if key not in ("held", "waiting")}
        for b in budgets
    ]
    held = [entry for b in budgets for entry in b.held]
    waiting = list({entry["id"]: entry for b in budgets for entry in b.waiting}.values())
    if len(budgets) == 1:
        return {**budgets[0].to_dict(), "devices": devices}
    return {
        "total_mb": sum(b.total_mb for b in budgets),
        "budget_mb": sum(b.budget_mb for b in budgets),
        "held_mb": sum(b.held_mb for b in budgets),
        "sessions_mb": sum(b.sessions_mb for b in budgets),
        "free_mb": sum(b.free_mb for b in budgets),
        "unified_memory": any(b.unified_memory for b in budgets),
        "held": held,
        "waiting": waiting,
        "devices": devices,
    }


def _row(row: MemoryReservation) -> dict[str, Any]:
    return {
        "id": str(row.id),
        "kind": row.kind,
        "ref_id": str(row.ref_id),
        "label": row.label,
        "memory_mb": row.memory_mb,
        "status": row.status,
        "priority": row.priority,
        "device_index": row.device_index,
        "requested_device_index": row.requested_device_index,
        "requested_at": row.requested_at.isoformat() if row.requested_at else None,
        "admitted_at": row.admitted_at.isoformat() if row.admitted_at else None,
        "detail": row.detail_json or {},
    }


async def _try_admit(reservation_id: uuid.UUID) -> tuple[str, dict[str, Any]]:
    """A single decision under the lock: `held`, `waiting` or `released` (cancelled).

    With several cards each candidate card is weighed separately: the job is placed on
    the card with the most free space among those it fits and where no long-waiting
    (AGING) job is ahead of it.
    """
    from app.services import gpu_devices

    async with session_scope() as session:
        await session.execute(
            text("SELECT pg_advisory_xact_lock(:key)"), {"key": ADVISORY_LOCK_KEY}
        )
        row = await session.get(MemoryReservation, reservation_id)
        if row is None or row.status == RELEASED:
            return RELEASED, {}
        if row.status == HELD:
            return HELD, row.detail_json or {}
        budgets = await snapshots(session, exclude=row.id)
        requested = row.requested_device_index
        candidates = [b for b in budgets if requested is None or b.device_index == requested]
        needed = row.memory_mb
        now = utcnow()

        def ahead(budget: Budget) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
            older = [
                w
                for w in budget.waiting
                if w["id"] != str(row.id)
                and (w["priority"], w["requested_at"])
                < (row.priority, row.requested_at.isoformat())
            ]
            aged = next(
                (
                    w
                    for w in older
                    if w["requested_at"]
                    and (now - _parse(w["requested_at"])).total_seconds() > AGING_SECONDS
                ),
                None,
            )
            return older, aged

        open_budgets = [b for b in candidates if ahead(b)[1] is None]
        chosen = gpu_devices.choose([(b.device_index, b.free_mb) for b in open_budgets], needed)
        if chosen is not None:
            budget = next(b for b in open_budgets if b.device_index == chosen)
        elif candidates:
            budget = min(candidates, key=lambda b: (-b.free_mb, b.device_index))
        else:
            # The requested card no longer exists (card removed): the job waits, reason recorded.
            row.detail_json = {
                "needed_mb": needed,
                "device_index": requested,
                "device_missing": True,
                "checked_at": now.isoformat(),
            }
            return WAITING, row.detail_json
        older, aged = ahead(budget)
        fits = needed <= budget.free_mb
        detail = {
            "needed_mb": needed,
            "budget_mb": budget.budget_mb,
            "held_mb": budget.held_mb,
            "sessions_mb": budget.sessions_mb,
            "free_mb": budget.free_mb,
            "device_index": budget.device_index,
            "waiting_ahead": len(older),
            "blocked_by": aged["label"] if aged and fits else None,
            "checked_at": now.isoformat(),
        }
        row.detail_json = detail
        if chosen is not None:
            row.status = HELD
            row.admitted_at = now
            row.device_index = chosen
            log.info("admission.held", kind=row.kind, ref=str(row.ref_id), mb=needed, device=chosen)
            return HELD, detail
        return WAITING, detail


def _parse(value: str) -> Any:
    from datetime import datetime

    return datetime.fromisoformat(value)


async def acquire(
    *,
    kind: str,
    ref_id: uuid.UUID,
    label: str,
    memory_mb: int,
    priority: int = 100,
    should_stop: Callable[[], Awaitable[bool]] | None = None,
    on_wait: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    gpu: bool = True,
    device_index: int | None = None,
) -> uuid.UUID | None:
    """Reserves memory; waits until it fits. None when inactive (old behaviour).

    A request that will never fit does not wait: `AdmissionImpossible`. If the job
    is cancelled while waiting (`should_stop`) the reservation is released and
    `AdmissionCancelled` is raised. `on_wait` is called once on the first wait (to
    write the reason to the job record).

    `gpu=False`: the container gets no GPU. On a discrete GPU it does not touch the
    card's memory, so no reservation is needed; on unified memory it uses the same
    pool and is reserved.

    `device_index`: the requested card (empty = Automatic). The job only looks at
    that card's budget; an Automatic job is rejected if it does not fit the largest
    card's budget.
    """
    if not enabled():
        return None
    async with session_scope() as session:
        pools = await device_pools(session)
        if not gpu:
            if not pools[0].unified_memory:
                return None
            # On unified memory a GPU-less job also uses the same pool.
            device_index = None
        candidates = [p for p in pools if device_index is None or p.index == device_index]
        if not candidates:
            raise AdmissionImpossible(
                f"GPU {device_index} is not on this machine; cards: "
                + ", ".join(str(p.index) for p in pools)
                + ".",
                code="gpu_device_unknown",
                detail={"requested": device_index, "available": [p.index for p in pools]},
            )
        pool = max(candidates, key=lambda p: budget_mb(p.total_mb, unified_memory=p.unified_memory))
        total, unified = pool.total_mb, pool.unified_memory
        limit = budget_mb(total, unified_memory=unified)
        if limit < memory_mb <= limit * RESERVATION_MARGIN:
            # The estimate fits the budget, only the margin overflows: the job reserves
            # the whole budget (it would also run with a single slot; it runs alone).
            memory_mb = limit
        if memory_mb > limit:
            where = (
                "the machine's"
                if len(pools) == 1
                else f"the best-fitting card's (GPU {pool.index})"
            )
            raise AdmissionImpossible(
                f"This job needs ~{memory_mb} MB of memory; {where} job budget is {limit} MB "
                f"(total {total} MB, minus the operating system and platform share). Choose "
                "a smaller model or quantization.",
                code="memory_budget_too_small",
                detail={
                    "needed_mb": memory_mb,
                    "budget_mb": limit,
                    "total_mb": total,
                    "device_index": pool.index,
                },
            )
        # Only one attempt of a job runs at a time: the previous attempt's open
        # reservation (worker restarted, arq re-delivered the job) is released.
        await session.execute(
            update(MemoryReservation)
            .where(
                MemoryReservation.kind == kind,
                MemoryReservation.ref_id == ref_id,
                MemoryReservation.status.in_(OPEN),
            )
            .values(status=RELEASED, released_at=utcnow())
        )
        row = MemoryReservation(
            kind=kind,
            ref_id=ref_id,
            label=label[:200],
            memory_mb=int(memory_mb),
            status=WAITING,
            priority=int(priority),
            requested_device_index=device_index,
            requested_at=utcnow(),
        )
        session.add(row)
        await session.flush()
        reservation_id = row.id
    notified = False
    try:
        while True:
            state, detail = await _try_admit(reservation_id)
            if state == HELD:
                return reservation_id
            if state == RELEASED:
                raise AdmissionCancelled()
            if should_stop is not None and await should_stop():
                raise AdmissionCancelled()
            if not notified:
                notified = True
                log.info("admission.waiting", kind=kind, ref=str(ref_id), **detail)
                if on_wait is not None:
                    await on_wait(detail)
            await asyncio.sleep(POLL_SECONDS)
    except BaseException:
        await release(reservation_id)
        raise


@dataclass(slots=True)
class Placement:
    """A job's memory reservation and card (services/gpu_devices)."""

    reservation_id: uuid.UUID | None
    # Card to give the container; None: job takes no GPU, or the card is unknown.
    device_index: int | None


async def reserve(
    *,
    kind: str,
    ref_id: uuid.UUID,
    label: str,
    memory_mb: int,
    priority: int = 100,
    should_stop: Callable[[], Awaitable[bool]] | None = None,
    on_wait: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    gpu: bool = True,
    device_index: int | None = None,
) -> Placement:
    """Reserves memory and places the job on a card (`acquire` + card choice).

    While the ledger is active the card comes with the admission decision. While the
    ledger is off (single slot) only one job runs at a time; the card is chosen with
    `gpu_devices.place_without_ledger`. A job that takes no GPU has no card.
    """
    from app.core.errors import ValidationError
    from app.services import gpu_devices, nodes

    if not enabled():
        if not gpu:
            return Placement(None, None)
        async with session_scope() as session:
            node = await nodes.current_node(session)
            try:
                device = await gpu_devices.place_without_ledger(session, node, device_index)
            except ValidationError as exc:
                raise AdmissionImpossible(
                    exc.message, code="gpu_device_unknown", detail=exc.detail
                ) from exc
        return Placement(None, device)
    reservation_id = await acquire(
        kind=kind,
        ref_id=ref_id,
        label=label,
        memory_mb=memory_mb,
        priority=priority,
        should_stop=should_stop,
        on_wait=on_wait,
        gpu=gpu,
        device_index=device_index,
    )
    if not gpu:
        return Placement(reservation_id, None)
    if reservation_id is None:
        return Placement(None, device_index)
    async with session_scope() as session:
        row = await session.get(MemoryReservation, reservation_id)
        placed = row.device_index if row is not None else None
    return Placement(reservation_id, placed)


async def release(reservation_id: uuid.UUID | None) -> None:
    if reservation_id is None:
        return
    async with session_scope() as session:
        await session.execute(
            update(MemoryReservation)
            .where(MemoryReservation.id == reservation_id, MemoryReservation.status != RELEASED)
            .values(status=RELEASED, released_at=utcnow())
        )


async def sweep_stale(session: AsyncSession) -> int:
    """Releases open reservations whose job has finished (or has no record left).

    So that a reservation does not hold the budget forever if the runner crashes
    and `finally` does not run.
    """
    from app.models.enums import JobStatus
    from app.models.evaluation import EvaluationRun
    from app.models.outputs import ExportJob
    from app.models.rag import RagEvaluation, RagIndex
    from app.models.training import TrainingJob

    terminal_training = {
        str(JobStatus.COMPLETED),
        str(JobStatus.FAILED),
        str(JobStatus.CANCELLED),
        str(JobStatus.ORPHANED),
    }
    # A RAG index ends with "ready"; other records with "completed".
    terminal_other = {"completed", "failed", "cancelled", "ready"}
    rows = list(
        (
            await session.execute(
                select(MemoryReservation).where(MemoryReservation.status.in_(OPEN))
            )
        ).scalars()
    )
    # No job can run longer than this (arq timeout); an evaluation whose record stayed
    # "running" but whose runner is dead must not hold the budget forever either.
    expired_before = utcnow() - timedelta(hours=settings.training_job_timeout_hours + 1)
    released = 0
    for row in rows:
        if row.requested_at < expired_before:
            done = True
        elif row.kind == TRAINING:
            job = await session.get(TrainingJob, row.ref_id)
            done = job is None or job.status in terminal_training
        elif row.kind == EVALUATION:
            run = await session.get(EvaluationRun, row.ref_id)
            done = run is None or run.status in terminal_other
        elif row.kind == EXPORT:
            export = await session.get(ExportJob, row.ref_id)
            done = export is None or export.status in terminal_other
        elif row.kind == RAG:
            index = await session.get(RagIndex, row.ref_id)
            evaluation = None if index is not None else await session.get(RagEvaluation, row.ref_id)
            record = index or evaluation
            done = record is None or record.status in terminal_other
        else:
            done = False
        if done:
            row.status = RELEASED
            row.released_at = utcnow()
            released += 1
    if released:
        log.info("admission.swept", released=released)
    return released


async def assert_session_fits(
    session: AsyncSession, *, fraction: float, label: str, device_index: int | None = None
) -> None:
    """A new session must fit the budget together with the running jobs' reservations.

    Previously only the sum of session shares (50% cap) was checked; the memory of a
    running training job was not counted. The decision is made under the same
    advisory lock as job admission; the lock lasts for the caller's transaction
    (until the session record is written and committed), so two requests cannot
    sell the same free space twice.
    """
    if not enabled():
        return
    await session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": ADVISORY_LOCK_KEY})
    budget = await snapshot(session, device_index=device_index)
    requested = round(fraction * budget.total_mb)
    if requested > budget.free_mb:
        where = "" if device_index is None else f"on GPU {budget.device_index} "
        raise ConflictError(
            f"The '{label}' session needs ~{requested} MB; running jobs {where}hold "
            f"{budget.held_mb} MB and open sessions {budget.sessions_mb} MB, "
            f"{max(0, budget.free_mb)} MB of the budget is free "
            f"(budget {budget.budget_mb} MB). Try again when a job finishes.",
            code="memory_budget_full",
            detail={
                "requested_mb": requested,
                "free_mb": budget.free_mb,
                "held_mb": budget.held_mb,
                "sessions_mb": budget.sessions_mb,
                "budget_mb": budget.budget_mb,
                "device_index": budget.device_index,
            },
        )
