"""Bellek defteri: birden fazla GPU isi ayni anda kosarken bellegin ayrilmasi.

Neden
-----
GPU isci tek yuvaliydi (`max_jobs=1`): egitim, degerlendirme, disa aktarim ve
oturum baslatma sirayla kosuyordu, bir egitim koserken yeni oturum bile
acilamiyordu. Birlesik bellekte (DGX Spark, 121,6 GB) yuva sayisini artirmak tek
basina tehlikelidir: her egitim havuzun %75'ine kadar CUDA tavani alir; iki is
ayni anda bunu isterse makine kilitlenir.

Nasil
-----
Konteyner baslatan her is (egitim, degerlendirme, GPU disa aktarimi, RAG, GGUF)
baslamadan once tahmini kadar bellek ister (`acquire`). PostgreSQL danisma
kilidi altinda kosanlarin ayirdiklari (`held`) ve acik ya da acilmakta olan
oturumlarin paylari toplanir; yeni is butceye sigiyorsa `held` olur, sigmiyorsa
`waiting` kalir ve nedeni (gereken, butce, dolu kisim) kayda yazilir. Is bitince
ayirma birakilir (`release`). Uzun bekleyen is (AGING) kucuk islerin surekli
onune gecmesiyle ac kalmaz: onun onune yeni is gecemez.

Her isin CUDA tavani kendi ayirmasina gore konur (compute/local_docker): tahminini
asan is yalnizca kendisi OOM ile duser, digerlerini ve makineyi etkilemez.

Birden fazla kart (services/gpu_devices): her kartin kendi butcesi vardir; is
bir karta yerlesir. Karti istenen is yalnizca o kartta, "Otomatik" is sigdigi
kartlardan en cok bos yeri olaninda kabul edilir. Kart, ayirmaya yazilir ve
konteyner yalnizca onu gorur. Tek kartli makinede (ve birlesik bellekte) tek
butce vardir; davranis oncekiyle aynidir.

Kapsam: yalnizca GPU isci birden fazla yuvayla kosarken (`GPU_WORKER_MAX_JOBS` > 1)
etkindir; tek yuvada davranis eskisidir.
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

# PostgreSQL danisma kilidinin anahtari ("DAVC"): butce kararlari sirayla verilir.
ADVISORY_LOCK_KEY = 0x44415643
POLL_SECONDS = 5.0
# Bu kadar bekleyen isin onune yeni is gecemez (kucuk isler buyugu ac birakmasin).
AGING_SECONDS = 600
# Tahminin uzerine konan pay ve en kucuk ayirma.
RESERVATION_MARGIN = 1.10
MIN_RESERVATION_MB = 2048


class AdmissionImpossible(ConflictError):
    """Is, makinenin is butcesine hic sigmaz; beklemek anlamsizdir."""


class AdmissionCancelled(Exception):
    """Is bellek beklerken iptal edildi."""


def enabled() -> bool:
    return settings.gpu_worker_max_jobs > 1


def reservation_mb(estimate_mb: int | float | None) -> int:
    """Tahminden ayirma: pay ve taban eklenmis tam sayi MB."""
    value = float(estimate_mb or 0) * RESERVATION_MARGIN
    return int(max(MIN_RESERVATION_MB, value))


async def unknown_estimate_mb(device_index: int | None = None) -> int:
    """Tahmini bilinmeyen isin ayirmasi: tek yuvadaki tavani kadar.

    Tahmin yoksa (eski kayit, tahmin uretilemeyen sablon) is kucuk sanilip
    taban kadar ayirsaydi, CUDA tavani da o kadar kucuk olurdu. Is eskiden
    oldugu gibi `TRAINING_CUDA_MEMORY_FRACTION` kadar yer tutar (tavan kapaliysa
    butcenin tamami): yanina yalnizca sigan kucuk isler gelir. Karti istenmisse
    o kartin, degilse en buyuk kartin bellegine gore.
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
    # Butcenin karti (services/gpu_devices); tek kartli makinede 0.
    device_index: int = 0
    device_name: str | None = None

    @property
    def free_mb(self) -> int:
        return self.budget_mb - self.held_mb - self.sessions_mb

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "free_mb": self.free_mb}


@dataclass(slots=True)
class DevicePool:
    """Bir kartin bellegi: butcesi ondan hesaplanir."""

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
    """Dugumun kartlari; tek kartli (ya da kartlari bilinmeyen) dugumde tek havuz."""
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
    """Kartin toplam bellegi; kart bilinmiyorsa ilk havuzunki."""
    pools = await device_pools(session)
    match = next((p for p in pools if p.index == device_index), None)
    return (match or pools[0]).total_mb


def budget_mb(total_mb: int, *, unified_memory: bool) -> int:
    """Islere ayrilabilecek bellek.

    Birlesik bellekte havuzun tamami degil: isletim sistemi ve kontrol duzlemi
    payi (`TRAINING_HOST_MEMORY_RESERVE_MB`) ve platform hizmetlerinin bosta
    kullandigi taban (`ADMISSION_PLATFORM_BASE_MB`: PostgreSQL, MinIO, API,
    isciler) dusulur. Ayrik GPU'da kartin kullanilabilir kismi.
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
    """Kart basina butce ve doluluk: ayirmalar ve oturum paylari.

    Kart bilgisi olmayan ayirma ve oturum (eski kayit) 0. kartta sayilir.
    Bekleyen ayirma, istedigi kartin (Otomatik ise her kartin) listesinde gorunur.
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
        # Tek kartta butun oturumlar o kartin: kart bilgisi olmayan eski kayit dahil.
        fraction = sum(fractions.values()) if single else fractions.get(pool.index, 0.0)
        budgets.append(
            Budget(
                total_mb=pool.total_mb,
                budget_mb=budget_mb(pool.total_mb, unified_memory=pool.unified_memory),
                held_mb=sum(r.memory_mb for r in held),
                sessions_mb=int(round(fraction * pool.total_mb)),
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
    """Bir kartin butcesi. Kart verilmezse en cok bos yeri olan kart."""
    budgets = await snapshots(session, exclude=exclude)
    if device_index is not None:
        match = next((b for b in budgets if b.device_index == device_index), None)
        if match is not None:
            return match
    return min(budgets, key=lambda b: (-b.free_mb, b.device_index))


async def ledger(session: AsyncSession) -> dict[str, Any]:
    """Altyapi sayfasinin defteri: kart basina butceler ve tum ayirmalar.

    Tek kartta ust alanlar o kartin butcesidir (eskisi gibi). Birden fazla
    kartta ust alanlar toplamdir; bir is tek karta yerlestigi icin asil sinir
    `devices` altindaki kart butceleridir.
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
    """Kilit altinda tek karar: `held`, `waiting` ya da `released` (iptal).

    Birden fazla kartta her aday kart ayri tartilir: is sigdigi ve onunde uzun
    bekleyen (AGING) bir is olmayan kartlardan en cok bos yeri olanina yerlesir.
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
            # Istenen kart artik yok (kart sokuldu): is bekler, nedeni yazilir.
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
    """Bellek ayirir; sigana dek bekler. Etkin degilse None (eski davranis).

    Hic sigmayacak istek beklemez: `AdmissionImpossible`. Bekleme sirasinda is
    iptal edilirse (`should_stop`) ayirma birakilir ve `AdmissionCancelled`.
    `on_wait` ilk beklemede bir kez cagrilir (is kaydina neden yazmak icin).

    `gpu=False`: konteyner GPU almaz. Ayrik GPU'da kartin bellegine dokunmaz,
    ayirma gerekmez; birlesik bellekte ayni havuzdan yer, ayrilir.

    `device_index`: istenen kart (bos = Otomatik). Is yalnizca o kartin
    butcesine bakar; Otomatik is en buyuk kartin butcesine sigmiyorsa reddedilir.
    """
    if not enabled():
        return None
    async with session_scope() as session:
        pools = await device_pools(session)
        if not gpu:
            if not pools[0].unified_memory:
                return None
            # Birlesik bellekte GPU'suz is de ayni havuzdan yer.
            device_index = None
        candidates = [p for p in pools if device_index is None or p.index == device_index]
        if not candidates:
            raise AdmissionImpossible(
                f"GPU {device_index} bu makinede yok; kartlar: "
                + ", ".join(str(p.index) for p in pools)
                + ".",
                code="gpu_device_unknown",
                detail={"requested": device_index, "available": [p.index for p in pools]},
            )
        pool = max(candidates, key=lambda p: budget_mb(p.total_mb, unified_memory=p.unified_memory))
        total, unified = pool.total_mb, pool.unified_memory
        limit = budget_mb(total, unified_memory=unified)
        if limit < memory_mb <= limit * RESERVATION_MARGIN:
            # Tahmin butceye sigiyor, yalnizca pay tasiyor: is butcenin tamamini
            # ayirir (tek yuvada da kosardi; yalniz kosar).
            memory_mb = limit
        if memory_mb > limit:
            where = "makinenin" if len(pools) == 1 else f"en uygun kartin (GPU {pool.index})"
            raise AdmissionImpossible(
                f"Bu is ~{memory_mb} MB bellek istiyor; {where} is butcesi {limit} MB "
                f"(toplam {total} MB, isletim sistemi ve platform payi dusulmus). Daha kucuk "
                "bir model ya da nicemleme secin.",
                code="memory_budget_too_small",
                detail={
                    "needed_mb": memory_mb,
                    "budget_mb": limit,
                    "total_mb": total,
                    "device_index": pool.index,
                },
            )
        # Bir isin ayni anda tek denemesi kosar: onceki denemenin (worker
        # yeniden basladi, arq isi yeniden verdi) acik kalan ayirmasi birakilir.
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
    """Bir isin bellek ayirmasi ve karti (services/gpu_devices)."""

    reservation_id: uuid.UUID | None
    # Konteynere verilecek kart; None: GPU almayan is ya da kart bilinmiyor.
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
    """Bellek ayirir ve isi bir karta yerlestirir (`acquire` + kart secimi).

    Defter etkinken kart, kabul karariyla birlikte verilir. Defter kapaliyken
    (tek yuva) ayni anda tek is kosar; kart `gpu_devices.place_without_ledger`
    ile secilir. GPU almayan isin karti yoktur.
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
    """Isi bitmis (ya da kaydi kalmamis) acik ayirmalari birakir.

    Kosucu coker ve `finally` calismazsa ayirma butceyi sonsuza dek tutmasin.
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
    # RAG indeksi "ready" ile biter; diger kayitlar "completed".
    terminal_other = {"completed", "failed", "cancelled", "ready"}
    rows = list(
        (
            await session.execute(
                select(MemoryReservation).where(MemoryReservation.status.in_(OPEN))
            )
        ).scalars()
    )
    # Hicbir is bu sureden uzun kosamaz (arq zaman asimi); kaydi "running"
    # kalmis ama kosucusu olmeyen degerlendirme de butceyi sonsuza dek tutmasin.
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
    """Yeni oturum, kosan islerin ayirdiklariyla birlikte butceye sigmali.

    Eskiden yalnizca oturum paylarinin toplami (%50 tavan) denetleniyordu; kosan
    egitimin bellegi hesaba girmiyordu. Karar, islerin kabuluyle ayni danisma
    kilidi altinda verilir; kilit cagiranin islemi (oturum kaydi yazilip
    commit edilene dek) surer, iki istek ayni bos yeri ikiye satamaz.
    """
    if not enabled():
        return
    await session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": ADVISORY_LOCK_KEY})
    budget = await snapshot(session, device_index=device_index)
    requested = int(round(fraction * budget.total_mb))
    if requested > budget.free_mb:
        where = "" if device_index is None else f"GPU {budget.device_index} kartinda "
        raise ConflictError(
            f"'{label}' oturumu ~{requested} MB istiyor; {where}kosan isler "
            f"{budget.held_mb} MB ve acik oturumlar {budget.sessions_mb} MB tutuyor, "
            f"butcede {max(0, budget.free_mb)} MB bos "
            f"(butce {budget.budget_mb} MB). Bir is bitince yeniden deneyin.",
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
