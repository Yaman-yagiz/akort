"""Is konteynerlerinin gozetimi: her konteynerin yasayan bir kosucusu olur.

Sorun (docs/security.md P9): konteyner, onu baslatan kosucudan bagimsiz
yasar. arq isi zaman asiminda ya da worker kapanirken (guncelleme, yeniden
baslatma) kosucuyu iptal eder; konteyner ise kosmaya devam ederdi. Kimse onu
beklemez, sonucunu kaydetmez, silmez. Spark'in paylasilan belleginde bir
sonraki isle birlikte makineyi kilitleyebilir. Yetim tespiti yalnizca
veritabani durumunu degistiriyordu.

Iki katman:

1. `supervise`: kosucu konteyneri beklerken Redis'te bir kira tutar. arq
   kosucuyu iptal ederse konteyner durdurulur (SIGTERM: egitim iptal
   checkpoint'ini yazar; sure dolunca SIGKILL) ve is kaydi nedeniyle kapatilir.
2. `reap_unsupervised`: kirasi olmayan isleri durdurur. Worker SIGKILL ile
   olduyse ya da makine yeniden basladiysa birinci katman calisamaz; kira
   kisa omurludur ve kendiliginden duser. Her iki worker dakikada bir supurur.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import socket
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextvars import ContextVar
from typing import Any

from app.compute.base import ComputeProvider, RunSpec, Workload
from app.core.config import settings
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.session import session_scope

log = get_logger(__name__)

LEASE_PREFIX = "akort:workload-lease:"
LEASE_TTL_SECONDS = 90
LEASE_REFRESH_SECONDS = 30
# Konteyner baslar baslamaz kira yazilir; aradaki anda supurucu onu sahipsiz
# sanmasin.
LAUNCH_GRACE_SECONDS = 120
# SIGTERM ile SIGKILL arasi: egitim iptal checkpoint'ini yazar. Worker'larin
# compose `stop_grace_period`'u bundan uzundur.
STOP_GRACE_SECONDS = 30

REASON_TIMEOUT = "timeout"
REASON_WORKER_STOPPED = "worker_stopped"
REASON_UNSUPERVISED = "unsupervised"
# Kosucu konteyneri beklerken beklenmedik bir istisna (Docker API, veritabani)
# aldi. Eskiden konteyner kirasi dusene kadar kosuyor, kayit "sahipsiz" diye
# kapaniyor ve is dizini diskte kaliyordu (2026-10-09: 20,2 GB).
REASON_RUNNER_ERROR = "runner_error"

# Kiranin sahibi: hangi worker sureci (gunluklerde ve hata ayiklamada).
_OWNER = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"


def lease_key(handle: str) -> str:
    return f"{LEASE_PREFIX}{handle}"


async def _redis() -> Any:
    from app.services.queue import get_redis

    return await get_redis()


async def _hold_lease(handle: str) -> None:
    """Kirayi yeniler. Redis'e ulasilamazsa is OLDURULMEZ; yalnizca yazilir.

    Kira dusecek olursa supurucu isi sahipsiz sanar; bu, Redis'in kendisi
    yokken zaten calisamaz (supurucu da Redis'i okur).
    """
    while True:
        try:
            redis = await _redis()
            await redis.set(lease_key(handle), _OWNER, ex=LEASE_TTL_SECONDS)
        except Exception as exc:
            log.warning("supervision.lease_refresh_failed", handle=handle[:12], error=str(exc))
        await asyncio.sleep(LEASE_REFRESH_SECONDS)


async def set_lease(handle: str) -> None:
    """Kirayi bir kez yazar (uzun omurlu oturumlar: yenilemeyi cron yapar)."""
    redis = await _redis()
    await redis.set(lease_key(handle), _OWNER, ex=LEASE_TTL_SECONDS)


async def _release(handle: str) -> None:
    with contextlib.suppress(Exception):
        redis = await _redis()
        await redis.delete(lease_key(handle))


async def release_lease(handle: str) -> None:
    """Uzun omurlu isin kirasini birakir (oturum bilerek durduruldu)."""
    await _release(handle)


def interrupt_reason(started: float | None, timeout_seconds: int | None) -> str:
    """arq iptalinin nedeni: sure siniri mi doldu, worker mi kapaniyor.

    arq iki durumda da isi ayni sekilde (CancelledError) iptal eder; ayrim
    gecen sureden yapilir.
    """
    if (
        started is not None
        and timeout_seconds
        and time.monotonic() - started >= timeout_seconds - 5
    ):
        return REASON_TIMEOUT
    return REASON_WORKER_STOPPED


# (neden, arq siniri sn) -> kaydi kapatir.
InterruptHandler = Callable[[str, int | None], Awaitable[None]]


def job_timeout_seconds(ctx: dict[str, Any]) -> int | None:
    """Isi kosturan worker'in arq siniri (worker acilista ctx'e yazar)."""
    value = ctx.get("job_timeout_seconds")
    return int(value) if value else None


# arq isinin baslangici ve siniri; konteyneri derinde baslatan kosucular
# (RAG: bir iste birden cok konteyner) icin `supervise` buradan okur.
_clock: ContextVar[tuple[float, int | None] | None] = ContextVar("akort_job_clock", default=None)


def start_clock(ctx: dict[str, Any]) -> None:
    """arq gorevinin basinda cagrilir: zaman asimi kesintiden ayirt edilir."""
    _clock.set((time.monotonic(), job_timeout_seconds(ctx)))


def record_closer(spec: RunSpec, handle: str) -> InterruptHandler:
    """Kesilen isin kaydini kapatan geri cagirim (`supervise(on_interrupt=)`)."""
    workload = Workload(
        handle=handle,
        job_id=str(spec.job_id),
        run_id=str(spec.run_id),
        template_key=spec.template_key,
        running=True,
        started_at=None,
    )

    async def _close(reason: str, timeout_seconds: int | None) -> None:
        await mark_interrupted(workload, reason, timeout_seconds=timeout_seconds)
        # Normal bitiste oldugu gibi is dizini silinir: kimse onu bir daha
        # okumayacak (checkpoint'ler S3'te) ve Spark'ta diski doldurur.
        await asyncio.to_thread(shutil.rmtree, spec.workspace_path, True)

    return _close


@contextlib.asynccontextmanager
async def supervise(
    provider: ComputeProvider,
    handle: str,
    *,
    on_interrupt: InterruptHandler | None = None,
    started: float | None = None,
    timeout_seconds: int | None = None,
    handover: bool = False,
    expected: tuple[type[BaseException], ...] = (),
) -> AsyncIterator[None]:
    """Konteyneri kosucusuna baglar: baslatildiktan silinene kadar sarar.

    `started`: kosucunun `time.monotonic()` baslangici; `timeout_seconds`:
    arq'in is siniri. Ikisi zaman asimini worker kapanisindan ayirir.

    `handover`: govde hatasiz biterse kira SILINMEZ; is (cikarim oturumu)
    kosucudan uzun yasar ve kirayi baska biri (cron) yeniler.

    Govdeden cikan beklenmedik istisna da kesinti gibi ele alinir: konteyner
    durdurulur, kayit nedeniyle kapanir, is dizini silinir. `expected`:
    kosucunun kaydi ve konteyneri kendisi kapattigi istisnalar (dokunulmaz).
    """
    clock = _clock.get()
    if started is None and clock is not None:
        started, timeout_seconds = clock[0], timeout_seconds or clock[1]
    lease = asyncio.create_task(_hold_lease(handle))
    completed = False
    try:
        yield
        completed = True
    except asyncio.CancelledError:
        reason = interrupt_reason(started, timeout_seconds)
        log.warning("supervision.interrupted", handle=handle[:12], reason=reason)
        # Ikinci bir iptal (worker'in kapanis suresi) durdurmayi yarida
        # birakmasin.
        await asyncio.shield(
            _stop_interrupted(provider, handle, on_interrupt, reason, timeout_seconds)
        )
        raise
    except Exception as exc:
        if isinstance(exc, expected):
            raise
        log.exception("supervision.runner_failed", handle=handle[:12], error=str(exc)[:300])
        await asyncio.shield(
            _stop_interrupted(provider, handle, on_interrupt, REASON_RUNNER_ERROR, timeout_seconds)
        )
        raise
    finally:
        lease.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await lease
        if completed and handover:
            await asyncio.shield(set_lease(handle))
        else:
            await asyncio.shield(_release(handle))


async def _stop_interrupted(
    provider: ComputeProvider,
    handle: str,
    on_interrupt: InterruptHandler | None,
    reason: str,
    timeout_seconds: int | None,
) -> None:
    try:
        await provider.terminate(handle, grace_seconds=STOP_GRACE_SECONDS)
    except Exception as exc:
        # Durdurulamadiysa kira duser ve supurucu yeniden dener.
        log.error("supervision.terminate_failed", handle=handle[:12], error=str(exc))
    if on_interrupt is not None:
        try:
            await on_interrupt(reason, timeout_seconds)
        except Exception as exc:
            log.error("supervision.record_failed", handle=handle[:12], error=str(exc))


# --- Supurucu ----------------------------------------------------------------------


async def reap_unsupervised(provider: ComputeProvider | None = None) -> dict[str, int]:
    """Kirasi olmayan isleri durdurur, geride kalan durmus konteynerleri siler.

    Kosan is: kira yoksa ve baslayali `LAUNCH_GRACE_SECONDS` gectiyse
    kosucusu yoktur; durdurulur ve kaydi nedeniyle kapatilir. Durmus is:
    kosucusu silme adimina gelemeden olmustur; yalnizca silinir.
    """
    from app.compute import get_provider

    provider = provider or get_provider()
    try:
        workloads = await provider.list_workloads()
    except Exception as exc:
        log.warning("supervision.list_failed", error=str(exc))
        return {"stopped": 0, "removed": 0}
    if not workloads:
        return {"stopped": 0, "removed": 0}
    redis = await _redis()
    now = utcnow()
    stopped = removed = 0
    for workload in workloads:
        if await redis.exists(lease_key(workload.handle)):
            continue
        if workload.started_at is not None:
            age = (now - workload.started_at).total_seconds()
            if age < LAUNCH_GRACE_SECONDS:
                continue
        try:
            if workload.running:
                log.warning(
                    "supervision.unsupervised_stopped",
                    handle=workload.handle[:12],
                    job_id=workload.job_id,
                    template=workload.template_key,
                )
                await provider.terminate(workload.handle, grace_seconds=STOP_GRACE_SECONDS)
                await mark_interrupted(workload, REASON_UNSUPERVISED)
                stopped += 1
            else:
                await provider.terminate(workload.handle, grace_seconds=0)
                removed += 1
        except Exception as exc:
            log.error("supervision.reap_failed", handle=workload.handle[:12], error=str(exc))
    return {"stopped": stopped, "removed": removed}


# --- Is kaydi ----------------------------------------------------------------------


# Kaydedilen ozet cumleleri SABITTIR: arayuz onlari `services/failure_text`
# ile taniyip iki dilde gosterir (tests/test_server_text_contract.py).
TRAINING_WORKER_STOPPED = (
    "Worker durduruldu (yeniden baslatma ya da guncelleme); egitim yarida kesildi. "
    "Son checkpoint'ten devam edebilirsiniz."
)
TRAINING_UNSUPERVISED = (
    "Egitimin kosucusu (worker) yoktu; sahipsiz kalan egitim durduruldu. "
    "Son checkpoint'ten devam edebilirsiniz."
)
TRAINING_TIMEOUT = (
    "Egitim {hours} saatlik sure sinirini asti ve durduruldu "
    "(TRAINING_JOB_TIMEOUT_HOURS). Son checkpoint'ten devam edebilirsiniz."
)
JOB_WORKER_STOPPED = (
    "Worker durduruldu (yeniden baslatma ya da guncelleme); is yarida kesildi. Yeniden baslatin."
)
JOB_UNSUPERVISED = "Isin kosucusu (worker) yoktu; sahipsiz kalan is durduruldu. Yeniden baslatin."
JOB_TIMEOUT = "Is {hours} saatlik sure sinirini asti ve durduruldu. Yeniden baslatin."
TRAINING_RUNNER_ERROR = (
    "Egitimin kosucusu beklenmedik bir hatayla durdu; egitim durduruldu. "
    "Son checkpoint'ten devam edebilirsiniz."
)
JOB_RUNNER_ERROR = "Isin kosucusu beklenmedik bir hatayla durdu; is durduruldu. Yeniden baslatin."


def interrupted_message(reason: str, *, training: bool, timeout_seconds: int | None = None) -> str:
    """Kesilen isin kaydina yazilan ozet cumlesi."""
    if reason == REASON_TIMEOUT:
        hours = (
            max(1, round(timeout_seconds / 3600))
            if timeout_seconds
            else settings.training_job_timeout_hours
        )
        return (TRAINING_TIMEOUT if training else JOB_TIMEOUT).format(hours=hours)
    if reason == REASON_WORKER_STOPPED:
        return TRAINING_WORKER_STOPPED if training else JOB_WORKER_STOPPED
    if reason == REASON_RUNNER_ERROR:
        return TRAINING_RUNNER_ERROR if training else JOB_RUNNER_ERROR
    return TRAINING_UNSUPERVISED if training else JOB_UNSUPERVISED


async def mark_interrupted(
    workload: Workload, reason: str, *, timeout_seconds: int | None = None
) -> None:
    """Kesilen isin kaydini nedeniyle kapatir. Zaten bitmis kayda dokunmaz."""
    template = workload.template_key or ""
    training = not (
        template.startswith(("export-", "rag-", "inference-")) or template == "evaluation-only"
    )
    message = interrupted_message(reason, training=training, timeout_seconds=timeout_seconds)
    if template.startswith("inference-"):
        await _close_inference(workload.job_id, message)
    elif template.startswith("export-"):
        await _close_export(workload.run_id, message)
    elif template == "evaluation-only":
        await _close_evaluation(workload.run_id, message)
    elif template.startswith("rag-"):
        await _close_rag(workload.job_id, message)
    else:
        await _close_training(workload.job_id, workload.run_id, reason, message)


def _uuid(value: str | None) -> uuid.UUID | None:
    try:
        return uuid.UUID(str(value))
    except ValueError:
        return None


async def _close_training(
    job_id: str | None, run_id: str | None, reason: str, message: str
) -> None:
    from app.models.enums import JobErrorCode, JobStatus
    from app.models.training import JobEvent, TrainingJob

    job_uuid = _uuid(job_id)
    if job_uuid is None:
        return
    emitted: tuple[uuid.UUID, dict[str, Any]] | None = None
    async with session_scope() as session:
        job = await session.get(TrainingJob, job_uuid)
        if job is None or job.status not in {JobStatus.PREPARING, JobStatus.RUNNING}:
            return
        # Zaman asimi isin kendi sinirinin sonucudur (`failed`); kosucunun
        # hatasi da bilinen bir altyapi hatasidir. Worker'in kapanmasi ya da
        # olmesi ise isin sucu degildir: `orphaned`, arayuz son checkpoint'ten
        # devam onerir.
        if reason in {REASON_TIMEOUT, REASON_RUNNER_ERROR}:
            job.status = JobStatus.FAILED
            job.error_code = JobErrorCode.INFRASTRUCTURE
        else:
            job.status = JobStatus.ORPHANED
            job.error_code = JobErrorCode.ORPHANED
        job.error_message = message
        job.finished_at = utcnow()
        session.add(
            JobEvent(
                job_id=job.id,
                run_id=_uuid(run_id),
                ts=utcnow(),
                type="status",
                payload_json={"status": str(job.status), "reason": reason},
            )
        )
        emitted = (
            job.project_id,
            {
                "job_id": str(job.id),
                "name": job.name,
                "status": str(job.status),
                "error_code": str(job.error_code),
            },
        )
    if emitted is not None:
        from app.services import webhooks

        await webhooks.emit("run.failed", project_id=emitted[0], data=emitted[1])
        if reason == REASON_TIMEOUT:
            # Sinir guvenlik agidir: ilerleyen egitim son checkpoint'inden
            # kendiliginden surer (sinirli ve ilerleme sartli; auto_resume).
            from app.services import auto_resume

            await auto_resume.after_timeout(job_uuid)


async def _close_export(export_id: str | None, message: str) -> None:
    from app.models.enums import ExportStatus
    from app.models.outputs import ExportJob

    export_uuid = _uuid(export_id)
    if export_uuid is None:
        return
    async with session_scope() as session:
        job = await session.get(ExportJob, export_uuid)
        if job is None or job.status not in {
            ExportStatus.QUEUED,
            ExportStatus.PREPARING,
            ExportStatus.RUNNING,
        }:
            return
        job.status = str(ExportStatus.FAILED)
        job.error_code = "interrupted"
        job.error_message = message
        job.finished_at = utcnow()


async def _close_evaluation(eval_id: str | None, message: str) -> None:
    from app.models.enums import EvaluationStatus
    from app.models.evaluation import EvaluationRun

    eval_uuid = _uuid(eval_id)
    if eval_uuid is None:
        return
    async with session_scope() as session:
        run = await session.get(EvaluationRun, eval_uuid)
        if run is None or run.status not in {EvaluationStatus.QUEUED, EvaluationStatus.RUNNING}:
            return
        if run.cancel_requested_at is not None:
            # Kullanici iptal etmisti; kesinti bunu basarisizliga cevirmez.
            from app.services.evaluation import mark_cancelled

            mark_cancelled(run)
            return
        run.status = str(EvaluationStatus.FAILED)
        run.error_message = message
        run.finished_at = utcnow()


async def _close_rag(record_id: str | None, message: str) -> None:
    """RAG konteyneri indeks de degerlendirme de olabilir (ayni imaj)."""
    from app.models.rag import RagEvaluation, RagIndex

    record_uuid = _uuid(record_id)
    if record_uuid is None:
        return
    async with session_scope() as session:
        record: RagIndex | RagEvaluation | None = await session.get(RagIndex, record_uuid)
        if record is None:
            record = await session.get(RagEvaluation, record_uuid)
        if record is not None and record.status == "running":
            record.status = "failed"
            record.error_message = message
            record.finished_at = utcnow()


async def _close_inference(session_id: str | None, message: str) -> None:
    """Kosucusu kesilen ya da sahipsiz kalan cikarim oturumu `failed` olur."""
    from app.models.inference import InferenceSession
    from app.services import inference

    record_uuid = _uuid(session_id)
    if record_uuid is None:
        return
    async with session_scope() as session:
        record = await session.get(InferenceSession, record_uuid)
        if record is None or record.status not in inference.ACTIVE:
            return
        record.status = inference.FAILED
        record.error_code = "interrupted"
        record.error_message = message
        record.stopped_at = utcnow()
