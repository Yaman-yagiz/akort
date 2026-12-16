"""Training container olaylarinin islenmesi (Bolum 6.2).

Container'lar `POST /internal/runs/{run_id}/events` uzerinden olay gonderir.
Olaylar veritabanina yazilir ve Redis pub/sub ile SSE'ye yayinlanir.
"""

from __future__ import annotations

import uuid
from collections import OrderedDict
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger, redact
from app.db.base import utcnow
from app.models.enums import JobEventType, TrainingStage
from app.models.outputs import Artifact, Checkpoint
from app.models.training import (
    GpuTelemetry,
    JobEvent,
    TrainingJob,
    TrainingLog,
    TrainingMetric,
    TrainingRun,
)
from app.services.metric_sampling import downsample_minmax, split_budget
from app.services.metric_semantics import lower_is_better as metric_lower_is_better
from app.services.queue import publish, run_channel

log = get_logger(__name__)

# UI'in hizli sorgusu icin DB'de tutulacak son N kayit.
MAX_LOG_ROWS_PER_RUN = 2000
# Kosu basina metrik satiri siniri. Tam seri MLflow'dadir; veritabanindaki
# kopya ekran icindir. Sinir asilinca seri sekli korunarak (min/max kovalari,
# ilk/son nokta) sinirin yarisina seyreltilir. Eskiden sabit tanimliydi ama
# hic uygulanmiyordu: 20k adimlik bir kosu 200k satir biriktiriyordu.
MAX_METRIC_ROWS_PER_RUN = 20_000
# Seyreltmede bir anahtarin en az koruyacagi nokta.
MIN_METRIC_ROWS_PER_KEY = 200
# Satir sayisi her N metrik olayinda bir kontrol edilir (sayim her olayda
# yapilsaydi her metrik olayina ek bir sorgu binerdi).
METRIC_COMPACT_CHECK_EVERY = 500

# Olay zaman cizelgesine (job_events) YAZILMAYAN turler. `metric` de burada:
# her metrik zaten `training_metrics`'e yaziliyor; ikinci kopya zaman
# cizelgesinin %69'unu olusturuyor ve durum/asama olaylarini gomuyordu
# (tek okuyucu `/runs/{id}/events`).
TIMELINE_SKIPPED_TYPES = frozenset({"log", "telemetry", "heartbeat", "metric"})

# Surec ici sayac: kosu basina metrik olayi (sinir kontrolunun sikligi icin).
_metric_events_seen: OrderedDict[uuid.UUID, int] = OrderedDict()
_METRIC_COUNTER_RUNS = 512


async def ingest_event(
    session: AsyncSession,
    *,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
) -> dict[str, Any]:
    """Tek bir olayi isler ve yayinlar."""
    event_type = str(event.get("type", ""))
    now = utcnow()
    run.last_heartbeat_at = now

    handler = _HANDLERS.get(event_type)
    if handler is None:
        log.warning("events.unknown_type", type=event_type, run_id=str(run.id))
        return {"accepted": False, "reason": "unknown_type"}

    await handler(session, run, job, event, now)

    # Ham olay zaman cizelgesine yazilir (audit).
    if event_type not in TIMELINE_SKIPPED_TYPES:
        session.add(
            JobEvent(
                job_id=job.id,
                run_id=run.id,
                ts=now,
                type=event_type,
                payload_json=_safe_payload(event),
            )
        )

    await session.flush()
    await publish(run_channel(str(run.id)), {**_safe_payload(event), "ts": now.isoformat()})
    return {"accepted": True}


def _safe_payload(event: dict[str, Any]) -> dict[str, Any]:
    """Sir redaksiyonu uygulanmis olay govdesi."""
    safe: dict[str, Any] = {}
    for key, value in event.items():
        safe[key] = redact(value) if isinstance(value, str) else value
    return safe


async def _on_progress(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    run.current_step = int(event.get("step", run.current_step))
    run.current_epoch = float(event.get("epoch", run.current_epoch))
    if event.get("total_steps"):
        run.total_steps = int(event["total_steps"])
    if event.get("eta_seconds") is not None:
        run.eta_seconds = int(event["eta_seconds"])
    if isinstance(event.get("throughput"), dict):
        run.throughput_json = event["throughput"]
    peak = process_peak_mb(event.get("memory"))
    if peak is not None and (run.peak_vram_mb is None or peak > run.peak_vram_mb):
        run.peak_vram_mb = peak
        run.peak_vram_method = "process"


def process_peak_mb(memory: Any) -> int | None:
    """Surecin bildirdigi bellek tepesi (MB); yalnizca coklu yuvada kullanilir.

    Coklu yuvada cihaz farki oteki islerin bellegini de icerir; tepe surecin
    kendi olcumunden alinir: torch ayiricisinin tepesi, birlesik bellekte buna
    surecin RSS tepesi eklenir (ayni havuz). Tek yuvada eski olcum (cihaz farki)
    gecerlidir; gecmis tepelerle karsilastirilabilir kalir.
    """
    from app.services import admission

    if not admission.enabled() or not isinstance(memory, dict):
        return None
    cuda = memory.get("cuda_reserved_peak_mb")
    if not isinstance(cuda, int | float) or cuda <= 0:
        return None
    rss = memory.get("rss_peak_mb") if memory.get("unified_memory") else 0
    return int(cuda) + int(rss if isinstance(rss, int | float) else 0)


async def _on_metric(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    session.add(
        TrainingMetric(
            run_id=run.id,
            step=int(event.get("step", run.current_step)),
            epoch=event.get("epoch"),
            key=str(event.get("key", "unknown"))[:80],
            value=float(event.get("value", 0.0)),
            ts=now,
        )
    )
    metrics = dict(run.final_metrics_json or {})
    metrics[str(event.get("key"))] = float(event.get("value", 0.0))
    run.final_metrics_json = metrics

    seen = _metric_events_seen.pop(run.id, 0) + 1
    _metric_events_seen[run.id] = seen
    while len(_metric_events_seen) > _METRIC_COUNTER_RUNS:
        _metric_events_seen.popitem(last=False)
    if seen % METRIC_COMPACT_CHECK_EVERY == 0:
        await session.flush()
        await compact_run_metrics(session, run.id)


def own_checkpoint_prefix(run_id: Any, reported: Any, step: int) -> str | None:
    """Konteynerin bildirdigi checkpoint yolu; KENDI kosusunun onekinde degilse None.

    Yol konteynerin olayindan gelir ve sunucu onu sonra ROOT kimligiyle
    kullanir: saklama politikasi siler, devam ettirme ve versiyon olusturma
    oradan okur. Dogrulanmazsa ele gecirilmis bir egitim konteyneri baska bir
    projenin checkpoint onekini "kendi" checkpoint'i gibi kaydettirip
    sildirebilirdi (karistirilmis vekil). Yalnizca `runs/<run_id>/` altindaki,
    `..` ve bos parca icermeyen yollar kabul edilir.
    """
    if reported is None:
        return f"runs/{run_id}/checkpoints/step-{step}"
    path = str(reported).strip().rstrip("/")
    parts = path.split("/")
    if (
        not path.startswith(f"runs/{run_id}/")
        or any(part in {"", ".", ".."} for part in parts)
        or "\\" in path
    ):
        return None
    return path


async def _on_final_metrics(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    """Kaydedilen modelin metrikleri (en iyi checkpoint geri yuklendi).

    Ozeti (`final_metrics_json`, birincil metrik) gunceller; zaman serisine
    nokta EKLEMEZ. Eskiden bu olcum son adima ikinci nokta olarak yaziliyor
    ve grafik o adimin gercek degerinin yerine onu gosteriyordu. Hangi
    checkpoint'ten geldigi (`best_step`) zaman cizelgesinde kalir.
    """
    metrics = dict(run.final_metrics_json or {})
    raw = event.get("metrics")
    for key, value in (raw if isinstance(raw, dict) else {}).items():
        if isinstance(value, int | float) and not isinstance(value, bool):
            metrics[str(key)[:80]] = float(value)
    run.final_metrics_json = metrics


async def _on_checkpoint(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    step = int(event.get("step", run.current_step))
    prefix = own_checkpoint_prefix(run.id, event.get("path"), step)
    if prefix is None:
        log.warning(
            "event.checkpoint_path_rejected",
            run_id=str(run.id),
            step=step,
            reported=str(event.get("path"))[:200],
        )
        return
    existing = (
        await session.execute(
            select(Checkpoint).where(Checkpoint.run_id == run.id, Checkpoint.step == step)
        )
    ).scalar_one_or_none()
    if existing is not None:
        existing.s3_prefix = prefix
        existing.size_bytes = int(event.get("size_bytes", existing.size_bytes))
        existing.metric_value = event.get("metric_value", existing.metric_value)
        return

    checkpoint = Checkpoint(
        run_id=run.id,
        step=step,
        epoch=event.get("epoch"),
        s3_prefix=prefix,
        size_bytes=int(event.get("size_bytes", 0)),
        metric_key=event.get("metric_key"),
        metric_value=event.get("metric_value"),
        manifest_json=event.get("manifest") or {},
    )
    session.add(checkpoint)
    await session.flush()
    await _refresh_best_checkpoint(session, run)


async def _refresh_best_checkpoint(session: AsyncSession, run: TrainingRun) -> None:
    """En iyi checkpoint'i isaretler ve kosuya BIR checkpoint baglar.

    Iki ayri karar var ve ikisi karistirilmamali:

    ``is_best`` bir OLCUME dayanir. Metrik yoksa hicbir checkpoint "en
    iyi" DEGILDIR ve rozet takilmaz - bilinmeyen bir sey iddia edilmez.

    ``run.best_checkpoint_id`` ise "bu kosudan hangi agirliklar kullanilir"
    sorusunu yanitlar ve BOS BIRAKILAMAZ. Eskiden metrik yoksa bos
    kaliyordu; sonuc zincirleme bir felaketti: ModelVersion checkpoint'siz
    olusuyor, degerlendirme indirecek bir sey bulamiyor ve SESSIZCE taban
    modeli olcuyordu. Olculen, olculmek istenen degildi.

    Metrik yoksa SON checkpoint secilir: hangisinin daha iyi oldugunu
    bilmiyoruz ama hangisinin nihai model oldugunu biliyoruz.
    """
    rows = list(
        (
            await session.execute(
                select(Checkpoint).where(
                    Checkpoint.run_id == run.id,
                    Checkpoint.deleted_at.is_(None),
                )
            )
        ).scalars()
    )
    if not rows:
        return

    scored = [c for c in rows if c.metric_value is not None]
    if scored:
        key = scored[0].metric_key or ""
        lower_is_better = metric_lower_is_better(key)
        best = (min if lower_is_better else max)(scored, key=lambda c: float(c.metric_value or 0))
        for row in rows:
            row.is_best = row.id == best.id
        run.best_checkpoint_id = best.id
        return

    # Olcum yok: rozet TAKILMAZ ama kosu yine de bir checkpoint'e baglanir.
    for row in rows:
        row.is_best = False
    run.best_checkpoint_id = max(rows, key=lambda c: c.step).id


async def _on_sample_generation(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    key = str(event.get("artifact_key", ""))
    if not key:
        return
    session.add(
        Artifact(
            run_id=run.id,
            type="samples",
            name=f"step-{event.get('step', run.current_step)} uretim ornekleri",
            s3_key=key,
            bucket="artifacts",
            size_bytes=int(event.get("size_bytes", 0)),
            metadata_json={"step": event.get("step"), "count": event.get("count")},
        )
    )


async def _on_stage(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    stage = str(event.get("stage", ""))
    valid = {str(s) for s in TrainingStage}
    if stage in valid:
        job.stage = stage


async def _on_warning(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    log.warning(
        "training.warning",
        run_id=str(run.id),
        code=event.get("code"),
        detail=str(event.get("detail"))[:200],
    )


async def _on_error(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    job.error_code = str(event.get("code", "runtime"))[:40]
    job.error_message = redact(str(event.get("detail", ""))[:2000])
    log.error("training.error", run_id=str(run.id), code=job.error_code)


async def _on_log(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    seq = int(
        (
            await session.execute(
                select(func.coalesce(func.max(TrainingLog.seq), 0)).where(
                    TrainingLog.run_id == run.id
                )
            )
        ).scalar_one()
    )
    session.add(
        TrainingLog(
            run_id=run.id,
            ts=now,
            level=str(event.get("level", "INFO"))[:10],
            message=redact(str(event.get("message", ""))[:8000]),
            seq=seq + 1,
        )
    )
    # Yayinlanan olay satirin sirasini tasir: arayuz sayfaya donuldugunde
    # cektigi gecmisi (`GET /runs/{id}/logs`) canli akisla bu sirayla
    # birlestirir. Eskiden kosan egitimde gecmis hic cekilmiyordu; sayfadan
    # cikip donunce onceki loglar kayboluyordu (GitHub #2).
    event["seq"] = seq + 1
    if (seq + 1) % 200 == 0:
        await trim_logs(session, run.id)


def _device_index(value: Any) -> int | None:
    """Ornegin karti; olay bildirmiyorsa (eski kosucu, konteyner) None."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


async def _on_telemetry(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    if job.node_id is None:
        return
    used = int(event.get("vram_used_mb", 0))
    session.add(
        GpuTelemetry(
            node_id=job.node_id,
            run_id=run.id,
            device_index=_device_index(event.get("device_index")),
            ts=now,
            vram_used_mb=used,
            vram_total_mb=int(event.get("vram_total_mb", 0)),
            # None = host olcemiyor. 0.0 yazmak grafikte gercek bir
            # "GPU bosta" olcumuymus gibi gorunurdu.
            utilization_percent=(
                None if event.get("utilization") is None else float(event["utilization"])
            ),
            temperature_c=event.get("temperature_c"),
            power_watts=event.get("power_watts"),
            throttling=bool(event.get("throttling", False)),
            host_ram_used_mb=event.get("host_ram_used_mb"),
            host_ram_total_mb=event.get("host_ram_total_mb"),
        )
    )
    # Kosunun payi: isten onceki cihaz kullanimi dusulmus deger (yoksa toplam).
    # Coklu yuvada bu fark oteki isleri de icerir; tepe surecin kendi
    # bildiriminden gelir (`process_peak_mb`).
    from app.services import admission

    if admission.enabled():
        return
    job_used = event.get("job_vram_mb")
    peak = int(job_used) if job_used is not None else used
    if run.peak_vram_mb is None or peak > run.peak_vram_mb:
        run.peak_vram_mb = peak
        # Mac'te (local-process) "kullanim" surec agacinin RSS'idir.
        run.peak_vram_method = (
            "process_rss"
            if event.get("memory_source") == "process_rss"
            else "device_delta"
            if job_used is not None
            else "device_total"
        )


async def _on_heartbeat(
    session: AsyncSession,
    run: TrainingRun,
    job: TrainingJob,
    event: dict[str, Any],
    now: Any,
) -> None:
    run.last_heartbeat_at = now


_HANDLERS = {
    str(JobEventType.PROGRESS): _on_progress,
    str(JobEventType.METRIC): _on_metric,
    str(JobEventType.FINAL_METRICS): _on_final_metrics,
    str(JobEventType.CHECKPOINT): _on_checkpoint,
    str(JobEventType.SAMPLE_GENERATION): _on_sample_generation,
    str(JobEventType.STAGE): _on_stage,
    str(JobEventType.WARNING): _on_warning,
    str(JobEventType.ERROR): _on_error,
    str(JobEventType.LOG): _on_log,
    str(JobEventType.TELEMETRY): _on_telemetry,
    str(JobEventType.HEARTBEAT): _on_heartbeat,
}


async def trim_logs(session: AsyncSession, run_id: uuid.UUID) -> None:
    """DB'de yalnizca son N log satirini tut; tamami MinIO'da arsivlenir."""
    total = int(
        (
            await session.execute(
                select(func.count(TrainingLog.id)).where(TrainingLog.run_id == run_id)
            )
        ).scalar_one()
    )
    if total <= MAX_LOG_ROWS_PER_RUN:
        return
    cutoff = int(
        (
            await session.execute(
                select(TrainingLog.seq)
                .where(TrainingLog.run_id == run_id)
                .order_by(TrainingLog.seq.desc())
                .limit(1)
                .offset(MAX_LOG_ROWS_PER_RUN - 1)
            )
        ).scalar_one()
    )
    await session.execute(
        delete(TrainingLog).where(TrainingLog.run_id == run_id, TrainingLog.seq < cutoff)
    )


async def compact_run_metrics(
    session: AsyncSession,
    run_id: uuid.UUID,
    *,
    limit: int | None = None,
) -> int:
    """Kosunun metrik satirlari `limit`'i asarsa seriyi sekli koruyarak seyreltir.

    Hedef `limit`'in yarisidir: her olayda yeniden seyreltmemek icin pay
    birakilir. Az noktali anahtarlar (degerlendirme metrikleri) oldugu gibi
    kalir; seyreltme en cok noktasi olanlardan yapilir. Ilk/son nokta ve her
    kovanin en kucuk/en buyuk degeri korunur. Silinen satir sayisini dondurur.
    """
    limit = MAX_METRIC_ROWS_PER_RUN if limit is None else limit
    counts = {
        key: int(count)
        for key, count in (
            await session.execute(
                select(TrainingMetric.key, func.count(TrainingMetric.id))
                .where(TrainingMetric.run_id == run_id)
                .group_by(TrainingMetric.key)
            )
        ).all()
    }
    if sum(counts.values()) <= limit:
        return 0
    budget = split_budget(counts, limit // 2, MIN_METRIC_ROWS_PER_KEY)
    removed = 0
    for key, keep in budget.items():
        if counts[key] <= keep:
            continue
        rows = (
            await session.execute(
                select(TrainingMetric.id, TrainingMetric.value)
                .where(TrainingMetric.run_id == run_id, TrainingMetric.key == key)
                .order_by(TrainingMetric.step, TrainingMetric.ts)
            )
        ).all()
        kept = {row.id for row in downsample_minmax(rows, keep, value=lambda row: row.value)}
        doomed = [row.id for row in rows if row.id not in kept]
        for start in range(0, len(doomed), 5000):
            await session.execute(
                delete(TrainingMetric).where(TrainingMetric.id.in_(doomed[start : start + 5000]))
            )
        removed += len(doomed)
    if removed:
        log.info("events.metrics_compacted", run_id=str(run_id), removed=removed)
    return removed
