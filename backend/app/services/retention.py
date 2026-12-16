"""Checkpoint saklama politikasi ve GC (Bolum 2.4).

Run bazinda `keep_best_n` (varsayilan 1) ve `keep_last_n` (varsayilan 2).
Politika disi checkpoint'ler run bitiminde otomatik silinir.
"""

from __future__ import annotations

import contextlib
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.logging import get_logger
from app.db.base import utcnow
from app.models.enums import JobStatus
from app.models.outputs import Artifact, Checkpoint, ExportJob
from app.models.training import TrainingJob, TrainingRun
from app.services import storage
from app.services.metric_semantics import lower_is_better as metric_lower_is_better

log = get_logger(__name__)


def checkpoint_object_prefix(checkpoint: Checkpoint) -> str:
    """Checkpoint nesnelerinin oneki; sondaki `/` sart.

    Kayittaki `s3_prefix` `runs/<id>/checkpoints/step-10` bicimindedir (sonda
    `/` yok) ve nesne deposu oneki dizgi olarak eslestirir: `step-10` oneki
    `step-100/...` ve `step-1000/...` nesnelerini de kapsar. Eskiden step-10'u
    silmek (elle, saklama politikasiyla ya da cop toplamada) ayni kosunun
    step-100 checkpoint'inin agirliklarini da siliyordu; o checkpoint genelde
    en iyisi ve model versiyonunun kaynagidir.
    """
    return checkpoint.s3_prefix.rstrip("/") + "/"


def _policy(job: TrainingJob) -> tuple[int, int]:
    retention = (job.config_json or {}).get("retention") or {}
    keep_best = int(retention.get("keep_best_n", settings.default_keep_best_n))
    keep_last = int(retention.get("keep_last_n", settings.default_keep_last_n))
    return keep_best, keep_last


def select_survivors(
    checkpoints: list[Checkpoint], *, keep_best_n: int, keep_last_n: int
) -> set[uuid.UUID]:
    """Politikaya gore korunacak checkpoint kimliklerini dondurur."""
    alive = [c for c in checkpoints if c.deleted_at is None]
    survivors: set[uuid.UUID] = {c.id for c in alive if c.is_protected}

    by_step = sorted(alive, key=lambda c: c.step, reverse=True)
    survivors.update(c.id for c in by_step[:keep_last_n])

    scored = [c for c in alive if c.metric_value is not None]
    if scored and keep_best_n > 0:
        key = scored[0].metric_key or ""
        lower_is_better = metric_lower_is_better(key)
        ordered = sorted(
            scored, key=lambda c: float(c.metric_value or 0), reverse=not lower_is_better
        )
        survivors.update(c.id for c in ordered[:keep_best_n])
    elif keep_best_n > 0:
        # Metrik yoksa en iyi olarak isaretlenmisi koru.
        survivors.update(c.id for c in alive if c.is_best)
    return survivors


async def apply_retention(
    session: AsyncSession, run: TrainingRun, job: TrainingJob
) -> dict[str, Any]:
    """Run bitiminde politika disi checkpoint'leri siler."""
    keep_best_n, keep_last_n = _policy(job)
    checkpoints = list(
        (await session.execute(select(Checkpoint).where(Checkpoint.run_id == run.id))).scalars()
    )
    survivors = select_survivors(checkpoints, keep_best_n=keep_best_n, keep_last_n=keep_last_n)
    # Kosunun KULLANILAN checkpoint'i (model versiyonunun kaynagi) politika
    # disinda kalsa da silinmez. `keep_best_n=0` iken en iyi checkpoint son
    # checkpoint degilse siliniyor, ardindan olusturulan model versiyonu
    # silinmis agirliklara isaret ediyordu; degerlendirme ve export "agirlik
    # yok" ile dusuyordu (BUG-training-14).
    if run.best_checkpoint_id is not None:
        survivors.add(run.best_checkpoint_id)

    deleted = 0
    freed_bytes = 0
    for checkpoint in checkpoints:
        if checkpoint.deleted_at is not None or checkpoint.id in survivors:
            continue
        removed = await storage.delete_prefix(
            settings.s3_bucket_artifacts, checkpoint_object_prefix(checkpoint)
        )
        checkpoint.deleted_at = utcnow()
        checkpoint.deleted_reason = "retention_policy"
        deleted += 1
        freed_bytes += int(checkpoint.size_bytes or 0)
        log.info(
            "retention.checkpoint_deleted",
            run_id=str(run.id),
            step=checkpoint.step,
            objects=removed,
        )

    await session.flush()
    return {
        "kept": len(survivors),
        "deleted": deleted,
        # DIKKAT: bu, silinen checkpoint'lerin KAYITLI boyutlarinin
        # toplamidir - diskin gercekten ne kadar bosaldigi DEGIL. Nesne
        # deposu alani gecikmeli iade eder (bkz. measure_release).
        "freed_bytes": freed_bytes,
        "keep_best_n": keep_best_n,
        "keep_last_n": keep_last_n,
    }


async def delete_checkpoint(session: AsyncSession, checkpoint: Checkpoint, *, reason: str) -> int:
    if checkpoint.deleted_at is not None:
        return 0
    removed = await storage.delete_prefix(
        settings.s3_bucket_artifacts, checkpoint_object_prefix(checkpoint)
    )
    checkpoint.deleted_at = utcnow()
    checkpoint.deleted_reason = reason
    await session.flush()
    return removed


def measure_release(
    *, used_before: int, used_after: int, objects_removed: int, bookkeeping_bytes: int
) -> dict[str, Any]:
    """Silmenin diske YANSIYAN etkisini olcer.

    Bu ayrim uctan uca testte olculdu: 11 checkpoint silindi, platform
    "8 GB bosaldi" dedi, `runs/` gercekten 19 GB'dan 11 GB'a dustu - ama
    dosya sisteminde bos alan 5,2 GB'dan 4,8 GB'a GERILEDI. Baytlar
    MinIO'nun `.minio.sys/tmp/.trash` dizinine tasinmisti ve oradan
    yaklasik 20 dakika sonra gercekten silindi.

    Bu, silme hatasi degildir; nesne deposunun davranisidir. Hata,
    platformun defter degerini disk gercegiymis gibi sunmasidir. Diski
    doldugu icin egitim baslatamayan bir kullanici "8 GB bosaldi" okur,
    yine baslatamaz ve nedenini OGRENEMEZ.

    `deferred`: nesneler silindi ama disk henuz bosalmadi.
    """
    actual = used_before - used_after
    return {
        "objects_removed": objects_removed,
        "bookkeeping_bytes": bookkeeping_bytes,
        "disk_freed_bytes": actual,
        "deferred": objects_removed > 0 and actual <= 0,
        "note": (
            "Nesneler silindi ancak disk henuz bosalmadi: nesne deposu alani "
            "gecikmeli iade ediyor. Bir sure sonra kendiliginden geri gelir."
            if objects_removed > 0 and actual <= 0
            else None
        ),
    }


async def collect_orphan_artifacts(session: AsyncSession) -> dict[str, Any]:
    """Silinmis checkpoint'lerin MinIO'da kalan kalintilarini temizler."""
    stale = list(
        (
            await session.execute(
                select(Checkpoint).where(
                    Checkpoint.deleted_at.is_not(None),
                    Checkpoint.deleted_reason != "gc_verified",
                )
            )
        ).scalars()
    )
    cleaned = 0
    for checkpoint in stale:
        removed = await storage.delete_prefix(
            settings.s3_bucket_artifacts, checkpoint_object_prefix(checkpoint)
        )
        if removed:
            cleaned += removed
        checkpoint.deleted_reason = "gc_verified"
    await session.flush()
    return {"checked": len(stale), "objects_removed": cleaned}


# --- Kayit disi checkpoint nesneleri ----------------------------------------

# `runs/<run_id>/checkpoints/step-<n>/...`: egitim surecinin checkpoint yukledigi yer.
_CHECKPOINT_KEY = re.compile(r"^(runs/([0-9a-f-]{36})/checkpoints/step-\d+)/")
# Kayit olayi yolda olabilir: bu sureden yeni nesnelere dokunulmaz.
UNREGISTERED_GRACE = timedelta(hours=1)
_ACTIVE_JOB_STATUSES = (JobStatus.QUEUED, JobStatus.PREPARING, JobStatus.RUNNING)


@dataclass(slots=True)
class UnregisteredCheckpoint:
    prefix: str
    run_id: uuid.UUID
    objects: int
    size_bytes: int
    last_modified: datetime
    job_name: str | None
    project_id: uuid.UUID | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "prefix": self.prefix,
            "run_id": str(self.run_id),
            "objects": self.objects,
            "size_bytes": self.size_bytes,
            "last_modified": self.last_modified,
            "job_name": self.job_name,
            "project_id": str(self.project_id) if self.project_id else None,
        }


async def scan_unregistered_checkpoints(
    session: AsyncSession, *, grace: timedelta | None = None
) -> list[UnregisteredCheckpoint]:
    """Veritabaninda HIC kaydi olmayan checkpoint nesnelerini bulur; SILMEZ.

    Egitim sureci checkpoint'i once nesne deposuna yukler, sonra olayla
    kaydettirir. Olay ulasmazsa (API yeniden baslarken, is yetim kalinca)
    nesneler satirsiz kalir. `collect_orphan_artifacts` yalnizca satiri
    olan silinmis checkpoint'lere bakiyordu; bunlar hic silinmiyordu (canli
    yiginda tek bir yetim kosu 2.5 GB birakti ve disk esigi asildi).

    Aday sayilmayanlar: satiri olan (silinmis olsa bile) onekler, kosusu
    hala kuyrukta/calisan isler ve son `grace` icinde yazilmis nesneler.
    """
    from app.models.training import TrainingJob, TrainingRun

    grouped: dict[str, dict[str, Any]] = {}
    for item in await storage.list_objects(settings.s3_bucket_artifacts, "runs/"):
        match = _CHECKPOINT_KEY.match(item["key"])
        if match is None:
            continue
        entry = grouped.setdefault(
            match.group(1),
            {
                "run_id": uuid.UUID(match.group(2)),
                "objects": 0,
                "size_bytes": 0,
                "last_modified": item["last_modified"],
            },
        )
        entry["objects"] += 1
        entry["size_bytes"] += int(item["size"])
        entry["last_modified"] = max(entry["last_modified"], item["last_modified"])
    if not grouped:
        return []

    known = set(
        (
            await session.execute(
                select(Checkpoint.s3_prefix).where(Checkpoint.s3_prefix.in_(list(grouped)))
            )
        ).scalars()
    )
    run_ids = {entry["run_id"] for entry in grouped.values()}
    jobs = {
        run_id: (name, project_id, status)
        for run_id, name, project_id, status in (
            await session.execute(
                select(TrainingRun.id, TrainingJob.name, TrainingJob.project_id, TrainingJob.status)
                .join(TrainingJob, TrainingJob.id == TrainingRun.job_id)
                .where(TrainingRun.id.in_(run_ids))
            )
        ).all()
    }
    active = {str(status) for status in _ACTIVE_JOB_STATUSES}
    cutoff = utcnow() - (grace if grace is not None else UNREGISTERED_GRACE)
    found: list[UnregisteredCheckpoint] = []
    for prefix, entry in sorted(grouped.items()):
        job = jobs.get(entry["run_id"])
        if prefix in known or entry["last_modified"] > cutoff:
            continue
        if job is not None and job[2] in active:
            continue
        found.append(
            UnregisteredCheckpoint(
                prefix=prefix,
                run_id=entry["run_id"],
                objects=entry["objects"],
                size_bytes=entry["size_bytes"],
                last_modified=entry["last_modified"],
                job_name=job[0] if job else None,
                project_id=job[1] if job else None,
            )
        )
    return found


async def purge_unregistered_checkpoints(
    session: AsyncSession, prefixes: list[str], *, grace: timedelta | None = None
) -> dict[str, Any]:
    """Onaylanan onekleri siler; her biri silmeden hemen once YENIDEN denetlenir.

    Deneme (scan) ile onay arasinda durum degismis olabilir: kayit olayi
    gelmis, is yeniden baslamis. Yalnizca HALA aday olan onekler silinir;
    digerleri `skipped` olarak doner.
    """
    requested = list(dict.fromkeys(prefix.rstrip("/") for prefix in prefixes))
    current = {
        item.prefix: item for item in await scan_unregistered_checkpoints(session, grace=grace)
    }
    removed: list[dict[str, Any]] = []
    skipped: list[str] = []
    for prefix in requested:
        candidate = current.get(prefix)
        if candidate is None:
            skipped.append(prefix)
            continue
        count = await storage.delete_prefix(settings.s3_bucket_artifacts, f"{prefix}/")
        removed.append({**candidate.to_dict(), "objects_removed": count})
        log.info(
            "gc.unregistered_checkpoint_removed",
            prefix=prefix,
            objects=count,
            size_bytes=candidate.size_bytes,
        )
    return {
        "removed": removed,
        "skipped": skipped,
        "objects_removed": sum(int(item["objects_removed"]) for item in removed),
        "bytes_removed": sum(int(item["size_bytes"]) for item in removed),
    }


# --- Export saklama ---------------------------------------------------------

# Disari yayinin kaydi (Hugging Face Hub): nesne deposunda karsiligi yoktur.
EXTERNAL_BUCKET = "external"


def export_output_prefix(job: ExportJob) -> str:
    """Export ciktilarinin nesne deposundaki oneki (sondaki `/` sart).

    Export betikleri tum ciktiyi `exports/<versiyon>/<hedef>/<is>/` altina
    yazar (bkz. `exports.build_export_spec`, `training/export/common.py`).
    Taban modelden (egitimsiz) export: `exports/base-models/<model>/<hedef>/<is>/`.
    """
    if job.base_model_id is not None:
        return f"exports/base-models/{job.base_model_id}/{job.target}/{job.id}/"
    return f"exports/{job.model_version_id}/{job.target}/{job.id}/"


async def purge_export_outputs(session: AsyncSession, job: ExportJob) -> dict[str, Any]:
    """Export'un MinIO'daki ciktilarini ve artifact kayitlarini siler.

    Merged 1 GB, GGUF 0,4 GB: her deneme MinIO'da birikiyordu ve silmenin
    tek yolu nesneleri elle kaldirmakti (kayitlar ise "indirilebilir"
    gorunmeye devam ediyordu). Disari yayin kaydi (Hub) nesne silmez.
    """
    artifacts = list(
        (await session.execute(select(Artifact).where(Artifact.export_job_id == job.id))).scalars()
    )
    prefix = export_output_prefix(job)
    # Onek disina yazilmis (eski) ciktilar tek tek silinir.
    stray = [
        (a.bucket, a.s3_key)
        for a in artifacts
        if a.bucket != EXTERNAL_BUCKET and not a.s3_key.startswith(prefix)
    ]
    freed = sum(int(a.size_bytes or 0) for a in artifacts if a.bucket != EXTERNAL_BUCKET)
    # Once kayitlar: "indirilebilir" gorunen ama dosyasi olmayan kayit
    # kalmasin. Nesne silme basarisiz olursa en kotu ihtimalle sahipsiz
    # nesne kalir (sonraki silme / GC toplar).
    await session.execute(delete(Artifact).where(Artifact.export_job_id == job.id))
    await session.flush()
    removed = 0
    with contextlib.suppress(Exception):
        removed = await storage.delete_prefix(settings.s3_bucket_exports, prefix)
    for bucket, key in stray:
        with contextlib.suppress(Exception):
            await storage.delete_object(bucket, key)
            removed += 1
    log.info("retention.export_purged", export_id=str(job.id), objects=removed)
    return {"objects_removed": removed, "freed_bytes": freed, "artifacts_removed": len(artifacts)}
