"""Dashboard verileri (Bolum 14.4)."""

from __future__ import annotations

import uuid
from datetime import timedelta
from typing import Any, TypeVar

from fastapi import APIRouter, Query
from sqlalchemy import desc, func, select
from sqlalchemy.orm import defer
from sqlalchemy.sql import Select

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    get_project_for_user,
    visible_project_ids,
)
from app.core.config import settings
from app.db.base import utcnow
from app.models.dataset import Dataset, DatasetVersion
from app.models.enterprise import ApprovalRequest
from app.models.enums import DatasetVersionStatus, ExportStatus, JobStatus
from app.models.evaluation import EvaluationRun
from app.models.infra import ComputeNode, ComputeProviderRecord
from app.models.model import FineTunedModel, ModelVersion
from app.models.outputs import Checkpoint, ExportJob
from app.models.training import TrainingJob, TrainingRun
from app.services import approvals as approval_service
from app.services.disk import disk_status
from app.services.metric_semantics import is_better, primary_metric
from app.services.nodes import latest_telemetry_by_node
from app.services.queue import QUEUE_GPU, queue_length
from app.services.resources import GPU_HOURS_DEFINITION, gpu_seconds_expression

_SelectT = TypeVar("_SelectT", bound=Select[Any])

router = APIRouter(prefix="/dashboard", tags=["dashboard"])

# Panelde "dikkat gerektirenler" icin geriye bakilan pencere.
ATTENTION_WINDOW = timedelta(days=7)


class _Scope:
    """Sorgulari secili (ya da gorulebilir) projelere daraltir."""

    def __init__(self, project_id: uuid.UUID | None, visible: list[uuid.UUID] | None) -> None:
        self.project_id = project_id
        self.visible = visible

    def __call__(self, stmt: _SelectT, column: Any) -> _SelectT:
        """Donus tipi girdiyle AYNI tutulur (TypeVar). `Any` dondurulurse
        `select(TrainingRun)` sonrasi satirlarin tipi kayboluyor ve
        `run.job_id` gibi erisimler sessizce denetlenmeden geciyordu.
        """
        if self.project_id is not None:
            return stmt.where(column == self.project_id)
        if self.visible is not None:
            return stmt.where(column.in_(self.visible))
        return stmt


async def _scope_for(session: DbSession, user: CurrentUser, project_id: uuid.UUID | None) -> _Scope:
    # Proje secildiyse erisim denetlenir; secilmediyse kullanicinin
    # gorebildigi projelerle sinirlanir. Eskiden ikisi de yoktu: herhangi
    # bir kullanici baska projelerin sayilarini ve kosu adlarini goruyordu.
    if project_id is not None:
        await get_project_for_user(session, project_id, user)
        return _Scope(project_id, None)
    return _Scope(None, await visible_project_ids(session, user))


async def _count(session: DbSession, stmt: Select[Any]) -> int:
    return int((await session.execute(stmt)).scalar_one() or 0)


@router.get(
    "/pulse",
    summary="Menu rozetleri ve sistem nabzi (hafif)",
    dependencies=[Allow("authenticated")],
)
async def pulse(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID | None = Query(default=None),
) -> dict[str, Any]:
    """Her sayfada acik duran menu icin TEK ve hafif istek.

    Eskiden kenar cubugu her 10 saniyede tam altyapi ozetini (dugumler,
    telemetri, host ajani, kuyruk listesi) cekiyordu; menude calisan is ve
    bekleyen onay sayisi ise hic yoktu. Burada yalnizca sayilar doner.
    """
    scoped = await _scope_for(session, user, project_id)
    running = await _count(
        session,
        scoped(
            select(func.count(TrainingJob.id)).where(
                TrainingJob.status.in_([JobStatus.PREPARING, JobStatus.RUNNING])
            ),
            TrainingJob.project_id,
        ),
    )
    queued = await _count(
        session,
        scoped(
            select(func.count(TrainingJob.id)).where(TrainingJob.status == JobStatus.QUEUED),
            TrainingJob.project_id,
        ),
    )
    pending_approvals = await _count(
        session,
        scoped(
            select(func.count(ApprovalRequest.id)).where(
                ApprovalRequest.status == approval_service.PENDING
            ),
            ApprovalRequest.project_id,
        ),
    )
    # Makine duzeyindeki kuyruk: Altyapi sayfasindaki listeyle ayni kaynak
    # (veritabani), egitim + export. Proje kapsami yok; kuyruk ortaktir.
    queue_total = await _count(
        session, select(func.count(TrainingJob.id)).where(TrainingJob.status == JobStatus.QUEUED)
    ) + await _count(
        session, select(func.count(ExportJob.id)).where(ExportJob.status == ExportStatus.QUEUED)
    )
    # En son ornek = dugumlerin son orneklerinin en yenisi. Tum tabloyu
    # `ts`'e gore siralamak (her sekmede 20 sn'de bir) 1M ornekte ~70 ms
    # tam tarama demekti; dugum basina `(node_id, ts)` indeksi tek satir okur.
    nodes = {node.id: node for node in (await session.execute(select(ComputeNode))).scalars()}
    latest = max(
        (await latest_telemetry_by_node(session, list(nodes))).values(),
        key=lambda sample: sample.ts,
        default=None,
    )
    sampled_node = nodes.get(latest.node_id) if latest is not None else None
    disk = await disk_status(session)
    return {
        "running_jobs": running,
        "queued_jobs": queued,
        "pending_approvals": pending_approvals,
        "queue_length": queue_total,
        "disk": {
            "used_percent": round(disk.used_percent, 2),
            "threshold_percent": disk.threshold_percent,
            "over_threshold": disk.over_threshold,
        },
        # Olculmemisse None: arayuz tahmin uretmez. `ts` ile arayuz eski olcumu
        # (is bittikten sonra kalan son ornek) "simdi" gibi gostermez.
        "vram": (
            {
                "used_mb": latest.vram_used_mb,
                "total_mb": latest.vram_total_mb,
                "ts": latest.ts,
                # Birlesik bellekte deger sistemin bellek kullanimidir.
                "unified_memory": bool(getattr(sampled_node, "unified_memory", False)),
            }
            if latest is not None
            else None
        ),
    }


@router.get("", summary="Dashboard ozeti", dependencies=[Allow("authenticated")])
async def dashboard(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID | None = Query(default=None),
) -> dict[str, Any]:
    scoped = await _scope_for(session, user, project_id)

    dataset_count = int(
        (
            await session.execute(
                scoped(
                    select(func.count(Dataset.id)).where(Dataset.archived_at.is_(None)),
                    Dataset.project_id,
                )
            )
        ).scalar_one()
    )
    model_count = int(
        (
            await session.execute(
                scoped(
                    select(func.count(FineTunedModel.id)).where(
                        FineTunedModel.archived_at.is_(None)
                    ),
                    FineTunedModel.project_id,
                )
            )
        ).scalar_one()
    )
    run_count = int(
        (
            await session.execute(
                scoped(select(func.count(TrainingRun.id)), TrainingRun.project_id)
            )
        ).scalar_one()
    )
    # Versiyonun projesi modelden gelir; eskiden bu sayi projeye kapsanmiyordu
    # (bos projede "Promote versiyon: 3").
    promoted_count = int(
        (
            await session.execute(
                scoped(
                    select(func.count(ModelVersion.id))
                    .join(FineTunedModel, FineTunedModel.id == ModelVersion.fine_tuned_model_id)
                    .where(ModelVersion.status == "promoted"),
                    FineTunedModel.project_id,
                )
            )
        ).scalar_one()
    )

    active_jobs = list(
        (
            await session.execute(
                scoped(
                    select(TrainingJob)
                    .where(
                        TrainingJob.status.in_(
                            [JobStatus.QUEUED, JobStatus.PREPARING, JobStatus.RUNNING]
                        )
                    )
                    .order_by(TrainingJob.queued_at),
                    TrainingJob.project_id,
                )
            )
        ).scalars()
    )
    # Her aktif isin son kosusu TEK sorguda (eskiden is basina bir sorgu).
    active_runs: dict[uuid.UUID, TrainingRun] = {}
    if active_jobs:
        active_runs = {
            run.job_id: run
            for run in (
                await session.execute(
                    select(TrainingRun)
                    .options(defer(TrainingRun.repro_json), defer(TrainingRun.final_metrics_json))
                    .where(TrainingRun.job_id.in_([job.id for job in active_jobs]))
                    .distinct(TrainingRun.job_id)
                    .order_by(TrainingRun.job_id, desc(TrainingRun.created_at))
                )
            ).scalars()
        }
    active_payload = []
    for job in active_jobs:
        run = active_runs.get(job.id)
        active_payload.append(
            {
                "job_id": str(job.id),
                "run_id": str(run.id) if run else None,
                "name": job.name,
                "status": job.status,
                "stage": job.stage,
                "is_mock": job.is_mock,
                "current_step": run.current_step if run else 0,
                "total_steps": run.total_steps if run else None,
                "eta_seconds": run.eta_seconds if run else None,
                "peak_vram_mb": run.peak_vram_mb if run else None,
            }
        )

    # Tek sorgu: eskiden her kosu icin ayri bir is sorgusu atiliyordu (N+1).
    recent_rows = (
        await session.execute(
            scoped(
                select(TrainingRun, TrainingJob)
                .options(defer(TrainingRun.repro_json), defer(TrainingJob.vram_estimate_json))
                .outerjoin(TrainingJob, TrainingJob.id == TrainingRun.job_id)
                .order_by(desc(TrainingRun.created_at))
                .limit(10),
                TrainingRun.project_id,
            )
        )
    ).all()
    recent_payload = []
    for run, run_job in recent_rows:
        if run is None:
            continue
        recent_payload.append(
            {
                "run_id": str(run.id),
                "job_id": str(run.job_id),
                "name": run_job.name if run_job else "-",
                "status": run_job.status if run_job else "-",
                "template_key": run_job.template_key if run_job else None,
                "is_mock": run.is_mock,
                "duration_seconds": run.duration_seconds,
                "final_metrics": run.final_metrics_json,
                "primary_metric": primary_metric(
                    run.final_metrics_json,
                    template_key=run_job.template_key if run_job else None,
                    preferred=(run_job.config_json or {}).get("metric_for_best_model")
                    if run_job
                    else None,
                ),
                "created_at": run.created_at,
            }
        )

    # Toplam GPU saati: kota ile AYNI kosu basina tanim
    # (`resources.GPU_HOURS_DEFINITION`). Eskiden demo kosulari dahil,
    # sahipsiz kosular haric ham sure toplamiydi.
    total_seconds = int(
        (
            await session.execute(
                scoped(
                    select(func.coalesce(func.sum(gpu_seconds_expression(utcnow())), 0))
                    .select_from(TrainingRun)
                    .join(TrainingJob, TrainingJob.id == TrainingRun.job_id),
                    TrainingRun.project_id,
                )
            )
        ).scalar_one()
        or 0
    )

    # En iyi sonuclar: son 30 gun, SABLON BASINA birincil metrige gore.
    # Eskiden her anahtar ayri ayri "en iyi" seciliyordu; `learning_rate`,
    # `epoch` gibi kalite olmayan sayilar da "en iyi metrik" diye listeleniyordu
    # ve farkli gorevlerin metrikleri birbirine karisiyordu.
    # Yalnizca gereken kolonlar: pencere binlerce kosu icerebilir ve eskiden
    # her biri icin kosu + is nesnesi (repro_json, config_json ...) yukleniyordu.
    since = utcnow() - timedelta(days=30)
    best_metrics: dict[str, Any] = {}
    for run_id, final_metrics, job_id, template_key, job_name, preferred in (
        await session.execute(
            scoped(
                select(
                    TrainingRun.id,
                    TrainingRun.final_metrics_json,
                    TrainingJob.id,
                    TrainingJob.template_key,
                    TrainingJob.name,
                    TrainingJob.config_json["metric_for_best_model"].as_string(),
                )
                .join(TrainingJob, TrainingJob.id == TrainingRun.job_id)
                .where(TrainingRun.created_at >= since, TrainingRun.is_mock.is_(False)),
                TrainingRun.project_id,
            )
        )
    ).all():
        primary = primary_metric(final_metrics, template_key=template_key, preferred=preferred)
        if primary is None:
            continue
        current = best_metrics.get(template_key)
        if current is None or (
            current["key"] == primary["key"]
            and is_better(primary["key"], primary["value"], current["value"])
        ):
            best_metrics[template_key] = {
                **primary,
                "run_id": str(run_id),
                "job_id": str(job_id),
                "name": job_name,
            }

    lifecycle = await _lifecycle(session, scoped)
    attention = await _attention(session, scoped)

    disk = await disk_status(session)
    export_count = int(
        (
            await session.execute(scoped(select(func.count(ExportJob.id)), ExportJob.project_id))
        ).scalar_one()
    )

    # Bu kurulumda GERCEKTEN is alan dugum: aktif saglayiciya bagli, en son
    # nabiz gonderen. Pano yalnizca .env'deki hedef GPU'yu gosterirse,
    # MacBook uzerinde "NVIDIA GeForce RTX 4060" yazar.
    detected_node = (
        await session.execute(
            select(ComputeNode)
            .join(ComputeProviderRecord, ComputeProviderRecord.id == ComputeNode.provider_id)
            .where(ComputeProviderRecord.kind == settings.compute_provider)
            .where(ComputeNode.last_heartbeat_at.is_not(None))
            .order_by(desc(ComputeNode.last_heartbeat_at))
            .limit(1)
        )
    ).scalar_one_or_none()

    # On-ucusla AYNI dugum ve AYNI kapasite kurali.
    from app.services import nodes
    from app.services.training_jobs import _node_capacity_mb

    capacity_mb, capacity_source = await _node_capacity_mb(await nodes.current_node(session))

    return {
        "counts": {
            "datasets": dataset_count,
            "models": model_count,
            "runs": run_count,
            "promoted_versions": promoted_count,
            "exports": export_count,
        },
        "active_runs": active_payload,
        "recent_runs": recent_payload,
        "queue_length": await queue_length(QUEUE_GPU),
        "total_gpu_seconds": total_seconds,
        "total_gpu_hours": round(total_seconds / 3600, 2),
        "gpu_hours_definition": GPU_HOURS_DEFINITION,
        "gpu_hours_period": "all_time",
        "best_metrics": best_metrics,
        "lifecycle": lifecycle,
        "attention": attention,
        "disk": disk.to_dict(),
        "gpu": {
            # Yapilandirilan degerler PLANLAMA BUTCESIDIR: on-ucus ve
            # kapasite hesabi bunlari kullanir ve hedef makineyi tarif
            # eder. Uzerinde calisilan makine baska olabilir.
            "name": settings.gpu_name,
            "vram_total_mb": settings.gpu_vram_total_mb,
            "provider": settings.compute_provider,
            # Bu makinede gercekten raporlanan dugum. Yoksa None kalir;
            # tahmin uretilmez.
            "detected_name": detected_node.gpu_model if detected_node else None,
            "detected_vram_total_mb": (detected_node.vram_total_mb if detected_node else None),
            "detected_hostname": detected_node.hostname if detected_node else None,
            # On-ucusun GERCEKTEN karsilastirdigi kapasite ve kaynagi: olculen
            # dugum, yoksa etkin donanim profili (tek kaynak, BUG-DEPLOY-6).
            # `vram_total_mb` yalnizca yapilandirma degeridir; eskiden panel onu
            # "planlama butcesi" diye gosteriyordu (36 GB'lik makinede 8 GiB).
            "capacity_mb": capacity_mb,
            "capacity_source": capacity_source,
        },
    }


async def _lifecycle(session: DbSession, scoped: _Scope) -> dict[str, int]:
    """Ilk model yolunun adimlari icin GERCEK sayilar.

    Panel'deki yol haritasi bunlardan hesaplanir; sahte ilerleme yoktur.
    "Veri seti" adimi icin veri setinin varligi yetmez: egitim ancak HAZIR
    (dogrulanmis) bir versiyonla baslar.
    """
    ready_datasets = await _count(
        session,
        scoped(
            select(func.count(func.distinct(Dataset.id)))
            .join(DatasetVersion, DatasetVersion.dataset_id == Dataset.id)
            .where(
                Dataset.archived_at.is_(None),
                DatasetVersion.status == DatasetVersionStatus.READY,
            ),
            Dataset.project_id,
        ),
    )
    completed_runs = await _count(
        session,
        scoped(
            select(func.count(TrainingJob.id)).where(TrainingJob.status == JobStatus.COMPLETED),
            TrainingJob.project_id,
        ),
    )
    evaluations = await _count(
        session,
        scoped(
            select(func.count(EvaluationRun.id)).where(EvaluationRun.status == "completed"),
            EvaluationRun.project_id,
        ),
    )
    model_versions = await _count(
        session,
        scoped(
            select(func.count(ModelVersion.id))
            .join(FineTunedModel, FineTunedModel.id == ModelVersion.fine_tuned_model_id)
            .where(ModelVersion.archived_at.is_(None)),
            FineTunedModel.project_id,
        ),
    )
    completed_exports = await _count(
        session,
        scoped(
            select(func.count(ExportJob.id)).where(ExportJob.status == ExportStatus.COMPLETED),
            ExportJob.project_id,
        ),
    )
    return {
        "ready_datasets": ready_datasets,
        "completed_runs": completed_runs,
        "completed_evaluations": evaluations,
        "model_versions": model_versions,
        "completed_exports": completed_exports,
    }


async def _attention(session: DbSession, scoped: _Scope) -> dict[str, Any]:
    """Eyleme donuk ogeler: basarisiz kosular, bekleyen onaylar, kopan isler
    ve disk icin en cok yer tutan (korunmayan) checkpoint'ler."""
    since = utcnow() - ATTENTION_WINDOW
    failed_filter = (
        TrainingJob.status == JobStatus.FAILED,
        TrainingJob.created_at >= since,
    )
    failed_rows = list(
        (
            await session.execute(
                scoped(
                    select(TrainingJob)
                    .where(*failed_filter)
                    .order_by(desc(TrainingJob.created_at))
                    .limit(5),
                    TrainingJob.project_id,
                )
            )
        ).scalars()
    )
    failed_total = await _count(
        session,
        scoped(select(func.count(TrainingJob.id)).where(*failed_filter), TrainingJob.project_id),
    )
    pending_approvals = await _count(
        session,
        scoped(
            select(func.count(ApprovalRequest.id)).where(
                ApprovalRequest.status == approval_service.PENDING
            ),
            ApprovalRequest.project_id,
        ),
    )
    orphaned = await _count(
        session,
        scoped(
            select(func.count(TrainingJob.id)).where(TrainingJob.status == JobStatus.ORPHANED),
            TrainingJob.project_id,
        ),
    )
    size = func.coalesce(func.sum(Checkpoint.size_bytes), 0)
    heavy_rows = (
        await session.execute(
            scoped(
                select(TrainingJob.id, TrainingJob.name, size, func.count(Checkpoint.id))
                .join(TrainingRun, TrainingRun.job_id == TrainingJob.id)
                .join(Checkpoint, Checkpoint.run_id == TrainingRun.id)
                .where(Checkpoint.deleted_at.is_(None), Checkpoint.is_protected.is_(False))
                .group_by(TrainingJob.id, TrainingJob.name)
                .order_by(desc(size))
                .limit(3),
                TrainingJob.project_id,
            )
        )
    ).all()
    return {
        "window_days": ATTENTION_WINDOW.days,
        "failed_runs": [
            {
                "job_id": str(job.id),
                "name": job.name,
                "error_code": job.error_code,
                "error_message": job.error_message,
                "finished_at": job.finished_at,
                "created_at": job.created_at,
            }
            for job in failed_rows
        ],
        "failed_runs_total": failed_total,
        "pending_approvals": pending_approvals,
        "orphaned_jobs": orphaned,
        # Silinebilir alan: korunan checkpoint'ler (en iyi / versiyona bagli)
        # sayilmaz, cunku onlar temizlikle geri kazanilmaz.
        "checkpoint_heavy_runs": [
            {
                "job_id": str(job_id),
                "name": name,
                "checkpoint_bytes": int(total or 0),
                "checkpoints": int(count or 0),
            }
            for job_id, name, total, count in heavy_rows
            if total
        ],
    }
