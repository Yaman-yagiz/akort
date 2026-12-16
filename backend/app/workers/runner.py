"""GPU worker: bir egitim job'unu bastan sona yurutur.

Egitim ASLA API process'inde calismaz (Bolum 0.2). Bu modul yalnizca
`worker-gpu` container'inda, arq tarafindan cagrilir.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import select

from app.compute import get_provider
from app.compute.base import (
    EXIT_CANCELLED,
    EXIT_CODE_TO_ERROR,
    EXIT_OOM,
    EXIT_SUCCESS,
    ComputeProvider,
    LaunchResult,
    RunSpec,
    S3Credentials,
    host_oom_message,
    is_host_oom,
)
from app.core.config import settings
from app.core.logging import get_logger, job_id_var
from app.core.metrics import active_runs, job_duration_seconds, jobs_total
from app.core.security import create_job_token
from app.db.base import utcnow
from app.db.session import session_scope
from app.models.dataset import Dataset, DatasetFile, DatasetVersion
from app.models.enums import DatasetFileRole, JobErrorCode, JobStatus, TrainingStage
from app.models.infra import ComputeNode, ResourceReservation
from app.models.model import BaseModelCatalog
from app.models.training import JobEvent, TrainingJob, TrainingRun
from app.services import (
    admission,
    hf_access,
    retention,
    scoped_credentials,
    storage,
    training_backend,
)
from app.services import events as event_service
from app.services.job_state import TERMINAL as TERMINAL_JOB_STATUSES
from app.services.job_state import assert_transition
from app.services.mlflow_client import create_run, log_params, set_terminated
from app.services.nodes import apply_node_info
from app.services.queue import PRIORITY_DEFAULT, QUEUE_GPU, enqueue, publish, run_channel
from app.services.repro import build_repro_package
from app.services.run_preview import build_container_payload
from app.services.vram import CHUNKED_LOSS_TEMPLATES
from app.templates import get_template
from app.workers import supervision

log = get_logger(__name__)

TELEMETRY_INTERVAL_SECONDS = 5


async def run_training_job(ctx: dict[str, Any], job_id: str) -> dict[str, Any]:
    """arq gorevi: tek bir egitim job'u."""
    job_uuid = uuid.UUID(job_id)
    job_id_var.set(job_id)
    provider = get_provider()
    active_runs.inc()
    started = time.monotonic()
    try:
        return await _execute(
            provider,
            job_uuid,
            started=started,
            timeout_seconds=supervision.job_timeout_seconds(ctx),
        )
    finally:
        active_runs.dec()
        job_id_var.set(None)


async def _execute(
    provider: ComputeProvider,
    job_uuid: uuid.UUID,
    *,
    started: float | None = None,
    timeout_seconds: int | None = None,
) -> dict[str, Any]:
    async with session_scope() as session:
        job = (
            await session.execute(select(TrainingJob).where(TrainingJob.id == job_uuid))
        ).scalar_one_or_none()
        if job is None:
            return {"status": "missing"}
        if job.cancel_requested_at is not None:
            job.status = str(JobStatus.CANCELLED)
            job.error_code = str(JobErrorCode.CANCELLED)
            job.finished_at = utcnow()
            return {"status": "cancelled_before_start"}
        if job.status != str(JobStatus.QUEUED):
            log.warning("runner.job_not_queued", status=job.status)
            return {"status": "skipped", "reason": job.status}

        job.status = str(assert_transition(job.status, JobStatus.PREPARING))
        job.stage = str(TrainingStage.LOADING_MODEL)
        job.started_at = utcnow()
        node = await _ensure_node(session, provider)
        job.node_id = node.id
        run = TrainingRun(
            job_id=job.id,
            project_id=job.project_id,
            seed=int((job.config_json or {}).get("seed", 42)),
            is_mock=job.is_mock,
            last_heartbeat_at=utcnow(),
        )
        if job.retry_of_job_id is not None:
            # OOM sonrasi kucultulmus yeniden deneme: bu kosu istenen degil,
            # donanima sigan ayarlarla egitir; neyin degistigi kosuda yazar.
            run.auto_downscaled = True
            run.downscale_note = await _downscale_change(session, job.id)
        session.add(run)
        await session.flush()
        job_snapshot = _snapshot(job)
        run_id = run.id
        node_id = node.id
        session.add(
            ResourceReservation(
                node_id=node.id,
                job_id=job.id,
                vram_mb=int(job.estimated_vram_mb or 0),
                acquired_at=utcnow(),
            )
        )

    # MLflow run'i olustur (hata alirsa egitim engellenmez).
    mlflow_run_id = await create_run(
        experiment_name=f"project-{job_snapshot['project_id']}",
        run_name=job_snapshot["name"],
        tags={
            "job_id": str(job_uuid),
            "run_id": str(run_id),
            "template": job_snapshot["template_key"],
            "is_mock": str(job_snapshot["is_mock"]).lower(),
        },
    )
    if mlflow_run_id:
        await log_params(mlflow_run_id, _flatten(job_snapshot["config"]))
        async with session_scope() as session:
            db_run = (
                await session.execute(select(TrainingRun).where(TrainingRun.id == run_id))
            ).scalar_one()
            db_run.mlflow_run_id = mlflow_run_id

    workspace = Path(settings.host_workspace_root) / str(run_id)
    # Hazirlik uzun surebilir (veri seti indirme, ilk model cekimi).
    # Bu pencerede kalp atmayan bir worker, olu worker'dan ayirt
    # edilemez ve supurucu isi hakli olarak toplardi.
    prepare_beat = asyncio.create_task(_beat_while_preparing(run_id, node_id))
    try:
        total_steps = await _prepare_workspace(workspace, job_snapshot, run_id, mlflow_run_id)
        # Konteynere root degil, yalnizca bu kosunun oneklerine yetkili
        # gecici bir S3 kimligi verilir. Alinamazsa is BASLATILMAZ.
        s3_credentials = await _issue_s3_credentials(provider, job_snapshot, run_id)
    except scoped_credentials.ScopedCredentialsError as exc:
        log.error("runner.s3_credentials_failed", error=str(exc))
        await asyncio.to_thread(shutil.rmtree, workspace, True)
        await _finalize_failure(
            job_uuid, run_id, node_id, JobErrorCode.INFRASTRUCTURE, str(exc)[:1000]
        )
        return {"status": "failed", "stage": "credentials"}
    except Exception as exc:
        log.exception("runner.prepare_failed", error=str(exc))
        # Yarim indirilmis veri seti ve model dosyalari kimsenin isi degildir.
        await asyncio.to_thread(shutil.rmtree, workspace, True)
        await _finalize_failure(job_uuid, run_id, node_id, JobErrorCode.DATA_ERROR, str(exc)[:1000])
        return {"status": "failed", "stage": "preparing"}
    finally:
        prepare_beat.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await prepare_beat

    # Bellek defteri (yalnizca coklu yuvada, services/admission): tahmini kadar bellek
    # ayrilir; butce doluysa is bekler ve nedeni is olaylarina yazilir. Bekleme
    # saatler surebilir: kalp atmazsa supurucu isi sahipsiz sayip toplardi.
    # Birden fazla kartta is bir karta yerlesir (istenen ya da Otomatik;
    # services/gpu_devices); konteyner yalnizca o karti gorur.
    requested_device = job_snapshot["requested_device_index"]
    reserve_mb = admission.reservation_mb(job_snapshot["estimated_vram_mb"])
    if not job_snapshot["estimated_vram_mb"] and admission.enabled():
        reserve_mb = await admission.unknown_estimate_mb(requested_device)
    memory_beat = asyncio.create_task(_beat_while_preparing(run_id, node_id))
    try:
        placement = await admission.reserve(
            kind=admission.TRAINING,
            ref_id=job_uuid,
            label=str(job_snapshot["name"]),
            memory_mb=reserve_mb,
            priority=int(job_snapshot["priority"] or 100),
            should_stop=lambda: _cancel_requested(job_uuid),
            on_wait=lambda detail: _record_memory_wait(job_uuid, run_id, detail),
            gpu=bool(job_snapshot["requires_gpu"]),
            device_index=requested_device,
        )
    except admission.AdmissionCancelled:
        await asyncio.to_thread(shutil.rmtree, workspace, True)
        await _finalize_cancelled_before_launch(job_uuid, run_id, node_id)
        return {"status": "cancelled", "stage": "waiting_for_memory"}
    except admission.AdmissionImpossible as exc:
        await asyncio.to_thread(shutil.rmtree, workspace, True)
        await _finalize_failure(
            job_uuid, run_id, node_id, JobErrorCode.INFRASTRUCTURE, str(exc)[:1000]
        )
        return {"status": "failed", "stage": "memory_budget"}
    finally:
        memory_beat.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await memory_beat
    reservation_id = placement.reservation_id
    device_index = placement.device_index
    if reservation_id is not None:
        await _end_memory_wait(job_uuid)
    if device_index is not None:
        await _record_device(run_id, device_index)
    try:
        try:
            spec = RunSpec(
                job_id=job_uuid,
                run_id=run_id,
                template_key=job_snapshot["template_key"],
                image_ref=job_snapshot["image_ref"],
                entrypoint=job_snapshot["entrypoint"],
                config=dict(job_snapshot["config"]),
                workspace_path=str(workspace),
                job_token=create_job_token(str(job_uuid), str(run_id)),
                mlflow_run_id=mlflow_run_id,
                gpu_required=job_snapshot["requires_gpu"],
                allow_egress=bool(job_snapshot["allow_egress"]),
                # P8: token yalnizca kapali/ozel taban modelli ise.
                hf_access=await hf_access.for_base_model_id(job_snapshot["base_model_id"]),
                s3_credentials=s3_credentials,
                memory_reservation_mb=(reserve_mb if reservation_id is not None else None),
                device_index=device_index,
            )
            # Isten ONCEKI cihaz kullanimi (masaustu, acik cikarim oturumu): kosunun
            # tepe VRAM'i bundan arindirilir (`_pump_telemetry`).
            vram_baseline_mb = await _vram_baseline_mb(provider, device_index)
            launch = await provider.launch(spec)
        except Exception as exc:
            # Baslatilamayan konteyner (imaj yok, allowlist, Docker soketi,
            # bellek kapisi) isi `preparing`de BIRAKMAMALI: yoksa is ancak
            # yetim supurucusu tarafindan, nedeni kaybolmus olarak kapanirdi.
            # Export/degerlendirme/RAG kosuculari bunu zaten yapiyordu.
            log.exception("runner.launch_failed", error=str(exc))
            await asyncio.to_thread(shutil.rmtree, workspace, True)
            await _finalize_failure(
                job_uuid,
                run_id,
                node_id,
                JobErrorCode.INFRASTRUCTURE,
                f"Egitim konteyneri baslatilamadi: {exc}"[:1000],
            )
            return {"status": "failed", "stage": "launch"}
        # Baslatildigi andan silindigi ana kadar konteynerin yasayan bir kosucusu
        # vardir: arq bu kosucuyu iptal ederse (zaman asimi, worker kapanisi)
        # konteyner durdurulur ve is nedeniyle kapanir (workers/supervision.py).
        async with supervision.supervise(
            provider,
            launch.container_id,
            on_interrupt=supervision.record_closer(spec, launch.container_id),
            started=started,
            timeout_seconds=timeout_seconds,
        ):
            return await _run_launched(
                provider,
                launch,
                job_uuid,
                run_id,
                node_id,
                workspace,
                total_steps,
                vram_baseline_mb=vram_baseline_mb,
                device_index=device_index,
                started=started,
                timeout_seconds=timeout_seconds,
            )

    finally:
        await admission.release(reservation_id)


async def _record_device(run_id: uuid.UUID, device_index: int) -> None:
    """Kosunun karti kayda yazilir: telemetri, rapor ve arayuz onu gosterir."""
    async with session_scope() as session:
        run = await session.get(TrainingRun, run_id)
        if run is not None:
            run.device_index = device_index


async def _cancel_requested(job_id: uuid.UUID) -> bool:
    async with session_scope() as session:
        job = await session.get(TrainingJob, job_id)
        return job is None or job.cancel_requested_at is not None


async def _record_memory_wait(job_id: uuid.UUID, run_id: uuid.UUID, detail: dict[str, Any]) -> None:
    """Bellek bekleyen isin nedeni (gereken, butce, dolu kisim) is olaylarinda gorunur.

    Asama "bellek bekliyor" olur: kosu sayfasi ve liste neyi bekledigini soyler.
    """
    async with session_scope() as session:
        job = await session.get(TrainingJob, job_id)
        if job is not None and job.stage == str(TrainingStage.LOADING_MODEL):
            job.stage = str(TrainingStage.WAITING_FOR_MEMORY)
        session.add(
            JobEvent(
                job_id=job_id,
                run_id=run_id,
                ts=utcnow(),
                type="warning",
                payload_json={"code": "waiting_for_memory", **detail},
            )
        )


async def _end_memory_wait(job_id: uuid.UUID) -> None:
    """Yer bulundu: asama yeniden "model yukleniyor"."""
    async with session_scope() as session:
        job = await session.get(TrainingJob, job_id)
        if job is not None and job.stage == str(TrainingStage.WAITING_FOR_MEMORY):
            job.stage = str(TrainingStage.LOADING_MODEL)


async def _finalize_cancelled_before_launch(
    job_id: uuid.UUID, run_id: uuid.UUID, node_id: uuid.UUID
) -> None:
    """Bellek beklerken iptal edilen is: konteyner hic baslamadi."""
    async with session_scope() as session:
        job = await session.get(TrainingJob, job_id)
        if job is None or JobStatus(job.status) in TERMINAL_JOB_STATUSES:
            return
        job.status = str(assert_transition(job.status, JobStatus.CANCELLED))
        job.error_code = str(JobErrorCode.CANCELLED)
        job.finished_at = utcnow()
        await _release_node_if_idle(session, node_id, exclude=job_id)
        session.add(
            JobEvent(
                job_id=job_id,
                run_id=run_id,
                ts=utcnow(),
                type="status",
                payload_json={"status": str(JobStatus.CANCELLED), "stage": "waiting_for_memory"},
            )
        )
    await _refresh_sweep(job_id)
    await _emit_run_event(job_id, run_id, str(JobStatus.CANCELLED))


async def _release_node_if_idle(
    session: Any, node_id: uuid.UUID, *, exclude: uuid.UUID | None = None
) -> None:
    """Dugum yalnizca uzerinde baska kosan egitim kalmadiysa `online` olur.

    Eskiden biten her is dugumu `online` yapiyordu; birden fazla yuvada diger isler
    hala koserken dugum bos gorunurdu.
    """
    node = (
        await session.execute(select(ComputeNode).where(ComputeNode.id == node_id))
    ).scalar_one_or_none()
    if node is None:
        return
    query = select(TrainingJob.id).where(
        TrainingJob.node_id == node_id,
        TrainingJob.status.in_([str(JobStatus.PREPARING), str(JobStatus.RUNNING)]),
    )
    if exclude is not None:
        query = query.where(TrainingJob.id != exclude)
    running = (await session.execute(query)).first()
    node.status = "busy" if running is not None else "online"


async def _run_launched(
    provider: ComputeProvider,
    launch: LaunchResult,
    job_uuid: uuid.UUID,
    run_id: uuid.UUID,
    node_id: uuid.UUID,
    workspace: Path,
    total_steps: int | None,
    *,
    vram_baseline_mb: int | None = None,
    device_index: int | None = None,
    started: float | None = None,
    timeout_seconds: int | None = None,
) -> dict[str, Any]:
    async with session_scope() as session:
        job = (
            await session.execute(select(TrainingJob).where(TrainingJob.id == job_uuid))
        ).scalar_one()
        job.container_id = launch.container_id
        # Hazirlik uzun surduyse supurucu isi `orphaned` isaretlemis
        # olabilir. Bu karar BIR TAHMINDIR; kosturucunun burada olmasi
        # dogrudan kanittir. Sessizce gecmek yerine kayda gecirilir:
        # supurucunun yanildigi gorunur kalmali.
        _reclaim_if_orphaned(session, job, run_id, status=JobStatus.PREPARING)
        job.status = str(assert_transition(job.status, JobStatus.RUNNING))
        job.stage = str(TrainingStage.TRAINING)
        db_run = (
            await session.execute(select(TrainingRun).where(TrainingRun.id == run_id))
        ).scalar_one()
        db_run.total_steps = total_steps
        session.add(
            JobEvent(
                job_id=job_uuid,
                run_id=run_id,
                ts=utcnow(),
                type="status",
                payload_json={
                    "status": str(JobStatus.RUNNING),
                    "container": launch.container_id[:12],
                },
            )
        )
    await publish(
        run_channel(str(run_id)),
        {"type": "status", "status": str(JobStatus.RUNNING), "ts": utcnow().isoformat()},
    )

    log_task = asyncio.create_task(_pump_logs(provider, launch.container_id, run_id, job_uuid))
    telemetry_task = asyncio.create_task(
        _pump_telemetry(
            provider,
            run_id,
            job_uuid,
            node_id,
            launch.container_id,
            vram_baseline_mb=vram_baseline_mb,
            device_index=device_index,
        )
    )
    cancel_task = asyncio.create_task(_watch_cancellation(provider, launch.container_id, job_uuid))
    disk_task = asyncio.create_task(_watch_disk(provider, launch.container_id, job_uuid, run_id))
    deadline_task = asyncio.create_task(
        _watch_deadline(job_uuid, run_id, started=started, timeout_seconds=timeout_seconds)
    )

    try:
        outcome = await provider.wait(launch.container_id)
    except asyncio.CancelledError:
        # Kosucu iptal edildi (zaman asimi, worker kapanisi). Surec yasiyor ve
        # log akisi kapanmaz: bosaltma 20 sn bosuna beklerdi. Once durdurulur
        # (egitim iptal checkpoint'ini ve son satirlarini yazar), sonra loglar
        # bosaltilir. Kayit gozetimde kapanir (workers/supervision.py).
        with contextlib.suppress(Exception):
            await asyncio.shield(
                provider.terminate(
                    launch.container_id, grace_seconds=supervision.STOP_GRACE_SECONDS
                )
            )
        raise
    finally:
        disk_stop = _finished_value(disk_task)
        for task in (telemetry_task, cancel_task, disk_task, deadline_task):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await _drain_logs(log_task)

    result = await _finalize(
        job_uuid,
        run_id,
        node_id,
        outcome,
        workspace,
        provider,
        launch.container_id,
        disk_stop=disk_stop,
    )
    await provider.cleanup(launch.container_id)
    return result


def _reclaim_if_orphaned(
    session: Any, job: TrainingJob, run_id: uuid.UUID, *, status: JobStatus
) -> bool:
    """Supurucunun `orphaned` isaretledigi isi, kosturucu yasiyorsa geri alir.

    Supurucunun karari bir TAHMINDIR (kalp atisi bayat - or. Mac uykudan
    uyandi); kosturucunun kayit yazabilmesi DOGRUDAN KANITTIR. Eskiden geri
    alma yalnizca konteyner BASLARKEN vardi: egitim sirasinda `orphaned`
    olan bir is bitince `ORPHANED -> COMPLETED` gecisi yasak oldugu icin
    hukum yazilamiyor, son-islem kosmuyor, is sonsuza dek `orphaned`
    kaliyordu.

    Kayit sessizce degistirilmez: supurucunun yanildigi olay olarak yazilir.
    """
    if job.status != str(JobStatus.ORPHANED):
        return False
    log.warning("runner.reclaimed_orphan", job_id=str(job.id), status=str(status))
    job.status = str(assert_transition(job.status, status))
    job.error_code = None
    job.error_message = None
    job.finished_at = None
    session.add(
        JobEvent(
            job_id=job.id,
            run_id=run_id,
            ts=utcnow(),
            type="status",
            payload_json={
                "status": str(status),
                "reason": "reclaimed_from_orphaned",
                "detail": (
                    "Is 'orphaned' isaretlenmisti ancak kosturucu calisiyordu; kayit duzeltildi."
                ),
            },
        )
    )
    return True


def _snapshot(job: TrainingJob) -> dict[str, Any]:
    spec = get_template(job.template_key)
    return {
        "project_id": str(job.project_id),
        "name": job.name,
        "template_key": job.template_key,
        # Unsloth isi kendi imajinda kosar (ayni betik, hizlandirilmis kurulum).
        "image_ref": training_backend.image_for(job.template_key, job.training_backend),
        "training_backend": job.training_backend,
        "entrypoint": spec.entrypoint,
        "requires_gpu": spec.requires_gpu,
        "config": dict(job.config_json or {}),
        "dataset_version_id": job.dataset_version_id,
        "base_model_id": job.base_model_id,
        "is_mock": job.is_mock,
        "resume_from_checkpoint_id": job.resume_from_checkpoint_id,
        "init_from_model_version_id": job.init_from_model_version_id,
        # ALLOW_TRAINING_EGRESS=false: is internete cikamaz (local-docker'da
        # `internal` ag, her saglayicida HF cevrimdisi kip; compute/egress.py).
        "allow_egress": settings.allow_training_egress,
        # Bellek defteri (services/admission): tahmin ve kuyruk onceligi.
        "estimated_vram_mb": job.estimated_vram_mb,
        "priority": job.priority,
        # Istenen kart (bos = Otomatik; services/gpu_devices).
        "requested_device_index": job.requested_device_index,
    }


async def _s3_scope(snapshot: dict[str, Any], run_id: uuid.UUID) -> scoped_credentials.S3Scope:
    """Egitim konteynerinin S3 kapsami: kendi kosusu + okudugu agirliklar.

    Okunan checkpoint'ler `_prepare_workspace`'in config.json'a yazdigi
    oneklerle AYNI kayitlardan gelir; kapsam ve betigin istedigi ayrisamaz.
    """
    from app.models.model import ModelVersion
    from app.models.outputs import Checkpoint

    def ref(checkpoint: Checkpoint | None) -> scoped_credentials.CheckpointRef | None:
        if checkpoint is None:
            return None
        return scoped_credentials.CheckpointRef(checkpoint.s3_prefix, checkpoint.run_id)

    resume = init_from = None
    content_hash: str | None = None
    async with session_scope() as session:
        if snapshot["resume_from_checkpoint_id"]:
            resume = ref(await session.get(Checkpoint, snapshot["resume_from_checkpoint_id"]))
        if snapshot.get("init_from_model_version_id"):
            version = await session.get(ModelVersion, snapshot["init_from_model_version_id"])
            if version is not None and version.source_checkpoint_id is not None:
                init_from = ref(await session.get(Checkpoint, version.source_checkpoint_id))
        if snapshot["dataset_version_id"]:
            dataset_version = await session.get(DatasetVersion, snapshot["dataset_version_id"])
            content_hash = dataset_version.content_hash if dataset_version else None
    return scoped_credentials.training_scope(
        run_id,
        template_key=snapshot["template_key"],
        resume=resume,
        init_from=init_from,
        dataset_content_hash=content_hash,
    )


async def _issue_s3_credentials(
    provider: ComputeProvider, snapshot: dict[str, Any], run_id: uuid.UUID
) -> S3Credentials | None:
    """Gercek saglayicida `scoped` kipte gecici kimlik; aksi halde None."""
    if not scoped_credentials.wanted(getattr(provider, "kind", None)):
        return None
    try:
        scope = await _s3_scope(snapshot, run_id)
    except Exception as exc:  # kapsam kurulamadiysa kimlik de verilmez
        raise scoped_credentials.ScopedCredentialsError(
            f"Kisitli S3 kimliginin kapsami kurulamadi: {type(exc).__name__}: {exc}"
        ) from exc
    return await scoped_credentials.issue(scope)


async def _ensure_node(session: Any, provider: ComputeProvider) -> ComputeNode:
    info = await provider.describe_node()
    node = (
        await session.execute(select(ComputeNode).where(ComputeNode.hostname == info.hostname))
    ).scalar_one_or_none()
    if node is None:
        from app.models.infra import ComputeProviderRecord

        record = (
            await session.execute(
                select(ComputeProviderRecord).where(ComputeProviderRecord.kind == provider.kind)
            )
        ).scalar_one_or_none()
        if record is None:
            record = ComputeProviderRecord(kind=provider.kind, name=provider.kind)
            session.add(record)
            await session.flush()
        node = ComputeNode(provider_id=record.id, hostname=info.hostname)
        session.add(node)
    apply_node_info(node, info)
    node.status = "busy"
    node.last_heartbeat_at = utcnow()
    await session.flush()
    return node


async def _prepare_workspace(
    workspace: Path, snapshot: dict[str, Any], run_id: uuid.UUID, mlflow_run_id: str | None
) -> int | None:
    """config.json ve dataset'i /workspace altina hazirlar (Bolum 6.1)."""
    for sub in ("data", "output", "cache/hf", "logs"):
        (workspace / sub).mkdir(parents=True, exist_ok=True)

    total_steps: int | None = None
    config = dict(snapshot["config"])
    data_files: list[dict[str, Any]] = []

    if snapshot["dataset_version_id"]:
        async with session_scope() as session:
            version = (
                await session.execute(
                    select(DatasetVersion).where(
                        DatasetVersion.id == snapshot["dataset_version_id"]
                    )
                )
            ).scalar_one()
            dataset = (
                await session.execute(select(Dataset).where(Dataset.id == version.dataset_id))
            ).scalar_one()
            # Sira, dogrulama hattinin manifest `index`ini yazdigi sirayla
            # AYNI olmali (egitim satirlari bu siraya gore esler).
            files = list(
                (
                    await session.execute(
                        select(DatasetFile)
                        .where(DatasetFile.dataset_version_id == version.id)
                        .order_by(DatasetFile.created_at, DatasetFile.id)
                    )
                ).scalars()
            )
            asset_count = 0
            for file_row in files:
                content = await storage.get_bytes(settings.s3_bucket_datasets, file_row.s3_key)
                target = workspace / "data" / file_row.filename
                target.write_bytes(content)
                # Medya varliklari kopyalanir (egitim onlara goreli yolla
                # erisir) ama dosya listesine tek tek yazilmaz: binlerce
                # goruntuyle config.json okunmaz hale gelir.
                if file_row.role == str(DatasetFileRole.ASSET):
                    asset_count += 1
                    continue
                data_files.append(
                    {
                        "filename": file_row.filename,
                        "role": file_row.role,
                        "rows": file_row.row_count,
                        "sha256": file_row.sha256,
                    }
                )
            from app.services.training_jobs import estimate_total_steps, train_row_count

            effective_batch = int(config.get("per_device_batch_size", 1)) * int(
                config.get("gradient_accumulation_steps", 1)
            )
            from app.services import instruction_mix as mix_service

            mix = await mix_service.mix_meta(session, config)
            domain_rows = train_row_count(version)
            total_steps = estimate_total_steps(
                row_count=domain_rows + mix_service.mixed_rows(domain_rows, mix),
                num_epochs=float(config.get("num_epochs", 1)),
                effective_batch=effective_batch,
                max_steps=config.get("max_steps"),
            )
            dataset_meta = {
                "format": dataset.dataset_format,
                "modality": dataset.modality,
                "task_type": dataset.task_type,
                "content_hash": version.content_hash,
                "split_hash": version.split_hash,
                "row_count": version.row_count,
                "files": data_files,
                "asset_count": asset_count,
                "split_manifest": "_splits.jsonl",
            }
    else:
        dataset_meta = {}
        mix = None

    if mix:
        # Talimat koruma karisimi kendi dizininde: ayni adli dosyalar (or. iki
        # ice aktarmanin `imported.jsonl`'i ve `_splits.jsonl`'i) cakismasin.
        from app.services.instruction_mix import version_files

        mix_dir = workspace / "data" / str(mix["dir"])
        mix_dir.mkdir(parents=True, exist_ok=True)
        async with session_scope() as session:
            for file_row in await version_files(session, uuid.UUID(str(mix["dataset_version_id"]))):
                if file_row.role == str(DatasetFileRole.ASSET):
                    continue
                content = await storage.get_bytes(settings.s3_bucket_datasets, file_row.s3_key)
                (mix_dir / file_row.filename).write_bytes(content)

    base_model_meta: dict[str, Any] = {}
    if snapshot["base_model_id"]:
        async with session_scope() as session:
            base_model = (
                await session.execute(
                    select(BaseModelCatalog).where(BaseModelCatalog.id == snapshot["base_model_id"])
                )
            ).scalar_one()
            base_model_meta = {
                "key": base_model.key,
                "hf_id": base_model.hf_id,
                "local_path": base_model.local_path,
                "family": base_model.family,
                "license": base_model.license,
                "requires_hf_token": base_model.requires_hf_token,
            }

    resume_prefix: str | None = None
    if snapshot["resume_from_checkpoint_id"]:
        from app.models.outputs import Checkpoint

        async with session_scope() as session:
            checkpoint = (
                await session.execute(
                    select(Checkpoint).where(Checkpoint.id == snapshot["resume_from_checkpoint_id"])
                )
            ).scalar_one()
            resume_prefix = checkpoint.s3_prefix

    # Onceki bir versiyonun agirliklarindan baslama (SFT -> DPO).
    init_from_prefix: str | None = None
    if snapshot.get("init_from_model_version_id"):
        from app.models.model import ModelVersion
        from app.models.outputs import Checkpoint as CheckpointModel

        async with session_scope() as session:
            model_version = (
                await session.execute(
                    select(ModelVersion).where(
                        ModelVersion.id == snapshot["init_from_model_version_id"]
                    )
                )
            ).scalar_one()
            source = (
                await session.execute(
                    select(CheckpointModel).where(
                        CheckpointModel.id == model_version.source_checkpoint_id
                    )
                )
            ).scalar_one()
            init_from_prefix = source.s3_prefix

    # Onizleme ile ayni fonksiyon: ikisi ayrisirsa arayuz yalan soylerdi.
    payload = build_container_payload(
        run_id=str(run_id),
        mlflow_run_id=mlflow_run_id,
        template_key=snapshot["template_key"],
        config=config,
        dataset_meta=dataset_meta,
        base_model_meta=base_model_meta,
        total_steps=total_steps,
        resume_prefix=resume_prefix,
        init_from_prefix=init_from_prefix,
        training_backend=snapshot.get("training_backend"),
        instruction_mix=mix,
    )
    (workspace / "config.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return total_steps


# Log satirlari bu kadar birikince YA DA en gec bu sure dolunca yazilir.
LOG_BATCH_LINES = 20
LOG_FLUSH_SECONDS = 1.0
# Surec bittikten sonra borudaki okunmamis satirlarin yazilmasi icin
# taninan en uzun sure.
LOG_DRAIN_SECONDS = 20.0


# Ayni satir en fazla bu kadar kez kayda yazilir; sonrakiler sayilir ve akis
# sonunda tek bir ozet satiri yazilir. Canli (2026-10-09, 8-bit QLoRA):
# bitsandbytes her matris carpiminda "MatMul8bitLt: inputs will be cast ..."
# uyarisini basti, 45 adimlik egitim 235.292 satir (20 MB) uretti. Her satir
# ayri bir olay olarak yazildigi icin log gorevi egitimin cok gerisinde
# kaldi; surec bitince kalan yuz binlerce satir nabizsiz yazilirken is
# 90 sn sonra `orphaned` sayildi (egitim 208 sn'de basariyla bitmisti).
LOG_REPEAT_LIMIT = 5
# Sayac bellegi sinirsiz buyumesin: bu kadar farkli satirdan sonra sifirlanir.
LOG_REPEAT_KEYS = 50_000


class RepeatedLines:
    """Birebir ayni log satirini `LOG_REPEAT_LIMIT` kezden sonra kayda yazmaz."""

    def __init__(self, limit: int = LOG_REPEAT_LIMIT) -> None:
        self.limit = limit
        self.seen: dict[str, int] = {}
        self.suppressed: dict[str, int] = {}

    def admit(self, line: str) -> bool:
        key = line.strip()
        count = self.seen.get(key, 0) + 1
        if len(self.seen) >= LOG_REPEAT_KEYS and key not in self.seen:
            self.seen.clear()
            count = 1
        self.seen[key] = count
        if count <= self.limit:
            return True
        self.suppressed[key] = self.suppressed.get(key, 0) + 1
        return False

    def summary(self) -> list[str]:
        """Bastirilan her satir icin tek bir ozet (en cok tekrarlanan once)."""
        ordered = sorted(self.suppressed.items(), key=lambda item: -item[1])
        lines = [
            f"[platform] Asagidaki satir {count} kez daha tekrarlandi; ilk {self.limit} "
            f"tanesinden sonrasi kayda yazilmadi: {key[:300]}"
            for key, count in ordered
        ]
        self.suppressed.clear()
        return lines


async def _drain_logs(log_task: asyncio.Task[None]) -> None:
    """Log akisinin SONUNA kadar yazilmasini bekler; sonra gorevi kapatir.

    Eskiden surec biter bitmez log gorevi `cancel()` ediliyordu. Gorev o
    anda cogunlukla 20 satirlik bir grubu yaziyordu: o grup geri aliniyor,
    `finally` ayni grubu yeniden yaziyor ve boruda okunmamis kalan her sey
    kayboluyordu. Canli kosularda log sayisi hep 20'nin katiydi; `asama:
    done` satiri, SIGTERM satiri ve hatali kosularda traceback'in sonu
    kalici olmuyordu (BUG-training-24).

    Saglayicinin akisi surec bitince kendiliginden kapanir (EOF); beklenen
    budur. Kapanmazsa (or. boruyu tutan sahipsiz bir alt surec) belli bir
    sureden sonra vazgecilir ve bu kayda gecer.
    """
    try:
        async with asyncio.timeout(LOG_DRAIN_SECONDS):
            await asyncio.shield(log_task)
    except TimeoutError:
        log.warning("runner.log_drain_timeout", seconds=LOG_DRAIN_SECONDS)
    except Exception as exc:  # log yazimi hukmu dusurmemeli
        log.warning("runner.log_drain_failed", error=str(exc))
    finally:
        if not log_task.done():
            log_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await log_task


async def _pump_logs(
    provider: ComputeProvider, container_id: str, run_id: uuid.UUID, job_id: uuid.UUID
) -> None:
    """Container stdout'unu TrainingLog olarak kaydeder ve SSE'ye yayinlar.

    Satirlar `LOG_BATCH_LINES`'lik gruplarla ya da en gec
    `LOG_FLUSH_SECONDS`'te bir yazilir: yalnizca sayiya bakmak, yavas
    ilerleyen bir LLM kosusunda son 19 satiri dakikalarca bekletiyordu.
    Akis bitince (EOF) kalan her satir yazilir.
    """
    lines: asyncio.Queue[str | None] = asyncio.Queue()

    async def read() -> None:
        try:
            async for line in provider.stream_logs(container_id):
                lines.put_nowait(line)
        except Exception as exc:
            log.warning("runner.log_stream_failed", error=str(exc))
        finally:
            lines.put_nowait(None)

    reader = asyncio.create_task(read())
    loop = asyncio.get_running_loop()
    buffer: list[str] = []
    repeats = RepeatedLines()
    last_flush = loop.time()
    finished = False
    try:
        while not finished:
            # `asyncio.wait_for` degil: Python 3.11'de satir tam alinirken
            # gelen iptali yutar (CPython gh-86296) ve `_drain_logs` pompayi
            # durduramaz. `asyncio.timeout` iptali her zaman iletir.
            try:
                async with asyncio.timeout(LOG_FLUSH_SECONDS):
                    item = await lines.get()
            except TimeoutError:
                item = ""
                timed_out = True
            else:
                timed_out = False
            if item is None:
                finished = True
                buffer.extend(repeats.summary())
            elif not timed_out and repeats.admit(item):
                buffer.append(item)
            due = finished or len(buffer) >= LOG_BATCH_LINES
            due = due or (loop.time() - last_flush >= LOG_FLUSH_SECONDS)
            if buffer and due:
                # Grup, yazim BASARIYLA bittikten sonra bosaltilir: yazim
                # yarida kesilirse `finally` ayni satirlari yeniden yazar.
                await _flush_logs(buffer, run_id, job_id)
                buffer = []
                last_flush = loop.time()
    finally:
        reader.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await reader
        # Gorev iptal edildiyse kalan satirlar yine de yazilir (tekrarlar ozetlenir).
        while not lines.empty():
            item = lines.get_nowait()
            if item is not None and repeats.admit(item):
                buffer.append(item)
        buffer.extend(repeats.summary())
        if buffer:
            with contextlib.suppress(Exception):
                await asyncio.shield(_flush_logs(buffer, run_id, job_id))


async def _flush_logs(lines: list[str], run_id: uuid.UUID, job_id: uuid.UUID) -> None:
    async with session_scope() as session:
        run = (
            await session.execute(select(TrainingRun).where(TrainingRun.id == run_id))
        ).scalar_one_or_none()
        job = (
            await session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
        ).scalar_one_or_none()
        if run is None or job is None:
            return
        for line in lines:
            level = _log_level(line)
            await event_service.ingest_event(
                session,
                run=run,
                job=job,
                event={"type": "log", "level": level, "message": line},
            )


# huggingface_hub'in yeniden deneme uyarilari: "'(ProtocolError(...))' thrown
# while requesting HEAD https://huggingface.co/..." ve ardindan "Retrying in 1s
# [Retry 1/5]". Istek kendiliginden yeniden denenir; denemeler tukenirse asil
# hata ayrica Traceback olarak gelir. Eskiden icindeki "Error" kelimesi
# yuzunden ERROR isaretleniyordu: canli bir egitimde checkpoint kaydi
# sirasindaki tek bir kopukluk, sorunsuz biten kosuyu arizali gosteriyordu.
_TRANSIENT_RETRY_MARKERS = ("thrown while requesting", "retrying in")


def _log_level(line: str) -> str:
    lowered = line.lower()
    if any(marker in lowered for marker in _TRANSIENT_RETRY_MARKERS):
        return "WARNING"
    return "ERROR" if _looks_like_error(line) else "INFO"


def _looks_like_error(line: str) -> bool:
    lowered = line.lower()
    return any(
        marker in lowered for marker in ("traceback", "error", "exception", "cuda out of memory")
    )


async def _pump_telemetry(
    provider: ComputeProvider,
    run_id: uuid.UUID,
    job_id: uuid.UUID,
    node_id: uuid.UUID,
    container_id: str | None = None,
    *,
    vram_baseline_mb: int | None = None,
    device_index: int | None = None,
) -> None:
    """GPU telemetrisini ve isin host bellegini periyodik okur, DB'ye ve
    Prometheus'a yazar. Birden fazla kartta isin kendi karti okunur.

    Cihaz kullanimi (grafik) oldugu gibi yazilir; kosunun tepe VRAM'i ise isten
    onceki kullanim (`vram_baseline_mb`: masaustu, acik oturum) dusulerek
    tutulur. Eskiden tepe cihazin toplamiydi: RTX 4060'ta masaustunun ~870 MB'i
    kosuya sayiliyor, VRAM tahmininin kalibrasyonu bu sayiyla yukseliyordu.

    Isin bellegi (cgroup anon + shmem) GPU orneginden bagimsizdir: GPU'suz
    dugumde de tepe kaydedilir. Ornekler 5 sn arayla alinir; daha kisa
    suren bir sicrama tepeye girmeyebilir.
    """
    import psutil

    from app.core.metrics import (
        gpu_temperature_celsius,
        gpu_utilization_percent,
        gpu_vram_total_mb,
        gpu_vram_used_mb,
    )

    samples: list[float] = []
    try:
        while True:
            sample = await provider.sample_gpu(device_index)
            # Kalp atisi, telemetriden BAGIMSIZ atilir. Ikisi farkli
            # olgulardir: "GPU ne durumda" ile "worker yasiyor mu".
            #
            # Eskiden heartbeat guncellemesi `if sample is not None`
            # blogunun ICINDEYDI. NVML'in olmadigi her makinede (macOS /
            # MPS, CPU-only node) hicbir ornek gelmez ve kalp atisi HIC
            # yenilenmez. Sonuc: 90 saniyeden uzun suren her kosu
            # saglikliyken "olu" ilan edilir.
            await _touch_heartbeat(run_id, node_id, reclaim_as=JobStatus.RUNNING)
            job_ram_mb = await provider.sample_job_memory(container_id) if container_id else None
            if sample is None and job_ram_mb is not None:
                await _record_host_ram_peak(run_id, job_ram_mb)
            if sample is not None:
                memory = psutil.virtual_memory()
                label = str(node_id)
                gpu_vram_used_mb.labels(node=label).set(sample.vram_used_mb)
                gpu_vram_total_mb.labels(node=label).set(sample.vram_total_mb)
                # Olculemeyen kullanim yuzdesi ne ortalamaya ne de Prometheus
                # gauge'ina yazilir: sifir yazmak uydurma metriktir.
                if sample.utilization_percent is not None:
                    samples.append(sample.utilization_percent)
                    gpu_utilization_percent.labels(node=label).set(sample.utilization_percent)
                if sample.temperature_c is not None:
                    gpu_temperature_celsius.labels(node=label).set(sample.temperature_c)

                async with session_scope() as session:
                    run = (
                        await session.execute(select(TrainingRun).where(TrainingRun.id == run_id))
                    ).scalar_one_or_none()
                    job = (
                        await session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
                    ).scalar_one_or_none()
                    if run is not None and job is not None:
                        if samples:
                            run.avg_gpu_utilization = sum(samples) / len(samples)
                        _raise_host_ram_peak(run, job_ram_mb)
                        node = (
                            await session.execute(
                                select(ComputeNode).where(ComputeNode.id == node_id)
                            )
                        ).scalar_one_or_none()
                        if node is not None:
                            node.last_heartbeat_at = utcnow()
                        await event_service.ingest_event(
                            session,
                            run=run,
                            job=job,
                            event={
                                "type": "telemetry",
                                "device_index": device_index,
                                "vram_used_mb": sample.vram_used_mb,
                                "job_vram_mb": (
                                    max(0, sample.vram_used_mb - vram_baseline_mb)
                                    if vram_baseline_mb is not None
                                    else None
                                ),
                                "vram_total_mb": sample.vram_total_mb,
                                "utilization": sample.utilization_percent,
                                "temperature_c": sample.temperature_c,
                                "power_watts": sample.power_watts,
                                "throttling": sample.throttling,
                                "memory_source": sample.memory_source,
                                "host_ram_used_mb": int(memory.used / (1024 * 1024)),
                                "host_ram_total_mb": int(memory.total / (1024 * 1024)),
                            },
                        )
            await asyncio.sleep(TELEMETRY_INTERVAL_SECONDS)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.warning("runner.telemetry_failed", error=str(exc))


async def _vram_baseline_mb(
    provider: ComputeProvider, device_index: int | None = None
) -> int | None:
    """Is baslamadan once isin kartinda kullanilan bellek (MB); olculemezse None."""
    try:
        sample = await provider.sample_gpu(device_index)
    except Exception as exc:  # olcum yoksa tepe cihaz toplami olarak kalir
        log.warning("runner.vram_baseline_failed", error=str(exc)[:200])
        return None
    return int(sample.vram_used_mb) if sample is not None else None


def _raise_host_ram_peak(run: TrainingRun, job_ram_mb: int | None) -> None:
    if job_ram_mb is not None and (
        run.peak_host_ram_mb is None or job_ram_mb > run.peak_host_ram_mb
    ):
        run.peak_host_ram_mb = job_ram_mb


async def _record_host_ram_peak(run_id: uuid.UUID, job_ram_mb: int) -> None:
    """GPU ornegi olmayan dugumde (CPU isi) yalnizca bellek tepesini yazar."""
    async with session_scope() as session:
        run = (
            await session.execute(select(TrainingRun).where(TrainingRun.id == run_id))
        ).scalar_one_or_none()
        if run is not None:
            _raise_host_ram_peak(run, job_ram_mb)


async def _touch_heartbeat(
    run_id: uuid.UUID, node_id: uuid.UUID, *, reclaim_as: JobStatus | None = None
) -> None:
    """Worker'in yasadigini kaydeder. Metrik URETMEZ.

    Bu ayrim kasitlidir: olculemeyen bir GPU degeri uydurulmaz, ama
    worker'in canliligi da olculemeyen bir GPU yuzunden kaybedilmez.

    `reclaim_as`: is bu arada `orphaned` isaretlendiyse (bayat kalp atisi,
    or. makine uykudaydi) kosturucu yasadigi icin geri alinir. Beklemek,
    kullaniciya kosmakta olan bir isi "olu" diye gostermek olurdu.
    """
    async with session_scope() as session:
        run = (
            await session.execute(select(TrainingRun).where(TrainingRun.id == run_id))
        ).scalar_one_or_none()
        if run is not None:
            run.last_heartbeat_at = utcnow()
            if reclaim_as is not None:
                job = (
                    await session.execute(select(TrainingJob).where(TrainingJob.id == run.job_id))
                ).scalar_one_or_none()
                if job is not None:
                    _reclaim_if_orphaned(session, job, run_id, status=reclaim_as)
        node = (
            await session.execute(select(ComputeNode).where(ComputeNode.id == node_id))
        ).scalar_one_or_none()
        if node is not None:
            node.last_heartbeat_at = utcnow()


async def _beat_while_preparing(run_id: uuid.UUID, node_id: uuid.UUID) -> None:
    """Hazirlik boyunca kalp atisi.

    `_pump_telemetry` ancak konteyner BASLADIKTAN sonra kurulur. Ondan
    once veri seti indirilir, dosyalar yazilir ve konteyner icinde taban
    model cekilir. Bu pencere ilk indirmede dakikalari bulur.

    Canli yasandi: 103 saniye suren bir hazirlik sirasinda supurucu isi
    `orphaned` isaretledi; ardindan kosturucu `preparing -> running`
    gecisinde `InvalidStateTransition` ile oldu ve konteyner SAHIPSIZ
    kosmaya devam etti - hicbir sey onu sonlandirmayacak, GPU yuvasini
    hicbir sey birakmayacakti.
    """
    try:
        while True:
            await _touch_heartbeat(run_id, node_id, reclaim_as=JobStatus.PREPARING)
            await asyncio.sleep(TELEMETRY_INTERVAL_SECONDS)
    except asyncio.CancelledError:
        raise


# Kaydedilen ozet cumlesi (services/failure_text'te tanimli; arayuz iki dilde).
DISK_STOP_MESSAGE = (
    "Disk dolulugu %{percent} ile kosu sirasindaki durdurma esigini (%{threshold}, "
    "DISK_RUNTIME_STOP_PERCENT) asti; egitim checkpoint yazilarak durduruldu. "
    "Yer acip son checkpoint'ten devam edebilirsiniz."
)


@dataclass(frozen=True)
class DiskStop:
    percent: int
    threshold: int


def _finished_value(task: asyncio.Task[Any]) -> Any:
    """Kendiliginden bitmis gorevin degeri; iptal edildiyse ya da hata verdiyse None."""
    if not task.done() or task.cancelled() or task.exception() is not None:
        return None
    return task.result()


async def _watch_disk(
    provider: ComputeProvider, container_id: str, job_id: uuid.UUID, run_id: uuid.UUID
) -> DiskStop | None:
    """Egitim surerken diski izler; esik asilinca egitimi checkpoint'le durdurur.

    On kontrol (`DISK_USAGE_THRESHOLD_PERCENT`) yalnizca baslangicta bakar.
    Uzun bir egitim checkpoint'leri ve loglariyla diski kosu sirasinda
    doldurabilir; dolan disk Postgres'i ve MinIO'yu da durdurur. Olcum on
    kontrolunkuyle aynidir (en dar disk). Olculemeyen tur atlanir.
    """
    threshold = settings.disk_runtime_stop_percent
    if threshold <= 0:
        return None
    from app.services.disk import disk_status

    while True:
        await asyncio.sleep(settings.disk_runtime_check_seconds)
        try:
            async with session_scope() as session:
                percent = float((await disk_status(session)).used_percent)
        except Exception as exc:  # olcum hatasi egitimi durdurmaz
            log.warning("runner.disk_check_failed", error=str(exc)[:200])
            continue
        if percent < threshold:
            continue
        stop = DiskStop(percent=int(percent), threshold=threshold)
        log.error("runner.disk_runtime_stop", percent=percent, threshold=threshold)
        async with session_scope() as session:
            session.add(
                JobEvent(
                    job_id=job_id,
                    run_id=run_id,
                    ts=utcnow(),
                    type="warning",
                    payload_json={
                        "code": "disk_runtime_stop",
                        "used_percent": round(percent, 1),
                        "threshold_percent": threshold,
                    },
                )
            )
        await provider.cancel(container_id, grace_seconds=settings.job_container_stop_grace_seconds)
        return stop


# Sure siniri izleyicisi: ETA, konteynerin kendi olctugu hizdan gelir
# (`callbacks.py`, degerlendirmeler dahil ortalama). Az adimla olculen hiz
# gurultuludur; ilk uyari en az bu kadar adimdan sonra.
DEADLINE_CHECK_SECONDS = 60.0
DEADLINE_MIN_MEASURED_STEPS = 20
TIME_LIMIT_WARNING = "eta_exceeds_time_limit"


def deadline_projection(
    *, elapsed_seconds: float, run: TrainingRun, timeout_seconds: int
) -> dict[str, Any] | None:
    """Kosu bu hizla sure sinirini asiyorsa uyari yuku; asmiyorsa None."""
    throughput = run.throughput_json or {}
    measured = int(throughput.get("measured_steps") or 0)
    if run.eta_seconds is None or measured < DEADLINE_MIN_MEASURED_STEPS:
        return None
    projected = elapsed_seconds + float(run.eta_seconds)
    if projected <= timeout_seconds:
        return None
    rate = float(throughput.get("steps_per_sec") or 0.0)
    remaining = max(0.0, timeout_seconds - elapsed_seconds)
    stop_step = int((run.current_step or 0) + remaining * rate) if rate > 0 else None
    return {
        "code": TIME_LIMIT_WARNING,
        "projected_seconds": int(projected),
        "limit_seconds": int(timeout_seconds),
        "eta_seconds": int(run.eta_seconds),
        "stop_step": min(stop_step, run.total_steps)
        if stop_step and run.total_steps
        else stop_step,
        "total_steps": run.total_steps,
        "auto_resume_max": settings.training_auto_resume_max,
        # Arayuz cevirisi: sinirda kendiliginden devam eder mi?
        "variant": "auto" if settings.training_auto_resume_max > 0 else "manual",
    }


async def _watch_deadline(
    job_id: uuid.UUID,
    run_id: uuid.UUID,
    *,
    started: float | None,
    timeout_seconds: int | None,
) -> None:
    """ETA sure sinirini asacaksa BIR KEZ uyarir (zaman cizelgesi, SSE, webhook).

    Canli (2026-10-21): ~34 saatlik egitimin ETA'si ilk dakikalarda belliydi
    ama hicbir sey onu 24 saatlik sinirla karsilastirmadi; egitim 14.312.
    adimda durdu ve bunu ancak duran kosu soyledi. Sure, arq'in saydigi
    saatle (kosucunun baslangici) olculur.
    """
    if started is None or not timeout_seconds:
        return
    while True:
        await asyncio.sleep(DEADLINE_CHECK_SECONDS)
        try:
            async with session_scope() as session:
                run = await session.get(TrainingRun, run_id)
                job = await session.get(TrainingJob, job_id)
                if run is None or job is None:
                    return
                payload = deadline_projection(
                    elapsed_seconds=time.monotonic() - started,
                    run=run,
                    timeout_seconds=timeout_seconds,
                )
                if payload is None:
                    continue
                session.add(
                    JobEvent(
                        job_id=job_id,
                        run_id=run_id,
                        ts=utcnow(),
                        type="warning",
                        payload_json=payload,
                    )
                )
                project_id, name = job.project_id, job.name
        except Exception as exc:  # olcum hatasi egitimi etkilemez
            log.warning("runner.deadline_check_failed", error=str(exc)[:200])
            continue
        log.warning("runner.time_limit_risk", **payload)
        await publish(
            run_channel(str(run_id)), {"type": "warning", **payload, "ts": utcnow().isoformat()}
        )
        from app.services import webhooks

        await webhooks.emit(
            "run.time_limit_risk",
            project_id=project_id,
            data={"job_id": str(job_id), "name": name, **payload},
        )
        return


async def _watch_cancellation(
    provider: ComputeProvider, container_id: str, job_id: uuid.UUID
) -> None:
    """Iptal istegini izler; geldiginde SIGTERM gonderir (Bolum 6.1)."""
    try:
        while True:
            await asyncio.sleep(2)
            async with session_scope() as session:
                job = (
                    await session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
                ).scalar_one_or_none()
                if job is None:
                    return
                if job.cancel_requested_at is not None:
                    log.info("runner.cancel_requested", job_id=str(job_id))
                    await provider.cancel(
                        container_id,
                        grace_seconds=settings.job_container_stop_grace_seconds,
                    )
                    return
    except asyncio.CancelledError:
        raise


# Konteyner bittikten SONRAKI adimlarin adlari. Kullaniciya bu adlarla
# gosterilir: "son-islem basarisiz" demek yetmez, HANGI adim denmeli.
POST_STEP_REPRO = "repro paketi"
POST_STEP_RETENTION = "saklama politikasi"
POST_STEP_VRAM = "VRAM profili"
POST_STEP_MODEL_VERSION = "model versiyonu"
POST_STEP_OOM_RETRY = "OOM yeniden deneme"
POST_STEP_LOG_ARCHIVE = "log arsivi"


async def _finalize(
    job_id: uuid.UUID,
    run_id: uuid.UUID,
    node_id: uuid.UUID,
    outcome: Any,
    workspace: Path,
    provider: ComputeProvider,
    container_id: str,
    *,
    disk_stop: DiskStop | None = None,
) -> dict[str, Any]:
    """Once hukum yazilir, sonra son-islem yapilir. Ayri transaction'larda.

    Bu ikisi eskiden TEK transaction'daydi. Son-islemde (repro paketi,
    VRAM profili, model versiyonu, log arsivi) bir istisna cikinca durum
    degisikligi de GERI ALINIYORDU: job hicbir terminal duruma gecmiyor,
    90 saniye sonra orphan supurucusu devraliyor ve "Worker heartbeat'i
    kesildi" diyordu. Gercek istisna kullaniciya HIC ulasmiyordu.

    Canli yasandi: bir ASR kosusu WER/CER uretti, sonra
    `_write_back_vram_profile` icinde KeyError atti ve "olu worker"
    damgasi yedi. Iki ifade de yanlisti - worker yasiyordu ve egitim
    basarili olmustu.

    Konteynerin ne yaptigi bir OLGUDUR; platformun onu kaydederken
    zorlanmasi o olguyu degistirmez.
    """
    status, mlflow_run_id = await _record_outcome(
        job_id, run_id, node_id, outcome, disk_stop=disk_stop
    )
    await _refresh_sweep(job_id)

    # Hukum yazildi: arayuz beklemesin.
    await publish(
        run_channel(str(run_id)),
        {"type": "status", "status": status, "ts": utcnow().isoformat()},
    )

    failures, retry_job_id = await _post_process(
        job_id, run_id, status, outcome, workspace, provider
    )
    if failures:
        await _record_post_processing_failure(job_id, run_id, failures)

    if mlflow_run_id:
        with contextlib.suppress(Exception):
            await set_terminated(
                mlflow_run_id,
                status="FINISHED" if status == str(JobStatus.COMPLETED) else "FAILED",
            )

    # Son-islem bitti: model versiyonu, retention ve repro paketi artik gorunur.
    # Hukum olayi bunlardan ONCE yayimlanir; istemci `post_processed_at`'i ve bu
    # olayi bekler. Eskiden isaret yoktu: kosu sayfasi versiyonu hukum aninda bir
    # kez soruyor, versiyon henuz yoksa sayfa yenilenene kadar "versiyon yok"
    # gosteriyordu (canli, Arch 2026-10-25).
    await _mark_post_processed(run_id)
    await publish(
        run_channel(str(run_id)),
        {
            "type": "post_processed",
            "status": status,
            "failures": [name for name, _ in failures],
            "ts": utcnow().isoformat(),
        },
    )

    if retry_job_id is not None:
        # Kucultulmus yeniden deneme bir ust oncelikle gelir (create_downscaled_retry).
        async with session_scope() as session:
            retry = await session.get(TrainingJob, retry_job_id)
            retry_priority = int(retry.priority) if retry is not None else PRIORITY_DEFAULT
        await enqueue(
            "run_training_job", str(retry_job_id), queue=QUEUE_GPU, priority=retry_priority
        )

    await _emit_run_event(job_id, run_id, status)
    shutil.rmtree(workspace, ignore_errors=True)
    return {
        "status": status,
        "exit_code": outcome.exit_code,
        "retry_job_id": str(retry_job_id) if retry_job_id else None,
        "post_processing_failures": [name for name, _ in failures],
    }


async def _record_outcome(
    job_id: uuid.UUID,
    run_id: uuid.UUID,
    node_id: uuid.UUID,
    outcome: Any,
    *,
    disk_stop: DiskStop | None = None,
) -> tuple[str, str | None]:
    """Konteynerin hukmunu yazar. Burada S3, MLflow, sablon okumasi YOK.

    Bu transaction'in kucuk ve disa bagimsiz kalmasi kasitlidir: icine
    ne kadar cok is konursa, hukmu dusurecek o kadar cok yol acilir.
    """
    async with session_scope() as session:
        job = (
            await session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
        ).scalar_one()
        run = (
            await session.execute(select(TrainingRun).where(TrainingRun.id == run_id))
        ).scalar_one()

        started = job.started_at or utcnow()
        run.duration_seconds = int((utcnow() - started).total_seconds())
        # Supurucu isi kosarken `orphaned` yaptiysa (bayat kalp atisi) ve
        # egitim sonra bittiyse hukum yine yazilabilmeli: kosturucunun
        # hukum yazmasi, isin olmedigini kanitlar.
        _reclaim_if_orphaned(session, job, run_id, status=JobStatus.RUNNING)
        job.finished_at = utcnow()

        if outcome.exit_code == EXIT_SUCCESS:
            job.status = str(assert_transition(job.status, JobStatus.COMPLETED))
            job.stage = str(TrainingStage.DONE)
        elif disk_stop is not None:
            # Platform durdurdu (kullanici degil): disk dolmak uzereydi.
            job.status = str(assert_transition(job.status, JobStatus.FAILED))
            job.error_code = str(JobErrorCode.DISK_FULL)
            job.error_message = DISK_STOP_MESSAGE.format(
                percent=disk_stop.percent, threshold=disk_stop.threshold
            )
        elif outcome.exit_code == EXIT_CANCELLED:
            job.status = str(assert_transition(job.status, JobStatus.CANCELLED))
            job.error_code = str(JobErrorCode.CANCELLED)
            job.error_message = outcome.error_message
        else:
            job.status = str(assert_transition(job.status, JobStatus.FAILED))
            reported_code, reported = await _reported_error(session, job.id, run.id)
            job.error_code = str(
                JobErrorCode.HOST_OOM
                if is_host_oom(outcome)
                else JobErrorCode.OOM
                if outcome.exit_code == EXIT_OOM
                # Betik veri hatasi (bos bolum, tek sinif, cevabi kesilen ornekler)
                # ya da NaN kayip bildirdiyse bu, genel "calisma zamani"ndan daha
                # dogru bir siniftir.
                else JobErrorCode(reported_code)
                if reported_code in _SPECIFIC_SCRIPT_ERRORS
                else JobErrorCode.RUNTIME
            )
            job.error_message = failure_message(
                host_oom_message(outcome) or outcome.error_message, reported
            )

        session.add(
            JobEvent(
                job_id=job.id,
                run_id=run.id,
                ts=utcnow(),
                type="status",
                payload_json={
                    "status": job.status,
                    "exit_code": outcome.exit_code,
                    "error_code": job.error_code,
                    # Saglayicinin gordugu ham kod ve iptal ayrintisi
                    # (zorla sonlandirma, iptal sirasinda cokme) kayda gecer.
                    "provider_detail": {
                        key: value
                        for key, value in (getattr(outcome, "detail", None) or {}).items()
                        if key in {"raw_exit_code", "forced_kill", "signal", "during_cancel"}
                    },
                },
            )
        )

        await _release_node_if_idle(session, node_id, exclude=job.id)
        node = (
            await session.execute(select(ComputeNode).where(ComputeNode.id == node_id))
        ).scalar_one_or_none()
        if node is not None:
            node.last_heartbeat_at = utcnow()
        reservation = (
            await session.execute(
                select(ResourceReservation).where(
                    ResourceReservation.job_id == job.id,
                    ResourceReservation.released_at.is_(None),
                )
            )
        ).scalar_one_or_none()
        if reservation is not None:
            reservation.released_at = utcnow()

        jobs_total.labels(template_key=job.template_key, status=job.status).inc()
        job_duration_seconds.labels(template_key=job.template_key).observe(
            run.duration_seconds or 0
        )
        return job.status, run.mlflow_run_id


_GENERIC_FAILURE_MESSAGES = frozenset(
    message for _, message in EXIT_CODE_TO_ERROR.values() if message
) | {"Egitim basarisiz oldu."}


def failure_message(provider_message: str | None, reported: str | None) -> str:
    """Kullaniciya gosterilecek hata: betigin OZGUL mesaji once gelir.

    Betik dusmeden once `error` olayiyla nedeni bildirir (or. `KeyError:
    eval_f1_micro ... not found`). Eskiden bu mesaj, saglayicinin genel
    "Egitim calisma zamani hatasiyla sonlandi." cumlesiyle eziliyordu;
    kullanici nedeni ancak loglari tarayarak bulabiliyordu (BUG-20).

    Saglayicinin mesaji genel degilse (or. "iptal sirasinda coktu") o da
    korunur: iki bilgi de dogrudur.
    """
    provider_message = (provider_message or "").strip()
    reported = (reported or "").strip()
    if not reported:
        return provider_message or "Egitim basarisiz oldu."
    if not provider_message or provider_message in _GENERIC_FAILURE_MESSAGES:
        return reported[:4000]
    return f"{provider_message} Betigin bildirdigi hata: {reported}"[:4000]


# Betigin bildirdigi ve isin hata sinifi olarak AYNEN alinan kodlar.
_SPECIFIC_SCRIPT_ERRORS = frozenset(
    {str(JobErrorCode.DATA_ERROR), str(JobErrorCode.NON_FINITE_LOSS)}
)


async def _reported_error(
    session: Any, job_id: uuid.UUID, run_id: uuid.UUID
) -> tuple[str | None, str | None]:
    """Betigin bu kosu icin bildirdigi SON hatanin (kodu, metni); yoksa (None, None)."""
    row = (
        await session.execute(
            select(JobEvent)
            .where(
                JobEvent.job_id == job_id,
                JobEvent.run_id == run_id,
                JobEvent.type == "error",
            )
            .order_by(JobEvent.ts.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if row is None:
        return None, None
    payload = row.payload_json or {}
    code = str(payload.get("code")) if payload.get("code") else None
    detail = payload.get("detail")
    if isinstance(detail, dict):
        text = detail.get("message") or detail.get("detail")
        if text:
            return code, str(text)
        return code, (str(detail) if detail else None)
    if isinstance(detail, str) and detail:
        return code, detail
    return code, None


async def _post_process(
    job_id: uuid.UUID,
    run_id: uuid.UUID,
    status: str,
    outcome: Any,
    workspace: Path,
    provider: ComputeProvider,
) -> tuple[list[tuple[str, str]], uuid.UUID | None]:
    """Hukum yazildiktan sonraki isler. Her adim TEK TEK korunur.

    Adimlar birbirinden bagimsizdir: repro paketi yazilamazsa model
    versiyonu yine olusmalidir. Tek bir `try` blogu bunu yapmaz -
    ilk istisna kalanlari sessizce atlar.

    Donus: (basarisiz adimlar, varsa yeniden deneme job'u).
    """
    failures: list[tuple[str, str]] = []
    retry_job_id: uuid.UUID | None = None

    async def step(name: str, action: Any) -> None:
        try:
            await action()
        except Exception as exc:  # kasitli genis yakalama: hukmu dusurmemeli
            log.exception("runner.post_processing_failed", step=name, error=str(exc))
            failures.append((name, f"{type(exc).__name__}: {exc}"))

    async def write_repro() -> None:
        async with session_scope() as session:
            job, run = await _load_pair(session, job_id, run_id)
            versions = _read_container_versions(workspace)
            pip_freeze = _read_text(workspace / "output" / "pip-freeze.txt")
            image_ref = training_backend.image_for(job.template_key, job.training_backend)
            # Etiket degil, imajin DEGISMEZ kimligi. Saglayiciya sorulur;
            # cozemezse neden cozemedigi kaydedilir ve tekrarlanabilirlik
            # hukmu "en iyi caba"ya duser. Sessizce gecilmez.
            try:
                image_fingerprint = await provider.image_fingerprint(image_ref)
            except Exception as exc:  # saglayici konusmuyorsa hukum dussun, paket yazilsin
                image_fingerprint = {
                    "ref": image_ref,
                    "resolved": False,
                    "reason": f"{type(exc).__name__}: {exc}"[:200],
                }
            await build_repro_package(
                session,
                run=run,
                job=job,
                container_versions={**versions, "image_ref": image_ref},
                pip_freeze=pip_freeze,
                image_fingerprint=image_fingerprint,
            )

    async def apply_retention() -> None:
        async with session_scope() as session:
            job, run = await _load_pair(session, job_id, run_id)
            await retention.apply_retention(session, run, job)

    async def write_vram_profile() -> None:
        async with session_scope() as session:
            job, run = await _load_pair(session, job_id, run_id)
            await _write_back_vram_profile(session, job, run)

    async def create_version() -> None:
        async with session_scope() as session:
            job, run = await _load_pair(session, job_id, run_id)
            await _create_draft_model_version(session, job, run)

    async def create_retry() -> None:
        nonlocal retry_job_id
        from app.services.training_jobs import create_downscaled_retry

        async with session_scope() as session:
            job, run = await _load_pair(session, job_id, run_id)
            # Ilk adimdan once (model yuklenirken) dusen iste batch/dizi kucultmek
            # yuklemeyi kucultmez; dusurme 4-bit'e gecer.
            during_load = not run.current_step and job.stage in {
                str(TrainingStage.QUEUED),
                str(TrainingStage.LOADING_MODEL),
            }
            retry = await create_downscaled_retry(session, job, during_load=during_load)
            if retry is not None:
                retry_job_id = retry.id
                run.auto_downscaled = True
                run.downscale_note = await _downscale_change(session, retry.id)
                if retry.sweep_id is not None:
                    # Hukum yazilirken tarama "bitti" sayilmis olabilir.
                    from app.services import sweeps as sweep_service

                    await sweep_service.refresh_status(session, retry.sweep_id)

    await step(POST_STEP_REPRO, write_repro)
    if status in {str(JobStatus.COMPLETED), str(JobStatus.CANCELLED)}:
        await step(POST_STEP_RETENTION, apply_retention)
    if status == str(JobStatus.COMPLETED):
        await step(POST_STEP_VRAM, write_vram_profile)
        await step(POST_STEP_MODEL_VERSION, create_version)
    # Kucultme yalnizca GPU OOM'unda: host RAM'ini asan iste batch'i yariya
    # indirmek yetmez (model yuklemesi ve veri host'tadir) ve tek yeniden
    # deneme hakki bosa gider.
    if outcome.exit_code == EXIT_OOM and not is_host_oom(outcome):
        await step(POST_STEP_OOM_RETRY, create_retry)
    await step(POST_STEP_LOG_ARCHIVE, lambda: _archive_logs(run_id, workspace))

    return failures, retry_job_id


async def _mark_post_processed(run_id: uuid.UUID) -> None:
    """Son-islemin bittigini kosuya yazar (basarisiz adim olsa da: adimlar bitti)."""
    async with session_scope() as session:
        run = await session.get(TrainingRun, run_id)
        if run is not None:
            run.post_processed_at = utcnow()


async def _downscale_change(session: Any, job_id: uuid.UUID) -> str | None:
    """Kucultulmus yeniden deneme olusturulurken kaydedilen degisiklik notu.

    `create_downscaled_retry` notu yalnizca yeniden deneme isinin olay kaydina
    yaziyordu; `TrainingRun.downscale_note` hic dolmuyordu. Ekran ve kosu
    raporu bu alani okur ("batch 8 -> 4" yerine genel bir ipucu ya da
    "not yok" gorunuyordu).
    """
    payloads = (
        await session.execute(
            select(JobEvent.payload_json)
            .where(JobEvent.job_id == job_id, JobEvent.type == "status")
            .order_by(JobEvent.ts)
        )
    ).scalars()
    for payload in payloads:
        if (payload or {}).get("auto_downscaled") and payload.get("change"):
            return str(payload["change"])
    return None


async def _load_pair(
    session: Any, job_id: uuid.UUID, run_id: uuid.UUID
) -> tuple[TrainingJob, TrainingRun]:
    job = (await session.execute(select(TrainingJob).where(TrainingJob.id == job_id))).scalar_one()
    run = (await session.execute(select(TrainingRun).where(TrainingRun.id == run_id))).scalar_one()
    return job, run


async def _record_post_processing_failure(
    job_id: uuid.UUID, run_id: uuid.UUID, failures: list[tuple[str, str]]
) -> None:
    """Son-islem hatasini kullaniciya ULASTIRIR.

    Job'un durumu DEGISMEZ: egitim gercekten bitti, checkpoint'ler
    diskte. Ama kullanici eksik ciktiyi (model versiyonu olusmamis,
    log arsivi yazilmamis) ancak aramaya cikarsa fark ederdi. Hatanin
    kendisi - istisna tipi ve mesaji - kayda gecer.

    Konteynerin kendi hatasi varsa o silinmez: ikisi de dogrudur ve
    kullanicinin ikisini de bilmesi gerekir.
    """
    detail = "; ".join(f"{name}: {message}" for name, message in failures)
    note = (
        "Egitim tamamlandi ancak son-islem adimlari basarisiz oldu. "
        f"Etkilenen adim(lar): {detail}"
    )
    async with session_scope() as session:
        job = (
            await session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
        ).scalar_one()
        session.add(
            JobEvent(
                job_id=job_id,
                run_id=run_id,
                ts=utcnow(),
                type="error",
                payload_json={
                    "code": str(JobErrorCode.POST_PROCESSING),
                    "steps": [name for name, _ in failures],
                    "detail": detail[:2000],
                },
            )
        )
        if job.error_message:
            job.error_message = f"{job.error_message}\n\n{note}"[:4000]
        else:
            job.error_code = str(JobErrorCode.POST_PROCESSING)
            job.error_message = note[:4000]


async def _finalize_failure(
    job_id: uuid.UUID,
    run_id: uuid.UUID,
    node_id: uuid.UUID,
    error_code: JobErrorCode,
    message: str,
) -> None:
    async with session_scope() as session:
        job = (
            await session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
        ).scalar_one()
        job.status = str(assert_transition(job.status, JobStatus.FAILED))
        job.error_code = str(error_code)
        job.error_message = message
        job.finished_at = utcnow()
        await _release_node_if_idle(session, node_id, exclude=job_id)
        session.add(
            JobEvent(
                job_id=job_id,
                run_id=run_id,
                ts=utcnow(),
                type="error",
                payload_json={"code": str(error_code), "detail": message},
            )
        )
    await _refresh_sweep(job_id)
    await _emit_run_event(job_id, run_id, str(JobStatus.FAILED))


async def _refresh_sweep(job_id: uuid.UUID) -> None:
    """Is bir taramanin denemesiyse taramanin durumunu gunceller (BUG-18).

    Ayri transaction: tarama ozetinin guncellenememesi isin hukmunu
    etkilememeli.
    """
    from app.services import sweeps as sweep_service

    try:
        async with session_scope() as session:
            sweep_id = (
                await session.execute(select(TrainingJob.sweep_id).where(TrainingJob.id == job_id))
            ).scalar_one_or_none()
            if sweep_id is not None:
                await sweep_service.refresh_status(session, sweep_id)
    except Exception as exc:  # hukum zaten yazildi; bu adim onu bozamaz
        log.warning("runner.sweep_refresh_failed", error=str(exc))


async def _emit_run_event(job_id: uuid.UUID, run_id: uuid.UUID, status: str) -> None:
    """Kosu bittiginde webhook olayi. Hukum ZATEN yazilmistir; bildirim onu bozamaz.

    Basarisizligin IKI yolu vardir (konteyner hukmu ve hazirlik hatasi) ve
    ikisi de buradan gecer: birinde bildirim olup digerinde olmamasi, bu
    depoda tekrar eden hata sinifidir.
    """
    from app.services import webhooks

    event = {str(JobStatus.COMPLETED): "run.completed", str(JobStatus.FAILED): "run.failed"}.get(
        status
    )
    if event is None:
        return
    async with session_scope() as session:
        job = (
            await session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
        ).scalar_one()
        data = {
            "job_id": str(job.id),
            "run_id": str(run_id),
            "name": job.name,
            "status": job.status,
            "error_code": job.error_code,
            "template_key": job.template_key,
        }
        project_id = job.project_id
    await webhooks.emit(event, project_id=project_id, data=data)


def _read_container_versions(workspace: Path) -> dict[str, Any]:
    path = workspace / "output" / "versions.json"
    if not path.exists():
        return {}
    try:
        return dict(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return {}


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8") if path.exists() else None
    except Exception:
        return None


async def _archive_logs(run_id: uuid.UUID, workspace: Path) -> None:
    """Tam log arsivini MinIO'ya yazar (DB'de yalnizca son N satir kalir)."""
    async with session_scope() as session:
        from app.models.training import TrainingLog

        rows = list(
            (
                await session.execute(
                    select(TrainingLog)
                    .where(TrainingLog.run_id == run_id)
                    .order_by(TrainingLog.seq)
                )
            ).scalars()
        )
        if not rows:
            return
        payload = "\n".join(
            json.dumps(
                {"ts": r.ts.isoformat(), "level": r.level, "message": r.message},
                ensure_ascii=False,
            )
            for r in rows
        ).encode()
        key = f"runs/{run_id}/logs/run.jsonl"
        await storage.put_bytes(
            settings.s3_bucket_artifacts, key, payload, content_type="application/x-ndjson"
        )
        run = (
            await session.execute(select(TrainingRun).where(TrainingRun.id == run_id))
        ).scalar_one()
        run.log_archive_key = key


async def _training_device(session: Any) -> str:
    """Egitimi kosan dugumun hesaplama arka ucu (cuda, mps, cpu); bilinmiyorsa cuda."""
    from app.services import nodes

    node = await nodes.current_node(session)
    return str(getattr(node, "backend", "") or "cuda")


async def _write_back_vram_profile(session: Any, job: TrainingJob, run: TrainingRun) -> None:
    """Olculen peak VRAM'i base model profiline geri yazar (Bolum 8.2)."""
    if not job.base_model_id or not run.peak_vram_mb:
        return
    base_model = (
        await session.execute(
            select(BaseModelCatalog).where(BaseModelCatalog.id == job.base_model_id)
        )
    ).scalar_one_or_none()
    if base_model is None:
        return
    profile = dict(base_model.vram_profile_json or {})
    measured = list(profile.get("measured_peaks") or [])
    config = job.config_json or {}
    # Ses, ASR ve gorsel sablonlarinda `max_seq_length` YOKTUR. Bu alanlar
    # None yazilirsa profil okunamaz hale gelir (bkz. vram._peak_int).
    # Olculmeyen boyut kaydedilmez; kayittan TAMAMEN cikarilir.
    entry: dict[str, Any] = {
        "quantization": config.get("quantization", "none"),
        "peak_mb": run.peak_vram_mb,
        "run_id": str(run.id),
        # Unsloth ve HF ayni konfigurasyonda farkli bellek kullanir; olcum
        # yalnizca kendi arka ucunun tahminini kalibre eder (vram.estimate_vram).
        "backend": job.training_backend or "hf",
        # Cihaz da: Mac'te egitim fp32, CUDA'da bf16; biri digerini kalibre etmez.
        "device": await _training_device(session),
        # Kayip yontemi: parcali kayipla (SFT/CPT, HF) olculen tepe tam logitli
        # eski yontemin tahminini kalibre etmez (ve tersi).
        "loss": (
            "chunked_nll"
            if job.template_key in CHUNKED_LOSS_TEMPLATES and (job.training_backend or "hf") == "hf"
            else "nll"
        ),
    }
    # Isin host bellek tepesi (cgroup). Unsloth'un host RAM tahminini kalibre
    # eder (vram.estimate_vram); olculmediyse kayitta yer almaz.
    if run.peak_host_ram_mb:
        entry["host_ram_peak_mb"] = run.peak_host_ram_mb
    for field, key in (("max_seq_length", "seq"), ("per_device_batch_size", "batch")):
        value = config.get(field)
        if isinstance(value, int) and not isinstance(value, bool):
            entry[key] = value
    # Ayni (quantization, seq, batch) uclusu icin eski olcumun yerine
    # yenisi gecer. Kayitta OLMAYAN boyut `None` sayilir: iki kayit da
    # boyutu tasimadiginda ayni kosula aittir.
    signature = (
        entry["quantization"],
        entry.get("seq"),
        entry.get("batch"),
        entry["backend"],
        entry["device"],
        entry["loss"],
    )
    measured = [
        m
        for m in measured
        if (
            m.get("quantization"),
            m.get("seq"),
            m.get("batch"),
            m.get("backend") or "hf",
            m.get("device") or "cuda",
            m.get("loss") or "nll",
        )
        != signature
    ]
    measured.append(entry)
    profile["measured_peaks"] = measured[-20:]
    base_model.vram_profile_json = profile
    log.info(
        "runner.vram_profile_updated",
        model=base_model.key,
        peak=run.peak_vram_mb,
        host_ram_peak=run.peak_host_ram_mb,
    )


async def _create_draft_model_version(session: Any, job: TrainingJob, run: TrainingRun) -> None:
    """Basarili run sonunda `draft` bir ModelVersion olusturur."""
    if not job.fine_tuned_model_id:
        return
    from sqlalchemy import func as sql_func

    from app.models.model import ModelVersion

    last_no = (
        await session.execute(
            select(sql_func.max(ModelVersion.version_no)).where(
                ModelVersion.fine_tuned_model_id == job.fine_tuned_model_id
            )
        )
    ).scalar_one() or 0
    version = ModelVersion(
        fine_tuned_model_id=job.fine_tuned_model_id,
        version_no=int(last_no) + 1,
        source_run_id=run.id,
        source_checkpoint_id=run.best_checkpoint_id,
        status="draft",
        metrics_snapshot_json=dict(run.final_metrics_json or {}),
        is_mock=run.is_mock,
    )
    session.add(version)
    await session.flush()

    # Elle olusturulan versiyonda kart ve denetim kaydi vardi, otomatik
    # olusanda YOKTU: ayni tur nesnenin kokeni iki yolda farkli izleniyordu.
    from app.services.audit import AuditAction, record_audit

    await record_audit(
        session,
        action=AuditAction.MODEL_VERSION_CREATE,
        user_id=job.created_by_id,
        object_type="model_version",
        object_id=version.id,
        project_id=job.project_id,
        detail={
            "source": "auto_after_training",
            "job_id": str(job.id),
            "run_id": str(run.id),
            "version_no": version.version_no,
            "checkpoint_id": str(run.best_checkpoint_id) if run.best_checkpoint_id else None,
        },
    )
    # Kart uretimi versiyonu DUSURMEMELI: ayri bir kayit noktasinda denenir,
    # basarisizsa geri alinir ve loglanir; kart ilk okumada yine uretilir.
    try:
        async with session.begin_nested():
            from app.services import model_card

            await model_card.get_or_create_card(session, version)
    except Exception as exc:  # kasitli genis yakalama: versiyon kalmali
        log.warning("runner.model_card_failed", version_id=str(version.id), error=str(exc))


def _flatten(config: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, f"{name}."))
        else:
            out[name] = value
    return out
