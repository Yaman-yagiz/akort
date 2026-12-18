"""Evaluation runner (Section 12).

The container only produces the predictions (`predictions.jsonl`); scoring is done
in the backend, in `app.services.evaluation`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.compute import get_provider
from app.compute.base import EXIT_SUCCESS, RunSpec, host_oom_message
from app.core.config import settings
from app.core.errors import NotFoundError
from app.core.logging import get_logger
from app.core.security import create_job_token
from app.db.base import utcnow
from app.db.session import session_scope
from app.models.dataset import Dataset, DatasetFile, DatasetVersion
from app.models.enums import EvaluationStatus
from app.models.evaluation import EvaluationRun, EvaluationSuite
from app.models.model import BaseModelCatalog, FineTunedModel, ModelVersion
from app.models.outputs import Checkpoint
from app.models.training import TrainingJob, TrainingRun
from app.services import admission, hf_access, nodes, scoped_credentials, storage
from app.services import evaluation as service
from app.services import judge as judge_service
from app.templates import get_template
from app.workers import supervision

log = get_logger(__name__)

# Poll interval for a cancel request on a running run (same as export).
CANCEL_POLL_SECONDS = 2.0


async def run_evaluation(ctx: dict[str, Any], eval_run_id: str) -> dict[str, Any]:
    started = time.monotonic()
    run_uuid = uuid.UUID(eval_run_id)
    provider = get_provider()

    async with session_scope() as session:
        eval_run = (
            await session.execute(select(EvaluationRun).where(EvaluationRun.id == run_uuid))
        ).scalar_one_or_none()
        if eval_run is None:
            return {"status": "missing"}
        if eval_run.status != str(EvaluationStatus.QUEUED):
            return {"status": "skipped", "reason": eval_run.status}
        eval_run.status = str(EvaluationStatus.RUNNING)
        eval_run.started_at = utcnow()
        spec_payload = await _build_spec(session, eval_run)
        s3_scope = (
            scoped_credentials.evaluation_scope(
                run_uuid, checkpoint=await _checkpoint_ref(session, eval_run)
            )
            if scoped_credentials.wanted(getattr(provider, "kind", None))
            else None
        )

    # The container gets not root but temporary S3 credentials scoped only to this
    # evaluation's prefixes. If they cannot be obtained, the job is NOT STARTED.
    try:
        s3_credentials = await scoped_credentials.issue(s3_scope) if s3_scope else None
    except scoped_credentials.ScopedCredentialsError as exc:
        log.error("evaluation.s3_credentials_failed", error=str(exc))
        await _fail(run_uuid, str(exc)[:1000])
        return {"status": "failed", "stage": "credentials"}

    workspace = Path(settings.host_workspace_root) / f"eval-{run_uuid}"
    for sub in ("data", "output", "cache/hf"):
        (workspace / sub).mkdir(parents=True, exist_ok=True)
    await _materialize_dataset(spec_payload, workspace)
    (workspace / "config.json").write_text(
        json.dumps(spec_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # A cancel that arrives during preparation: the container is never started.
    if await _is_cancel_requested(run_uuid):
        await _mark_cancelled(run_uuid)
        shutil.rmtree(workspace, ignore_errors=True)
        return {"status": "cancelled"}

    template = get_template("evaluation-only")
    run_spec = RunSpec(
        job_id=run_uuid,
        run_id=run_uuid,
        template_key=template.key,
        image_ref=template.image_ref,
        entrypoint=template.entrypoint,
        config=spec_payload,
        workspace_path=str(workspace),
        job_token=create_job_token(str(run_uuid), str(run_uuid)),
        # With a session target the model is loaded in the session: the GPU is only for
        # the judge; if the judge is in a session too, the container asks for no GPU.
        gpu_required=not spec_payload.get("endpoint") or _judge_loads_locally(spec_payload),
        allow_egress=settings.allow_training_egress,
        # P8: the download token if the base model or the judge is in a gated/private repo.
        hf_access=await hf_access.for_refs(
            [
                spec_payload.get("base_model"),
                (spec_payload.get("judge") or {}).get("model_ref")
                if _judge_loads_locally(spec_payload)
                else None,
            ]
        ),
        s3_credentials=s3_credentials,
    )

    # Memory ledger (with multiple slots): memory for the model and the local judge is reserved.
    reserve_mb = admission.reservation_mb(await _memory_need_mb(spec_payload))
    try:
        # With more than one card it is placed automatically (services/gpu_devices).
        placement = await admission.reserve(
            kind=admission.EVALUATION,
            ref_id=run_uuid,
            label=f"degerlendirme {str(run_uuid)[:8]}",
            memory_mb=reserve_mb,
            should_stop=lambda: _is_cancel_requested(run_uuid),
            gpu=run_spec.gpu_required,
        )
    except admission.AdmissionCancelled:
        await _mark_cancelled(run_uuid)
        shutil.rmtree(workspace, ignore_errors=True)
        return {"status": "cancelled"}
    except admission.AdmissionImpossible as exc:
        await _fail(run_uuid, str(exc)[:1000])
        shutil.rmtree(workspace, ignore_errors=True)
        return {"status": "failed"}
    reservation_id = placement.reservation_id
    run_spec.device_index = placement.device_index
    if reservation_id is not None and run_spec.gpu_required:
        run_spec.memory_reservation_mb = reserve_mb
    try:
        try:
            launch = await provider.launch(run_spec)
        except Exception as exc:
            await _fail(run_uuid, str(exc)[:1000])
            shutil.rmtree(workspace, ignore_errors=True)
            return {"status": "failed"}
        # The container gets a live runner (workers/supervision.py): if arq cancels this
        # runner, the container is stopped and the evaluation closes.
        async with supervision.supervise(
            provider,
            launch.container_id,
            on_interrupt=supervision.record_closer(run_spec, launch.container_id),
            started=started,
            timeout_seconds=supervision.job_timeout_seconds(ctx),
        ):
            return await _run_launched(provider, launch, run_uuid, workspace)
    finally:
        await admission.release(reservation_id)


# Non-model share of the evaluation container (Python, tokenizer, data, CUDA context).
EVALUATION_BASE_MB = 2400


async def _memory_need_mb(spec_payload: dict[str, Any]) -> int:
    """Memory need of the evaluation: the larger of the model and the local judge + a base.

    The model and the judge are not held in memory at the same time (the judge is loaded
    after the model is freed). With a session target the model is in the session; if
    the judge is in a session too, the container runs only the client.
    """
    from app.models.model import BaseModelCatalog

    model_mb = 0
    if not spec_payload.get("endpoint"):
        model_mb = int(spec_payload.get("memory_required_mb") or 0)
        params = int(spec_payload.get("memory_param_count") or 0)
        if not model_mb and params:
            model_mb = round(
                params * service.BF16_BYTES_PER_PARAM / 2**20 * service.EVAL_WEIGHT_OVERHEAD
                + service.EVAL_RUNTIME_MB
            )
        if not model_mb and admission.enabled():
            # Model size unknown: do not assume small and squeeze it under a tight CUDA cap.
            return await admission.unknown_estimate_mb()
    judge_mb = 0
    judge = spec_payload.get("judge") or {}
    if judge and not judge.get("endpoint") and judge.get("model_ref"):
        async with session_scope() as session:
            row = (
                await session.execute(
                    select(BaseModelCatalog.param_count).where(
                        BaseModelCatalog.hf_id == judge["model_ref"]
                    )
                )
            ).first()
        if row is not None and row[0]:
            judge_mb = int(row[0] * 2 / 2**20 * 1.25) + 1536
    return max(model_mb, judge_mb) + EVALUATION_BASE_MB


async def _run_launched(
    provider: Any, launch: Any, run_uuid: uuid.UUID, workspace: Path
) -> dict[str, Any]:
    lines: list[str] = []
    log_task = asyncio.create_task(_collect(provider, launch.container_id, lines))
    cancel_task = asyncio.create_task(_watch_cancellation(provider, launch.container_id, run_uuid))
    try:
        outcome = await provider.wait(launch.container_id)
    finally:
        for task in (log_task, cancel_task):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    if await _is_cancel_requested(run_uuid):
        # A cancelled run closes as `cancelled`; even if the container finished before
        # the signal, partial predictions are not scored and are not left in storage.
        await _mark_cancelled(run_uuid)
        await provider.cleanup(launch.container_id)
        shutil.rmtree(workspace, ignore_errors=True)
        return {"status": "cancelled", "exit_code": outcome.exit_code}

    if outcome.exit_code != EXIT_SUCCESS:
        await _fail(
            run_uuid,
            host_oom_message(outcome) or outcome.error_message or "Degerlendirme basarisiz oldu.",
            log_lines=lines,
        )
        await provider.cleanup(launch.container_id)
        shutil.rmtree(workspace, ignore_errors=True)
        return {"status": "failed", "exit_code": outcome.exit_code}

    # If the container could not write its outputs to MinIO, upload them from the workspace.
    # `judge.json` gets the same fallback: putting a fallback on only one of the
    # sibling files would be exactly the drift seen again and again in this
    # project.
    for local_name, key, content_type in (
        ("predictions.jsonl", service.predictions_key(run_uuid), "application/x-ndjson"),
        ("judge.json", service.judge_metadata_key(run_uuid), "application/json"),
    ):
        local_path = workspace / "output" / local_name
        if local_path.exists():
            await storage.put_bytes(
                settings.s3_bucket_artifacts,
                key,
                local_path.read_bytes(),
                content_type=content_type,
            )

    async with session_scope() as session:
        eval_run = (
            await session.execute(select(EvaluationRun).where(EvaluationRun.id == run_uuid))
        ).scalar_one()
        try:
            await service.score_evaluation_run(session, eval_run)
        except Exception as exc:
            log.exception("evaluation.scoring_failed", error=str(exc))
            eval_run.status = str(EvaluationStatus.FAILED)
            eval_run.error_message = str(exc)[:1000]
            eval_run.finished_at = utcnow()

    await provider.cleanup(launch.container_id)
    shutil.rmtree(workspace, ignore_errors=True)
    return {"status": "completed"}


async def _precision(
    session: AsyncSession,
    eval_run: EvaluationRun,
    suite: EvaluationSuite,
    eval_config: dict[str, Any],
    base_model: BaseModelCatalog | None,
) -> dict[str, Any]:
    """Precision of the measurement (`service.resolve_precision`) for this node and model."""
    from app.services.inference_capacity import reserved_by_sessions_mb

    if eval_run.inference_session_id is not None:
        # Predictions from the session: the precision is the session's own (bf16, NVFP4...).
        return {"quantization": None, "reason": "session", "trained_quantization": None}
    node = await nodes.current_node(session)
    total_mb = int(
        getattr(node, "accelerator_memory_mb", None) or getattr(node, "vram_total_mb", 0) or 0
    )
    capacity_mb: int | None = None
    if total_mb:
        reserved_mb, _ = await reserved_by_sessions_mb(session, total_mb=total_mb)
        capacity_mb = max(0, total_mb - reserved_mb)
    return service.resolve_precision(
        eval_config,
        node,
        task_type=suite.task_type,
        param_count=int(base_model.param_count) if base_model and base_model.param_count else None,
        capacity_mb=capacity_mb,
        trained_quantization=await _trained_quantization(session, eval_run),
    )


async def _trained_quantization(session: AsyncSession, eval_run: EvaluationRun) -> str | None:
    """Quantization of the training that produced the measured weights (QLoRA or bf16)."""
    checkpoint_id = eval_run.checkpoint_id
    if checkpoint_id is None and eval_run.model_version_id is not None:
        version = await session.get(ModelVersion, eval_run.model_version_id)
        checkpoint_id = version.source_checkpoint_id if version is not None else None
    if checkpoint_id is None:
        return None
    checkpoint = await session.get(Checkpoint, checkpoint_id)
    run = await session.get(TrainingRun, checkpoint.run_id) if checkpoint is not None else None
    job = await session.get(TrainingJob, run.job_id) if run is not None else None
    value = (job.config_json or {}).get("quantization") if job is not None else None
    return str(value) if value else None


def _judge_loads_locally(spec_payload: dict[str, Any]) -> bool:
    """Is the judge loaded in the container (if it does not run in a session)?"""
    judge = spec_payload.get("judge") or {}
    return bool(judge) and not judge.get("endpoint")


async def _resolve_judge_model(session: AsyncSession, config: dict[str, Any]) -> str | None:
    """Runnable reference of the judge model.

    It can be chosen from the catalog (`base_model_id`) or given directly as a Hub
    id (`model_ref`). If neither is set, returns None and
    `judge.resolve` reports it as an ERROR - silently turning the judge off and
    producing a report would mean not making the measurement the user asked for.
    """
    raw = config.get("judge")
    if not isinstance(raw, dict) or not raw.get("enabled"):
        return None
    explicit = raw.get("model_ref")
    if explicit:
        return str(explicit)
    base_model_id = raw.get("base_model_id")
    if not base_model_id:
        return None
    model = (
        await session.execute(
            select(BaseModelCatalog).where(BaseModelCatalog.id == uuid.UUID(str(base_model_id)))
        )
    ).scalar_one_or_none()
    if model is None:
        raise NotFoundError("Yargic modeli katalogda bulunamadi.", code="judge_model_not_found")
    return model.local_path or model.hf_id


async def _build_spec(session: Any, eval_run: EvaluationRun) -> dict[str, Any]:
    suite = (
        await session.execute(
            select(EvaluationSuite).where(EvaluationSuite.id == eval_run.suite_id)
        )
    ).scalar_one()
    version = (
        await session.execute(
            select(DatasetVersion).where(DatasetVersion.id == suite.dataset_version_id)
        )
    ).scalar_one()
    dataset = (
        await session.execute(select(Dataset).where(Dataset.id == version.dataset_id))
    ).scalar_one()
    files = list(
        (
            await session.execute(
                select(DatasetFile).where(DatasetFile.dataset_version_id == version.id)
            )
        ).scalars()
    )

    checkpoint_prefix: str | None = None
    base_model_ref: str | None = None
    base_model_row: BaseModelCatalog | None = None
    if eval_run.model_version_id:
        model_version = (
            await session.execute(
                select(ModelVersion).where(ModelVersion.id == eval_run.model_version_id)
            )
        ).scalar_one()
        model = (
            await session.execute(
                select(FineTunedModel).where(FineTunedModel.id == model_version.fine_tuned_model_id)
            )
        ).scalar_one()
        if model.base_model_id:
            base_model = (
                await session.execute(
                    select(BaseModelCatalog).where(BaseModelCatalog.id == model.base_model_id)
                )
            ).scalar_one_or_none()
            if base_model is not None:
                base_model_ref = base_model.local_path or base_model.hf_id
                base_model_row = base_model
        if model_version.source_checkpoint_id:
            checkpoint = (
                await session.execute(
                    select(Checkpoint).where(Checkpoint.id == model_version.source_checkpoint_id)
                )
            ).scalar_one_or_none()
            checkpoint_prefix = checkpoint.s3_prefix if checkpoint else None
    elif eval_run.checkpoint_id:
        checkpoint = (
            await session.execute(select(Checkpoint).where(Checkpoint.id == eval_run.checkpoint_id))
        ).scalar_one()
        checkpoint_prefix = checkpoint.s3_prefix
        # The base model was NOT resolved ON THIS PATH.
        #
        # When evaluating through a model version the base
        # model was found (the branch above); through a checkpoint
        # it was not. A LoRA adapter on its own is NOT a
        # model; it cannot be loaded without the base model it sits on.
        # Result: the API returned 201, the job was queued and the container
        # failed with "Taban model referansi yok.".
        #
        # Seen live: the first judge run of the Phase 2 validation failed in exactly
        # this way. The same class of bug was seen in Phase 0 for
        # `resume_from_checkpoint_id` too - a fix present on one path
        # but missing on its sibling.
        #
        # Chain: checkpoint -> run -> job -> base_model_id.
        run = (
            await session.execute(select(TrainingRun).where(TrainingRun.id == checkpoint.run_id))
        ).scalar_one_or_none()
        job = (
            (
                await session.execute(select(TrainingJob).where(TrainingJob.id == run.job_id))
            ).scalar_one_or_none()
            if run is not None
            else None
        )
        if job is not None and job.base_model_id:
            base_model = (
                await session.execute(
                    select(BaseModelCatalog).where(BaseModelCatalog.id == job.base_model_id)
                )
            ).scalar_one_or_none()
            if base_model is not None:
                base_model_ref = base_model.local_path or base_model.hf_id
                base_model_row = base_model

    # Quantization is ALWAYS written explicitly (the script does not fall back to its own
    # default). The default is the served precision (bf16); 4-bit if memory is short.
    # The choice and its reason are written on the run: scoring adds it to the set
    # identity, the report shows it. The user's explicit choice is kept.
    eval_config = dict(suite.metric_config_json or {})
    # The script's run settings are written with their effective values (the script does
    # not silently fall back to its own default; config.json says what it measured with).
    eval_config.update(service.run_settings(eval_config))
    precision = await _precision(session, eval_run, suite, eval_config, base_model_row)
    eval_config["quantization"] = precision["quantization"] or service.SERVED_QUANTIZATION
    eval_run.target_json = {**(eval_run.target_json or {}), "precision": precision}

    # LLM-as-judge: when on, the judge model is written into the spec WITH ITS IDENTITY.
    # The judge is a model too; comparing scores without knowing which
    # one was used is meaningless.
    judge_session = (eval_run.target_json or {}).get(service.JUDGE_SESSION_KEY)
    judge_endpoint = None
    if judge_session:
        from app.models.inference import InferenceSession
        from app.services import inference

        judge_record = await session.get(InferenceSession, uuid.UUID(judge_session["session_id"]))
        if judge_record is None:
            raise NotFoundError("Yargic oturumu bulunamadi.", code="judge_session_not_found")
        # It may have closed while waiting in the queue: say so plainly before scoring.
        inference.require_ready(judge_record)
        judge_endpoint = {
            "base_url": inference.job_base_url(judge_record),
            "model": judge_record.served_model_name,
        }
    judge_block = judge_service.resolve(
        eval_config,
        model_ref=await _resolve_judge_model(session, eval_config),
        runtime=(
            {
                "kind": "inference_session",
                "engine": judge_session.get("engine"),
                "quantization": judge_session.get("quantization"),
                "session_id": judge_session.get("session_id"),
                "served_model_name": judge_session.get("served_model_name"),
            }
            if judge_session
            else None
        ),
    )
    if judge_block is not None and judge_endpoint is not None:
        judge_block["endpoint"] = judge_endpoint
        judge_block["concurrency"] = settings.evaluation_judge_session_concurrency

    # If the target is an inference session, predictions come from the session's endpoint;
    # the container loads no model (with the judge on, it loads only the judge model).
    endpoint = None
    if eval_run.inference_session_id is not None:
        from app.models.inference import InferenceSession
        from app.services import inference

        record = await session.get(InferenceSession, eval_run.inference_session_id)
        if record is None:
            raise NotFoundError("Cikarim oturumu bulunamadi.", code="inference_session_not_found")
        inference.require_ready(record)
        endpoint = {
            "base_url": inference.job_base_url(record),
            "model": record.served_model_name,
        }

    return {
        "eval_run_id": str(eval_run.id),
        "task_type": suite.task_type,
        "modality": suite.modality,
        "endpoint": endpoint,
        "dataset": {
            "format": dataset.dataset_format,
            "content_hash": version.content_hash,
            "split_hash": version.split_hash,
            # Single source: the same function as the section written to the evidence context.
            "eval_split": service.eval_split(suite.metric_config_json),
            "files": [{"filename": f.filename, "role": f.role, "s3_key": f.s3_key} for f in files],
        },
        "base_model": base_model_ref,
        "checkpoint_prefix": checkpoint_prefix,
        "config": eval_config,
        "judge": judge_block,
        # For the memory ledger: the memory the model needs (same computation as the
        # pre-check) and, if the precision did not give it (explicit quantization, no
        # bitsandbytes), the parameter count.
        "memory_required_mb": precision.get("required_mb"),
        "memory_param_count": (
            int(base_model_row.param_count)
            if base_model_row is not None and base_model_row.param_count
            else None
        ),
        "predictions_key": service.predictions_key(eval_run.id),
        # Deriving the path in the container by string replacement meant both sides
        # repeating the same rule without knowing about each other. The key is
        # sent EXPLICITLY, so the backend is the single source of truth.
        "judge_metadata_key": service.judge_metadata_key(eval_run.id),
        "artifact_bucket": settings.s3_bucket_artifacts,
        "output_dir": "/workspace/output",
        "data_dir": "/workspace/data",
    }


async def _checkpoint_ref(
    session: AsyncSession, eval_run: EvaluationRun
) -> scoped_credentials.CheckpointRef | None:
    """The measured checkpoint and the run it BELONGS TO (same selection order as `_build_spec`)."""
    checkpoint_id = eval_run.checkpoint_id
    if eval_run.model_version_id:
        version = await session.get(ModelVersion, eval_run.model_version_id)
        checkpoint_id = version.source_checkpoint_id if version is not None else None
    if checkpoint_id is None:
        return None
    checkpoint = await session.get(Checkpoint, checkpoint_id)
    if checkpoint is None:
        return None
    return scoped_credentials.CheckpointRef(checkpoint.s3_prefix, checkpoint.run_id)


async def _materialize_dataset(spec: dict[str, Any], workspace: Path) -> None:
    for file_meta in spec["dataset"]["files"]:
        content = await storage.get_bytes(settings.s3_bucket_datasets, file_meta["s3_key"])
        (workspace / "data" / file_meta["filename"]).write_bytes(content)


async def _is_cancel_requested(eval_run_id: uuid.UUID) -> bool:
    async with session_scope() as session:
        eval_run = await session.get(EvaluationRun, eval_run_id)
        return eval_run is not None and eval_run.cancel_requested_at is not None


async def _watch_cancellation(provider: Any, container_id: str, eval_run_id: uuid.UUID) -> None:
    """Watches for a cancel request; on one, stops the container (SIGTERM, then SIGKILL)."""
    while True:
        await asyncio.sleep(CANCEL_POLL_SECONDS)
        if await _is_cancel_requested(eval_run_id):
            log.info("evaluation.cancel_requested", eval_run_id=str(eval_run_id))
            await provider.cancel(
                container_id, grace_seconds=settings.job_container_stop_grace_seconds
            )
            return


async def _mark_cancelled(eval_run_id: uuid.UUID) -> None:
    """Closes the cancelled run and deletes its partial outputs (predictions, judge)."""
    with contextlib.suppress(Exception):
        await storage.delete_prefix(settings.s3_bucket_artifacts, f"evaluations/{eval_run_id}/")
    async with session_scope() as session:
        eval_run = await session.get(EvaluationRun, eval_run_id)
        if eval_run is not None:
            service.mark_cancelled(eval_run)


async def _collect(provider: Any, container_id: str, sink: list[str]) -> None:
    try:
        async for line in provider.stream_logs(container_id):
            sink.append(line)
    except asyncio.CancelledError:
        raise
    except Exception:
        return


# The container's last output in a failed evaluation. The collected lines used to be
# written NOWHERE: the user saw nothing but "Degerlendirme basarisiz oldu",
# and the workspace was deleted too. That is why the error could not
# be diagnosed.
FAILURE_LOG_LINES = 40
FAILURE_LOG_CHARS = 4000


def _failure_detail(message: str, log_lines: list[str] | None) -> str:
    if not log_lines:
        return message
    tail = "\n".join(line.rstrip() for line in log_lines[-FAILURE_LOG_LINES:])
    if len(tail) > FAILURE_LOG_CHARS:
        tail = "...\n" + tail[-FAILURE_LOG_CHARS:]
    return f"{message}\n\n--- son cikti ---\n{tail}"


async def _fail(eval_run_id: uuid.UUID, message: str, log_lines: list[str] | None = None) -> None:
    async with session_scope() as session:
        eval_run = (
            await session.execute(select(EvaluationRun).where(EvaluationRun.id == eval_run_id))
        ).scalar_one()
        if eval_run.cancel_requested_at is not None:
            # Cancellation was requested (e.g. during startup): the result is `cancelled`.
            service.mark_cancelled(eval_run)
            return
        eval_run.status = str(EvaluationStatus.FAILED)
        eval_run.error_message = _failure_detail(message, log_lines)
        eval_run.finished_at = utcnow()
