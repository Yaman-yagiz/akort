"""Export job runner (Section 9).

Export runs in a container using the export images on the allowlist.
CPU-heavy targets are processed on the `cpu` queue; merge/vLLM steps that need VRAM
on the `gpu` queue.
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

from app.compute import get_provider
from app.compute.base import EXIT_SUCCESS, RunOutcome, RunSpec, is_host_oom
from app.core.config import settings
from app.core.errors import AppError
from app.core.logging import get_logger, job_id_var
from app.core.security import create_job_token
from app.db.base import utcnow
from app.db.session import session_scope
from app.models.enums import ExportStatus, ExportTarget, JobErrorCode
from app.models.outputs import ExportJob
from app.services import admission, hf_access, model_card, scoped_credentials, storage
from app.services import exports as export_service
from app.services.retention import EXTERNAL_BUCKET, export_output_prefix
from app.workers import supervision

log = get_logger(__name__)

# Poll interval for a cancel request (seconds). Same as the training runner.
CANCEL_POLL_SECONDS = 2.0

# The provider's exit code messages were written for training ("Training exited
# with a runtime error"); an export user needs export wording.
EXPORT_ERROR_MESSAGES = {
    "runtime": "Export exited with a runtime error. See the log for details.",
    "oom": "Memory ran out during the export (OOM).",
    "cancelled": "Export was cancelled by the user.",
}
# The container went over its memory limit (OOMKilled): the sentence names the limit and
# the settings that set it, so the fix does not have to be found in the guide first.
EXPORT_HOST_OOM_MESSAGE = (
    "Memory ran out during the export: it went over its {limit_mb} MB limit. Free memory "
    "on the machine or raise the limit (TRAINING_JOB_MEMORY_HEADROOM_MB, "
    "TRAINING_JOB_MEMORY_LIMIT_MB)."
)


def export_failure_message(outcome: RunOutcome) -> str:
    code = outcome.error_code or ""
    limit = (outcome.detail or {}).get("memory_limit_mb") if is_host_oom(outcome) else None
    if code == "oom" and limit:
        return EXPORT_HOST_OOM_MESSAGE.format(limit_mb=int(limit))
    if code in EXPORT_ERROR_MESSAGES:
        return EXPORT_ERROR_MESSAGES[code]
    return outcome.error_message or "Export failed."


def directory_artifact_size(artifact: dict[str, Any]) -> int | None:
    """Real total size of a directory artifact; None if it is a single file.

    For directory artifacts `s3_key` points to the MANIFEST, not the payload.
    Measured with HEAD, it gives the size of a manifest file of a few KB, and a
    100 MB export shows as "2.5 KB" in the UI. `file_count` reveals that it is a
    directory; in that case the total reported by the export script is
    used.
    """
    if not artifact.get("file_count"):
        return None
    return int(artifact.get("size_bytes", 0))


def is_external(artifact: dict[str, Any]) -> bool:
    """Output with no counterpart in the object store (e.g. a Hugging Face Hub publish)."""
    return not artifact.get("s3_key")


def external_record(artifact: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Artifact fields for recording an external publish.

    For a Hub publish the container writes `s3_key: None, bucket: None`: the files
    are not copied to MinIO. Since the columns are NOT NULL, the record used to
    fail with IntegrityError, the job stayed `running`, and the repo/commit address of
    the IRREVERSIBLE external publish was never recorded. The publish address is
    written as the key and `external` as the bucket; download does not offer this
    record and delete does not look for objects.
    """
    repo_id = artifact.get("repo_id")
    locator = (
        artifact.get("commit_url")
        or artifact.get("repo_url")
        or (f"hf://{repo_id}" if repo_id else f"external://{artifact.get('name', 'artifact')}")
    )
    files = artifact.get("files") or []
    return {
        "name": str(artifact.get("name") or "external"),
        "s3_key": str(locator)[:600],
        "bucket": EXTERNAL_BUCKET,
        "size_bytes": int(artifact.get("size_bytes") or 0),
        "sha256": artifact.get("sha256"),
        "artifact_type": str(artifact.get("type") or "external"),
        "metadata": {
            "external": True,
            "repo_id": repo_id,
            "repo_url": artifact.get("repo_url"),
            "commit_url": artifact.get("commit_url"),
            "pr_url": artifact.get("pr_url"),
            "private": artifact.get("private"),
            "source": artifact.get("source"),
            "file_count": artifact.get("file_count") or len(files),
            "files": [f.get("name") for f in files if isinstance(f, dict)][:200],
            "produced_in_seconds": artifact.get("duration_seconds"),
            "source_run_id": result.get("source_run_id"),
        },
    }


def export_s3_scope(export_id: uuid.UUID, spec: dict[str, Any]) -> scoped_credentials.S3Scope:
    """S3 scope of the export container: from the prefixes `build_export_spec` writes.

    The scope is built from the SAME dict as the config.json the container reads;
    if the two diverged, permissions would end up either missing or excessive.
    """
    checkpoint = spec.get("checkpoint") or {}
    return scoped_credentials.export_scope(
        export_id,
        output_prefix=str(spec["output_prefix"]),
        checkpoint=(
            scoped_credentials.CheckpointRef(
                str(checkpoint["s3_prefix"]), str(spec.get("source_run_id") or "")
            )
            if checkpoint.get("s3_prefix")
            else None
        ),
        source_prefix=spec.get("source_prefix"),
    )


async def _is_cancel_requested(export_id: uuid.UUID) -> bool:
    async with session_scope() as session:
        job = (
            await session.execute(select(ExportJob).where(ExportJob.id == export_id))
        ).scalar_one_or_none()
        return job is not None and job.cancel_requested_at is not None


async def _watch_cancellation(provider: Any, container_id: str, export_id: uuid.UUID) -> None:
    """Watches for a cancel request; stops the container when it arrives.

    `cancel` used to only set a flag: the runner never looked at it, and a
    running export ran to the end and became `completed`.
    """
    try:
        while True:
            await asyncio.sleep(CANCEL_POLL_SECONDS)
            if await _is_cancel_requested(export_id):
                log.info("export.cancel_requested", export_id=str(export_id))
                await provider.cancel(
                    container_id, grace_seconds=settings.job_container_stop_grace_seconds
                )
                return
    except asyncio.CancelledError:
        raise


async def _mark_cancelled(export_id: uuid.UUID, *, log_tail: str | None = None) -> None:
    """Deletes the partial outputs of a cancelled export and closes its status."""
    async with session_scope() as session:
        job = (
            await session.execute(select(ExportJob).where(ExportJob.id == export_id))
        ).scalar_one()
        with contextlib.suppress(Exception):
            await storage.delete_prefix(settings.s3_bucket_exports, export_output_prefix(job))
        job.status = str(ExportStatus.CANCELLED)
        job.stage = "cancelled"
        job.error_code = "cancelled"
        job.error_message = EXPORT_ERROR_MESSAGES["cancelled"]
        job.finished_at = utcnow()
        if log_tail:
            job.log_tail = log_tail


async def run_export_job(ctx: dict[str, Any], export_id: str) -> dict[str, Any]:
    started = time.monotonic()
    export_uuid = uuid.UUID(export_id)
    job_id_var.set(export_id)
    provider = get_provider()

    async with session_scope() as session:
        job = (
            await session.execute(select(ExportJob).where(ExportJob.id == export_uuid))
        ).scalar_one_or_none()
        if job is None:
            return {"status": "missing"}
        if job.cancel_requested_at is not None or job.status != str(ExportStatus.QUEUED):
            return {"status": "skipped", "reason": job.status}
        job.status = str(ExportStatus.PREPARING)
        job.stage = "preparing"
        job.started_at = utcnow()
        spec_payload = await export_service.build_export_spec(session, job)
        target = ExportTarget(job.target)
        requires_gpu = job.requires_gpu

    # A cancel that arrives during preparation: the container is never started.
    if await _is_cancel_requested(export_uuid):
        await _mark_cancelled(export_uuid)
        return {"status": "cancelled"}

    # The container gets not root but temporary S3 credentials scoped only to this
    # export's prefixes. If they cannot be obtained, the job is NOT STARTED.
    try:
        s3_credentials = (
            await scoped_credentials.issue(export_s3_scope(export_uuid, spec_payload))
            if scoped_credentials.wanted(getattr(provider, "kind", None))
            else None
        )
    except scoped_credentials.ScopedCredentialsError as exc:
        log.error("export.s3_credentials_failed", error=str(exc))
        await _fail(export_uuid, str(JobErrorCode.INFRASTRUCTURE), str(exc)[:1000])
        return {"status": "failed", "stage": "credentials"}

    workspace = Path(settings.host_workspace_root) / f"export-{export_uuid}"
    for sub in ("output", "cache/hf", "input"):
        (workspace / sub).mkdir(parents=True, exist_ok=True)
    # GGUF imatrix / evaluation text: read from the dataset and written to the
    # workspace (the container has no S3 access to datasets).
    try:
        async with session_scope() as session:
            inputs = await export_service.stage_text_sources(
                session, spec_payload.get("config") or {}, workspace / "input"
            )
    except AppError as exc:
        await _fail(export_uuid, exc.code, exc.message[:1000])
        shutil.rmtree(workspace, ignore_errors=True)
        return {"status": "failed", "stage": "inputs"}
    if inputs:
        spec_payload["inputs"] = inputs
    (workspace / "config.json").write_text(
        json.dumps(spec_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    run_spec = RunSpec(
        job_id=export_uuid,
        run_id=export_uuid,
        template_key=export_service.export_template_key(target),
        image_ref=export_service.EXPORT_IMAGES[target],
        entrypoint="python -u /app/export.py",
        config=spec_payload,
        env=export_service.export_environment(target),
        workspace_path=str(workspace),
        job_token=create_job_token(str(export_uuid), str(export_uuid)),
        gpu_required=requires_gpu,
        # An HF Hub publish reaches the internet by definition; other targets
        # follow ALLOW_TRAINING_EGRESS (if off, the base model comes from the cache).
        allow_egress=target == ExportTarget.HF_HUB or settings.allow_training_egress,
        # P8: a Hub publish gets the PUBLISH token (this job only); other targets
        # get the download token if the base model is gated/private.
        hf_access=(
            hf_access.PUBLISH
            if target == ExportTarget.HF_HUB
            else await hf_access.for_refs([(spec_payload.get("base_model") or {}).get("hf_id")])
        ),
        s3_credentials=s3_credentials,
    )

    # Memory ledger (with multiple slots): memory for merging and validation is reserved.
    need_mb = export_memory_need_mb(target, spec_payload, requires_gpu=requires_gpu)
    try:
        # With more than one card it is placed automatically (services/gpu_devices).
        placement = await admission.reserve(
            kind=admission.EXPORT,
            ref_id=export_uuid,
            label=f"export {target}",
            memory_mb=admission.reservation_mb(need_mb),
            should_stop=lambda: _is_cancel_requested(export_uuid),
            gpu=requires_gpu,
        )
    except admission.AdmissionCancelled:
        await _mark_cancelled(export_uuid)
        shutil.rmtree(workspace, ignore_errors=True)
        return {"status": "cancelled"}
    except admission.AdmissionImpossible as exc:
        await _fail(export_uuid, "memory_budget", str(exc)[:1000])
        shutil.rmtree(workspace, ignore_errors=True)
        return {"status": "failed"}
    reservation_id = placement.reservation_id
    run_spec.device_index = placement.device_index
    if reservation_id is not None and requires_gpu:
        run_spec.memory_reservation_mb = admission.reservation_mb(need_mb)
    try:
        try:
            launch = await provider.launch(run_spec)
        except Exception as exc:
            log.exception("export.launch_failed", error=str(exc))
            await _fail(export_uuid, "launch_failed", str(exc)[:1000])
            shutil.rmtree(workspace, ignore_errors=True)
            return {"status": "failed"}
        # The container gets a live runner (workers/supervision.py): if arq cancels this
        # runner, the container is stopped and the job closes with the reason.
        async with supervision.supervise(
            provider,
            launch.container_id,
            on_interrupt=supervision.record_closer(run_spec, launch.container_id),
            started=started,
            timeout_seconds=supervision.job_timeout_seconds(ctx),
        ):
            return await _run_launched(provider, launch, export_uuid, export_id, workspace)
    finally:
        await admission.release(reservation_id)


# Share of exports whose target is a small file operation (adapter, package, Hub).
SMALL_EXPORT_MB = 2048


def export_memory_need_mb(target: Any, spec_payload: dict[str, Any], *, requires_gpu: bool) -> int:
    """Memory need of the export (MB).

    GPU targets (merged model, vllm-ready) load the base model in bf16 and merge the
    adapter; vllm-ready then loads and validates it with vLLM. GGUF and Ollama merge
    and convert on the CPU (~3x the weights); that cannot exceed its own cgroup limit
    (TRAINING_CPU_JOB_MEMORY_LIMIT_MB), and the reservation does not exceed it either.
    """
    params = int(((spec_payload.get("base_model") or {}).get("param_count")) or 0)
    weights_mb = int(params * 2 / 2**20)
    if requires_gpu:
        return weights_mb * 2 + 4096 if weights_mb else 16384
    # The Ollama package also goes through the same GGUF conversion (same image, `gguf_export`).
    if target in {ExportTarget.GGUF, ExportTarget.OLLAMA_MODELFILE}:
        # Converting a base model (no training) involves no merge: the converter reads
        # the tensors one by one, and the llama.cpp tools open the weights once (mmap).
        # The 3x (merge) estimate would never have started a 27B on the Spark (154 GB).
        factor = 1 if spec_payload.get("source") == "base_model" else 3
        need = max(4096, weights_mb * factor) if weights_mb else 16384
        limit = int(settings.training_cpu_job_memory_limit_mb)
        return min(need, limit) if limit > 0 else need
    return SMALL_EXPORT_MB


async def _run_launched(
    provider: Any,
    launch: Any,
    export_uuid: uuid.UUID,
    export_id: str,
    workspace: Path,
) -> dict[str, Any]:
    async with session_scope() as session:
        job = (
            await session.execute(select(ExportJob).where(ExportJob.id == export_uuid))
        ).scalar_one()
        job.status = str(ExportStatus.RUNNING)
        job.stage = "running"

    log_lines: list[str] = []
    log_task = asyncio.create_task(_collect_logs(provider, launch.container_id, log_lines))
    cancel_task = asyncio.create_task(
        _watch_cancellation(provider, launch.container_id, export_uuid)
    )
    try:
        outcome = await provider.wait(launch.container_id)
    finally:
        for task in (log_task, cancel_task):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    tail = "\n".join(log_lines[-200:])
    if await _is_cancel_requested(export_uuid):
        # If the user cancelled, the result is `cancelled`; even if the container
        # finished before the cancel signal arrived, partial/unwanted outputs are
        # not left in the object store.
        await _mark_cancelled(export_uuid, log_tail=tail)
        await provider.cleanup(launch.container_id)
        shutil.rmtree(workspace, ignore_errors=True)
        return {"status": "cancelled", "exit_code": outcome.exit_code}

    if outcome.exit_code != EXIT_SUCCESS:
        await _fail(
            export_uuid,
            outcome.error_code or "export_failed",
            export_failure_message(outcome),
            log_tail=tail,
        )
        await provider.cleanup(launch.container_id)
        shutil.rmtree(workspace, ignore_errors=True)
        return {"status": "failed", "exit_code": outcome.exit_code}

    result_path = workspace / "output" / "result.json"
    result: dict[str, Any] = {}
    if result_path.exists():
        with contextlib.suppress(Exception):
            result = json.loads(result_path.read_text(encoding="utf-8"))

    async with session_scope() as session:
        job = (
            await session.execute(select(ExportJob).where(ExportJob.id == export_uuid))
        ).scalar_one()
        job.tool_versions_json = result.get("tool_versions", {})
        # GGUF quality measurement (KLD, perplexity, same-token rate) and imatrix summary.
        job.quality_json = result.get("quality") or {}
        for artifact in result.get("artifacts", []):
            if is_external(artifact):
                await export_service.register_artifact(
                    session, job, **external_record(artifact, result)
                )
                continue
            bucket = artifact.get("bucket") or settings.s3_bucket_exports
            directory_size = directory_artifact_size(artifact)
            if directory_size is not None:
                size = directory_size
            else:
                head = await storage.head_object(bucket, artifact["s3_key"])
                size = (
                    int(head.get("ContentLength", 0))
                    if head
                    else int(artifact.get("size_bytes", 0))
                )
            await export_service.register_artifact(
                session,
                job,
                name=artifact.get("name") or artifact["s3_key"].rsplit("/", 1)[-1],
                s3_key=artifact["s3_key"],
                bucket=bucket,
                size_bytes=size,
                sha256=artifact.get("sha256"),
                artifact_type=artifact.get("type", "merged-model"),
                metadata={
                    "quantization": artifact.get("quantization"),
                    "produced_in_seconds": artifact.get("duration_seconds"),
                    "source_run_id": result.get("source_run_id"),
                    "file_count": artifact.get("file_count"),
                },
            )
        job.status = str(ExportStatus.COMPLETED)
        job.stage = "completed"
        job.progress_percent = 100.0
        job.finished_at = utcnow()
        job.duration_seconds = int(
            (job.finished_at - (job.started_at or job.finished_at)).total_seconds()
        )
        job.log_tail = tail

        # The model card belongs to a version; an export from a base model (no training)
        # has no version.
        if job.model_version_id is not None:
            from app.services.registry import get_version

            version = await get_version(session, job.model_version_id)
            await model_card.get_or_create_card(session, version)

    await provider.cleanup(launch.container_id)
    shutil.rmtree(workspace, ignore_errors=True)
    log.info("export.completed", export_id=export_id, artifacts=len(result.get("artifacts", [])))
    return {"status": "completed", "artifacts": len(result.get("artifacts", []))}


async def _collect_logs(provider: Any, container_id: str, sink: list[str]) -> None:
    try:
        async for line in provider.stream_logs(container_id):
            sink.append(line)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.warning("export.log_stream_failed", error=str(exc))


async def _fail(
    export_id: uuid.UUID, code: str, message: str, *, log_tail: str | None = None
) -> None:
    async with session_scope() as session:
        job = (
            await session.execute(select(ExportJob).where(ExportJob.id == export_id))
        ).scalar_one()
        job.status = str(ExportStatus.FAILED)
        job.error_code = code[:40]
        job.error_message = message
        job.finished_at = utcnow()
        if log_tail:
            job.log_tail = log_tail
