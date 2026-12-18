"""Inference session: starts the engine, waits until it is ready, keeps it alive, stops it.

Lifecycle (services/inference.py):

  queued -> starting -> ready -> stopping -> stopped
                 \\-> failed (could not start / never became ready / closed while running)

- `start_inference_session` (GPU queue): starts the engine and waits until the health
  endpoint answers. Meanwhile it holds the job's lease itself; once ready it HANDS
  the lease OVER to `keep_inference_sessions` and returns. The session does not lock
  the GPU lane; it holds its share of memory (`memory_fraction`).
- `keep_inference_sessions` (CPU worker, 30 s): renews the lease of ready sessions,
  stops those that expired or were asked to stop, marks a closed engine
  `failed` and updates the log tail. Without this cron (the CPU worker
  crashed) the lease expires and the orphaned job cleaner stops the engine.
- `stop_inference_session` (CPU queue): immediately when the user stops it.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import socket
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import select

from app.compute import get_provider
from app.compute.base import ComputeProvider, RunSpec, Workload
from app.core.config import settings
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.session import session_scope
from app.models.inference import InferenceSession
from app.schemas.inference import SessionConfig
from app.services import hf_access, inference_engines, scoped_credentials
from app.services import inference as service
from app.workers import supervision

log = get_logger(__name__)

ENTRYPOINT = "python -u /app/inference/serve.py"
# Embedding/reranking: in the rag-index image (the same library as indexing).
POOLING_ENTRYPOINT = "python -u /app/serve_pooling.py"
POOLING_IMAGE = "akort/rag-index:1"
HEALTH_POLL_SECONDS = 3.0
LOG_REFRESH_POLLS = 5
LOG_TAIL_LINES = 200
STOP_GRACE_SECONDS = 20
# Marker between the error summary and the engine output (services/failure_text.OUTPUT_MARKERS).
OUTPUT_MARKER = "\n\n--- last output ---\n"

# Stored summary sentences (defined in services/failure_text; the UI has two languages).
LAUNCH_FAILED = "The inference engine could not be started: "
STARTUP_TIMEOUT = "The inference engine was not ready within {seconds} s and was stopped."
EXITED = "The inference engine exited before it was ready. See the engine output for details."
CRASHED = "The inference engine exited while running. See the engine output for details."

STOP_USER = "user"
STOP_EXPIRED = "ttl_expired"


class _StartFailed(Exception):
    """The engine did not become ready; the record was closed, the container stopped."""


def _free_port() -> int:
    """A free port on the host (local-process). Only 127.0.0.1."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def workspace_for(session_id: uuid.UUID | str) -> Path:
    return Path(settings.host_workspace_root) / f"inference-{session_id}"


def _with_output(message: str, tail: str) -> str:
    tail = tail.strip()
    return f"{message}{OUTPUT_MARKER}{tail[-6000:]}" if tail else message


async def _workload(provider: ComputeProvider, handle: str | None) -> Workload | bool | None:
    """Engine job record; None if absent. True if the provider is unreachable (no verdict)."""
    if not handle:
        return None
    try:
        workloads = await provider.list_workloads()
    except Exception as exc:  # provider unreachable: no verdict is made
        log.warning("inference.list_failed", error=str(exc))
        return True
    return next((w for w in workloads if w.handle == handle), None)


async def _alive(provider: ComputeProvider, handle: str | None) -> bool:
    found = await _workload(provider, handle)
    if found is True:
        return True
    return isinstance(found, Workload) and found.running


async def _child_oom(provider: ComputeProvider, handle: str | None) -> str | None:
    """Was a process killed at the cgroup limit while the container is up? If so, the sentence.

    When the engine's helper process (TensorRT-LLM's MPI worker) dies, the main process
    stays up and the health endpoint never answers; waiting only uses up the start
    timeout.
    """
    from app.compute.base import HOST_OOM_LIMIT_MESSAGE, HOST_OOM_MESSAGE

    found = await _workload(provider, handle)
    if not isinstance(found, Workload) or not found.running or not found.oom_killed:
        return None
    if found.memory_limit_mb:
        return HOST_OOM_LIMIT_MESSAGE.format(limit_mb=found.memory_limit_mb)
    return HOST_OOM_MESSAGE


async def _host_oom_message(provider: ComputeProvider, handle: str) -> str | None:
    """Sentence to record if the stopped container was OOMKilled; None if not or unreadable."""
    from app.compute.base import host_oom_message

    try:
        async with asyncio.timeout(10):
            outcome = await provider.wait(handle)
    except Exception as exc:  # unreadable: the generic "closed" sentence stays
        log.warning("inference.exit_state_failed", error=str(exc)[:200])
        return None
    return host_oom_message(outcome)


async def _healthy(client: httpx.AsyncClient, base_url: str) -> bool:
    try:
        response = await client.get(f"{base_url}/health")
    except httpx.HTTPError:
        return False
    return response.status_code == 200


async def _update(session_id: uuid.UUID, **fields: Any) -> None:
    async with session_scope() as session:
        record = await session.get(InferenceSession, session_id)
        if record is None:
            return
        for key, value in fields.items():
            setattr(record, key, value)


async def _fail(session_id: uuid.UUID, code: str, message: str, *, tail: str = "") -> None:
    await _update(
        session_id,
        status=service.FAILED,
        error_code=code,
        error_message=message,
        log_tail=tail[-20000:] or None,
        stopped_at=utcnow(),
    )


async def _credentials(
    provider: ComputeProvider, session_id: uuid.UUID, source: dict[str, Any]
) -> Any:
    if not scoped_credentials.wanted(getattr(provider, "kind", None)):
        return None
    merged = merged_weights(source)
    checkpoint = None
    if source.get("checkpoint_prefix") and merged is None:
        checkpoint = scoped_credentials.CheckpointRef(
            str(source["checkpoint_prefix"]), str(source.get("checkpoint_run_id") or "")
        )
    return await scoped_credentials.issue(
        scoped_credentials.inference_scope(
            session_id, checkpoint=checkpoint, merged_prefix=merged[0] if merged else None
        )
    )


def merged_weights(source: dict[str, Any]) -> tuple[str, str] | None:
    """(prefix, bucket) if served from a merged export; otherwise None."""
    if source.get("weights") != "merged" or not source.get("merged_prefix"):
        return None
    bucket = source.get("merged_bucket") or settings.s3_bucket_exports
    return str(source["merged_prefix"]), str(bucket)


# --- Start -------------------------------------------------------------------------


async def start_inference_session(ctx: dict[str, Any], session_id: str) -> dict[str, Any]:
    supervision.start_clock(ctx)
    session_uuid = uuid.UUID(session_id)
    provider = get_provider()

    async with session_scope() as session:
        record = await session.get(InferenceSession, session_uuid)
        if record is None:
            return {"status": "missing"}
        if record.status != service.QUEUED:
            return {"status": "skipped", "reason": record.status}
        if record.stop_requested_at is not None:
            record.status = service.STOPPED
            record.error_code = STOP_USER
            record.stopped_at = utcnow()
            return {"status": "stopped_before_start"}
        record.status = service.STARTING
        record.started_at = utcnow()
        local = record.provider_kind == "local-process"
        record.endpoint_port = _free_port() if local else service.CONTAINER_PORT
        engine = record.engine
        # The session's card (services/gpu_devices); the container sees only that one.
        device_index = record.device_index
        source = dict(record.source_json or {})
        config = SessionConfig.model_validate(record.config_json or {})
        merged = merged_weights(source)
        decision = dict(source.get("engine_decision") or {})
        payload = {
            "session_id": session_id,
            "engine": engine,
            "served_model_name": record.served_model_name,
            "base_model_ref": source.get("base_model_ref"),
            # Weights to download: the merged export's directory (full
            # model, no LoRA) or the version's checkpoint.
            "checkpoint_prefix": merged[0] if merged else source.get("checkpoint_prefix"),
            "weights_bucket": merged[1] if merged else settings.s3_bucket_artifacts,
            # An engine on the host listens only on this machine; an engine in a
            # container on its own network (NO published port).
            "host": "127.0.0.1" if local else "0.0.0.0",
            "port": record.endpoint_port,
            "max_model_len": config.max_model_len,
            "dtype": config.dtype,
            "trust_remote_code": config.trust_remote_code,
            "vllm_args": service.vllm_args(config) if engine == inference_engines.VLLM else [],
            # vLLM's KV cache on unified memory (bytes); the container does not measure.
            "kv_cache_bytes": decision.get("kv_cache_bytes")
            if engine == inference_engines.VLLM
            else None,
            # TensorRT-LLM: command-line flags and LLM API settings (YAML).
            **(
                {
                    "host_memory_min_mb": inference_engines.trtllm_host_mb(source, config),
                    "trtllm_args": service.trtllm_args(config),
                    "trtllm_options": service.trtllm_options(
                        config, kv_cache_max_tokens=decision.get("kv_cache_max_tokens")
                    ),
                }
                if engine == inference_engines.TRTLLM
                else {}
            ),
            "pooling_mode": source.get("pooling_mode"),
            "artifact_bucket": settings.s3_bucket_artifacts,
            # llama.cpp (GGUF): `llama-server` flags; path to the binary on the host.
            **(
                {
                    "llamacpp_args": service.llamacpp_args(config),
                    "llama_server_bin": settings.llama_server_bin if local else "",
                }
                if engine == inference_engines.LLAMACPP
                else {}
            ),
        }

    workspace = workspace_for(session_uuid)
    await asyncio.to_thread(workspace.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(
        (workspace / "config.json").write_text, json.dumps(payload, indent=2), "utf-8"
    )
    try:
        credentials = await _credentials(provider, session_uuid, source)
    except scoped_credentials.ScopedCredentialsError as exc:
        await _fail(session_uuid, "infrastructure", str(exc)[:2000])
        await asyncio.to_thread(shutil.rmtree, workspace, True)
        return {"status": "failed", "stage": "credentials"}

    spec = RunSpec(
        job_id=session_uuid,
        run_id=session_uuid,
        template_key=f"inference-{engine}",
        image_ref=POOLING_IMAGE
        if engine == service.POOLING_ENGINE
        else inference_engines.engine_image(engine),
        entrypoint=POOLING_ENTRYPOINT if engine == service.POOLING_ENGINE else ENTRYPOINT,
        config=payload,
        workspace_path=str(workspace),
        job_token="",
        reports_events=False,
        # The embedding model is fast on the GPU (NVIDIA); on a Mac the host process uses MPS.
        gpu_required=engine
        in {
            *inference_engines.GENERATION_ENGINES,
            service.POOLING_ENGINE,
            inference_engines.LLAMACPP,
        },
        allow_egress=settings.allow_training_egress,
        # P8: the download token if the session's base model is in a gated/private repo.
        # A merged model downloads from the platform's storage; no Hub needed.
        hf_access=await hf_access.for_refs([] if merged else [source.get("base_model_ref")]),
        s3_credentials=credentials,
        log_file=str(workspace / "engine.log") if payload["host"] == "127.0.0.1" else None,
        device_index=device_index,
    )
    try:
        launch = await provider.launch(spec)
    except Exception as exc:
        log.exception("inference.launch_failed", session=session_id, error=str(exc))
        await _fail(session_uuid, "launch_failed", f"{LAUNCH_FAILED}{exc}"[:2000])
        await asyncio.to_thread(shutil.rmtree, workspace, True)
        return {"status": "failed", "stage": "launch"}
    await _update(session_uuid, container_id=launch.container_id)

    started = time.monotonic()
    try:
        # The lease stays here while this task lasts; once ready it is handed to the cron.
        async with supervision.supervise(
            provider,
            launch.container_id,
            on_interrupt=supervision.record_closer(spec, launch.container_id),
            handover=True,
            expected=(_StartFailed,),
        ):
            result = await _wait_until_ready(provider, session_uuid, launch.container_id)
    except _StartFailed as exc:
        await asyncio.to_thread(shutil.rmtree, workspace, True)
        return {"status": "failed", "reason": str(exc)}

    tail = await provider.tail_logs(launch.container_id, lines=LOG_TAIL_LINES)
    if result == "stop":
        await provider.terminate(launch.container_id, grace_seconds=STOP_GRACE_SECONDS)
        await supervision.release_lease(launch.container_id)
        await _update(
            session_uuid,
            status=service.STOPPED,
            error_code=STOP_USER,
            stopped_at=utcnow(),
            log_tail=tail or None,
        )
        await asyncio.to_thread(shutil.rmtree, workspace, True)
        return {"status": "stopped"}

    async with session_scope() as session:
        record = await session.get(InferenceSession, session_uuid)
        if record is not None:
            record.status = service.READY
            record.ready_at = utcnow()
            record.expires_at = service.expires_after_ready(record)
            record.load_seconds = round(time.monotonic() - started, 1)
            record.log_tail = tail or None
    log.info("inference.ready", session=session_id, seconds=round(time.monotonic() - started, 1))
    return {"status": "ready"}


async def _wait_until_ready(provider: ComputeProvider, session_uuid: uuid.UUID, handle: str) -> str:
    """'ready' or 'stop'. If not ready, closes the record and raises `_StartFailed`."""
    deadline = time.monotonic() + settings.inference_startup_timeout_seconds
    polls = 0
    async with session_scope() as session:
        record = await session.get(InferenceSession, session_uuid)
        base_url = service.job_base_url(record) if record is not None else ""
    async with httpx.AsyncClient(timeout=5.0) as client:
        while True:
            if await _healthy(client, base_url):
                return "ready"
            async with session_scope() as session:
                record = await session.get(InferenceSession, session_uuid)
                if record is None or record.stop_requested_at is not None:
                    return "stop"
            child_oom = await _child_oom(provider, handle)
            if child_oom is not None:
                tail = await provider.tail_logs(handle, lines=LOG_TAIL_LINES)
                await provider.terminate(handle, grace_seconds=0)
                await _fail(session_uuid, "host_oom", _with_output(child_oom, tail), tail=tail)
                raise _StartFailed("host_oom")
            if not await _alive(provider, handle):
                tail = await provider.tail_logs(handle, lines=LOG_TAIL_LINES)
                # Was the container killed at the host RAM limit (OOMKilled)? The output
                # does not say so; it just stops.
                host_oom = await _host_oom_message(provider, handle)
                await provider.terminate(handle, grace_seconds=0)
                if host_oom is not None:
                    await _fail(session_uuid, "host_oom", _with_output(host_oom, tail), tail=tail)
                    raise _StartFailed("host_oom")
                await _fail(session_uuid, "exited", _with_output(EXITED, tail), tail=tail)
                raise _StartFailed("exited")
            if time.monotonic() > deadline:
                tail = await provider.tail_logs(handle, lines=LOG_TAIL_LINES)
                await provider.terminate(handle, grace_seconds=STOP_GRACE_SECONDS)
                seconds = settings.inference_startup_timeout_seconds
                await _fail(
                    session_uuid,
                    "startup_timeout",
                    _with_output(STARTUP_TIMEOUT.format(seconds=seconds), tail),
                    tail=tail,
                )
                raise _StartFailed("timeout")
            polls += 1
            if polls % LOG_REFRESH_POLLS == 0:
                # Loading can take minutes: the UI sees the progress from the logs.
                tail = await provider.tail_logs(handle, lines=LOG_TAIL_LINES)
                await _update(session_uuid, log_tail=tail or None)
            await asyncio.sleep(HEALTH_POLL_SECONDS)


# --- Stop and keep-alive -------------------------------------------------------------


async def _stop(provider: ComputeProvider, session_uuid: uuid.UUID, reason: str) -> bool:
    async with session_scope() as session:
        record = await session.get(InferenceSession, session_uuid)
        if record is None or record.status in service.TERMINAL:
            return False
        if record.status == service.QUEUED:
            record.status = service.STOPPED
            record.error_code = reason
            record.stopped_at = utcnow()
            return True
        if record.status == service.STARTING:
            # The starting task sees the request and stops the engine itself.
            return False
        record.status = service.STOPPING
        handle = record.container_id
    tail = await provider.tail_logs(handle, lines=LOG_TAIL_LINES) if handle else ""
    if handle:
        await provider.terminate(handle, grace_seconds=STOP_GRACE_SECONDS)
        await supervision.release_lease(handle)
    await _update(
        session_uuid,
        status=service.STOPPED,
        error_code=reason,
        stopped_at=utcnow(),
        log_tail=tail or None,
    )
    await asyncio.to_thread(shutil.rmtree, workspace_for(session_uuid), True)
    log.info("inference.stopped", session=str(session_uuid), reason=reason)
    return True


async def stop_inference_session(ctx: dict[str, Any], session_id: str) -> dict[str, Any]:
    stopped = await _stop(get_provider(), uuid.UUID(session_id), STOP_USER)
    return {"stopped": stopped}


async def keep_inference_sessions(ctx: dict[str, Any]) -> dict[str, int]:
    """Renews the lease of ready sessions; closes those expired, stopped or closed."""
    provider = get_provider()
    async with session_scope() as session:
        rows = list(
            (
                await session.execute(
                    select(InferenceSession).where(
                        InferenceSession.status.in_([service.READY, service.STOPPING])
                    )
                )
            ).scalars()
        )
        sessions = [
            (r.id, r.container_id, r.status, r.stop_requested_at, r.expires_at) for r in rows
        ]
    kept = stopped = failed = 0
    now = utcnow()
    for session_id, handle, status, stop_requested, expires in sessions:
        if status == service.STOPPING or stop_requested is not None:
            stopped += int(await _stop(provider, session_id, STOP_USER))
            continue
        if expires is not None and now >= expires:
            stopped += int(await _stop(provider, session_id, STOP_EXPIRED))
            continue
        tail = await provider.tail_logs(handle, lines=LOG_TAIL_LINES) if handle else ""
        child_oom = await _child_oom(provider, handle)
        if child_oom is not None and handle:
            # A process was killed while running: the engine may be left half working.
            with contextlib.suppress(Exception):
                await provider.terminate(handle, grace_seconds=0)
                await supervision.release_lease(handle)
            await _fail(session_id, "host_oom", _with_output(child_oom, tail), tail=tail)
            failed += 1
            continue
        if not await _alive(provider, handle):
            with contextlib.suppress(Exception):
                if handle:
                    await provider.terminate(handle, grace_seconds=0)
                    await supervision.release_lease(handle)
            await _fail(session_id, "crashed", _with_output(CRASHED, tail), tail=tail)
            failed += 1
            continue
        if handle:
            await supervision.set_lease(handle)
        await _update(session_id, log_tail=tail or None)
        kept += 1
    return {"kept": kept, "stopped": stopped, "failed": failed}
