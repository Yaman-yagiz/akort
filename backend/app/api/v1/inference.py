"""Development inference: sessions, OpenAI-compatible proxy, capacity measurement, report.

OpenAI-compatible clients use `<Akort>/api/v1/inference/sessions/<id>/v1` as
`base_url` and an API token (`Authorization: Bearer akt_...`). The engine's own
address is never exposed; requests go through these endpoints (identity,
project permission, `model` name).
"""

from __future__ import annotations

import io
import json
import uuid
import zipfile
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import httpx
from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from sqlalchemy import func, select

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    client_ip,
    get_project_for_user,
    visible_project_ids,
)
from app.core.config import settings
from app.core.errors import AppError, ConflictError, ValidationError
from app.db.base import utcnow
from app.models.evaluation import EvaluationRun
from app.models.inference import InferenceBenchmark, InferenceSession, InstructionProbeRun
from app.schemas.common import DeleteConfirmation, MessageResponse, Page
from app.schemas.inference import (
    BenchmarkCreate,
    BenchmarkOut,
    EngineChoice,
    InferenceCapacity,
    InferenceOptions,
    ProbeRunOut,
    QueueRunning,
    QueueStanding,
    SessionConfig,
    SessionCreate,
    SessionLogs,
    SessionOut,
    SessionWeights,
)
from app.services import inference as service
from app.services.audit import AuditAction, record_audit
from app.services.queue import QUEUE_CPU, QUEUE_GPU, container_queue, enqueue, queue_standing

router = APIRouter(prefix="/inference", tags=["inference"])

# The engine can produce long responses; the read timeout is set accordingly.
PROXY_TIMEOUT = httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=30.0)
# Maximum number of choices (`n`) a client can send in a request.
MAX_CHOICES = 4


class EngineUnreachable(AppError):
    status_code = 502
    code = "inference_unreachable"


@router.get(
    "/options",
    response_model=InferenceOptions,
    summary="Session options",
    dependencies=[Allow("authenticated")],
)
async def options(session: DbSession, _user: CurrentUser) -> InferenceOptions:
    return await service.options(session)


@router.get(
    "/capacity",
    response_model=InferenceCapacity,
    summary="Session capacity",
    dependencies=[Allow("infrastructure:read")],
)
async def capacity(session: DbSession, _user: CurrentUser) -> InferenceCapacity:
    """Memory held by open sessions (estimate) and the host's measured free memory."""
    from app.services.inference_capacity import capacity as summarize

    engine = service.engine_for(settings.compute_provider)
    return InferenceCapacity.model_validate(await summarize(session, engine=engine))


# Kind of the job running at the head of the queue (the UI translates it).
_RUNNING_KINDS = {
    "run_training_job": "training",
    "start_inference_session": "session_start",
    "run_evaluation": "evaluation",
    "run_export_job": "export",
    "build_rag_index": "rag_index",
    "run_rag_evaluation": "rag_evaluation",
}


async def _running_label(session: DbSession, function: str | None, args: list[Any]) -> str | None:
    """User-recognizable name of the running job (training name, session name)."""
    if not args:
        return None
    try:
        object_id = uuid.UUID(str(args[0]))
    except ValueError:
        return None
    if function == "run_training_job":
        from app.models.training import TrainingJob

        job = await session.get(TrainingJob, object_id)
        return job.name if job else None
    if function == "start_inference_session":
        other = await session.get(InferenceSession, object_id)
        return other.name if other else None
    return None


async def _with_queue(session: DbSession, record: InferenceSession) -> SessionOut:
    """The session; if queued, with its position and what is running ahead of it."""
    out = SessionOut.model_validate(record)
    if record.status != service.QUEUED:
        return out
    try:
        standing = await queue_standing(container_queue(QUEUE_GPU), service.start_job_id(record.id))
    except Exception:
        standing = None
    if standing is None:
        return out
    running = [
        QueueRunning(
            kind=_RUNNING_KINDS.get(str(item.get("function")), "other"),
            label=await _running_label(session, item.get("function"), item.get("args") or []),
        )
        for item in standing["running"]
    ]
    out.queue = QueueStanding(
        position=standing["position"], ahead=standing["ahead"], running=running
    )
    return out


async def _start_session(
    session: DbSession,
    payload: SessionCreate,
    request: Request,
    user: CurrentUser,
    *,
    relaunched_from: uuid.UUID | None = None,
) -> SessionOut:
    record = await service.create_session(session, payload, user_id=user.id)
    await record_audit(
        session,
        action=AuditAction.INFERENCE_SESSION_START,
        user_id=user.id,
        actor_email=user.email,
        object_type="inference_session",
        object_id=record.id,
        project_id=record.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "model": record.source_json.get("label"),
            "engine": record.engine,
            **(
                {"weights": record.source_json["weights"]}
                if record.source_json.get("weights")
                else {}
            ),
            "memory_fraction": record.memory_fraction,
            "ttl_minutes": record.ttl_minutes,
            **({"relaunched_from": str(relaunched_from)} if relaunched_from else {}),
        },
    )
    await session.commit()
    await enqueue(
        "start_inference_session",
        str(record.id),
        queue=container_queue(QUEUE_GPU),
        _job_id=service.start_job_id(record.id),
    )
    return await _with_queue(session, record)


@router.post(
    "/sessions",
    response_model=SessionOut,
    status_code=201,
    summary="Start an inference session (queued)",
    dependencies=[Allow("inference:run")],
)
async def create_session(
    payload: SessionCreate,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> SessionOut:
    await get_project_for_user(session, payload.project_id, user)
    return await _start_session(session, payload, request, user)


@router.post(
    "/sessions/{session_id}/relaunch",
    response_model=SessionOut,
    status_code=201,
    summary="Prepare a new session with the same settings",
    dependencies=[Allow("inference:run")],
)
async def relaunch_session(
    session_id: uuid.UUID,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> SessionOut:
    """A NEW session with the source, engine settings and lifetime of a stopped or
    failed session; no need to fill in the form from scratch. The old record (chat
    report, measurements) stays as it is."""
    previous = await _session_for(session, session_id, user)
    if previous.status not in service.TERMINAL:
        raise ConflictError(
            "The session is still open; stop it before preparing it again.",
            code="inference_session_active",
        )
    if previous.base_model_id is None and previous.model_version_id is None:
        raise ConflictError(
            "The session's model no longer exists (deleted); open a new session from the form.",
            code="inference_source_missing",
        )
    payload = SessionCreate(
        project_id=previous.project_id,
        name=previous.name,
        base_model_id=None if previous.model_version_id else previous.base_model_id,
        model_version_id=previous.model_version_id,
        # A field that no longer exists in the old record is skipped (schema `extra=forbid`).
        config=SessionConfig.model_validate(
            {
                key: value
                for key, value in (previous.config_json or {}).items()
                if key in SessionConfig.model_fields
            }
        ),
        ttl_minutes=previous.ttl_minutes,
        # The weights choice is kept; `auto` is resolved again (a merged export may
        # have been created or deleted in the meantime).
        weights=_previous_weights(previous),
        engine=_previous_engine(previous),
    )
    return await _start_session(session, payload, request, user, relaunched_from=previous.id)


def _previous_engine(previous: InferenceSession) -> EngineChoice:
    """The engine choice is kept; `auto` is resolved again (a measurement may have been
    added in the meantime)."""
    requested = ((previous.source_json or {}).get("engine_decision") or {}).get("requested")
    return requested if requested in ("vllm", "tensorrt-llm") else "auto"


def _previous_weights(previous: InferenceSession) -> SessionWeights:
    if previous.model_version_id is None:
        return "auto"
    requested = (previous.source_json or {}).get("weights_requested")
    return requested if requested in ("adapter", "merged") else "auto"


@router.get(
    "/sessions",
    response_model=Page[SessionOut],
    summary="Sessions",
    dependencies=[Allow("project:read")],
)
async def list_sessions(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID | None = None,
    status: str | None = Query(default=None, max_length=20),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Page[SessionOut]:
    stmt = select(InferenceSession)
    if project_id is not None:
        await get_project_for_user(session, project_id, user)
        stmt = stmt.where(InferenceSession.project_id == project_id)
    else:
        visible = await visible_project_ids(session, user)
        if visible is not None:
            stmt = stmt.where(InferenceSession.project_id.in_(visible))
    if status:
        stmt = stmt.where(InferenceSession.status == status)
    total = (await session.execute(select(func.count()).select_from(stmt.subquery()))).scalar_one()
    rows = (
        await session.execute(
            stmt.order_by(InferenceSession.created_at.desc()).limit(limit).offset(offset)
        )
    ).scalars()
    return Page(
        items=[await _with_queue(session, r) for r in rows],
        total=int(total),
        limit=limit,
        offset=offset,
    )


async def _session_for(
    session: DbSession, session_id: uuid.UUID, user: CurrentUser
) -> InferenceSession:
    record = await service.get_session(session, session_id)
    await get_project_for_user(session, record.project_id, user)
    return record


@router.get(
    "/sessions/{session_id}",
    response_model=SessionOut,
    summary="Session",
    dependencies=[Allow("project:read")],
)
async def get_session(session_id: uuid.UUID, session: DbSession, user: CurrentUser) -> SessionOut:
    return await _with_queue(session, await _session_for(session, session_id, user))


@router.get(
    "/sessions/{session_id}/logs",
    response_model=SessionLogs,
    summary="Engine output",
    dependencies=[Allow("project:read")],
)
async def session_logs(session_id: uuid.UUID, session: DbSession, user: CurrentUser) -> SessionLogs:
    record = await _session_for(session, session_id, user)
    return SessionLogs(session_id=record.id, status=record.status, log_tail=record.log_tail or "")


@router.post(
    "/sessions/{session_id}/stop",
    response_model=SessionOut,
    summary="Stop a session",
    dependencies=[Allow("inference:run", archived_ok=True)],
)
async def stop_session(
    session_id: uuid.UUID,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> SessionOut:
    record = await _session_for(session, session_id, user)
    if record.status in service.TERMINAL:
        return SessionOut.model_validate(record)
    record.stop_requested_at = record.stop_requested_at or utcnow()
    await record_audit(
        session,
        action=AuditAction.INFERENCE_SESSION_STOP,
        user_id=user.id,
        actor_email=user.email,
        object_type="inference_session",
        object_id=record.id,
        project_id=record.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
    )
    await session.commit()
    # A ready session is stopped right away; a starting session is stopped by the task
    # that starts it.
    await enqueue("stop_inference_session", str(record.id), queue=QUEUE_CPU)
    await session.refresh(record)
    return SessionOut.model_validate(record)


@router.delete(
    "/sessions/{session_id}",
    response_model=MessageResponse,
    summary="Delete a finished session",
    dependencies=[Allow("inference:run", archived_ok=True)],
)
async def delete_session(
    session_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> MessageResponse:
    """Only a finished (stopped/failed) session is deleted. Measurements (evaluation,
    capacity) carry the session's id in their own records; they are not deleted."""
    record = await _session_for(session, session_id, user)
    if payload.confirm_name.strip() != record.name:
        raise ValidationError(
            "To confirm, type the session name exactly.",
            code="confirmation_mismatch",
            detail={"expected": record.name},
        )
    if record.status not in service.TERMINAL:
        raise ConflictError(
            "An open session cannot be deleted; stop it first.",
            code="inference_session_active",
            detail={"status": record.status},
        )
    await record_audit(
        session,
        action=AuditAction.INFERENCE_SESSION_DELETE,
        user_id=user.id,
        actor_email=user.email,
        object_type="inference_session",
        object_id=record.id,
        project_id=record.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"name": record.name},
    )
    await session.delete(record)
    return MessageResponse(message="Session deleted.")


# --- OpenAI-compatible proxy --------------------------------------------------------


async def _json_body(request: Request) -> Any:
    """The client's JSON body; a broken body is the client's error (422 `invalid_body`).

    `request.json()` used to be called directly: a broken or empty body was an
    uncaught exception, the OpenAI client got 500 `internal_error` and a stack
    trace landed in the server log.
    """
    try:
        return await request.json()
    except ValueError as exc:
        raise ValidationError("The request body is not valid JSON.", code="invalid_body") from exc


def _engine_payload(record: InferenceSession, body: dict[str, Any]) -> dict[str, Any]:
    """The client's body; `model` is pinned to the session's name, limits are checked."""
    if not isinstance(body, dict):
        raise ValidationError("The request body must be a JSON object.", code="invalid_body")
    payload = dict(body)
    payload["model"] = record.served_model_name
    config = SessionConfig.model_validate(record.config_json or {})
    max_tokens = payload.get("max_tokens", payload.get("max_completion_tokens"))
    if max_tokens is not None and (
        not isinstance(max_tokens, int) or max_tokens < 1 or max_tokens > config.max_model_len
    ):
        raise ValidationError(
            f"max_tokens must be between 1 and {config.max_model_len}.",
            code="inference_bad_max_tokens",
            detail={"max": config.max_model_len},
        )
    choices = payload.get("n", 1)
    if not isinstance(choices, int) or not 1 <= choices <= MAX_CHOICES:
        raise ValidationError(
            f"n must be between 1 and {MAX_CHOICES}.", code="inference_bad_choices"
        )
    return payload


async def _forward(record: InferenceSession, path: str, body: dict[str, Any]) -> Response:
    service.require_ready(record)
    service.require_engine(record, pooling=False)
    payload = _engine_payload(record, body)
    url = f"{service.api_base_url(record)}{path}"
    client = httpx.AsyncClient(timeout=PROXY_TIMEOUT)
    try:
        upstream = await client.send(client.build_request("POST", url, json=payload), stream=True)
    except httpx.HTTPError as exc:
        await client.aclose()
        raise EngineUnreachable(
            "Could not reach the inference engine; the session may have closed.",
            detail={"error": type(exc).__name__},
        ) from exc

    if not payload.get("stream") or upstream.status_code != 200:
        try:
            raw = await upstream.aread()
        finally:
            await upstream.aclose()
            await client.aclose()
        try:
            content = json.loads(raw)
        except ValueError:
            content = {"error": {"message": raw.decode("utf-8", "replace")[:2000]}}
        return JSONResponse(content=content, status_code=upstream.status_code)

    async def relay() -> AsyncIterator[bytes]:
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await upstream.aclose()
            await client.aclose()

    return StreamingResponse(
        relay(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post(
    "/sessions/{session_id}/v1/chat/completions",
    summary="OpenAI-compatible chat",
    dependencies=[Allow("inference:use")],
)
async def chat_completions(
    session_id: uuid.UUID, request: Request, session: DbSession, user: CurrentUser
) -> Response:
    record = await _session_for(session, session_id, user)
    return await _forward(record, "/v1/chat/completions", await _json_body(request))


@router.post(
    "/sessions/{session_id}/v1/completions",
    summary="OpenAI-compatible text completion",
    dependencies=[Allow("inference:use")],
)
async def completions(
    session_id: uuid.UUID, request: Request, session: DbSession, user: CurrentUser
) -> Response:
    record = await _session_for(session, session_id, user)
    return await _forward(record, "/v1/completions", await _json_body(request))


async def _forward_pooling(record: InferenceSession, path: str, body: Any) -> Response:
    """Embedding/reranking request: the body as is, `model` pinned to the session."""
    service.require_ready(record)
    service.require_engine(record, pooling=True)
    if not isinstance(body, dict):
        raise ValidationError("The request body must be a JSON object.", code="invalid_body")
    payload = {**body, "model": record.served_model_name}
    try:
        async with httpx.AsyncClient(timeout=PROXY_TIMEOUT) as client:
            upstream = await client.post(f"{service.api_base_url(record)}{path}", json=payload)
    except httpx.HTTPError as exc:
        raise EngineUnreachable(
            "Could not reach the inference engine; the session may have closed.",
            detail={"error": type(exc).__name__},
        ) from exc
    try:
        content = upstream.json()
    except ValueError:
        content = {"error": {"message": upstream.text[:2000]}}
    return JSONResponse(content=content, status_code=upstream.status_code)


@router.post(
    "/sessions/{session_id}/v1/embeddings",
    summary="OpenAI-compatible embeddings",
    dependencies=[Allow("inference:use")],
)
async def embeddings(
    session_id: uuid.UUID, request: Request, session: DbSession, user: CurrentUser
) -> Response:
    record = await _session_for(session, session_id, user)
    return await _forward_pooling(record, "/v1/embeddings", await _json_body(request))


@router.post(
    "/sessions/{session_id}/v1/rerank",
    summary="Rerank (vLLM format)",
    dependencies=[Allow("inference:use")],
)
async def rerank(
    session_id: uuid.UUID, request: Request, session: DbSession, user: CurrentUser
) -> Response:
    record = await _session_for(session, session_id, user)
    return await _forward_pooling(record, "/v1/rerank", await _json_body(request))


@router.get(
    "/sessions/{session_id}/v1/models",
    summary="OpenAI-compatible model list",
    dependencies=[Allow("project:read")],
)
async def models(session_id: uuid.UUID, session: DbSession, user: CurrentUser) -> dict[str, Any]:
    record = await _session_for(session, session_id, user)
    service.require_ready(record)
    config = SessionConfig.model_validate(record.config_json or {})
    return {
        "object": "list",
        "data": [
            {
                "id": record.served_model_name,
                "object": "model",
                "owned_by": "akort",
                "max_model_len": config.max_model_len,
                "engine": record.engine,
            }
        ],
    }


# --- Capacity measurement -----------------------------------------------------------


@router.post(
    "/sessions/{session_id}/benchmarks",
    response_model=BenchmarkOut,
    status_code=201,
    summary="Start a capacity benchmark",
    dependencies=[Allow("inference:run")],
)
async def create_benchmark(
    session_id: uuid.UUID,
    payload: BenchmarkCreate,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> BenchmarkOut:
    record = await _session_for(session, session_id, user)
    service.require_ready(record)
    service.require_engine(record, pooling=False)
    config = SessionConfig.model_validate(record.config_json or {})
    if payload.input_tokens + payload.output_tokens > config.max_model_len:
        raise ValidationError(
            f"Prompt + response ({payload.input_tokens + payload.output_tokens} tokens) "
            f"exceeds the session's maximum length ({config.max_model_len}).",
            code="inference_benchmark_too_long",
            detail={"max_model_len": config.max_model_len},
        )
    running = (
        await session.execute(
            select(func.count())
            .select_from(InferenceBenchmark)
            .where(
                InferenceBenchmark.session_id == record.id,
                InferenceBenchmark.status.in_(["queued", "running"]),
            )
        )
    ).scalar_one()
    if running:
        # If two measurements share the same engine, both are wrong.
        raise ConflictError(
            "A benchmark is already running in this session; wait for it to finish.",
            code="inference_benchmark_running",
        )
    benchmark = InferenceBenchmark(
        project_id=record.project_id,
        session_id=record.id,
        session_snapshot_json=service.snapshot(record),
        config_json=payload.model_dump(),
        status="queued",
        results_json={},
        created_by_id=user.id,
    )
    session.add(benchmark)
    await session.flush()
    await record_audit(
        session,
        action=AuditAction.INFERENCE_BENCHMARK_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="inference_benchmark",
        object_id=benchmark.id,
        project_id=record.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail=payload.model_dump(),
    )
    await session.commit()
    # The client is only HTTP; the engine uses the GPU. Runs in the CPU queue.
    await enqueue("run_inference_benchmark", str(benchmark.id), queue=QUEUE_CPU)
    return BenchmarkOut.model_validate(benchmark)


@router.get(
    "/benchmarks",
    response_model=list[BenchmarkOut],
    summary="Capacity benchmarks",
    dependencies=[Allow("project:read")],
)
async def list_benchmarks(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID,
    session_id: uuid.UUID | None = None,
    limit: int = Query(default=50, ge=1, le=200),
) -> list[BenchmarkOut]:
    await get_project_for_user(session, project_id, user)
    stmt = select(InferenceBenchmark).where(InferenceBenchmark.project_id == project_id)
    if session_id is not None:
        stmt = stmt.where(InferenceBenchmark.session_id == session_id)
    rows = (
        await session.execute(stmt.order_by(InferenceBenchmark.created_at.desc()).limit(limit))
    ).scalars()
    return [BenchmarkOut.model_validate(r) for r in rows]


@router.get(
    "/benchmarks/{benchmark_id}",
    response_model=BenchmarkOut,
    summary="Capacity benchmark",
    dependencies=[Allow("project:read")],
)
async def get_benchmark(
    benchmark_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> BenchmarkOut:
    benchmark = await session.get(InferenceBenchmark, benchmark_id)
    if benchmark is None:
        from app.core.errors import NotFoundError

        raise NotFoundError("Benchmark not found.", code="inference_benchmark_not_found")
    await get_project_for_user(session, benchmark.project_id, user)
    return BenchmarkOut.model_validate(benchmark)


# --- Instruction-following probe ---------------------------------------------------


@router.post(
    "/sessions/{session_id}/instruction-probes",
    response_model=ProbeRunOut,
    status_code=201,
    summary="Start an instruction-following probe",
    dependencies=[Allow("inference:run")],
)
async def create_instruction_probe(
    session_id: uuid.UUID,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> ProbeRunOut:
    """Send the fixed probe set (language, format, length) to the session; temperature 0."""
    from app.services.instruction_probes import PROBE_SET_VERSION

    record = await _session_for(session, session_id, user)
    service.require_ready(record)
    service.require_engine(record, pooling=False)
    running = (
        await session.execute(
            select(func.count())
            .select_from(InstructionProbeRun)
            .where(
                InstructionProbeRun.session_id == record.id,
                InstructionProbeRun.status.in_(["queued", "running"]),
            )
        )
    ).scalar_one()
    if running:
        raise ConflictError(
            "A probe is already running in this session; wait for it to finish.",
            code="instruction_probe_running",
        )
    run = InstructionProbeRun(
        project_id=record.project_id,
        session_id=record.id,
        session_snapshot_json=service.snapshot(record),
        probe_set_version=PROBE_SET_VERSION,
        status="queued",
        results_json=[],
        summary_json={},
        created_by_id=user.id,
    )
    session.add(run)
    await session.flush()
    await record_audit(
        session,
        action=AuditAction.INSTRUCTION_PROBE_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="instruction_probe",
        object_id=run.id,
        project_id=record.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"session_id": str(record.id), "probe_set_version": PROBE_SET_VERSION},
    )
    await session.commit()
    await enqueue("run_instruction_probe", str(run.id), queue=QUEUE_CPU)
    return ProbeRunOut.model_validate(run)


@router.get(
    "/instruction-probes",
    response_model=list[ProbeRunOut],
    summary="Instruction probes",
    dependencies=[Allow("project:read")],
)
async def list_instruction_probes(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID,
    session_id: uuid.UUID | None = None,
    limit: int = Query(default=50, ge=1, le=200),
) -> list[ProbeRunOut]:
    await get_project_for_user(session, project_id, user)
    stmt = select(InstructionProbeRun).where(InstructionProbeRun.project_id == project_id)
    if session_id is not None:
        stmt = stmt.where(InstructionProbeRun.session_id == session_id)
    rows = (
        await session.execute(stmt.order_by(InstructionProbeRun.created_at.desc()).limit(limit))
    ).scalars()
    return [ProbeRunOut.model_validate(r) for r in rows]


@router.get(
    "/instruction-probes/{run_id}",
    response_model=ProbeRunOut,
    summary="Instruction probe",
    dependencies=[Allow("project:read")],
)
async def get_instruction_probe(
    run_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> ProbeRunOut:
    run = await session.get(InstructionProbeRun, run_id)
    if run is None:
        from app.core.errors import NotFoundError

        raise NotFoundError("Probe not found.", code="instruction_probe_not_found")
    await get_project_for_user(session, run.project_id, user)
    return ProbeRunOut.model_validate(run)


# --- Report -------------------------------------------------------------------------


def _report_readme(record: InferenceSession, benchmarks: int, evaluations: int) -> str:
    source = record.source_json or {}
    return (
        f"# Inference report: {record.name}\n\n"
        f"- Model: {source.get('label')} ({source.get('base_model_ref') or '-'})\n"
        f"- Weights: {_weights_line(source)}\n"
        f"- Engine: {record.engine} ({record.provider_kind})\n"
        f"- Served name: {record.served_model_name}\n"
        f"- Memory fraction: {record.memory_fraction:g}\n"
        f"- Capacity benchmarks: {benchmarks}, evaluations: {evaluations}\n\n"
        "Files:\n\n"
        "- `manifest.json`: the session's source and engine settings\n"
        "- `serve-command.txt`: the command that starts vLLM with the same settings (one line)\n"
        "- `benchmarks.json`: latency and throughput per concurrency level\n"
        "- `evaluations.json`: results of the evaluations run against this session\n"
    )


def _weights_line(source: dict[str, Any]) -> str:
    weights = source.get("weights")
    if weights == "merged":
        return f"merged export ({source.get('merged_prefix')})"
    if weights == "lora":
        return f"base + LoRA adapter ({source.get('checkpoint_prefix')})"
    if weights == "full":
        return f"full model checkpoint ({source.get('checkpoint_prefix')})"
    if source.get("checkpoint_prefix"):
        return f"checkpoint ({source.get('checkpoint_prefix')})"
    return "base model"


@router.get(
    "/sessions/{session_id}/report",
    summary="Session report (zip)",
    dependencies=[Allow("project:read")],
)
async def session_report(session_id: uuid.UUID, session: DbSession, user: CurrentUser) -> Response:
    record = await _session_for(session, session_id, user)
    benchmarks = list(
        (
            await session.execute(
                select(InferenceBenchmark)
                .where(InferenceBenchmark.session_id == record.id)
                .order_by(InferenceBenchmark.created_at)
            )
        ).scalars()
    )
    evaluations = list(
        (
            await session.execute(
                select(EvaluationRun)
                .where(EvaluationRun.inference_session_id == record.id)
                .order_by(EvaluationRun.created_at)
            )
        ).scalars()
    )
    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "session": {**service.snapshot(record), "status": record.status},
        "load_seconds": record.load_seconds,
        "ready_at": record.ready_at.isoformat() if record.ready_at else None,
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("README.md", _report_readme(record, len(benchmarks), len(evaluations)))
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        archive.writestr("serve-command.txt", service.serve_command(record))
        archive.writestr(
            "benchmarks.json",
            json.dumps(
                [
                    {
                        "id": str(b.id),
                        "status": b.status,
                        "config": b.config_json,
                        "results": b.results_json,
                        "finished_at": b.finished_at.isoformat() if b.finished_at else None,
                    }
                    for b in benchmarks
                ],
                ensure_ascii=False,
                indent=2,
            ),
        )
        archive.writestr(
            "evaluations.json",
            json.dumps(
                [
                    {
                        "id": str(e.id),
                        "suite_id": str(e.suite_id),
                        "status": e.status,
                        "results": e.results_json,
                        "finished_at": e.finished_at.isoformat() if e.finished_at else None,
                    }
                    for e in evaluations
                ],
                ensure_ascii=False,
                indent=2,
            ),
        )
    filename = f"inference-{record.served_model_name}-{str(record.id)[:8]}.zip"
    return Response(
        content=buffer.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
