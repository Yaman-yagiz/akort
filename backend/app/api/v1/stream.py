"""SSE streams: live log, progress, metrics and GPU telemetry (Section 4.1/14.4).

Authentication
--------------
The browser's EventSource cannot send headers. The 30-minute access JWT used to
be written to the URL with `?token=`: it ended up in the nginx access log, the
browser history and every intermediate proxy, and could be used on every
endpoint until it expired. Now the client first gets a SHORT-LIVED, SINGLE-USE
ticket with `POST /stream-tickets` (authenticated with a header); the ticket is
valid only for the stream it was requested for. What is written to the URL is a
value that is consumed on the first connection and is useless on any other endpoint.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import secrets
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sse_starlette.sse import EventSourceResponse

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    assert_session_open,
    get_current_user,
    get_project_for_user,
    visible_project_ids,
)
from app.core.config import settings
from app.core.errors import AuthenticationError, NotFoundError, ValidationError
from app.core.logging import get_logger
from app.core.metrics import sse_connections
from app.core.security import decode_token
from app.models.identity import User
from app.models.training import TrainingJob, TrainingRun
from app.services.auth_provider import get_auth_provider
from app.services.queue import run_channel, subscribe, system_channel

log = get_logger(__name__)
router = APIRouter(tags=["stream"])

HEARTBEAT_SECONDS = 15
SYSTEM_SCOPE = "system"
_TICKET_PREFIX = "stream:ticket"
_RUN_STREAM_PATH = re.compile(
    r"^/v1/runs/(?P<run_id>[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12})/stream$"
)


# --- Ticket ------------------------------------------------------------------


class StreamTicketRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        min_length=1,
        max_length=200,
        description=(
            "Path of the stream to open: `/v1/runs/{run_id}/stream` or `/v1/system/stream`."
        ),
    )


class StreamTicketOut(BaseModel):
    ticket: str
    expires_in: int


def _scope_for_path(path: str) -> tuple[str, uuid.UUID | None]:
    """Map the requested stream path to a ticket scope. An unknown path is rejected."""
    clean = path.split("?", 1)[0].rstrip("/")
    if clean == "/v1/system/stream":
        return SYSTEM_SCOPE, None
    match = _RUN_STREAM_PATH.match(clean)
    if match:
        run_id = uuid.UUID(match.group("run_id"))
        return f"run:{run_id}", run_id
    raise ValidationError("Unknown stream path.", code="unknown_stream_path")


def _ticket_key(ticket: str) -> str:
    # The ticket is not kept in clear in Redis; the key is a digest.
    return f"{_TICKET_PREFIX}:{hashlib.sha256(ticket.encode('utf-8')).hexdigest()}"


async def issue_ticket(user_id: uuid.UUID, scope: str) -> str:
    from app.services.queue import get_redis

    ticket = secrets.token_urlsafe(32)
    redis = await get_redis()
    await redis.set(
        _ticket_key(ticket),
        json.dumps({"user_id": str(user_id), "scope": scope}),
        ex=max(1, settings.stream_ticket_ttl_seconds),
    )
    return ticket


async def consume_ticket(ticket: str, scope: str) -> uuid.UUID:
    """CONSUME the ticket (GETDEL): a second use, an expired ticket or one taken for
    another stream returns 401. Returns the user id."""
    from app.services.queue import get_redis

    redis = await get_redis()
    raw = await redis.getdel(_ticket_key(ticket))
    if raw is None:
        raise AuthenticationError(
            "The stream ticket is invalid, expired or already used.",
            code="stream_ticket_invalid",
        )
    data = json.loads(raw)
    if data.get("scope") != scope:
        raise AuthenticationError(
            "The stream ticket was not issued for this stream.", code="stream_ticket_scope_mismatch"
        )
    return uuid.UUID(str(data["user_id"]))


@router.post(
    "/stream-tickets",
    response_model=StreamTicketOut,
    status_code=201,
    summary="Get a single-use SSE ticket",
    dependencies=[Allow("authenticated")],
)
async def create_stream_ticket(
    payload: StreamTicketRequest, session: DbSession, user: CurrentUser
) -> StreamTicketOut:
    """EventSource cannot send headers; the identity is carried by this ticket.

    The ticket is valid for `stream_ticket_ttl_seconds` (default 60 s), ONLY on the
    requested stream and ONLY once. For a run stream, project access is also checked
    when the ticket is issued (and again on connect).
    Tag `stream`: a ticket cannot be obtained with an API token.
    """
    scope, run_id = _scope_for_path(payload.path)
    if run_id is not None:
        await _run_for_user(session, run_id, user)
    ticket = await issue_ticket(user.id, scope)
    return StreamTicketOut(ticket=ticket, expires_in=settings.stream_ticket_ttl_seconds)


# --- Identity ----------------------------------------------------------------


async def _authorize_stream(
    session: DbSession,
    request: Request,
    *,
    scope: str,
    ticket: str | None,
    token: str | None,
) -> User:
    """In order: ticket, (transition period) query token, Authorization header."""
    provider = get_auth_provider()
    if ticket:
        user_id = await consume_ticket(ticket, scope)
        user = await provider.get_by_id(session, str(user_id))
        if user is None or not user.is_active:
            raise AuthenticationError("User not found.", code="user_inactive")
        return user
    if token:
        if not settings.sse_allow_query_token:
            raise AuthenticationError(
                "A token in the query string is not accepted; use a stream ticket.",
                code="stream_query_token_disabled",
            )
        # The value is NEVER logged; we only learn that an old client still uses it.
        log.warning("stream.legacy_query_token", scope=scope.split(":", 1)[0])
        payload = decode_token(token, expected_type="access")
        user = await provider.get_by_id(session, str(payload.get("sub", "")))
        if user is None or not user.is_active:
            raise AuthenticationError("User not found.", code="user_inactive")
        # The same rule as a token in the header: a token of a closed session cannot open
        # a stream either (this path used to check neither logout nor password change).
        await assert_session_open(session, user, payload)
        return user
    return await get_current_user(request, session, request.headers.get("authorization"))


async def _run_for_user(session: DbSession, run_id: uuid.UUID, user: User) -> TrainingRun:
    run = (
        await session.execute(select(TrainingRun).where(TrainingRun.id == run_id))
    ).scalar_one_or_none()
    if run is None:
        raise NotFoundError("Run not found.")
    await get_project_for_user(session, run.project_id, user)
    return run


# --- Streams -----------------------------------------------------------------


@router.get(
    "/runs/{run_id}/stream", summary="Run event stream (SSE)", dependencies=[Allow("public")]
)
async def stream_run(
    run_id: uuid.UUID,
    request: Request,
    session: DbSession,
    ticket: str | None = Query(default=None, max_length=200),
    token: str | None = Query(default=None, description="Deprecated: use a ticket."),
) -> EventSourceResponse:
    user = await _authorize_stream(
        session, request, scope=f"run:{run_id}", ticket=ticket, token=token
    )
    await _run_for_user(session, run_id, user)

    async def event_generator() -> AsyncIterator[dict[str, str]]:
        sse_connections.inc()
        queue: asyncio.Queue[dict[str, str]] = asyncio.Queue(maxsize=2000)

        async def reader() -> None:
            async for payload in subscribe(run_channel(str(run_id))):
                await queue.put(
                    {
                        "event": str(payload.get("type", "message")),
                        "data": json.dumps(payload, ensure_ascii=False, default=str),
                    }
                )

        task = asyncio.create_task(reader())
        try:
            while True:
                if await request.is_disconnected():
                    break
                # `yield` is OUTSIDE the timeout block: inside it, the timeout would
                # also count the time the consumer waits.
                try:
                    async with asyncio.timeout(HEARTBEAT_SECONDS):
                        item = await queue.get()
                except TimeoutError:
                    yield {"event": "ping", "data": "{}"}
                else:
                    yield item
        finally:
            task.cancel()
            sse_connections.dec()

    return EventSourceResponse(event_generator())


class _JobProjectCache:
    """Job id -> project mapping in the system stream.

    No database connection is HELD during the stream; a short-lived session is
    opened for unknown jobs. The result stays in the cache (a job's project does
    not change).
    """

    def __init__(self) -> None:
        self._projects: dict[str, uuid.UUID | None] = {}

    async def projects_of(self, job_ids: list[str]) -> dict[str, uuid.UUID | None]:
        unknown = [job_id for job_id in job_ids if job_id not in self._projects]
        if unknown:
            from app.db.session import session_scope

            parsed: list[uuid.UUID] = []
            for raw_id in unknown:
                try:
                    parsed.append(uuid.UUID(raw_id))
                except ValueError:
                    self._projects[raw_id] = None
            if parsed:
                async with session_scope() as db:
                    rows = await db.execute(
                        select(TrainingJob.id, TrainingJob.project_id).where(
                            TrainingJob.id.in_(parsed)
                        )
                    )
                    found = {str(row[0]): row[1] for row in rows}
                for parsed_id in parsed:
                    self._projects[str(parsed_id)] = found.get(str(parsed_id))
        return {job_id: self._projects.get(job_id) for job_id in job_ids}


async def redact_foreign_jobs(
    payload: dict[str, Any], visible: set[uuid.UUID] | None, cache: _JobProjectCache
) -> dict[str, Any]:
    """Hide the NAMES of jobs that belong to other projects in the system status.

    The queue and the GPU are shared: a job's existence and position are needed by
    everyone (I should know why I am waiting), but its name belongs to its project.
    """
    active = payload.get("active")
    if visible is None or not isinstance(active, list):
        return payload
    projects = await cache.projects_of([str(item.get("job_id")) for item in active])
    redacted = []
    for item in active:
        project_id = projects.get(str(item.get("job_id")))
        if project_id is not None and project_id in visible:
            redacted.append(item)
        else:
            redacted.append({**item, "job_id": None, "name": None, "restricted": True})
    return {**payload, "active": redacted}


@router.get(
    "/system/stream",
    summary="System event stream (queue, GPU) (SSE)",
    dependencies=[Allow("public")],
)
async def stream_system(
    request: Request,
    session: DbSession,
    ticket: str | None = Query(default=None, max_length=200),
    token: str | None = Query(default=None, description="Deprecated: use a ticket."),
) -> EventSourceResponse:
    user = await _authorize_stream(session, request, scope=SYSTEM_SCOPE, ticket=ticket, token=token)
    visible_list = await visible_project_ids(session, user)
    visible = None if visible_list is None else set(visible_list)
    cache = _JobProjectCache()

    async def event_generator() -> AsyncIterator[dict[str, str]]:
        sse_connections.inc()
        queue: asyncio.Queue[dict[str, str]] = asyncio.Queue(maxsize=500)

        async def reader() -> None:
            async for payload in subscribe(system_channel()):
                if payload.get("type") == "system_state":
                    payload = await redact_foreign_jobs(payload, visible, cache)
                await queue.put(
                    {
                        "event": str(payload.get("type", "message")),
                        "data": json.dumps(payload, ensure_ascii=False, default=str),
                    }
                )

        task = asyncio.create_task(reader())
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    async with asyncio.timeout(HEARTBEAT_SECONDS):
                        item = await queue.get()
                except TimeoutError:
                    yield {"event": "ping", "data": "{}"}
                else:
                    yield item
        finally:
            task.cancel()
            sse_connections.dec()

    return EventSourceResponse(event_generator())
