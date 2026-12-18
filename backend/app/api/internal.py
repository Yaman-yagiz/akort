"""Internal API for training containers (Section 6.1).

Identity: a job-specific, short-lived `PLATFORM_JOB_TOKEN`. The token can only
write to its own run. This router does not accept user JWTs.
"""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Header
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.api.deps import (
    Allow,
    DbSession,
)
from app.core.errors import AuthenticationError, ForbiddenError, NotFoundError
from app.core.security import decode_token
from app.models.training import TrainingJob, TrainingRun
from app.services.events import ingest_event

router = APIRouter(prefix="/internal", tags=["internal"])


class EventIn(BaseModel):
    type: str = Field(max_length=32)
    model_config = {"extra": "allow"}


class EventBatchIn(BaseModel):
    events: list[dict[str, Any]] = Field(max_length=500)


async def _authorize(
    session: DbSession, run_id: uuid.UUID, authorization: str | None
) -> tuple[TrainingRun, TrainingJob]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise AuthenticationError("Job token is missing.", code="missing_job_token")
    payload = decode_token(authorization.split(" ", 1)[1].strip(), expected_type="job")
    if str(payload.get("run_id")) != str(run_id):
        raise ForbiddenError("This token belongs to another run.", code="job_token_run_mismatch")
    run = (
        await session.execute(select(TrainingRun).where(TrainingRun.id == run_id))
    ).scalar_one_or_none()
    if run is None:
        raise NotFoundError("Run not found.")
    job = (
        await session.execute(select(TrainingJob).where(TrainingJob.id == run.job_id))
    ).scalar_one()
    return run, job


@router.post(
    "/runs/{run_id}/events", summary="Report a training event", dependencies=[Allow("public")]
)
async def post_event(
    run_id: uuid.UUID,
    event: EventIn,
    session: DbSession,
    authorization: Annotated[str | None, Header()] = None,
) -> dict[str, Any]:
    run, job = await _authorize(session, run_id, authorization)
    return await ingest_event(session, run=run, job=job, event=event.model_dump())


@router.post(
    "/runs/{run_id}/events/batch",
    summary="Report events in a batch",
    dependencies=[Allow("public")],
)
async def post_events(
    run_id: uuid.UUID,
    payload: EventBatchIn,
    session: DbSession,
    authorization: Annotated[str | None, Header()] = None,
) -> dict[str, Any]:
    run, job = await _authorize(session, run_id, authorization)
    accepted = 0
    for item in payload.events:
        result = await ingest_event(session, run=run, job=job, event=item)
        accepted += 1 if result.get("accepted") else 0
    return {"accepted": accepted, "received": len(payload.events)}


@router.get(
    "/runs/{run_id}/control", summary="Is there a cancel request?", dependencies=[Allow("public")]
)
async def control(
    run_id: uuid.UUID,
    session: DbSession,
    authorization: Annotated[str | None, Header()] = None,
) -> dict[str, Any]:
    """The container polls periodically; this is another way it learns about a cancel request."""
    _run, job = await _authorize(session, run_id, authorization)
    return {
        "cancel_requested": job.cancel_requested_at is not None,
        "status": job.status,
    }


class AlertmanagerPayload(BaseModel):
    """Alertmanager webhook body (version 4); only `alerts` is read."""

    alerts: list[dict[str, Any]] = Field(default_factory=list, max_length=200)
    model_config = {"extra": "allow"}


@router.post(
    "/alerts",
    status_code=202,
    summary="Monitoring alert (Alertmanager receiver)",
    dependencies=[Allow("public")],
)
async def receive_alerts(
    payload: AlertmanagerPayload,
    authorization: Annotated[str | None, Header()] = None,
) -> dict[str, int]:
    """Identity: the shared `ALERT_WEBHOOK_TOKEN` (not a job token).

    nginx closes `/internal/` to the outside; the endpoint is reachable only from
    the container network (Alertmanager).
    """
    from app.services import monitoring_alerts

    monitoring_alerts.authorize(authorization)
    deliveries = await monitoring_alerts.forward(payload.alerts)
    return {"alerts": len(payload.alerts), "deliveries": deliveries}
