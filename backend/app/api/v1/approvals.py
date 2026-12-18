"""Two-person approval. Tag `approvals`: CANNOT be CALLED with a token."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    client_ip,
    get_project_for_user,
    require_project_permission,
)
from app.core.errors import AppError
from app.models.enterprise import ApprovalRequest
from app.models.identity import User
from app.services import approvals, registry
from app.services.audit import AuditAction, record_audit

router = APIRouter(prefix="/approval-requests", tags=["approvals"])


class ApprovalCreate(BaseModel):
    action: str = Field(min_length=1, max_length=60)
    model_version_id: uuid.UUID
    override_reason: str | None = Field(default=None, max_length=2000)
    config: dict[str, Any] = Field(default_factory=dict)


class Decision(BaseModel):
    note: str | None = Field(default=None, max_length=2000)


async def _notify(event: str, item: ApprovalRequest, actor: User) -> None:
    """Waiting for the approver to happen to see the request in the UI would
    turn the rule into "the request waits forever" in practice."""
    from app.services import webhooks

    await webhooks.emit(
        event,
        project_id=item.project_id,
        data={
            "approval_request_id": str(item.id),
            "action": item.action,
            "object_id": item.object_id,
            "status": item.status,
            "actor": actor.email,
        },
    )


async def _emails(session: Any, requests: list[ApprovalRequest]) -> dict[uuid.UUID, str]:
    ids = {r.requested_by_id for r in requests} | {r.decided_by_id for r in requests}
    ids.discard(None)
    if not ids:
        return {}
    rows = (await session.execute(select(User.id, User.email).where(User.id.in_(ids)))).all()
    return {row[0]: row[1] for row in rows}


async def _audit(
    session: Any, request: Request, user: User, action: str, item: ApprovalRequest, **detail: Any
) -> None:
    await record_audit(
        session,
        action=action,
        user_id=user.id,
        actor_email=user.email,
        object_type="approval_request",
        object_id=item.id,
        project_id=item.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"action": item.action, "object_id": item.object_id, **detail},
    )


@router.post(
    "", status_code=201, summary="Create an approval request", dependencies=[Allow("model:write")]
)
async def create_request(
    payload: ApprovalCreate, request: Request, session: DbSession, user: CurrentUser
) -> dict[str, Any]:
    version = await registry.get_version(session, payload.model_version_id)
    project_id = await registry.project_id_for_version(session, version)
    await get_project_for_user(session, project_id, user)
    item = await approvals.create(
        session,
        project_id=project_id,
        action=payload.action,
        object_id=version.id,
        payload={
            "override_reason": payload.override_reason,
            "config": payload.config,
        },
        user=user,
    )
    await _audit(session, request, user, AuditAction.APPROVAL_REQUEST, item)
    await session.commit()
    await _notify("approval.requested", item, user)
    return approvals.describe(item, emails={user.id: user.email})


@router.get("", summary="Approval requests", dependencies=[Allow("project:read")])
async def list_requests(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID = Query(),
    status: str | None = Query(default=None, max_length=20),
    object_id: uuid.UUID | None = Query(default=None),
) -> list[dict[str, Any]]:
    await get_project_for_user(session, project_id, user)
    stmt = select(ApprovalRequest).where(ApprovalRequest.project_id == project_id)
    if status:
        stmt = stmt.where(ApprovalRequest.status == status)
    if object_id:
        stmt = stmt.where(ApprovalRequest.object_id == str(object_id))
    items = list(
        (
            await session.execute(stmt.order_by(ApprovalRequest.created_at.desc()).limit(200))
        ).scalars()
    )
    emails = await _emails(session, items)
    return [approvals.describe(item, emails=emails) for item in items]


@router.post(
    "/{request_id}/approve", summary="Approve and execute", dependencies=[Allow("model:approve")]
)
async def approve_request(
    request_id: uuid.UUID,
    payload: Decision,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> dict[str, Any]:
    item = await approvals.get(session, request_id)
    project = await get_project_for_user(session, item.project_id, user)
    if item.action == approvals.PUBLISH:
        # A Hub publish cannot be undone and is the only job that goes outside: the
        # approver must be someone who could publish it themselves without the rule
        # (`export:publish`; maintainer, owner, admin). A contributor can also open
        # the request; `model:approve` is enough to reject it.
        await require_project_permission(session, user, project, "export:publish", request=request)
    result = await approvals.approve(session, item, approver=user, note=payload.note)
    requester = str(item.requested_by_id) if item.requested_by_id else None
    await _audit(
        session,
        request,
        user,
        AuditAction.APPROVAL_APPROVE,
        item,
        requested_by_id=requester,
        outcome=item.status,
    )
    if item.status == approvals.EXECUTED and item.action == approvals.PROMOTE:
        from app.services import model_card as card_service

        version = await registry.get_version(session, uuid.UUID(item.object_id))
        # If the gate could not be passed and it was promoted WITH A REASON,
        # `promote_override` is written as on the direct path (BUG-evalexp-16): the
        # approval path showed a promotion with a reason like an ordinary one.
        overridden = result.get("gate_allowed") is False
        await record_audit(
            session,
            action=(
                AuditAction.MODEL_PROMOTE_OVERRIDE if overridden else AuditAction.MODEL_PROMOTE
            ),
            user_id=user.id,
            actor_email=user.email,
            object_type="model_version",
            object_id=version.id,
            project_id=item.project_id,
            ip=client_ip(request),
            user_agent=request.headers.get("user-agent"),
            detail={
                "approval_request_id": str(item.id),
                "requested_by_id": requester,
                "approved_by_id": str(user.id),
                "override_reason": (item.payload_json or {}).get("override_reason"),
            },
        )
        await card_service.get_or_create_card(session, version)
    await session.commit()
    await _notify("approval.decided", item, user)

    if result.get("failed"):
        # The record was written first; the error is raised now.
        raise AppError(
            str(result.get("message")),
            code=str(result.get("error")),
            detail=dict(result.get("detail") or {}),
            status_code=int(result.get("status_code") or 409),
        )
    if item.action == approvals.PUBLISH and result.get("export_job_id"):
        from app.models.enums import ExportTarget
        from app.services import exports
        from app.services.queue import enqueue

        await enqueue(
            "run_export_job",
            str(result["export_job_id"]),
            queue=exports.queue_for_target(ExportTarget.HF_HUB),
        )
    emails = await _emails(session, [item])
    return {"request": approvals.describe(item, emails=emails), "result": result}


@router.post("/{request_id}/reject", summary="Reject", dependencies=[Allow("model:approve")])
async def reject_request(
    request_id: uuid.UUID,
    payload: Decision,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> dict[str, Any]:
    item = await approvals.get(session, request_id)
    await get_project_for_user(session, item.project_id, user)
    await approvals.reject(session, item, approver=user, note=payload.note)
    await _audit(session, request, user, AuditAction.APPROVAL_REJECT, item, note=payload.note)
    await session.commit()
    await _notify("approval.decided", item, user)
    return approvals.describe(item, emails=await _emails(session, [item]))


@router.post(
    "/{request_id}/cancel",
    summary="Cancel the request",
    dependencies=[Allow("authenticated", archived_ok=True)],
)
async def cancel_request(
    request_id: uuid.UUID, request: Request, session: DbSession, user: CurrentUser
) -> dict[str, Any]:
    item = await approvals.get(session, request_id)
    await approvals.cancel(session, item, user=user)
    await _audit(session, request, user, AuditAction.APPROVAL_CANCEL, item)
    await session.commit()
    return approvals.describe(item, emails=await _emails(session, [item]))
