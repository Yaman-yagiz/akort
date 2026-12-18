"""Two-person rule: promotion and publishing need approval from someone OTHER than the requester.

Why this module exists
----------------------
The promotion gate and the evidence gate check what a model is BASED ON.
Both are open to a single person's decision: the person who overrides the
gate is the person who writes the override. The audit log records this but
does NOT PREVENT it.

In enterprise settings two irreversible operations - promotion to production
and external publishing - require four eyes. This module provides that.

Design decisions
----------------
- **No silent conversion.** When the rule is on, the promote endpoint does not
  turn the operation into something else (e.g. a request); it rejects with a
  `two_person_rule` error and the client explicitly creates an approval
  request. An endpoint doing something other than what it says when called
  misleads whoever reads the API.
- **No approving your own request.** The approver cannot be the requester.
- **The gate is re-evaluated at approval time.** Between request and approval
  a file may have gone missing or a better version may have been promoted.
  The approver decides on the facts at APPROVAL time, not at request time.
- **No approval with a token.** A CI pipeline approving its own request with
  another user's token would defeat the rule.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import AppError, ConflictError, ForbiddenError, NotFoundError, ValidationError
from app.db.base import utcnow
from app.models.enterprise import ApprovalRequest
from app.models.identity import Project, User

PROMOTE = "model_version.promote"
PUBLISH = "model_version.publish"
ACTIONS = frozenset({PROMOTE, PUBLISH})

PENDING = "pending"
EXECUTED = "executed"
REJECTED = "rejected"
CANCELLED = "cancelled"
FAILED = "failed"


def two_person_error(action: str) -> ConflictError:
    return ConflictError(
        "In this project this action requires two-person approval. Create an approval "
        "request; someone other than you must approve it.",
        code="two_person_rule",
        detail={"action": action},
    )


async def project_requires_approval(session: AsyncSession, project_id: uuid.UUID) -> bool:
    project = (
        await session.execute(select(Project).where(Project.id == project_id))
    ).scalar_one_or_none()
    return bool(project and project.require_two_person)


async def create(
    session: AsyncSession,
    *,
    project_id: uuid.UUID,
    action: str,
    object_id: uuid.UUID,
    payload: dict[str, Any],
    user: User,
) -> ApprovalRequest:
    if action not in ACTIONS:
        raise ValidationError(
            f"Unknown action: '{action}'.",
            code="unknown_approval_action",
            detail={"allowed": sorted(ACTIONS)},
        )
    if action == PROMOTE:
        from app.models.enums import ModelVersionStatus
        from app.services import registry

        # A request that can never be executed is not created: the approver must
        # not say "approved" and then hit an invalid transition.
        version = await registry.get_version(session, object_id)
        allowed = registry.ALLOWED_STATUS_TRANSITIONS.get(
            ModelVersionStatus(version.status), frozenset()
        )
        if ModelVersionStatus.PROMOTED not in allowed:
            raise ConflictError(
                f"The version is '{version.status}'; it must be validated before promotion.",
                code="invalid_model_status_transition",
                detail={"allowed": sorted(str(s) for s in allowed)},
            )
        # The gate is also checked at REQUEST time: for a gate that requires a
        # justification, a request without one would hand the approver a job that
        # can never run. The gate is RE-evaluated at approval time (it may change).
        gate = await registry.evaluate_promote_gate(session, version)
        reason = (payload.get("override_reason") or "").strip()
        if not gate.allowed and (not gate.requires_override or not reason):
            await registry._emit_gate_blocked(session, version, gate="promote", reason=gate.reason)
            raise ConflictError(
                gate.reason
                + ("" if not gate.requires_override else " Add a justification to the request."),
                code="promote_blocked"
                if not gate.requires_override
                else "promote_gate_override_required",
                detail={"gate": gate.model_dump()},
            )
    if action == PUBLISH:
        from app.services import exports, registry

        version = await registry.get_version(session, object_id)
        # Hard blockers of the publish gate (no checkpoint, missing compliance file,
        # mock) are shown at request time; the approver should not have to discover them.
        readiness = await exports.publish_readiness(session, version)
        errors = [b for b in readiness.blockers if b.severity == "error"]
        if errors:
            await registry._emit_gate_blocked(
                session, version, gate="publish", reason=errors[0].message
            )
            raise ConflictError(
                errors[0].message,
                code=errors[0].code,
                detail={"blockers": [b.to_dict() for b in readiness.blockers]},
            )
    existing = (
        await session.execute(
            select(ApprovalRequest).where(
                ApprovalRequest.action == action,
                ApprovalRequest.object_id == str(object_id),
                ApprovalRequest.status == PENDING,
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        # A second pending request for the same job would lead two approvers to do
        # the same thing twice.
        raise ConflictError(
            "There is already a pending approval request for this action.",
            code="approval_already_pending",
            detail={"approval_request_id": str(existing.id)},
        )
    request = ApprovalRequest(
        project_id=project_id,
        action=action,
        object_type="model_version",
        object_id=str(object_id),
        payload_json=payload,
        status=PENDING,
        requested_by_id=user.id,
    )
    session.add(request)
    await session.flush()
    return request


async def get(session: AsyncSession, request_id: uuid.UUID) -> ApprovalRequest:
    request = (
        await session.execute(select(ApprovalRequest).where(ApprovalRequest.id == request_id))
    ).scalar_one_or_none()
    if request is None:
        raise NotFoundError("Approval request not found.")
    return request


def _assert_pending(request: ApprovalRequest) -> None:
    if request.status != PENDING:
        raise ConflictError(
            f"The request is '{request.status}'; it cannot be decided.",
            code="approval_not_pending",
        )


async def _execute(
    session: AsyncSession, request: ApprovalRequest, approver: User
) -> dict[str, Any]:
    from app.models.enums import ExportTarget, ModelVersionStatus
    from app.services import exports, registry

    version = await registry.get_version(session, uuid.UUID(request.object_id))
    if request.action == PROMOTE:
        updated, gate = await registry.change_status(
            session,
            version,
            target=ModelVersionStatus.PROMOTED,
            user_id=approver.id,
            override_reason=(request.payload_json or {}).get("override_reason"),
        )
        return {
            "status": updated.status,
            "gate_allowed": gate.allowed if gate else None,
            "gate_reason": gate.reason if gate else None,
        }
    job = await exports.create_export_job(
        session,
        model_version_id=version.id,
        target=ExportTarget.HF_HUB,
        config=dict((request.payload_json or {}).get("config") or {}),
        user_id=request.requested_by_id or approver.id,
    )
    return {"export_job_id": str(job.id)}


async def approve(
    session: AsyncSession, request: ApprovalRequest, *, approver: User, note: str | None
) -> dict[str, Any]:
    _assert_pending(request)
    if request.requested_by_id == approver.id:
        raise ForbiddenError(
            "You cannot approve your own request; the two-person rule needs someone else's "
            "approval.",
            code="self_approval_forbidden",
        )
    request.decided_by_id = approver.id
    request.decided_at = utcnow()
    request.decision_note = note
    try:
        # Savepoint: if execution fails halfway, the changes IT made are rolled
        # back, while the request's FAILED state stays in the outer transaction.
        async with session.begin_nested():
            result = await _execute(session, request, approver)
    except AppError as exc:
        # If the gate fails at approval time the request is closed as FAILED and
        # the reason is recorded. The error is NOT raised HERE: if it were, the
        # error handler's rollback would also erase the FAILED state and the
        # request would look "pending" forever. The endpoint records first,
        # then returns the error.
        request.status = FAILED
        request.result_json = {
            "error": exc.code,
            "message": str(exc.message),
            "status_code": exc.status_code,
            # Detail may carry values that cannot be written to JSON, like UUID.
            "detail": json.loads(json.dumps(exc.detail, default=str)),
        }
        await session.flush()
        return {"failed": True, **request.result_json}
    request.status = EXECUTED
    request.result_json = result
    await session.flush()
    return result


async def reject(
    session: AsyncSession, request: ApprovalRequest, *, approver: User, note: str | None
) -> None:
    _assert_pending(request)
    if request.requested_by_id == approver.id:
        raise ForbiddenError(
            "You cannot reject your own request; cancel it.", code="self_approval_forbidden"
        )
    if not (note or "").strip():
        # A rejection without a reason means the requester does not know what to fix.
        raise ValidationError(
            "A rejection needs a written reason.", code="rejection_reason_required"
        )
    request.status = REJECTED
    request.decided_by_id = approver.id
    request.decided_at = utcnow()
    request.decision_note = note
    await session.flush()


async def cancel(session: AsyncSession, request: ApprovalRequest, *, user: User) -> None:
    _assert_pending(request)
    if request.requested_by_id != user.id:
        raise ForbiddenError("Only the requester can cancel the request.", code="not_request_owner")
    request.status = CANCELLED
    request.decided_at = utcnow()
    await session.flush()


def describe(request: ApprovalRequest, *, emails: dict[uuid.UUID, str]) -> dict[str, Any]:
    return {
        "id": str(request.id),
        "project_id": str(request.project_id),
        "action": request.action,
        "object_type": request.object_type,
        "object_id": request.object_id,
        "payload": request.payload_json,
        "status": request.status,
        "requested_by": emails.get(request.requested_by_id) if request.requested_by_id else None,
        "requested_by_id": str(request.requested_by_id) if request.requested_by_id else None,
        "decided_by": emails.get(request.decided_by_id) if request.decided_by_id else None,
        "decided_at": request.decided_at.isoformat() if request.decided_at else None,
        "decision_note": request.decision_note,
        "result": request.result_json,
        "created_at": request.created_at.isoformat() if request.created_at else None,
    }
