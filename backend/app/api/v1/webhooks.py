"""Webhook management (admin only). The signing secret and the full URL are never
returned in any response."""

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
)
from app.core.errors import NotFoundError, ValidationError
from app.models.enterprise import Webhook, WebhookDelivery
from app.models.identity import Project, User
from app.schemas.common import DeleteConfirmation
from app.services import webhooks
from app.services.audit import AuditAction, record_audit

router = APIRouter(prefix="/webhooks", tags=["webhooks"])


class WebhookCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    url: str = Field(min_length=8, max_length=2000)
    events: list[str] = Field(min_length=1, max_length=20)
    # The secret comes FROM THE USER: the same value must be set on the receiving side too.
    secret: str = Field(min_length=webhooks.MIN_SECRET_LENGTH, max_length=500)
    project_id: uuid.UUID | None = None


class WebhookUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    url: str | None = Field(default=None, min_length=8, max_length=2000)
    events: list[str] | None = Field(default=None, min_length=1, max_length=20)
    secret: str | None = Field(default=None, min_length=webhooks.MIN_SECRET_LENGTH, max_length=500)
    is_active: bool | None = None


async def _audit(
    session: DbSession,
    request: Request,
    user: User,
    action: str,
    hook: Webhook,
    detail: dict[str, Any],
) -> None:
    await record_audit(
        session,
        action=action,
        user_id=user.id,
        actor_email=user.email,
        object_type="webhook",
        object_id=hook.id,
        project_id=hook.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"name": hook.name, "url_hint": hook.url_hint, **detail},
    )


async def _last_deliveries(
    session: DbSession, ids: list[uuid.UUID]
) -> dict[uuid.UUID, WebhookDelivery]:
    if not ids:
        return {}
    rows = (
        await session.execute(
            select(WebhookDelivery)
            .where(WebhookDelivery.webhook_id.in_(ids))
            .order_by(WebhookDelivery.created_at.desc())
        )
    ).scalars()
    last: dict[uuid.UUID, WebhookDelivery] = {}
    for row in rows:
        last.setdefault(row.webhook_id, row)
    return last


@router.get(
    "/events", summary="Events you can subscribe to", dependencies=[Allow("webhooks:manage")]
)
async def list_events(_admin: CurrentUser) -> dict[str, Any]:
    return {
        "events": [{"key": key, "description": text} for key, text in webhooks.EVENTS.items()],
        "signature": {
            "header": "X-Akort-Signature",
            "timestamp_header": "X-Akort-Timestamp",
            "scheme": "v1=HMAC-SHA256(secret, '<timestamp>.<body>')",
        },
        "min_secret_length": webhooks.MIN_SECRET_LENGTH,
    }


@router.get("", summary="Webhooks", dependencies=[Allow("webhooks:manage")])
async def list_webhooks(
    session: DbSession, _admin: CurrentUser, project_id: uuid.UUID | None = Query(default=None)
) -> list[dict[str, Any]]:
    stmt = select(Webhook).order_by(Webhook.created_at.desc())
    if project_id is not None:
        stmt = stmt.where(Webhook.project_id == project_id)
    hooks = list((await session.execute(stmt)).scalars())
    last = await _last_deliveries(session, [h.id for h in hooks])
    return [webhooks.describe(h, last=last.get(h.id)) for h in hooks]


@router.post(
    "", status_code=201, summary="Create a webhook", dependencies=[Allow("webhooks:manage")]
)
async def create_webhook(
    payload: WebhookCreate, request: Request, session: DbSession, admin: CurrentUser
) -> dict[str, Any]:
    if payload.project_id is not None:
        exists = (
            await session.execute(select(Project.id).where(Project.id == payload.project_id))
        ).scalar_one_or_none()
        if exists is None:
            raise NotFoundError("Project not found.")
    hook = await webhooks.create(
        session,
        name=payload.name,
        url=payload.url,
        events=payload.events,
        secret=payload.secret,
        project_id=payload.project_id,
        user_id=admin.id,
    )
    await _audit(session, request, admin, AuditAction.WEBHOOK_CREATE, hook, {"events": hook.events})
    await session.commit()
    return webhooks.describe(hook)


@router.patch("/{webhook_id}", summary="Update a webhook", dependencies=[Allow("webhooks:manage")])
async def update_webhook(
    webhook_id: uuid.UUID,
    payload: WebhookUpdate,
    request: Request,
    session: DbSession,
    admin: CurrentUser,
) -> dict[str, Any]:
    hook = await webhooks.get(session, webhook_id)
    changed = await webhooks.update(
        session,
        hook,
        name=payload.name,
        url=payload.url,
        events=payload.events,
        secret=payload.secret,
        is_active=payload.is_active,
    )
    # NAMES of the changed fields, not the values: the secret and the URL are not recorded.
    await _audit(session, request, admin, AuditAction.WEBHOOK_UPDATE, hook, {"changed": changed})
    await session.commit()
    return webhooks.describe(hook)


@router.post(
    "/{webhook_id}/delete", summary="Delete a webhook", dependencies=[Allow("webhooks:manage")]
)
async def delete_webhook(
    webhook_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    admin: CurrentUser,
) -> dict[str, Any]:
    hook = await webhooks.get(session, webhook_id)
    if payload.confirm_name.strip() != hook.name:
        raise ValidationError("To confirm, type the webhook name.", code="confirmation_mismatch")
    await _audit(
        session, request, admin, AuditAction.WEBHOOK_DELETE, hook, {"reason": payload.reason}
    )
    await session.delete(hook)
    await session.commit()
    return {"deleted": True, "id": str(webhook_id)}


@router.post(
    "/{webhook_id}/test",
    status_code=202,
    summary="Send a test notification",
    dependencies=[Allow("webhooks:manage")],
)
async def test_webhook(
    webhook_id: uuid.UUID, session: DbSession, admin: CurrentUser
) -> dict[str, Any]:
    """For trying out signature verification while setting up the receiver. Produces no
    real event."""
    hook = await webhooks.get(session, webhook_id)
    delivery = await webhooks.queue_delivery(
        session,
        hook,
        webhooks.TEST_EVENT,
        {"message": "Akort test notification", "requested_by": admin.email},
    )
    await session.commit()
    await webhooks.enqueue_delivery(delivery.id)
    return webhooks.describe_delivery(delivery)


@router.get(
    "/{webhook_id}/deliveries", summary="Delivery history", dependencies=[Allow("webhooks:manage")]
)
async def list_deliveries(
    webhook_id: uuid.UUID,
    session: DbSession,
    _admin: CurrentUser,
    limit: int = Query(default=50, ge=1, le=200),
) -> list[dict[str, Any]]:
    await webhooks.get(session, webhook_id)
    rows = (
        await session.execute(
            select(WebhookDelivery)
            .where(WebhookDelivery.webhook_id == webhook_id)
            .order_by(WebhookDelivery.created_at.desc())
            .limit(limit)
        )
    ).scalars()
    return [webhooks.describe_delivery(row) for row in rows]


@router.post(
    "/{webhook_id}/deliveries/{delivery_id}/redeliver",
    status_code=202,
    summary="Retry a delivery",
    dependencies=[Allow("webhooks:manage")],
)
async def redeliver(
    webhook_id: uuid.UUID, delivery_id: uuid.UUID, session: DbSession, _admin: CurrentUser
) -> dict[str, Any]:
    delivery = (
        await session.execute(
            select(WebhookDelivery).where(
                WebhookDelivery.id == delivery_id, WebhookDelivery.webhook_id == webhook_id
            )
        )
    ).scalar_one_or_none()
    if delivery is None:
        raise NotFoundError("Delivery not found.")
    await webhooks.redeliver(session, delivery)
    await session.commit()
    await webhooks.enqueue_delivery(delivery.id)
    return webhooks.describe_delivery(delivery)
