"""v1 router toplayicisi."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import (
    approvals,
    audit,
    auth,
    base_models,
    credentials,
    dashboard,
    datasets,
    evaluations,
    exports,
    hardware,
    inference,
    infrastructure,
    labeling,
    local_models,
    models,
    projects,
    rag,
    roles,
    stream,
    tokens,
    training,
    users,
    views,
    webhooks,
)

api_router = APIRouter()
api_router.include_router(auth.router)
api_router.include_router(users.router)
api_router.include_router(roles.router)
api_router.include_router(projects.router)
api_router.include_router(datasets.router)
# Yerel modeller `/base-models/{id}`'den ONCE: aksi halde `local` UUID diye ayristirilir.
api_router.include_router(local_models.router)
api_router.include_router(base_models.router)
api_router.include_router(hardware.router)
api_router.include_router(training.router)
api_router.include_router(stream.router)
api_router.include_router(models.router)
api_router.include_router(exports.router)
api_router.include_router(evaluations.router)
api_router.include_router(labeling.router)
api_router.include_router(infrastructure.router)
api_router.include_router(dashboard.router)
api_router.include_router(audit.router)
api_router.include_router(credentials.router)
api_router.include_router(rag.router)
api_router.include_router(inference.router)
api_router.include_router(views.router)
api_router.include_router(tokens.router)
api_router.include_router(approvals.router)
api_router.include_router(webhooks.router)
