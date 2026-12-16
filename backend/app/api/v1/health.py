"""Saglik kontrolleri (Bolum 15.2)."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from fastapi import APIRouter, Response
from sqlalchemy import text

from app.api.deps import (
    Allow,
)
from app.core.config import settings
from app.db.session import get_sessionmaker
from app.services.queue import redis_healthy
from app.services.storage import storage_healthy

router = APIRouter(tags=["health"])


@router.get("/health", summary="Liveness", dependencies=[Allow("public")])
async def health() -> dict[str, Any]:
    # `api_docs`: arayuz API belgeleri baglantisini yalnizca aciksa gosterir.
    return {"status": "ok", "app": settings.app_name, "api_docs": settings.api_docs_active}


async def _db_healthy() -> bool:
    try:
        async with get_sessionmaker()() as session:
            await session.execute(text("SELECT 1"))
    except Exception:
        return False
    return True


async def _mlflow_healthy() -> bool:
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(f"{settings.mlflow_tracking_uri}/health")
            return response.status_code < 500
    except Exception:
        return False


@router.get(
    "/health/ready",
    summary="Readiness: DB, Redis, MinIO (MLflow aciksa o da)",
    dependencies=[Allow("public")],
)
async def readiness(response: Response) -> dict[str, Any]:
    db, redis, minio = await asyncio.gather(_db_healthy(), redis_healthy(), storage_healthy())
    checks = {"database": db, "redis": redis, "minio": minio}
    # MLflow istege bagli bir aynadir (ADR-0019): kapaliysa denetime girmez.
    if settings.mlflow_enabled:
        checks["mlflow"] = await _mlflow_healthy()
    ready = all(checks.values())
    if not ready:
        response.status_code = 503
    return {"status": "ready" if ready else "degraded", "checks": checks}
