"""MLflow entegrasyonu (istege bagli ayna, ADR-0019).

MLflow YALNIZCA run, parametre ve metrik kopyasi icindir. Model Registry
KULLANILMAZ; versiyonlarin ve metriklerin dogruluk kaynagi PostgreSQL'dir ve
arayuz MLflow'dan hicbir sey okumaz. `MLFLOW_TRACKING_URI` bossa buradaki her
cagri hicbir sey yapmaz (servis kurulu degildir).
"""

from __future__ import annotations

import asyncio
from typing import Any

from app.core.config import settings
from app.core.logging import get_logger

log = get_logger(__name__)


def _client() -> Any:
    from mlflow.tracking import MlflowClient

    return MlflowClient(tracking_uri=settings.mlflow_tracking_uri)


def _create_run_sync(experiment_name: str, run_name: str, tags: dict[str, str]) -> str | None:
    client = _client()
    experiment = client.get_experiment_by_name(experiment_name)
    experiment_id = (
        experiment.experiment_id
        if experiment is not None
        else client.create_experiment(experiment_name)
    )
    run = client.create_run(experiment_id=experiment_id, run_name=run_name, tags=tags)
    return str(run.info.run_id)


async def create_run(
    *, experiment_name: str, run_name: str, tags: dict[str, str] | None = None
) -> str | None:
    """MLflow'da bir run olusturur ve run_id dondurur.

    MLflow erisilemezse egitim engellenmez; run_id None kalir ve bu durum
    loglanir (izleme kaybi, is kaybi degil).
    """

    if not settings.mlflow_enabled:
        return None
    try:
        return await asyncio.to_thread(_create_run_sync, experiment_name, run_name, tags or {})
    except Exception as exc:
        log.warning("mlflow.create_run_failed", error=str(exc))
        return None


def _log_params_sync(run_id: str, params: dict[str, Any]) -> None:
    client = _client()
    for key, value in params.items():
        try:
            client.log_param(run_id, key[:250], str(value)[:500])
        except Exception:  # noqa: S112 - tek parametre hatasi run'i durdurmaz
            continue


async def log_params(run_id: str, params: dict[str, Any]) -> None:
    if not settings.mlflow_enabled:
        return
    try:
        await asyncio.to_thread(_log_params_sync, run_id, params)
    except Exception as exc:
        log.warning("mlflow.log_params_failed", error=str(exc))


def _set_terminated_sync(run_id: str, status: str) -> None:
    _client().set_terminated(run_id, status)


async def set_terminated(run_id: str, *, status: str = "FINISHED") -> None:
    if not settings.mlflow_enabled:
        return
    try:
        await asyncio.to_thread(_set_terminated_sync, run_id, status)
    except Exception as exc:
        log.warning("mlflow.set_terminated_failed", error=str(exc))


def _log_metric_sync(run_id: str, key: str, value: float, step: int) -> None:
    _client().log_metric(run_id, key.replace("/", "_"), value, step=step)


async def log_metric(run_id: str, key: str, value: float, *, step: int = 0) -> None:
    """Tek bir metrigi MLflow'a yazar (hata egitimi durdurmaz)."""
    if not settings.mlflow_enabled:
        return
    try:
        await asyncio.to_thread(_log_metric_sync, run_id, key, value, step)
    except Exception as exc:
        log.warning("mlflow.log_metric_failed", error=str(exc), key=key)
