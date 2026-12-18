"""Job-creation gate while network egress is off (ALLOW_TRAINING_EGRESS=false).

The training preflight already reported this (training_jobs.egress_preflight_issues).
Evaluation, export and RAG jobs, however, entered the queue even when the model could
not be loaded without internet, and then failed in the container with "model could
not be downloaded". Here the same rule (compute/egress.preflight_findings) is applied
BEFORE the job is created: if there is a blocking finding, a clear 422 is returned.

Warnings (for example, network isolation not being enforceable on local-process) do
not stop job creation; they are shown in the training preflight.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Iterable

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import ValidationError
from app.models.model import BaseModelCatalog, FineTunedModel, ModelVersion
from app.models.outputs import Checkpoint
from app.models.training import TrainingJob, TrainingRun

ModelRef = tuple[str | None, str | None]
"""(Hugging Face kimligi, katalogdaki yerel yol)"""


async def assert_models_available_offline(models: Iterable[ModelRef], *, purpose: str) -> None:
    """Whether every model can be loaded while network egress is off; 422 if not."""
    if settings.allow_training_egress:
        return
    from app.compute import egress

    for hf_id, local_path in models:
        if not hf_id and not local_path:
            continue
        findings = await asyncio.to_thread(
            egress.preflight_findings,
            provider=settings.compute_provider,
            allow_egress=False,
            hf_home=settings.hf_home,
            shared_cache=settings.training_hf_cache_volume,
            model_ref=hf_id,
            local_path=local_path,
        )
        blocking = next((f for f in findings if f.severity == "error"), None)
        if blocking is not None:
            raise ValidationError(
                blocking.message,
                code=blocking.code,
                detail={**blocking.detail, "purpose": purpose},
            )


def _ref(model: BaseModelCatalog | None) -> ModelRef:
    return (model.hf_id, model.local_path) if model is not None else (None, None)


async def base_model_of_version(session: AsyncSession, version_id: uuid.UUID) -> ModelRef:
    """Base model of the version (the LoRA adapter is loaded on top of it)."""
    row = (
        await session.execute(
            select(BaseModelCatalog)
            .join(FineTunedModel, FineTunedModel.base_model_id == BaseModelCatalog.id)
            .join(ModelVersion, ModelVersion.fine_tuned_model_id == FineTunedModel.id)
            .where(ModelVersion.id == version_id)
        )
    ).scalar_one_or_none()
    return _ref(row)


async def base_model_of_checkpoint(session: AsyncSession, checkpoint_id: uuid.UUID) -> ModelRef:
    """Base model of the checkpoint's run."""
    row = (
        await session.execute(
            select(BaseModelCatalog)
            .join(TrainingJob, TrainingJob.base_model_id == BaseModelCatalog.id)
            .join(TrainingRun, TrainingRun.job_id == TrainingJob.id)
            .join(Checkpoint, Checkpoint.run_id == TrainingRun.id)
            .where(Checkpoint.id == checkpoint_id)
        )
    ).scalar_one_or_none()
    return _ref(row)
