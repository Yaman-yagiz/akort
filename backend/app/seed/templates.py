"""Sablon registry'sini veritabanina senkronize eder.

Dogruluk kaynagi kod icindeki registry'dir; DB tablosu UI'in sorgulayabilmesi
ve job kayitlarinin referans verebilmesi icin tutulur.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.models.training import TrainingTemplate
from app.templates import all_templates

log = get_logger(__name__)


async def seed_templates(session: AsyncSession) -> None:
    for spec in all_templates():
        row = (
            await session.execute(
                select(TrainingTemplate).where(
                    TrainingTemplate.key == spec.key,
                    TrainingTemplate.version == spec.version,
                )
            )
        ).scalar_one_or_none()
        payload = {
            "name": spec.name,
            "description": spec.description,
            "modality": str(spec.modality),
            "task_type": str(spec.task_type),
            "config_schema_json": spec.config_schema(),
            "image_ref": spec.image_ref,
            "entrypoint": spec.entrypoint,
            "accepted_formats": [str(f) for f in spec.accepted_formats],
            "is_enabled": True,
        }
        if row is None:
            session.add(TrainingTemplate(key=spec.key, version=spec.version, **payload))
            log.info("seed.template_created", key=spec.key)
        else:
            for field, value in payload.items():
                setattr(row, field, value)
    await session.flush()
