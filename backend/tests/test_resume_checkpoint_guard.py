"""Devam edilecek checkpoint her iki yolda da dogrulanmali.

Koruma "Devam ettir" dugmesinin yolunda (`create_resume_job`) vardi ve
kardesi olan dogrudan job olusturma yolunda YOKTU. Canli dogrulandi:

    POST /api/v1/training/jobs
      template_key: audio-classification
      resume_from_checkpoint_id: <text-classification kosusunun checkpoint'i>
    -> HTTP 201

Konteyner ya cokerdi ya da - daha kotusu - yanlis bir baslangic
noktasindan sessizce egitirdi. Ikincisi B1'in aynisidir: dogru gorunen
bir sayi, yanlis bir seyi olcer.
"""

from __future__ import annotations

import inspect
import uuid
from typing import Any

import pytest
from app.core.errors import ConflictError, ForbiddenError, ValidationError
from app.db.base import utcnow

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


async def _make_checkpoint(
    project_id: uuid.UUID,
    *,
    template_key: str = "text-classification",
    base_model_id: uuid.UUID | None = None,
    deleted: bool = False,
):
    from app.db.session import session_scope
    from app.models.enums import JobStatus
    from app.models.outputs import Checkpoint
    from app.models.training import TrainingJob, TrainingRun

    async with session_scope() as session:
        job = TrainingJob(
            project_id=project_id,
            name=f"kaynak-{uuid.uuid4().hex[:6]}",
            template_key=template_key,
            base_model_id=base_model_id,
            config_json={},
            status=str(JobStatus.COMPLETED),
            stage="done",
            provider_kind="mock",
        )
        session.add(job)
        await session.flush()
        run = TrainingRun(job_id=job.id, project_id=project_id, seed=42)
        session.add(run)
        await session.flush()
        checkpoint = Checkpoint(
            run_id=run.id,
            step=10,
            s3_prefix=f"runs/{run.id}/checkpoints/step-10",
            size_bytes=1024,
            deleted_at=utcnow() if deleted else None,
        )
        session.add(checkpoint)
        await session.flush()
        return checkpoint.id


async def _guard(checkpoint_id: uuid.UUID, project_id: uuid.UUID, **kwargs: Any):
    from app.db.session import session_scope
    from app.services.training_jobs import assert_resume_checkpoint_usable

    async with session_scope() as session:
        return await assert_resume_checkpoint_usable(
            session,
            checkpoint_id,
            project_id=project_id,
            template_key=kwargs.get("template_key", "text-classification"),
            base_model_id=kwargs.get("base_model_id"),
        )


async def test_a_matching_checkpoint_passes(seeded: dict[str, Any]) -> None:
    """Regresyon kalkani: koruma dogru kullanimi engellemiyor."""
    checkpoint_id = await _make_checkpoint(seeded["project_id"])
    result = await _guard(checkpoint_id, seeded["project_id"])
    assert result.id == checkpoint_id


async def test_a_foreign_template_is_refused(seeded: dict[str, Any]) -> None:
    """Canli yasanan durum: metin checkpoint'i ses isine veriliyordu."""
    checkpoint_id = await _make_checkpoint(seeded["project_id"], template_key="text-classification")
    with pytest.raises(ValidationError) as error:
        await _guard(checkpoint_id, seeded["project_id"], template_key="audio-classification")
    assert error.value.code == "checkpoint_template_mismatch"
    # Kullanici NE YAPACAGINI ogrenmeli: devam etmek ile baslamak ayri.
    assert "init_from_model_version_id" in str(error.value)


async def test_a_deleted_checkpoint_is_refused(seeded: dict[str, Any]) -> None:
    checkpoint_id = await _make_checkpoint(seeded["project_id"], deleted=True)
    with pytest.raises(ConflictError) as error:
        await _guard(checkpoint_id, seeded["project_id"])
    assert error.value.code == "checkpoint_deleted"


async def test_another_projects_checkpoint_is_refused(seeded: dict[str, Any]) -> None:
    """Proje izolasyonu burada da gecerli."""
    checkpoint_id = await _make_checkpoint(seeded["project_id"])
    with pytest.raises(ForbiddenError) as error:
        await _guard(checkpoint_id, uuid.uuid4())
    assert error.value.code == "checkpoint_other_project"


async def test_a_different_base_model_is_refused(seeded: dict[str, Any]) -> None:
    """LoRA adaptoru baska bir mimarinin uzerine yuklenemez."""
    checkpoint_id = await _make_checkpoint(
        seeded["project_id"], base_model_id=seeded["base_model_id"]
    )
    with pytest.raises(ValidationError) as error:
        await _guard(checkpoint_id, seeded["project_id"], base_model_id=uuid.uuid4())
    assert error.value.code == "checkpoint_base_model_mismatch"


async def test_an_unknown_checkpoint_is_refused(seeded: dict[str, Any]) -> None:
    from app.core.errors import NotFoundError

    with pytest.raises(NotFoundError):
        await _guard(uuid.uuid4(), seeded["project_id"])


def test_both_creation_paths_run_the_guard() -> None:
    """Kardes yollarin AYNI korumadan gecmesi testle sabitlenir.

    Elle tutulan bir kural elle unutulur; bu hata tam olarak oyle
    olusmustu.
    """
    from app.services import training_jobs

    direct = inspect.getsource(training_jobs.create_job)
    assert "assert_resume_checkpoint_usable(" in direct
    # Kontrol job kaydedilmeden ONCE olmali.
    assert direct.index("assert_resume_checkpoint_usable") < direct.index("session.add(job)")

    resume = inspect.getsource(training_jobs.create_resume_job)
    assert "_resolve_resume_checkpoint(" in resume
