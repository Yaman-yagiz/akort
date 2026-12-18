"""A job exceeding host RAM (OOMKilled) closes separately from GPU OOM and is not shrunk.

Docker sets the `OOMKilled` flag when host RAM is exceeded (cgroup limit or the
host's own OOM). This used to be written as "GPU bellegi yetersiz" too, and a
retry halving the batch was created: since model loading and data sit in host
RAM, the retry fails at the same place, and the user tries to fix the wrong
thing (VRAM).
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest

from .conftest import requires_docker
from .test_post_processing_failure import _load_job, _make_running_job, _Provider

pytestmark = [pytest.mark.integration, requires_docker]


async def _finalize_with(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, detail: dict
) -> tuple[Any, list[uuid.UUID]]:
    from app.compute.base import EXIT_OOM, RunOutcome
    from app.services import training_jobs
    from app.workers import runner

    job_id, run_id = await _make_running_job(seeded["project_id"], template_key="llm-sft-lora")
    retried: list[uuid.UUID] = []

    async def fake_retry(session: Any, job: Any, **kwargs: Any) -> None:
        retried.append(job.id)

    async def no_archive(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(training_jobs, "create_downscaled_retry", fake_retry)
    monkeypatch.setattr(runner, "_archive_logs", no_archive)
    outcome = RunOutcome(
        exit_code=EXIT_OOM,
        error_code="oom",
        error_message="GPU bellegi yetersiz (OOM).",
        detail=detail,
    )
    await runner._finalize(job_id, run_id, uuid.uuid4(), outcome, tmp_path, _Provider(), "c0ffee")
    return await _load_job(job_id), retried


async def test_host_oom_is_its_own_error_and_is_not_downscaled(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.models.enums import JobErrorCode, JobStatus
    from app.schemas.failure import failure_out

    job, retried = await _finalize_with(
        seeded, monkeypatch, tmp_path, {"host_oom": True, "memory_limit_mb": 7464}
    )

    assert job.status == str(JobStatus.FAILED)
    assert job.error_code == str(JobErrorCode.HOST_OOM)
    assert "host RAM sinirini (7464 MB)" in (job.error_message or "")
    assert "GPU" not in (job.error_message or "")
    assert retried == []
    # The UI builds the summary from the code; the limit number comes in the detail.
    failure = failure_out("training", job.error_message, job.error_code)
    assert failure is not None
    assert failure.code == "host_oom"
    assert failure.detail.get("limit_mb") == 7464


async def test_a_gpu_oom_still_gets_the_single_downscaled_retry(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.models.enums import JobErrorCode

    job, retried = await _finalize_with(seeded, monkeypatch, tmp_path, {})

    assert job.error_code == str(JobErrorCode.OOM)
    assert retried == [job.id]


async def test_a_cancelled_job_is_never_downscaled_and_retried(seeded: dict[str, Any]) -> None:
    """A job hitting GPU OOM while writing the cancel checkpoint is not requeued."""
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.training import TrainingJob
    from app.services.training_jobs import create_downscaled_retry
    from sqlalchemy import select

    job_id, _run_id = await _make_running_job(seeded["project_id"], template_key="llm-sft-lora")
    async with session_scope() as session:
        job = (
            await session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
        ).scalar_one()
        job.cancel_requested_at = utcnow()
        job.config_json = {**(job.config_json or {}), "per_device_batch_size": 4}
        assert await create_downscaled_retry(session, job) is None


async def test_a_job_that_ran_out_while_loading_retries_in_4bit(seeded: dict[str, Any]) -> None:
    from app.db.session import session_scope
    from app.models.training import TrainingJob
    from app.services.training_jobs import create_downscaled_retry
    from sqlalchemy import select

    job_id, _run_id = await _make_running_job(seeded["project_id"], template_key="llm-sft-lora")
    async with session_scope() as session:
        job = (
            await session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
        ).scalar_one()
        job.config_json = {
            **(job.config_json or {}),
            "quantization": "none",
            "per_device_batch_size": 2,
            "max_seq_length": 1024,
        }
        retry = await create_downscaled_retry(session, job, during_load=True)
        assert retry is not None
        assert retry.config_json["quantization"] == "4bit-nf4"
        # The batch is left untouched: batch has no effect on loading.
        assert retry.config_json["per_device_batch_size"] == 2
