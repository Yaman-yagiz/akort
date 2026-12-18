"""The disk limit during a run (DISK_RUNTIME_STOP_PERCENT).

The preflight only looked at the disk at start (85%). A long training run can
fill the disk during the run with its checkpoints and logs; a full disk also
stops Postgres and MinIO (it happened on the Mac: Postgres entered a restart
loop with `No space left on device`). On Arch the threshold was exceeded twice
during the lab night (2026-10-09).
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from .conftest import requires_docker
from .test_api_training import _create_job, _ready_dataset
from .test_training_pipeline_fixes import _running_job_with_run


class _Provider:
    def __init__(self) -> None:
        self.cancelled: list[tuple[str, int]] = []

    async def cancel(self, container_id: str, *, grace_seconds: int) -> None:
        self.cancelled.append((container_id, grace_seconds))


def test_the_disk_stop_sentence_is_translated() -> None:
    from app.services import failure_text
    from app.workers.runner import DISK_STOP_MESSAGE

    found = failure_text.recognize(DISK_STOP_MESSAGE.format(percent=97, threshold=95))
    assert found is not None
    code, _sentence, detail, rest = found
    assert code == "disk_full"
    assert detail == {"percent": 97, "threshold": 95}
    assert not rest


async def test_the_guard_is_off_at_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.config import settings
    from app.workers import runner

    monkeypatch.setattr(settings, "disk_runtime_stop_percent", 0)
    provider = _Provider()
    stop = await runner._watch_disk(provider, "c", uuid.uuid4(), uuid.uuid4())  # type: ignore[arg-type]
    assert stop is None
    assert provider.cancelled == []


@requires_docker
@pytest.mark.integration
async def test_a_full_disk_stops_the_training_and_fails_it_as_disk_full(
    monkeypatch: pytest.MonkeyPatch,
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    from app.compute.base import EXIT_CODE_TO_ERROR, RunOutcome
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.training import JobEvent, TrainingJob
    from app.services import disk
    from app.workers import runner
    from sqlalchemy import select

    readings = iter([80.0, 96.4])

    async def disk_status(session: Any) -> Any:
        return SimpleNamespace(used_percent=next(readings))

    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    job = await _create_job(
        client, researcher_headers, project_id, version_id, str(seeded["base_model_id"])
    )
    job_id, run_id, node_id = await _running_job_with_run(job["id"])

    # The fake measurement AFTER setup: the data upload also checks the disk.
    monkeypatch.setattr(disk, "disk_status", disk_status)
    monkeypatch.setattr(settings, "disk_runtime_stop_percent", 95)
    monkeypatch.setattr(settings, "disk_runtime_check_seconds", 0.01)
    provider = _Provider()
    stop = await runner._watch_disk(provider, "kap-1", job_id, run_id)  # type: ignore[arg-type]
    assert stop == runner.DiskStop(percent=96, threshold=95)
    assert provider.cancelled == [("kap-1", settings.job_container_stop_grace_seconds)]

    # Training writes a checkpoint on SIGTERM and exits with the cancel code; the
    # record is not cancelled but becomes `disk_full` with its reason.
    code, message = EXIT_CODE_TO_ERROR[3]
    status, _ = await runner._record_outcome(
        job_id,
        run_id,
        node_id,
        RunOutcome(exit_code=3, error_code=code, error_message=message),
        disk_stop=stop,
    )
    assert status == "failed"
    async with session_scope() as session:
        row = (
            await session.execute(select(TrainingJob).where(TrainingJob.id == job_id))
        ).scalar_one()
        events = list(
            (await session.execute(select(JobEvent).where(JobEvent.job_id == job_id))).scalars()
        )
    assert row.error_code == "disk_full"
    assert row.error_message == runner.DISK_STOP_MESSAGE.format(percent=96, threshold=95)
    warning = next(e for e in events if e.type == "warning")
    assert warning.payload_json == {
        "code": "disk_runtime_stop",
        "used_percent": 96.4,
        "threshold_percent": 95,
    }
