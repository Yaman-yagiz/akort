"""Evaluation run cancellation: immediate in the queue, by stopping the container while running.

Live (2026-10-09): there was no cancel path. The test measurement of an ASR
model stuck in a loop (old evaluator, CPU) held the GPU lane for 4 h 9 min; the
training behind it waited that long.
"""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from .conftest import requires_docker
from .test_evaluation_suite_delete import _run, _suite

pytestmark = [pytest.mark.integration, requires_docker]


async def _status(run_id: uuid.UUID) -> Any:
    from app.db.session import session_scope
    from app.models.evaluation import EvaluationRun

    async with session_scope() as session:
        return await session.get(EvaluationRun, run_id)


async def test_a_queued_run_is_cancelled_at_once(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    suite = await _suite(client, researcher_headers, seeded["project_id"])
    run_id = await _run(suite, status="queued")

    response = await client.post(
        f"/api/v1/evaluation-runs/{run_id}/cancel", headers=researcher_headers
    )
    assert response.status_code == 200, response.text
    run = await _status(run_id)
    assert run.status == "cancelled"
    assert run.cancel_requested_at is not None and run.finished_at is not None

    detail = (
        await client.get(f"/api/v1/evaluation-runs/{run_id}", headers=researcher_headers)
    ).json()
    assert detail["status"] == "cancelled"
    assert detail["failure"]["code"] == "evaluation_cancelled"


async def test_a_running_run_records_the_request_for_the_runner(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    suite = await _suite(client, researcher_headers, seeded["project_id"])
    run_id = await _run(suite, status="running")

    response = await client.post(
        f"/api/v1/evaluation-runs/{run_id}/cancel", headers=researcher_headers
    )
    assert response.status_code == 200, response.text
    assert "being stopped" in response.json()["message"]
    run = await _status(run_id)
    assert run.status == "running", "the runner closes the running run"
    assert run.cancel_requested_at is not None


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled"])
async def test_a_finished_run_cannot_be_cancelled(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any], status: str
) -> None:
    suite = await _suite(client, researcher_headers, seeded["project_id"])
    run_id = await _run(suite, status=status)
    response = await client.post(
        f"/api/v1/evaluation-runs/{run_id}/cancel", headers=researcher_headers
    )
    assert response.status_code == 409
    assert response.json()["code"] == "evaluation_terminal"


class _Provider:
    """The container runs until the cancel signal; on cancel it exits with 143."""

    def __init__(self) -> None:
        self.stopped = asyncio.Event()
        self.cancelled_with: int | None = None
        self.cleaned = False

    async def wait(self, _container_id: str) -> Any:
        await asyncio.wait_for(self.stopped.wait(), timeout=10)
        return SimpleNamespace(exit_code=143, error_message=None)

    async def cancel(self, _container_id: str, *, grace_seconds: int) -> None:
        self.cancelled_with = grace_seconds
        self.stopped.set()

    async def cleanup(self, _container_id: str) -> None:
        self.cleaned = True

    async def stream_logs(self, _container_id: str) -> Any:
        if False:  # pragma: no cover - a container that produces no logs
            yield ""


async def test_the_runner_stops_the_container_and_drops_partial_predictions(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import settings
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.evaluation import EvaluationRun
    from app.services import evaluation, storage
    from app.workers import evaluation_runner

    monkeypatch.setattr(evaluation_runner, "CANCEL_POLL_SECONDS", 0.01)
    suite = await _suite(client, researcher_headers, seeded["project_id"])
    run_id = await _run(suite, status="running")
    workspace = tmp_path / f"eval-{run_id}"
    (workspace / "output").mkdir(parents=True)
    provider = _Provider()

    async def cancel_soon() -> None:
        await asyncio.sleep(0.05)
        async with session_scope() as session:
            (await session.get(EvaluationRun, run_id)).cancel_requested_at = utcnow()

    canceller = asyncio.create_task(cancel_soon())
    result = await evaluation_runner._run_launched(
        provider, SimpleNamespace(container_id="c" * 12), run_id, workspace
    )
    await canceller

    assert result["status"] == "cancelled"
    assert provider.cancelled_with == settings.job_container_stop_grace_seconds
    assert provider.cleaned and not workspace.exists()
    run = await _status(run_id)
    assert run.status == "cancelled" and run.finished_at is not None
    assert not await storage.object_exists(
        settings.s3_bucket_artifacts, evaluation.predictions_key(run_id)
    ), "partial predictions are neither scored nor left in storage"


async def test_an_interrupted_run_that_was_cancelled_stays_cancelled(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """A worker interruption (restart) does not turn a cancel request into a failure."""
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.evaluation import EvaluationRun
    from app.workers import supervision

    suite = await _suite(client, researcher_headers, seeded["project_id"])
    run_id = await _run(suite, status="running")
    async with session_scope() as session:
        (await session.get(EvaluationRun, run_id)).cancel_requested_at = utcnow()

    await supervision._close_evaluation(str(run_id), "Worker stopped.")
    assert (await _status(run_id)).status == "cancelled"
