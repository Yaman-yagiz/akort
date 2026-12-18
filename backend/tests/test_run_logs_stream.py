"""The live log event carries the database sequence (GitHub #2).

When the user returns to a running training's page, the UI fetches the history
with `GET /runs/{id}/logs` and merges it with the live stream. The merge is free
of duplicates and gaps only if both sides use the SAME sequence number.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker


async def _run(project_id: uuid.UUID) -> tuple[uuid.UUID, uuid.UUID]:
    from app.db.session import session_scope
    from app.models.training import TrainingJob, TrainingRun

    async with session_scope() as session:
        job = TrainingJob(
            project_id=project_id,
            name=f"logs-{uuid.uuid4().hex[:6]}",
            template_key="text-classification",
            template_version="1",
            config_json={"seed": 42},
            status="running",
            stage="training",
            provider_kind="mock",
        )
        session.add(job)
        await session.flush()
        run = TrainingRun(job_id=job.id, project_id=project_id, seed=42)
        session.add(run)
        await session.flush()
        return job.id, run.id


@requires_docker
@pytest.mark.integration
async def test_published_log_lines_carry_the_stored_sequence(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.db.session import session_scope
    from app.models.training import TrainingJob, TrainingRun
    from app.services import events

    published: list[dict[str, Any]] = []

    async def capture(_channel: str, payload: dict[str, Any]) -> None:
        published.append(payload)

    monkeypatch.setattr(events, "publish", capture)
    job_id, run_id = await _run(seeded["project_id"])
    async with session_scope() as session:
        run = await session.get(TrainingRun, run_id)
        job = await session.get(TrainingJob, job_id)
        for message in ("model yukleniyor", "adim 1/10", "adim 2/10"):
            event = {"type": "log", "level": "INFO", "message": message}
            assert (await events.ingest_event(session, run=run, job=job, event=event))["accepted"]

    stored = (await client.get(f"/api/v1/runs/{run_id}/logs", headers=researcher_headers)).json()

    assert [line["seq"] for line in stored] == [1, 2, 3]
    assert [(p["message"], p["seq"]) for p in published] == [
        (line["message"], line["seq"]) for line in stored
    ]
    # A client returning to the page only asks for what comes after what it knows.
    tail = (
        await client.get(
            f"/api/v1/runs/{run_id}/logs", params={"after_seq": 2}, headers=researcher_headers
        )
    ).json()
    assert [line["message"] for line in tail] == ["adim 2/10"]
