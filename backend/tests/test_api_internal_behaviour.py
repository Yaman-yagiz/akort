"""Behaviour of the job container's internal endpoints: event reporting and the cancel query.

The container comes with a job token specific to its own run (`create_job_token`).
The token only writes to its own run and reads its own job's cancel request; a user
access token, another run's token and a missing header are rejected and leave no
trace on the run. Accepted events show up in the run's read endpoints
(`/runs/{id}`, `/metrics`, `/logs`, `/checkpoints`, `/events`) and are
published to the live stream. When the user asks to cancel, the container learns
it from the `control` endpoint.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

import pytest

from .conftest import requires_docker
from .test_api_checkpoints_behaviour import _user
from .test_api_runs_behaviour import _AsgiStream, _sse_events

pytestmark = [pytest.mark.integration, requires_docker]


async def _project(client: Any, headers: dict[str, str]) -> str:
    response = await client.post(
        "/api/v1/projects",
        json={"name": f"ic-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


async def _job(project_id: str, *, status: str = "running") -> dict[str, Any]:
    """A running (or queued) job, its run and the run-specific job token."""
    from app.core.security import create_job_token
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.training import TrainingJob, TrainingRun

    async with session_scope() as session:
        job = TrainingJob(
            project_id=uuid.UUID(project_id),
            name=f"ic-is-{uuid.uuid4().hex[:6]}",
            template_key="text-classification",
            template_version="1",
            config_json={"seed": 42},
            status=status,
            stage="training" if status == "running" else "queued",
            provider_kind="local-docker",
            is_mock=False,
            started_at=utcnow() if status == "running" else None,
        )
        session.add(job)
        await session.flush()
        run = TrainingRun(job_id=job.id, project_id=job.project_id, seed=42, is_mock=False)
        session.add(run)
        await session.flush()
        return {
            "job_id": str(job.id),
            "run_id": str(run.id),
            "headers": {"Authorization": f"Bearer {create_job_token(str(job.id), str(run.id))}"},
        }


async def _finish(*jobs: dict[str, Any]) -> None:
    """A job left running would show as taken in the system status and the GPU lane."""
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.training import TrainingJob

    async with session_scope() as session:
        for item in jobs:
            job = await session.get(TrainingJob, uuid.UUID(item["job_id"]))
            assert job is not None
            if job.status not in {"completed", "failed", "cancelled"}:
                job.status = "cancelled"
                job.finished_at = utcnow()


async def _run_state(run_id: str) -> tuple[Any, Any]:
    from app.db.session import session_scope
    from app.models.training import TrainingJob, TrainingRun

    async with session_scope() as session:
        run = await session.get(TrainingRun, uuid.UUID(run_id))
        assert run is not None
        job = await session.get(TrainingJob, run.job_id)
        return run, job


def _events_url(run_id: str, batch: bool = False) -> str:
    return f"/internal/runs/{run_id}/events" + ("/batch" if batch else "")


# --- GET /internal/runs/{id}/control -------------------------------------------------


async def test_the_control_endpoint_reports_a_cancel_requested_by_a_project_member(
    client: Any, admin_headers: dict[str, str]
) -> None:
    _, owner = await _user(client, admin_headers)
    viewer_email, viewer = await _user(client, admin_headers)
    project_id = await _project(client, owner)
    added = await client.post(
        f"/api/v1/projects/{project_id}/members",
        json={"email": viewer_email, "role": "viewer"},
        headers=owner,
    )
    assert added.status_code == 201, added.text
    running = await _job(project_id)
    queued = await _job(project_id, status="queued")
    control = f"/internal/runs/{running['run_id']}/control"
    try:
        before = await client.get(control, headers=running["headers"])
        assert before.status_code == 200, before.text
        assert before.json() == {"cancel_requested": False, "status": "running"}

        # A member with a read-only role cannot cancel; the container sees nothing.
        denied = await client.post(
            f"/api/v1/training/jobs/{running['job_id']}/cancel",
            json={"reason": "izleyici"},
            headers=viewer,
        )
        assert denied.status_code == 403
        assert (await client.get(control, headers=running["headers"])).json()[
            "cancel_requested"
        ] is False

        cancelled = await client.post(
            f"/api/v1/training/jobs/{running['job_id']}/cancel",
            json={"reason": "yanlis ayar"},
            headers=owner,
        )
        assert cancelled.status_code == 200, cancelled.text
        # A running job stops itself: the request is seen, the status is still `running`.
        after = await client.get(control, headers=running["headers"])
        assert after.json() == {"cancel_requested": True, "status": "running"}

        # A queued job is cancelled at once; the container sees that too.
        await client.post(
            f"/api/v1/training/jobs/{queued['job_id']}/cancel", json={}, headers=owner
        )
        closed = await client.get(
            f"/internal/runs/{queued['run_id']}/control", headers=queued["headers"]
        )
        assert closed.json() == {"cancel_requested": True, "status": "cancelled"}
    finally:
        await _finish(running, queued)


async def test_a_job_token_reads_and_writes_only_its_own_run(
    client: Any, admin_headers: dict[str, str], researcher_headers: dict[str, str]
) -> None:
    from app.core.security import create_job_token

    _, owner = await _user(client, admin_headers)
    project_id = await _project(client, owner)
    target = await _job(project_id)
    other = await _job(project_id)
    ghost_run = str(uuid.uuid4())
    ghost = {"Authorization": f"Bearer {create_job_token(target['job_id'], ghost_run)}"}
    event = {"type": "log", "level": "INFO", "message": "baskasinin kosusuna"}
    batch = {"events": [event, {"type": "progress", "step": 99}]}
    try:
        cases: list[tuple[dict[str, str], int, set[str]]] = [
            ({}, 401, {"missing_job_token"}),
            ({"Authorization": "Basic abc"}, 401, {"missing_job_token"}),
            ({"Authorization": "Bearer bozuk.token.degeri"}, 401, {"invalid_token"}),
            # A user session is not a job token.
            (researcher_headers, 401, {"invalid_token", "invalid_token_type"}),
            (other["headers"], 403, {"job_token_run_mismatch"}),
        ]
        run_id = target["run_id"]
        for headers, status, codes in cases:
            for method, url, body in (
                ("POST", _events_url(run_id), event),
                ("POST", _events_url(run_id, batch=True), batch),
                ("GET", f"/internal/runs/{run_id}/control", None),
            ):
                response = await client.request(method, url, json=body, headers=headers)
                assert response.status_code == status, (url, headers, response.text)
                assert response.json()["code"] in codes
        missing = await client.post(_events_url(ghost_run), json=event, headers=ghost)
        assert missing.status_code == 404

        # None of the rejected requests left a trace on the run.
        run, _ = await _run_state(run_id)
        assert run.current_step == 0 and run.last_heartbeat_at is None
        logs = await client.get(f"/api/v1/runs/{run_id}/logs", headers=owner)
        assert logs.json() == []
        # The same request with its own token is accepted.
        own = await client.post(_events_url(run_id), json=event, headers=target["headers"])
        assert own.json() == {"accepted": True}
        other_logs = await client.get(f"/api/v1/runs/{other['run_id']}/logs", headers=owner)
        assert other_logs.json() == []
    finally:
        await _finish(target, other)


# --- POST /internal/runs/{id}/events -------------------------------------------------


async def test_events_update_the_run_and_show_up_in_its_read_endpoints(
    client: Any, admin_headers: dict[str, str]
) -> None:
    _, owner = await _user(client, admin_headers)
    project_id = await _project(client, owner)
    job = await _job(project_id)
    run_id = job["run_id"]
    other_run = str(uuid.uuid4())

    async def post(event: dict[str, Any]) -> dict[str, Any]:
        response = await client.post(_events_url(run_id), json=event, headers=job["headers"])
        assert response.status_code == 200, response.text
        return dict(response.json())

    try:
        progress = {
            "type": "progress",
            "step": 5,
            "total_steps": 50,
            "epoch": 0.1,
            "eta_seconds": 90,
            "throughput": {"samples_per_second": 12.5},
        }
        assert await post(progress) == {"accepted": True}
        assert await post({"type": "metric", "key": "train/loss", "value": 1.25, "step": 5}) == {
            "accepted": True
        }
        assert await post({"type": "metric", "key": "train/loss", "value": 0.75, "step": 10})
        assert await post({"type": "log", "level": "WARNING", "message": "ilk satir"})
        assert await post({"type": "log", "message": "ikinci satir"})
        for step, loss in ((5, 0.9), (10, 0.7)):
            assert await post(
                {
                    "type": "checkpoint",
                    "step": step,
                    "path": f"runs/{run_id}/checkpoints/step-{step}",
                    "size_bytes": 1000 + step,
                    "metric_key": "eval/loss",
                    "metric_value": loss,
                }
            )
        # A checkpoint pointing at another run's prefix is not recorded.
        await post(
            {"type": "checkpoint", "step": 7, "path": f"runs/{other_run}/checkpoints/step-7"}
        )
        await post({"type": "stage", "stage": "evaluating"})
        await post({"type": "stage", "stage": "uydurma-asama"})
        assert await post({"type": "uydurma"}) == {"accepted": False, "reason": "unknown_type"}

        detail = (await client.get(f"/api/v1/runs/{run_id}", headers=owner)).json()
        assert (detail["current_step"], detail["total_steps"]) == (5, 50)
        assert detail["current_epoch"] == 0.1 and detail["eta_seconds"] == 90
        assert detail["throughput_json"] == {"samples_per_second": 12.5}
        # The summary carries the last measurement; the series has two points.
        assert detail["final_metrics_json"] == {"train/loss": 0.75}
        assert detail["last_heartbeat_at"] is not None
        series = (await client.get(f"/api/v1/runs/{run_id}/metrics", headers=owner)).json()
        assert [(s["key"], [(p["step"], p["value"]) for p in s["points"]]) for s in series] == [
            ("train/loss", [(5, 1.25), (10, 0.75)])
        ]
        logs = (await client.get(f"/api/v1/runs/{run_id}/logs", headers=owner)).json()
        assert [(line["seq"], line["level"], line["message"]) for line in logs] == [
            (1, "WARNING", "ilk satir"),
            (2, "INFO", "ikinci satir"),
        ]
        checkpoints = (await client.get(f"/api/v1/runs/{run_id}/checkpoints", headers=owner)).json()
        assert [(c["step"], c["s3_prefix"], c["is_best"]) for c in checkpoints] == [
            (10, f"runs/{run_id}/checkpoints/step-10", True),
            (5, f"runs/{run_id}/checkpoints/step-5", False),
        ]
        assert checkpoints[0]["size_bytes"] == 1010
        run, stored_job = await _run_state(run_id)
        # eval/loss is better when small: the best checkpoint is step-10.
        assert str(run.best_checkpoint_id) == checkpoints[0]["id"]
        assert stored_job.stage == "evaluating"

        # The timeline keeps status events; log and metric lines are in separate tables.
        timeline = (await client.get(f"/api/v1/runs/{run_id}/events", headers=owner)).json()
        kinds = {item["type"] for item in timeline}
        assert {"progress", "checkpoint", "stage"} <= kinds
        assert not kinds & {"log", "metric", "uydurma"}
        saved = {item["payload_json"]["step"] for item in timeline if item["type"] == "checkpoint"}
        assert {5, 10} <= saved
    finally:
        await _finish(job)


# --- POST /internal/runs/{id}/events/batch -------------------------------------------


async def test_a_batch_is_ingested_in_order_and_counts_only_known_events(
    client: Any, admin_headers: dict[str, str]
) -> None:
    _, owner = await _user(client, admin_headers)
    project_id = await _project(client, owner)
    job = await _job(project_id)
    run_id = job["run_id"]
    events = [
        {"type": "log", "message": "a"},
        {"type": "log", "message": "b"},
        {"type": "metric", "key": "eval/f1_macro", "value": 0.6, "step": 3},
        {"type": "bilinmeyen", "value": 1},
        {"type": "progress", "step": 3, "total_steps": 9},
        {"type": "heartbeat"},
        {"type": "log", "message": "c"},
    ]
    try:
        response = await client.post(
            _events_url(run_id, batch=True), json={"events": events}, headers=job["headers"]
        )
        assert response.status_code == 200, response.text
        assert response.json() == {"accepted": 6, "received": 7}
        logs = (await client.get(f"/api/v1/runs/{run_id}/logs", headers=owner)).json()
        assert [(line["seq"], line["message"]) for line in logs] == [(1, "a"), (2, "b"), (3, "c")]
        detail = (await client.get(f"/api/v1/runs/{run_id}", headers=owner)).json()
        assert (detail["current_step"], detail["total_steps"]) == (3, 9)
        assert detail["final_metrics_json"] == {"eval/f1_macro": 0.6}

        # The second batch continues the sequence.
        again = await client.post(
            _events_url(run_id, batch=True),
            json={"events": [{"type": "log", "message": "d"}]},
            headers=job["headers"],
        )
        assert again.json() == {"accepted": 1, "received": 1}
        logs = (await client.get(f"/api/v1/runs/{run_id}/logs", headers=owner)).json()
        assert logs[-1]["seq"] == 4 and logs[-1]["message"] == "d"

        too_many = await client.post(
            _events_url(run_id, batch=True),
            json={"events": [{"type": "heartbeat"}] * 501},
            headers=job["headers"],
        )
        assert too_many.status_code == 422
        assert len((await client.get(f"/api/v1/runs/{run_id}/logs", headers=owner)).json()) == 4
    finally:
        await _finish(job)


async def test_a_posted_log_event_reaches_the_live_run_stream_with_its_sequence(
    client: Any, admin_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from sse_starlette.sse import AppStatus

    # sse_starlette's shutdown event binds to the first event loop that waits on it.
    monkeypatch.setattr(AppStatus, "should_exit_event", None)
    _, owner = await _user(client, admin_headers)
    project_id = await _project(client, owner)
    job = await _job(project_id)
    run_id = job["run_id"]
    path = f"/v1/runs/{run_id}/stream"
    ticket = (
        await client.post("/api/v1/stream-tickets", json={"path": path}, headers=owner)
    ).json()["ticket"]

    stop = asyncio.Event()

    async def container() -> None:
        # The subscription is set up when the stream starts; anything published before is lost.
        for index in range(100):
            if stop.is_set():
                return
            await client.post(
                _events_url(run_id),
                json={"type": "log", "level": "INFO", "message": f"satir {index}"},
                headers=job["headers"],
            )
            await asyncio.sleep(0.1)

    try:
        async with _AsgiStream(client._transport.app, f"/api{path}", f"ticket={ticket}") as stream:
            status, _ = await stream.start()
            assert status == 200
            sender = asyncio.create_task(container())
            buffer = b""
            try:
                while True:
                    message = await asyncio.wait_for(stream.messages.get(), timeout=15)
                    buffer += message.get("body", b"")
                    found = [e for e in _sse_events(buffer) if e.get("event") == "log"]
                    if found:
                        break
            finally:
                # Do not cut the request halfway: the sender stops when the round ends.
                stop.set()
                await asyncio.wait_for(sender, timeout=15)
        data = json.loads(found[0]["data"])
        assert data["type"] == "log" and data["message"].startswith("satir ")
        # A published event carries the row's sequence: the UI merges history with the live stream.
        logs = (await client.get(f"/api/v1/runs/{run_id}/logs", headers=owner)).json()
        stored = {line["message"]: line["seq"] for line in logs}
        assert data["seq"] == stored[data["message"]]
        assert "ts" in data
    finally:
        await _finish(job)
