"""Job time limit: early warning and automatic resume when the limit is reached.

Live (2026-10-21, Spark, XiYanSQL 3B): a ~34-hour training was queued with a
24-hour limit; preflight said nothing, there was no warning during the run
although the ETA was known, and training stopped at step 14,312. The rest was
finished only by a manual "Devam ettir".

The automatic resume tests go through the real closing path
(`supervision.mark_interrupted` -> `_close_training` -> `auto_resume`).
"""

from __future__ import annotations

import time
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from app.compute.base import Workload
from app.core.config import settings
from app.db.base import utcnow

from .conftest import requires_docker

TRAINER_FILES = ["adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "trainer_state.json"]


# --- preflight ----------------------------------------------------------------


def _measured(hours: float) -> dict[str, Any]:
    return {"measured": True, "seconds_p50": int(hours * 3600)}


@pytest.mark.parametrize(
    ("hours", "auto", "variant", "resumes"),
    [
        (34, 3, "auto", 1),  # live case: one resume is enough
        (100, 3, "auto_short", 4),  # the automatic resume limit is not enough
        (34, 0, "manual", 1),  # automatic resume disabled
    ],
)
def test_preflight_warns_when_the_measured_estimate_exceeds_the_limit(
    monkeypatch: pytest.MonkeyPatch, hours: float, auto: int, variant: str, resumes: int
) -> None:
    from app.services.training_jobs import time_limit_issue

    monkeypatch.setattr(settings, "training_job_timeout_hours", 24)
    monkeypatch.setattr(settings, "training_auto_resume_max", auto)

    issue = time_limit_issue(_measured(hours))

    assert issue is not None
    assert (issue.code, issue.severity, issue.field) == (
        "duration_exceeds_time_limit",
        "warning",
        "max_steps",
    )
    assert issue.detail["variant"] == variant
    assert issue.detail["resumes_needed"] == resumes
    assert issue.detail["limit_seconds"] == 24 * 3600
    assert issue.detail["estimate_seconds"] == int(hours * 3600)


def test_preflight_says_nothing_without_a_measurement_or_within_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.training_jobs import time_limit_issue

    monkeypatch.setattr(settings, "training_job_timeout_hours", 24)
    # Without a measurement no number is made up: the watcher warns during the run.
    assert time_limit_issue({"measured": False, "reason": "no_history"}) is None
    assert time_limit_issue(_measured(23.9)) is None


def test_a_time_limit_warning_never_blocks_queueing(monkeypatch: pytest.MonkeyPatch) -> None:
    """It is a warning, not an error: automatic resume finishes the job."""
    from app.services.training_jobs import time_limit_issue

    monkeypatch.setattr(settings, "training_job_timeout_hours", 24)
    issue = time_limit_issue(_measured(500))
    assert issue is not None and issue.severity == "warning"


# --- during the run: ETA watcher -----------------------------------------------


def _run(**overrides: Any) -> Any:
    base = {
        "eta_seconds": 30 * 3600,
        "current_step": 100,
        "total_steps": 19_768,
        "throughput_json": {"measured_steps": 100, "steps_per_sec": 0.18},
    }
    return SimpleNamespace(**{**base, **overrides})


def test_the_projection_names_the_step_where_training_will_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.workers.runner import deadline_projection

    monkeypatch.setattr(settings, "training_auto_resume_max", 3)
    payload = deadline_projection(elapsed_seconds=600, run=_run(), timeout_seconds=24 * 3600)

    assert payload is not None
    assert payload["code"] == "eta_exceeds_time_limit"
    assert payload["projected_seconds"] == 600 + 30 * 3600
    assert payload["limit_seconds"] == 24 * 3600
    # Remaining 23 h 50 min x 0.18 steps/s + the current step.
    assert payload["stop_step"] == 100 + int((24 * 3600 - 600) * 0.18)
    assert payload["variant"] == "auto"


def test_the_projection_stays_quiet_within_the_limit_or_on_a_noisy_estimate() -> None:
    from app.workers.runner import deadline_projection

    within = _run(eta_seconds=3600)
    assert deadline_projection(elapsed_seconds=600, run=within, timeout_seconds=24 * 3600) is None
    noisy = _run(throughput_json={"measured_steps": 5, "steps_per_sec": 0.18})
    assert deadline_projection(elapsed_seconds=60, run=noisy, timeout_seconds=24 * 3600) is None
    unknown = _run(eta_seconds=None)
    assert deadline_projection(elapsed_seconds=60, run=unknown, timeout_seconds=24 * 3600) is None


# --- database tests --------------------------------------------------------------


async def _job_with_run(
    project_id: uuid.UUID,
    *,
    steps: list[int],
    template_key: str = "text-classification",
    files: list[str] | None = None,
    resume_from: uuid.UUID | None = None,
    name: str | None = None,
) -> tuple[uuid.UUID, uuid.UUID, list[uuid.UUID]]:
    from app.db.session import session_scope
    from app.models.outputs import Checkpoint
    from app.models.training import TrainingJob, TrainingRun

    async with session_scope() as session:
        job = TrainingJob(
            project_id=project_id,
            name=name or f"sinir-{uuid.uuid4().hex[:6]}",
            template_key=template_key,
            config_json={},
            status="running",
            stage="training",
            provider_kind="local-docker",
            resume_from_checkpoint_id=resume_from,
        )
        session.add(job)
        await session.flush()
        run = TrainingRun(job_id=job.id, project_id=project_id, seed=42)
        session.add(run)
        await session.flush()
        checkpoints = []
        for step in steps:
            checkpoint = Checkpoint(
                run_id=run.id,
                step=step,
                s3_prefix=f"runs/{run.id}/checkpoints/step-{step}",
                size_bytes=1024,
                manifest_json={"files": TRAINER_FILES if files is None else files},
            )
            session.add(checkpoint)
            await session.flush()
            checkpoints.append(checkpoint.id)
        return job.id, run.id, checkpoints


async def _time_out(job_id: uuid.UUID, template_key: str = "text-classification") -> None:
    from app.workers import supervision

    await supervision.mark_interrupted(
        Workload(
            handle="h",
            job_id=str(job_id),
            run_id=None,
            template_key=template_key,
            running=True,
            started_at=None,
        ),
        supervision.REASON_TIMEOUT,
        timeout_seconds=24 * 3600,
    )


async def _warnings(job_id: uuid.UUID) -> list[dict[str, Any]]:
    from app.db.session import session_scope
    from app.models.training import JobEvent
    from sqlalchemy import select

    async with session_scope() as session:
        rows = (
            await session.execute(
                select(JobEvent.payload_json)
                .where(JobEvent.job_id == job_id, JobEvent.type == "warning")
                .order_by(JobEvent.ts)
            )
        ).scalars()
        return list(rows)


async def _job(job_id: uuid.UUID) -> Any:
    from app.db.session import session_scope
    from app.models.training import TrainingJob

    async with session_scope() as session:
        return await session.get(TrainingJob, job_id)


@pytest.fixture
def queued(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, tuple[Any, ...]]]:
    """Jobs sent to arq (not actually written to the queue)."""
    calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fake_enqueue(function: str, *args: Any, **_: Any) -> str:
        calls.append((function, args))
        return "test"

    async def no_webhook(*_: Any, **__: Any) -> int:
        return 0

    import app.services.queue as queue
    from app.services import webhooks

    monkeypatch.setattr(queue, "enqueue", fake_enqueue)
    monkeypatch.setattr(webhooks, "emit", no_webhook)
    monkeypatch.setattr(settings, "training_auto_resume_max", 3)
    return calls


@pytest.mark.integration
@requires_docker
async def test_a_timed_out_training_resumes_from_its_last_checkpoint(
    seeded: dict[str, Any], queued: list[tuple[str, tuple[Any, ...]]]
) -> None:
    job_id, _run_id, checkpoints = await _job_with_run(
        seeded["project_id"], steps=[2000, 14312], name="xiyan"
    )

    await _time_out(job_id)

    source = await _job(job_id)
    assert (source.status, source.error_code) == ("failed", "infrastructure")
    (event,) = [w for w in await _warnings(job_id) if w["code"] == "auto_resumed"]
    assert (event["resume_step"], event["attempt"], event["max_attempts"]) == (14312, 1, 3)
    resumed = await _job(uuid.UUID(event["resume_job_id"]))
    assert resumed.status == "queued"
    assert resumed.resume_from_checkpoint_id == checkpoints[-1]
    assert resumed.name == "xiyan (resume @14312)"
    assert queued == [("run_training_job", (str(resumed.id),))]


@pytest.mark.integration
@requires_docker
async def test_automatic_resumes_stop_at_the_limit_and_names_do_not_grow(
    seeded: dict[str, Any], queued: list[tuple[str, tuple[Any, ...]]]
) -> None:
    """Every link makes progress; at the fourth limit hit there is no resume."""
    from app.db.session import session_scope
    from app.models.outputs import Checkpoint
    from app.models.training import TrainingJob, TrainingRun

    job_id, _, _ = await _job_with_run(seeded["project_id"], steps=[100], name="zincir")
    step = 100
    for attempt in (1, 2, 3):
        await _time_out(job_id)
        (event,) = [w for w in await _warnings(job_id) if w["code"] == "auto_resumed"]
        assert event["attempt"] == attempt
        job_id = uuid.UUID(event["resume_job_id"])
        step += 100
        async with session_scope() as session:  # the resume job runs and makes progress
            job = await session.get(TrainingJob, job_id)
            assert job is not None
            assert job.name == f"zincir (resume @{step - 100})"
            job.status = "running"
            run = TrainingRun(job_id=job.id, project_id=job.project_id, seed=42)
            session.add(run)
            await session.flush()
            session.add(
                Checkpoint(
                    run_id=run.id,
                    step=step,
                    s3_prefix=f"runs/{run.id}/checkpoints/step-{step}",
                    size_bytes=1,
                    manifest_json={"files": TRAINER_FILES},
                )
            )

    await _time_out(job_id)

    skipped = [w for w in await _warnings(job_id) if w["code"] == "auto_resume_skipped"]
    assert skipped == [
        {
            "code": "auto_resume_skipped",
            "reason": "limit_reached",
            "variant": "limit_reached",
            "attempts": 3,
            "max_attempts": 3,
        }
    ]
    assert len(queued) == 3


@pytest.mark.integration
@requires_docker
async def test_a_manual_resume_resets_the_automatic_counter(
    seeded: dict[str, Any],
    queued: list[tuple[str, tuple[Any, ...]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.db.session import session_scope
    from app.models.training import TrainingJob
    from app.services import auto_resume

    monkeypatch.setattr(settings, "training_auto_resume_max", 1)
    _, _, checkpoints = await _job_with_run(seeded["project_id"], steps=[100])
    # The user resumed by hand: the chain's automatic counter starts from zero.
    manual, _, _ = await _job_with_run(
        seeded["project_id"], steps=[200], resume_from=checkpoints[0]
    )
    async with session_scope() as session:
        job = await session.get(TrainingJob, manual)
        assert job is not None
        assert await auto_resume.consecutive_auto_resumes(session, job) == 0

    await _time_out(manual)

    assert [w["code"] for w in await _warnings(manual)] == ["auto_resumed"]


@pytest.mark.integration
@requires_docker
@pytest.mark.parametrize(
    ("steps", "files", "template", "reason"),
    [
        ([], None, "text-classification", "no_progress"),
        ([100], ["adapter_model.safetensors"], "text-classification", "not_resumable"),
        ([100], None, "tabular-classification", "unsupported"),
    ],
)
async def test_a_timed_out_job_that_cannot_continue_says_why(
    seeded: dict[str, Any],
    queued: list[tuple[str, tuple[Any, ...]]],
    steps: list[int],
    files: list[str] | None,
    template: str,
    reason: str,
) -> None:
    job_id, _, _ = await _job_with_run(
        seeded["project_id"], steps=steps, files=files, template_key=template
    )

    await _time_out(job_id, template)

    (event,) = await _warnings(job_id)
    assert (event["code"], event["reason"], event["variant"]) == (
        "auto_resume_skipped",
        reason,
        reason,
    )
    assert queued == []
    assert (await _job(job_id)).status == "failed"


@pytest.mark.integration
@requires_docker
async def test_no_progress_since_the_last_resume_is_not_resumed(
    seeded: dict[str, Any], queued: list[tuple[str, tuple[Any, ...]]]
) -> None:
    """A stuck resume job (no new checkpoint) is not run again."""
    _, _, checkpoints = await _job_with_run(seeded["project_id"], steps=[500])
    stuck, _, _ = await _job_with_run(seeded["project_id"], steps=[], resume_from=checkpoints[0])

    await _time_out(stuck)

    (event,) = await _warnings(stuck)
    assert (event["reason"], event["resumed_from_step"]) == ("no_progress", 500)
    assert queued == []


@pytest.mark.integration
@requires_docker
async def test_automatic_resume_can_be_turned_off(
    seeded: dict[str, Any],
    queued: list[tuple[str, tuple[Any, ...]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "training_auto_resume_max", 0)
    job_id, _, _ = await _job_with_run(seeded["project_id"], steps=[100])

    await _time_out(job_id)

    (event,) = await _warnings(job_id)
    assert event["reason"] == "disabled"
    assert queued == []


@pytest.mark.integration
@requires_docker
async def test_a_worker_stop_is_not_auto_resumed(
    seeded: dict[str, Any], queued: list[tuple[str, tuple[Any, ...]]]
) -> None:
    """Only the time limit: a worker shutdown is `orphaned`, the UI suggests resuming."""
    from app.workers import supervision

    job_id, _, _ = await _job_with_run(seeded["project_id"], steps=[100])
    await supervision.mark_interrupted(
        Workload(
            handle="h",
            job_id=str(job_id),
            run_id=None,
            template_key="text-classification",
            running=True,
            started_at=None,
        ),
        supervision.REASON_WORKER_STOPPED,
    )

    assert (await _job(job_id)).status == "orphaned"
    assert await _warnings(job_id) == []
    assert queued == []


@pytest.mark.integration
@requires_docker
async def test_the_deadline_watcher_warns_once_with_the_stop_step(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.db.session import session_scope
    from app.models.training import TrainingRun
    from app.services import webhooks
    from app.workers import runner

    published: list[dict[str, Any]] = []
    hooks: list[str] = []

    async def fake_publish(_channel: str, payload: dict[str, Any]) -> None:
        published.append(payload)

    async def fake_emit(event: str, **_: Any) -> int:
        hooks.append(event)
        return 1

    monkeypatch.setattr(runner, "DEADLINE_CHECK_SECONDS", 0.01)
    monkeypatch.setattr(runner, "publish", fake_publish)
    monkeypatch.setattr(webhooks, "emit", fake_emit)
    job_id, run_id, _ = await _job_with_run(seeded["project_id"], steps=[])
    async with session_scope() as session:
        run = await session.get(TrainingRun, run_id)
        assert run is not None
        run.current_step, run.total_steps, run.eta_seconds = 100, 19_768, 30 * 3600
        run.throughput_json = {"measured_steps": 100, "steps_per_sec": 0.18}
        run.last_heartbeat_at = utcnow()

    # A run with a 24-hour limit started 10 min ago: ETA 30 h -> the limit is exceeded.
    await runner._watch_deadline(
        job_id, run_id, started=time.monotonic() - 600, timeout_seconds=24 * 3600
    )

    (warning,) = await _warnings(job_id)
    assert warning["code"] == "eta_exceeds_time_limit"
    assert warning["stop_step"] == pytest.approx(100 + (24 * 3600 - 600) * 0.18, abs=2)
    assert [p["type"] for p in published] == ["warning"]
    assert hooks == ["run.time_limit_risk"]


# --- UI text -----------------------------------------------------------------------


def test_every_run_warning_has_text_in_both_languages() -> None:
    """A warning without a translation is never shown in the UI (RunWarningAlerts)."""
    from app.workers.runner import deadline_projection

    from .test_server_text_contract import LOCALES, _assert_translated, _namespace

    eta = deadline_projection(elapsed_seconds=600, run=_run(), timeout_seconds=24 * 3600)
    assert eta is not None
    produced: dict[str, set[str] | None] = {
        "eta_exceeds_time_limit": set(eta),
        "auto_resumed": {
            "code",
            "resumed",
            "resume_job_id",
            "resume_step",
            "attempt",
            "max_attempts",
        },
        "auto_resume_skipped": {
            "code",
            "reason",
            "variant",
            "attempts",
            "max_attempts",
            "resumed_from_step",
            "checkpoint_step",
        },
    }
    _assert_translated("runWarnings", produced)
    for locale in LOCALES:
        texts = _namespace(locale, "runWarnings")
        for variant in ("auto", "manual"):
            assert f"eta_exceeds_time_limit_{variant}" in texts, (locale, variant)
        for reason in (
            "disabled",
            "unsupported",
            "limit_reached",
            "no_progress",
            "not_resumable",
            "resume_already_active",
        ):
            assert f"auto_resume_skipped_{reason}" in texts, (locale, reason)
        for code in produced:
            assert f"titles.{code}" in texts, (locale, code)
