"""Supervision of job containers (docs/security.md P9).

A container lives independently of the runner that started it. When arq cancelled
the runner (timeout, worker shutdown) or the worker died, the container kept
running: nobody waited for it or removed it; on Spark's shared memory it could lock
up the machine together with the next job.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import subprocess
import sys
import time
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from app.compute.base import ComputeProvider, RunSpec, Workload
from app.db.base import utcnow

from .conftest import requires_docker

REPO = Path(__file__).resolve().parents[2]


class FakeProvider(ComputeProvider):
    """The supervision-related face of the real provider; the rest is unused."""

    kind = "fake"

    def __init__(self, workloads: list[Workload] | None = None) -> None:
        self.workloads = workloads or []
        self.terminated: list[tuple[str, int]] = []

    async def list_workloads(self) -> list[Workload]:
        return list(self.workloads)

    async def terminate(self, handle: str, *, grace_seconds: int) -> None:
        self.terminated.append((handle, grace_seconds))

    async def describe_node(self) -> Any:  # pragma: no cover
        raise NotImplementedError

    async def launch(self, spec: RunSpec) -> Any:  # pragma: no cover
        raise NotImplementedError

    async def stream_logs(self, container_id: str) -> Any:  # pragma: no cover
        raise NotImplementedError

    async def wait(self, container_id: str) -> Any:  # pragma: no cover
        raise NotImplementedError

    async def cancel(self, container_id: str, *, grace_seconds: int) -> None:  # pragma: no cover
        raise NotImplementedError

    async def cleanup(self, container_id: str) -> None:  # pragma: no cover
        raise NotImplementedError

    async def sample_gpu(self, device_index: int | None = None) -> Any:  # pragma: no cover
        return None

    async def image_fingerprint(self, image_ref: str) -> dict[str, Any]:  # pragma: no cover
        return {}


# --- Unit ----------------------------------------------------------------------------


def test_a_cancellation_after_the_time_limit_is_a_timeout() -> None:
    from app.workers.supervision import REASON_TIMEOUT, REASON_WORKER_STOPPED, interrupt_reason

    assert interrupt_reason(time.monotonic() - 100, 90) == REASON_TIMEOUT
    assert interrupt_reason(time.monotonic() - 10, 90) == REASON_WORKER_STOPPED
    assert interrupt_reason(None, None) == REASON_WORKER_STOPPED


def test_the_job_token_outlives_the_longest_job() -> None:
    """With a 12-hour token, a 20-hour training could not send events at hour 12;
    the heartbeat would stop and the job would be counted as `orphaned`."""
    from app.core.config import Settings

    settings = Settings(_env_file=None, secret_key="x" * 64, training_job_timeout_hours=48)  # type: ignore[call-arg]
    assert settings.job_token_ttl >= timedelta(hours=48)
    short = Settings(_env_file=None, secret_key="x" * 64, job_token_ttl_minutes=60)  # type: ignore[call-arg]
    assert short.job_token_ttl >= timedelta(hours=short.training_job_timeout_hours)


def test_the_training_s3_credential_cannot_expire_before_the_job() -> None:
    from app.core.config import Settings
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="SCOPED_CREDENTIALS_TRAINING_TTL_HOURS"):
        Settings(  # type: ignore[call-arg]
            _env_file=None,
            secret_key="x" * 64,
            training_job_timeout_hours=100,
            scoped_credentials_training_ttl_hours=72,
        )


def test_the_gpu_worker_limit_and_the_token_come_from_the_same_setting() -> None:
    from app.core.config import settings
    from app.core.security import create_job_token, decode_token
    from app.workers.gpu_worker import WorkerSettings

    assert WorkerSettings.job_timeout == settings.training_job_timeout_hours * 3600
    payload = decode_token(create_job_token("j", "r"), expected_type="job")
    lifetime = payload["exp"] - payload["iat"]
    assert lifetime >= WorkerSettings.job_timeout


def test_every_container_runner_is_supervised() -> None:
    """All four runners wait for the container under supervision; if one is forgotten,
    the same class of bug comes back on that path."""
    for name in ("runner", "export_runner", "evaluation_runner", "rag_runner"):
        text = (REPO / "backend" / "app" / "workers" / f"{name}.py").read_text(encoding="utf-8")
        assert "supervision.supervise(" in text, name
    for worker in ("gpu_worker", "cpu_worker"):
        text = (REPO / "backend" / "app" / "workers" / f"{worker}.py").read_text(encoding="utf-8")
        assert "reap_workloads" in text, worker
        assert 'ctx["job_timeout_seconds"]' in text, worker


def test_workers_get_time_to_stop_their_containers() -> None:
    import yaml

    compose = yaml.safe_load((REPO / "infra" / "docker-compose.yml").read_text(encoding="utf-8"))
    from app.workers.supervision import STOP_GRACE_SECONDS

    for name in ("worker-gpu", "worker-cpu"):
        grace = compose["services"][name]["stop_grace_period"]
        assert int(grace.rstrip("s")) > STOP_GRACE_SECONDS + 15, name


# --- Runner side ---------------------------------------------------------------------


@pytest.mark.integration
@requires_docker
async def test_a_cancelled_runner_stops_its_container_and_closes_the_record() -> None:
    from app.services.queue import get_redis
    from app.workers import supervision

    provider = FakeProvider()
    handle = f"test-{uuid.uuid4().hex}"
    closed: list[str] = []

    async def on_interrupt(reason: str, timeout_seconds: int | None) -> None:
        closed.append(reason)

    entered = asyncio.Event()

    async def runner() -> None:
        async with supervision.supervise(provider, handle, on_interrupt=on_interrupt):
            entered.set()
            await asyncio.sleep(3600)  # provider.wait

    task = asyncio.create_task(runner())
    await asyncio.wait_for(entered.wait(), 5)
    await asyncio.sleep(0.05)
    redis = await get_redis()
    assert await redis.exists(supervision.lease_key(handle))  # the runner is alive

    task.cancel()  # arq: the worker is shutting down
    with pytest.raises(asyncio.CancelledError):
        await task
    assert provider.terminated == [(handle, supervision.STOP_GRACE_SECONDS)]
    assert closed == [supervision.REASON_WORKER_STOPPED]
    assert not await redis.exists(supervision.lease_key(handle))


@pytest.mark.integration
@requires_docker
async def test_a_runner_that_finishes_normally_leaves_the_container_to_its_own_cleanup() -> None:
    from app.workers import supervision

    provider = FakeProvider()
    async with supervision.supervise(provider, f"test-{uuid.uuid4().hex}"):
        pass
    assert provider.terminated == []


@pytest.mark.integration
@requires_docker
async def test_a_runner_error_stops_the_container_and_closes_the_record() -> None:
    """If the runner gets an unexpected exception while waiting, the container does not
    run until the lease expires, the record does not close as "ownerless", and no job
    directory is left behind (2026-10-09: a 20.2 GB directory was deleted by hand)."""
    from app.services.queue import get_redis
    from app.workers import supervision

    provider = FakeProvider()
    handle = f"test-{uuid.uuid4().hex}"
    closed: list[str] = []

    async def on_interrupt(reason: str, timeout_seconds: int | None) -> None:
        closed.append(reason)

    with pytest.raises(RuntimeError, match="docker"):
        async with supervision.supervise(provider, handle, on_interrupt=on_interrupt):
            raise RuntimeError("the docker API did not respond")
    assert provider.terminated == [(handle, supervision.STOP_GRACE_SECONDS)]
    assert closed == [supervision.REASON_RUNNER_ERROR]
    redis = await get_redis()
    assert not await redis.exists(supervision.lease_key(handle))


@pytest.mark.integration
@requires_docker
async def test_an_error_the_runner_handles_itself_is_left_alone() -> None:
    from app.workers import supervision

    class Handled(Exception):
        pass

    provider = FakeProvider()
    closed: list[str] = []

    async def on_interrupt(reason: str, timeout_seconds: int | None) -> None:
        closed.append(reason)

    with pytest.raises(Handled):
        async with supervision.supervise(
            provider, f"test-{uuid.uuid4().hex}", on_interrupt=on_interrupt, expected=(Handled,)
        ):
            raise Handled
    assert provider.terminated == []
    assert closed == []


# --- Sweeper -------------------------------------------------------------------------


async def _training_job(project_id: uuid.UUID, status: str = "running") -> uuid.UUID:
    from app.db.session import session_scope
    from app.models.training import TrainingJob

    async with session_scope() as session:
        job = TrainingJob(
            project_id=project_id,
            name=f"gozetim-{uuid.uuid4().hex[:6]}",
            template_key="text-classification-lora",
            config_json={"seed": 42},
            status=status,
            stage="training",
            provider_kind="local-docker",
        )
        session.add(job)
        await session.flush()
        return job.id


async def _job(job_id: uuid.UUID) -> Any:
    from app.db.session import session_scope
    from app.models.training import JobEvent, TrainingJob
    from sqlalchemy import select

    async with session_scope() as session:
        job = await session.get(TrainingJob, job_id)
        events = list(
            (await session.execute(select(JobEvent).where(JobEvent.job_id == job_id))).scalars()
        )
        return job, events


@pytest.mark.integration
@requires_docker
async def test_the_reaper_stops_only_workloads_without_a_living_runner(
    seeded: dict[str, Any],
) -> None:
    from app.services.queue import get_redis
    from app.workers import supervision

    project_id = seeded["project_id"]
    orphan_job = await _training_job(project_id)
    finished_job = await _training_job(project_id, status="completed")
    old = utcnow() - timedelta(minutes=10)

    def workload(name: str, job_id: uuid.UUID | None, *, running: bool, started: Any) -> Workload:
        return Workload(
            handle=f"{name}-{uuid.uuid4().hex}",
            job_id=str(job_id) if job_id else None,
            run_id=str(uuid.uuid4()),
            template_key="text-classification-lora",
            running=running,
            started_at=started,
        )

    supervised = workload("kirali", orphan_job, running=True, started=old)
    young = workload("yeni", orphan_job, running=True, started=utcnow())
    unsupervised = workload("sahipsiz", orphan_job, running=True, started=old)
    leftover = workload("durmus", finished_job, running=False, started=old)
    provider = FakeProvider([supervised, young, unsupervised, leftover])
    redis = await get_redis()
    await redis.set(supervision.lease_key(supervised.handle), "test", ex=60)
    try:
        result = await supervision.reap_unsupervised(provider)
    finally:
        await redis.delete(supervision.lease_key(supervised.handle))

    assert result == {"stopped": 1, "removed": 1}
    assert provider.terminated == [
        (unsupervised.handle, supervision.STOP_GRACE_SECONDS),
        (leftover.handle, 0),
    ]
    job, events = await _job(orphan_job)
    assert job.status == "orphaned"
    assert "No worker was running this training" in (job.error_message or "")
    assert any(e.payload_json.get("reason") == supervision.REASON_UNSUPERVISED for e in events)
    # A finished job record is not touched.
    finished, _ = await _job(finished_job)
    assert finished.status == "completed"


@pytest.mark.integration
@requires_docker
async def test_a_timeout_fails_the_job_and_a_worker_stop_orphans_it(
    seeded: dict[str, Any],
) -> None:
    from app.workers import supervision

    timed_out = await _training_job(seeded["project_id"])
    stopped = await _training_job(seeded["project_id"])
    for job_id, reason in ((timed_out, supervision.REASON_TIMEOUT), (stopped, "worker_stopped")):
        await supervision.mark_interrupted(
            Workload(
                handle="h",
                job_id=str(job_id),
                run_id=None,
                template_key="text-classification-lora",
                running=True,
                started_at=None,
            ),
            reason,
        )
    job, _ = await _job(timed_out)
    assert (job.status, job.error_code) == ("failed", "infrastructure")
    assert "TRAINING_JOB_TIMEOUT_HOURS" in (job.error_message or "")
    assert f"{settings_hours()}-hour" in (job.error_message or "")
    job, _ = await _job(stopped)
    assert (job.status, job.error_code) == ("orphaned", "orphaned")
    assert "checkpoint" in (job.error_message or "")


@pytest.mark.integration
@requires_docker
async def test_a_runner_error_fails_the_job_as_infrastructure(seeded: dict[str, Any]) -> None:
    from app.workers import supervision

    job_id = await _training_job(seeded["project_id"])
    await supervision.mark_interrupted(
        Workload(
            handle="h",
            job_id=str(job_id),
            run_id=None,
            template_key="text-classification-lora",
            running=True,
            started_at=None,
        ),
        supervision.REASON_RUNNER_ERROR,
    )
    job, events = await _job(job_id)
    assert (job.status, job.error_code) == ("failed", "infrastructure")
    assert job.error_message == supervision.TRAINING_RUNNER_ERROR
    assert any(e.payload_json.get("reason") == supervision.REASON_RUNNER_ERROR for e in events)


def settings_hours() -> int:
    from app.core.config import settings

    return settings.training_job_timeout_hours


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("reason", ["timeout", "worker_stopped", "unsupervised", "runner_error"])
def test_every_interruption_sentence_is_translated(reason: str, training: bool) -> None:
    """The UI recognizes the sentence via `failure_text` and shows it in both languages;
    otherwise the Turkish summary would stay as is in the English UI."""
    from app.services import failure_text
    from app.workers.supervision import interrupted_message

    text = interrupted_message(reason, training=training, timeout_seconds=6 * 3600)
    found = failure_text.recognize(text)
    assert found is not None, text
    _code, _sentence, detail, rest = found
    assert not rest
    if reason == "timeout":
        assert detail == {"hours": 6}


# --- Providers -----------------------------------------------------------------------


def _spec(run_id: uuid.UUID) -> RunSpec:
    return RunSpec(
        job_id=uuid.uuid4(),
        run_id=run_id,
        template_key="text-classification-lora",
        image_ref="-",
        entrypoint="-",
        config={},
        workspace_path="/tmp",  # noqa: S108
        job_token="-",
    )


def _spawn_sleeper() -> subprocess.Popen[bytes]:
    """A process that starts in its own session, like the training process."""
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(300)"],
        start_new_session=True,
    )


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
async def test_a_host_process_left_by_a_dead_worker_is_found_and_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mac: the job process starts in its own session; when the worker stops with Ctrl-C
    the signal does not reach it. Another worker (a new process) finds it from the record."""
    from app.compute import local_process
    from app.core.config import settings

    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    process = _spawn_sleeper()
    try:
        local_process._record_workload(process.pid, _spec(uuid.uuid4()))
        # The record of a dead process: the pid may have been reused, it is not touched.
        (tmp_path / local_process.WORKLOAD_DIR_NAME / "999999.json").write_text(
            '{"pid": 999999, "create_time": 1.0, "job_id": null, "run_id": null,'
            ' "template_key": "x", "started_at": "2026-01-01T00:00:00+00:00"}',
            encoding="utf-8",
        )
        other_worker = local_process.LocalProcessProvider()
        workloads = {w.handle: w for w in await other_worker.list_workloads()}
        assert workloads[f"process-{process.pid}"].running is True
        assert workloads["process-999999"].running is False

        await other_worker.terminate(f"process-{process.pid}", grace_seconds=5)
        assert process.wait(timeout=10) == -signal.SIGTERM
        await other_worker.terminate("process-999999", grace_seconds=0)
        assert await other_worker.list_workloads() == []
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)


def _docker_image(tag: str) -> bool:
    try:
        import docker

        docker.from_env().images.get(tag)
    except Exception:
        return False
    return True


@pytest.mark.integration
@pytest.mark.skipif(
    not _docker_image("nginx:1.30-alpine"), reason="nginx:1.30-alpine not present locally"
)
async def test_docker_workloads_are_listed_and_terminated_by_label() -> None:
    import docker
    from app.compute.local_docker import LocalDockerProvider

    client = docker.from_env()
    run_id = str(uuid.uuid4())
    container = client.containers.run(
        "nginx:1.30-alpine",
        command=["sleep", "300"],
        detach=True,
        labels={"akort.run_id": run_id, "akort.job_id": run_id, "akort.template": "t"},
        name=f"akort-test-{run_id[:8]}",
    )
    try:
        provider = LocalDockerProvider()
        found = [w for w in await provider.list_workloads() if w.run_id == run_id]
        assert len(found) == 1 and found[0].running and found[0].started_at is not None
        await provider.terminate(found[0].handle, grace_seconds=1)
        assert not [w for w in await provider.list_workloads() if w.run_id == run_id]
        # Stopping a second time (two workers swept at once) raises no error.
        await provider.terminate(found[0].handle, grace_seconds=1)
    finally:
        with contextlib.suppress(docker.errors.NotFound):
            container.remove(force=True)
