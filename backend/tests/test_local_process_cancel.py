"""`local-process` cancellation: with a REAL child process (BUG-training-27).

This happened live: cancel sent SIGTERM to the process GROUP; the DataLoader
workers died too, and the main process crashed with
"DataLoader worker (pid ...) is killed by signal: Terminated" while writing the
cancel checkpoint. Although the exit code was 1, the provider turned it into 3
("cancelled"): the crash was hidden.

These tests are not fakes: a real Python process, a real child process
(worker) and real signals are used. Docker is not needed.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import textwrap
import uuid
from pathlib import Path

import pytest
from app.compute.base import EXIT_CANCELLED, RunSpec
from app.compute.local_process import LocalProcessProvider, _ProcessRun

# The main process starts a worker (mimics a DataLoader worker: a child process in the
# same process group that dies on SIGTERM with the default action). On SIGTERM the
# main process checks, before writing the "checkpoint", whether the worker is still
# alive - in real training the worker dying while the checkpoint was written led to
# a crash. If the worker was killed it exits with 1 (crash), if alive with 3.
_TRAINER = textwrap.dedent(
    """
    import os, signal, subprocess, sys, time
    from pathlib import Path

    out = Path(sys.argv[1])
    mode = sys.argv[2]
    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    (out / "worker.pid").write_text(str(worker.pid))
    stop = {"flag": False}

    def handle(signum, frame):
        stop["flag"] = True

    if mode == "ignore":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    else:
        signal.signal(signal.SIGTERM, handle)
    (out / "ready").write_text("1")
    while not stop["flag"]:
        time.sleep(0.05)
    time.sleep(0.3)  # "finish the current step"
    if worker.poll() is not None:
        print("DataLoader worker is killed by signal", flush=True)
        sys.exit(1)
    if mode == "crash":
        print("error while writing the checkpoint", flush=True)
        sys.exit(1)
    (out / "checkpoint").write_text("step")
    worker.terminate()
    worker.wait()
    sys.exit(3)
    """
)


def _spec(tmp_path: Path) -> RunSpec:
    return RunSpec(
        job_id=uuid.uuid4(),
        run_id=uuid.uuid4(),
        template_key="llm-sft-lora",
        image_ref="x",
        entrypoint="python -u /app/train.py",
        config={},
        workspace_path=str(tmp_path),
        job_token="t",
    )


async def _start(
    provider: LocalProcessProvider, tmp_path: Path, mode: str
) -> tuple[str, _ProcessRun]:
    script = tmp_path / "trainer.py"
    script.write_text(_TRAINER, encoding="utf-8")
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        str(script),
        str(tmp_path),
        mode,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    container_id = f"process-{process.pid}"
    run = _ProcessRun(process, _spec(tmp_path))
    provider._runs[container_id] = run
    for _ in range(200):
        if (tmp_path / "ready").exists():
            break
        await asyncio.sleep(0.05)
    assert (tmp_path / "ready").exists(), "the test process did not become ready"
    return container_id, run


async def _finish(provider: LocalProcessProvider, container_id: str, run: _ProcessRun) -> None:
    """Cleans up the group and waits for the pipe to close (the transport object closes cleanly)."""
    await provider.cleanup(container_id)
    await asyncio.wait_for(run.process.wait(), timeout=10)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # In a container without init (PID 1 does not reap children) a killed process
    # stays a zombie; it still responds to signals but is not running.
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii") as stat:
            return stat.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return True


@pytest.mark.asyncio
async def test_cancel_signals_only_the_main_process_so_the_checkpoint_is_written(
    tmp_path: Path,
) -> None:
    provider = LocalProcessProvider()
    container_id, run = await _start(provider, tmp_path, "clean")
    await provider.cancel(container_id, grace_seconds=20)
    outcome = await provider.wait(container_id)

    assert outcome.exit_code == EXIT_CANCELLED, outcome
    assert (tmp_path / "checkpoint").exists(), "the cancel checkpoint was not written"
    assert outcome.error_code == "cancelled"
    assert "did not exit cleanly" not in (outcome.error_message or "")
    worker_pid = int((tmp_path / "worker.pid").read_text())
    await _finish(provider, container_id, run)
    assert not _alive(worker_pid)


@pytest.mark.asyncio
async def test_crash_during_cancel_is_not_reported_as_a_clean_cancel(tmp_path: Path) -> None:
    provider = LocalProcessProvider()
    container_id, run = await _start(provider, tmp_path, "crash")
    await provider.cancel(container_id, grace_seconds=20)
    outcome = await provider.wait(container_id)

    assert outcome.exit_code == 1, "a crash must not be turned into 'cancelled'"
    assert outcome.error_code == "runtime"
    assert outcome.detail.get("during_cancel") is True
    assert "crashed" in (outcome.error_message or "")
    await _finish(provider, container_id, run)


@pytest.mark.asyncio
async def test_grace_expiry_kills_the_whole_group_and_says_so(tmp_path: Path) -> None:
    provider = LocalProcessProvider()
    container_id, run = await _start(provider, tmp_path, "ignore")
    worker_pid = int((tmp_path / "worker.pid").read_text())
    await provider.cancel(container_id, grace_seconds=1)
    outcome = await provider.wait(container_id)

    assert run.force_killed is True
    assert outcome.exit_code == EXIT_CANCELLED
    assert outcome.detail.get("forced_kill") is True
    assert outcome.detail.get("signal") == signal.SIGKILL
    assert "did not exit cleanly" in (outcome.error_message or "")
    await asyncio.sleep(0.2)
    assert not _alive(worker_pid), "when time runs out the worker in the group must be killed too"
    await _finish(provider, container_id, run)


@pytest.mark.asyncio
async def test_signal_death_without_cancel_is_a_failure_with_the_signal_named(
    tmp_path: Path,
) -> None:
    provider = LocalProcessProvider()
    container_id, run = await _start(provider, tmp_path, "clean")
    os.killpg(run.pgid, signal.SIGKILL)
    outcome = await provider.wait(container_id)

    assert outcome.exit_code == -signal.SIGKILL
    assert "signal 9" in (outcome.error_message or "")
    await _finish(provider, container_id, run)
