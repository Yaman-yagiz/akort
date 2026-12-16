"""`local-process` iptali: GERCEK alt surecle (BUG-training-27).

Canli yasandi: iptal SIGTERM'i surec GRUBUNA gonderiyordu; DataLoader
iscileri de oluyordu ve ana surec iptal checkpoint'ini yazarken
"DataLoader worker (pid ...) is killed by signal: Terminated" ile
cokuyordu. Cikis kodu 1 oldugu halde saglayici onu 3'e ("iptal edildi")
ceviriyordu: cokme gizleniyordu.

Bu testler sahte degil: gercek bir Python sureci, gercek bir alt sureci
(isci) ve gercek sinyaller kullanilir. Docker gerekmez.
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

# Ana surec bir isci baslatir (DataLoader iscisini taklit eder: ayni surec
# grubunda, SIGTERM'e varsayilan eylemle olen bir alt surec). SIGTERM gelince
# ana surec "checkpoint" yazmadan once iscinin hala yasadigini denetler -
# gercek egitimde checkpoint yazimi sirasinda iscinin olmesi cokmeye yol
# aciyordu. Isci oldurulduyse 1 ile cikar (cokme), yasiyorsa 3 ile.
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
    time.sleep(0.3)  # "mevcut adimi bitir"
    if worker.poll() is not None:
        print("DataLoader worker is killed by signal", flush=True)
        sys.exit(1)
    if mode == "crash":
        print("checkpoint yazilirken hata", flush=True)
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
    assert (tmp_path / "ready").exists(), "test sureci hazir olmadi"
    return container_id, run


async def _finish(provider: LocalProcessProvider, container_id: str, run: _ProcessRun) -> None:
    """Grubu temizler ve borunun kapanmasini bekler (tasima nesnesi duzgun kapanir)."""
    await provider.cleanup(container_id)
    await asyncio.wait_for(run.process.wait(), timeout=10)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # Init'siz konteynerde (PID 1 cocuk toplamaz) oldurulen surec zombi kalir;
    # sinyale hala yanit verir ama calismiyordur.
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
    assert (tmp_path / "checkpoint").exists(), "iptal checkpoint'i yazilmadi"
    assert outcome.error_code == "cancelled"
    assert "temiz cikis" not in (outcome.error_message or "")
    worker_pid = int((tmp_path / "worker.pid").read_text())
    await _finish(provider, container_id, run)
    assert not _alive(worker_pid)


@pytest.mark.asyncio
async def test_crash_during_cancel_is_not_reported_as_a_clean_cancel(tmp_path: Path) -> None:
    provider = LocalProcessProvider()
    container_id, run = await _start(provider, tmp_path, "crash")
    await provider.cancel(container_id, grace_seconds=20)
    outcome = await provider.wait(container_id)

    assert outcome.exit_code == 1, "cokme 'iptal edildi'ye cevrilmemeli"
    assert outcome.error_code == "runtime"
    assert outcome.detail.get("during_cancel") is True
    assert "coktu" in (outcome.error_message or "")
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
    assert "temiz cikis yapmadi" in (outcome.error_message or "")
    await asyncio.sleep(0.2)
    assert not _alive(worker_pid), "sure dolunca gruptaki isci de oldurulmeli"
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
    assert "sinyal 9" in (outcome.error_message or "")
    await _finish(provider, container_id, run)
