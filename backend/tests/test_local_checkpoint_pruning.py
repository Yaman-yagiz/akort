"""The local copy of uploaded checkpoints is deleted while training runs.

Live (2026-10-09): although every checkpoint was uploaded to MinIO, the local copy
stayed until the job ended; for the BERTurk reranker 16 x 1.3 GB = 20.7 GB.
The disk passed the 85% threshold during the run (the threshold is checked only in preflight).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "training"))

from common import callbacks as callbacks_module  # noqa: E402
from common import instruction_guard  # noqa: E402


class _Reporter:
    def __init__(self) -> None:
        self.logs: list[str] = []
        self.checkpoints: list[int] = []

    def stage(self, _name: str) -> None: ...

    def log(self, message: str, **_: Any) -> None:
        self.logs.append(message)

    def checkpoint(self, *, step: int, **_: Any) -> None:
        self.checkpoints.append(step)


@pytest.fixture
def failing_files(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """File names that fail to upload; every other file counts as uploaded.

    The patch goes to the module of the `upload_tree` the callback USES: other
    tests in the package may reload `common.reporter`; a patch through
    `sys.modules` would not reach the callback in that case.
    """
    failing: set[str] = set()

    def upload_file(path: Path, key: str, **_: Any) -> str | None:
        return None if path.name in failing else key

    monkeypatch.setitem(callbacks_module.upload_tree.__globals__, "upload_file", upload_file)
    return failing


def _save(
    callback: callbacks_module.PlatformCallback, root: Path, step: int, *, best: int | None = None
) -> None:
    local = root / f"checkpoint-{step}"
    local.mkdir(parents=True)
    (local / "model.safetensors").write_bytes(b"0" * 1024)
    state = SimpleNamespace(
        global_step=step,
        epoch=1.0,
        best_model_checkpoint=str(root / f"checkpoint-{best}") if best else None,
        best_global_step=best,
    )
    callback.on_save(SimpleNamespace(output_dir=str(root)), state, SimpleNamespace())  # type: ignore[arg-type]


def _callback() -> tuple[callbacks_module.PlatformCallback, _Reporter]:
    reporter = _Reporter()
    return callbacks_module.PlatformCallback(reporter, artifact_prefix="runs/x"), reporter  # type: ignore[arg-type]


def _local_steps(root: Path) -> list[int]:
    return sorted(int(p.name.split("-")[1]) for p in root.glob("checkpoint-*"))


def test_uploaded_checkpoints_leave_only_the_latest_and_the_best(
    tmp_path: Path, failing_files: set[str]
) -> None:
    callback, reporter = _callback()
    for step in (100, 200, 300, 400):
        _save(callback, tmp_path, step, best=200)
    assert _local_steps(tmp_path) == [200, 400]
    assert reporter.checkpoints == [100, 200, 300, 400], "every checkpoint is still reported"
    assert any("steps 300" in line for line in reporter.logs)


def test_a_checkpoint_with_a_failed_upload_stays_on_disk(
    tmp_path: Path, failing_files: set[str]
) -> None:
    callback, _ = _callback()
    failing_files.add("model.safetensors")
    _save(callback, tmp_path, 100)
    failing_files.clear()
    _save(callback, tmp_path, 200)
    _save(callback, tmp_path, 300)
    assert _local_steps(tmp_path) == [100, 300], (
        "a checkpoint whose only copy is local is not deleted"
    )


def test_a_keeper_protects_its_checkpoint(tmp_path: Path, failing_files: set[str]) -> None:
    callback, _ = _callback()
    callback.local_keepers.append(lambda: 100)
    for step in (100, 200, 300):
        _save(callback, tmp_path, step)
    assert _local_steps(tmp_path) == [100, 300]


def test_the_instruction_guard_keeps_its_last_good_checkpoint() -> None:
    """Without an in-memory copy, `restore_last_good` reads the last good checkpoint locally."""
    callback, reporter = _callback()
    guard, _ = instruction_guard.setup(
        reporter,
        {"instruction_guard": "stop", "instruction_guard_every_n_steps": 10},
        platform_callback=callback,
        tokenizer=None,
    )
    assert len(callback.local_keepers) == 1
    guard.last_good_saved_step = 40
    assert callback.local_keepers[0]() == 40


def test_uploads_report_the_files_that_failed(tmp_path: Path, failing_files: set[str]) -> None:
    (tmp_path / "a.bin").write_bytes(b"12")
    (tmp_path / "b.bin").write_bytes(b"345")
    failing_files.add("b.bin")
    assert callbacks_module.upload_tree(tmp_path, "runs/x/checkpoints/step-1") == (2, 1)
