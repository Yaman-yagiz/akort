"""Liveness and telemetry are separate facts (B22).

This happened live (while verifying these fixes): preparation of an
`audio-classification` run took 103 seconds (downloading 48 audio files and
pulling the base model for the first time). Nothing refreshed the heartbeat in
that window; the sweeper marked the job `orphaned`.

Then the runner tried the `preparing -> running` transition and died with
`InvalidStateTransition`. The container kept running WITHOUT AN OWNER:
nothing would terminate it, nothing would release its GPU reservation.

Root cause: the heartbeat update was INSIDE the `if sample is not None`
block. On every machine without NVML (macOS/MPS, CPU-only node) no sample
arrives - and every run longer than 90 seconds is declared "dead" while
healthy.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

from app.models.enums import JobStatus
from app.services.job_state import can_transition


def _runner_function(name: str) -> ast.FunctionDef:
    source = (Path(__file__).resolve().parents[1] / "app" / "workers" / "runner.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef) and node.name == name
    )


def test_the_heartbeat_does_not_depend_on_gpu_telemetry() -> None:
    """The heartbeat must be OUTSIDE the `if sample is not None` block.

    The shape of this test is deliberate: it pins the STRUCTURE OF THE CODE, not
    the behaviour. Because the bug itself was a structural bug - the right call
    stood in the wrong place.
    """
    node = _runner_function("_pump_telemetry")
    loop = next(n for n in ast.walk(node) if isinstance(n, ast.While))

    # CAUTION: `ast.unparse(stmt)` turns an `if` statement into a string TOGETHER
    # WITH ITS BODY. Searching in that string would match even if the call moved
    # back inside the `if` - so the test would pass either way. The first version
    # I wrote was exactly like that and mutation testing did not catch it.
    # So the statement ITSELF is inspected.
    def is_heartbeat_call(stmt: ast.stmt) -> bool:
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Await):
            return False
        call = stmt.value.value
        return isinstance(call, ast.Call) and getattr(call.func, "id", "") == "_touch_heartbeat"

    assert any(is_heartbeat_call(stmt) for stmt in loop.body), (
        "the heartbeat is not DIRECTLY in the loop body; it is still tied to telemetry"
    )


def test_preparation_also_beats() -> None:
    """`_pump_telemetry` is set up only AFTER the container STARTS.

    Before that the dataset is downloaded and the base model is pulled inside
    the container; on the first download this window lasts minutes.
    """
    source = inspect.getsource(__import__("app.workers.runner", fromlist=["_execute"])._execute)
    assert "_beat_while_preparing" in source
    assert source.index("_beat_while_preparing") < source.index("_prepare_workspace(workspace")


def test_the_heartbeat_invents_no_metrics() -> None:
    """A heartbeat is not a MEASUREMENT; it must not produce a fake GPU value."""
    node = _runner_function("_touch_heartbeat")
    body = "\n".join(ast.unparse(stmt) for stmt in node.body)
    assert "last_heartbeat_at" in body
    for forbidden in ("vram_used_mb", "utilization", "ingest_event", "temperature"):
        assert forbidden not in body, f"the heartbeat produces telemetry: {forbidden}"


def test_a_live_runner_can_reclaim_a_wrongly_orphaned_job() -> None:
    """The sweeper's decision is a GUESS, the runner's presence is PROOF."""
    assert can_transition(JobStatus.ORPHANED, JobStatus.RUNNING)
    assert can_transition(JobStatus.ORPHANED, JobStatus.PREPARING)


def test_reclaiming_is_recorded_not_silent() -> None:
    """That the sweeper was wrong must stay visible."""
    runner = __import__("app.workers.runner", fromlist=["_reclaim_if_orphaned"])
    source = inspect.getsource(runner._reclaim_if_orphaned)
    assert "reclaimed_from_orphaned" in source
    # The leftover of the wrong diagnosis must also be cleared: when the job completes
    # the "Worker heartbeat'i kesildi" message must not stay on screen.
    assert "job.error_message = None" in source
    assert "job.finished_at = None" in source
    # Reverting happens not only at start: also on heartbeat and while writing the
    # verdict (S15: the verdict could not be written because `ORPHANED -> COMPLETED`
    # was forbidden).
    # The steps after the container starts are in `_run_launched`, under supervision.
    for name in ("_run_launched", "_touch_heartbeat", "_record_outcome"):
        assert "_reclaim_if_orphaned(" in inspect.getsource(getattr(runner, name)), name


def test_a_completed_job_can_never_be_reclaimed() -> None:
    """Reverting is only for a wrong diagnosis, not for rewriting history."""
    for target in (JobStatus.RUNNING, JobStatus.PREPARING, JobStatus.QUEUED):
        assert not can_transition(JobStatus.COMPLETED, target)
