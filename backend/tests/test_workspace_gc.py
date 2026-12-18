"""Cleanup of job directories without an owner (workers/workspace_gc.py).

Live (2026-10-09): the directory of a reranker training whose runner died on an
unexpected error (`akort_workspaces/90a9b551-...`) held 20.2 GB and pushed the disk to
the preflight threshold. The runner only deleted the directory at the end of its own path.
"""

from __future__ import annotations

import os
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from app.compute.base import Workload
from app.db.base import utcnow

from .conftest import requires_docker
from .test_supervision import FakeProvider


def test_only_known_workspace_names_are_considered() -> None:
    from app.workers.workspace_gc import classify

    run = uuid.uuid4()
    assert classify(str(run)) == ("training", run)
    assert classify(f"eval-{run}") == ("evaluation", run)
    assert classify(f"export-{run}") == ("export", run)
    assert classify(f"rag-{run}-rerank") == ("rag", run)
    assert classify(f"inference-{run}") == ("inference", run)
    # On a Mac the HF cache and the local process record live under the same root.
    for name in ("hf-cache", ".workloads", f"{run}-yedek", "lost+found", f"rag-{run}"):
        assert classify(name) is None, name


def _workspace(root: Path, name: str, *, age: timedelta) -> Path:
    path = root / name
    (path / "output").mkdir(parents=True)
    (path / "output" / "model.bin").write_bytes(b"x" * 4096)
    stamp = (utcnow() - age).timestamp()
    os.utime(path, (stamp, stamp))
    return path


async def _training(project_id: uuid.UUID, status: str, finished_ago: timedelta | None) -> Any:
    from app.db.session import session_scope
    from app.models.training import TrainingJob, TrainingRun

    async with session_scope() as session:
        job = TrainingJob(
            project_id=project_id,
            name=f"gc-{uuid.uuid4().hex[:6]}",
            template_key="text-classification-lora",
            config_json={"seed": 42},
            status=status,
            stage="training",
            provider_kind="local-docker",
            finished_at=utcnow() - finished_ago if finished_ago is not None else None,
        )
        session.add(job)
        await session.flush()
        run = TrainingRun(job_id=job.id, project_id=project_id, seed=42)
        session.add(run)
        await session.flush()
        return job.id, run.id


@pytest.mark.integration
@requires_docker
async def test_the_sweep_removes_only_workspaces_nobody_owns(
    seeded: dict[str, Any], tmp_path: Path
) -> None:
    from app.workers.workspace_gc import sweep_stale_workspaces

    project_id = seeded["project_id"]
    old = timedelta(hours=3)
    _, finished = await _training(project_id, "failed", finished_ago=old)
    _, orphaned = await _training(project_id, "orphaned", finished_ago=old)
    _, recent = await _training(project_id, "completed", finished_ago=timedelta(minutes=5))
    _, running = await _training(project_id, "running", finished_ago=None)
    live_job, live = await _training(project_id, "failed", finished_ago=old)

    stale = _workspace(tmp_path, str(finished), age=old)
    orphan_dir = _workspace(tmp_path, str(orphaned), age=old)
    recent_dir = _workspace(tmp_path, str(recent), age=old)
    running_dir = _workspace(tmp_path, str(running), age=old)
    live_dir = _workspace(tmp_path, str(live), age=old)
    # An old directory without a record (project deleted) is deleted, a new one is kept.
    unknown_old = _workspace(tmp_path, f"eval-{uuid.uuid4()}", age=old)
    unknown_new = _workspace(tmp_path, f"export-{uuid.uuid4()}", age=timedelta(minutes=1))
    cache = _workspace(tmp_path, "hf-cache", age=old)

    # The record is finished but its container is still listed: post-processing may be running.
    provider = FakeProvider(
        [
            Workload(
                handle="h",
                job_id=str(live_job),
                run_id=str(live),
                template_key="text-classification-lora",
                running=False,
                started_at=None,
            )
        ]
    )
    result = await sweep_stale_workspaces(provider, root=tmp_path)

    assert result["removed"] == 3
    assert result["bytes"] == 3 * 4096
    for gone in (stale, orphan_dir, unknown_old):
        assert not gone.exists(), gone.name
    for kept in (recent_dir, running_dir, live_dir, unknown_new, cache):
        assert kept.exists(), kept.name


@pytest.mark.integration
@requires_docker
async def test_the_sweep_deletes_nothing_when_the_provider_cannot_list(tmp_path: Path) -> None:
    from app.workers.workspace_gc import sweep_stale_workspaces

    class Blind(FakeProvider):
        async def list_workloads(self) -> list[Workload]:
            raise RuntimeError("docker-proxy did not respond")

    path = _workspace(tmp_path, str(uuid.uuid4()), age=timedelta(days=2))
    assert await sweep_stale_workspaces(Blind(), root=tmp_path) == {"removed": 0, "bytes": 0}
    assert path.exists()
