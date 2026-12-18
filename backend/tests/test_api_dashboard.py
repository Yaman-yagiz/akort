"""The dashboard must report the machine it is RUNNING on.

Real bug: the dashboard only showed the `GPU_NAME` value from `.env`.
That value is a PLANNING BUDGET (preflight and capacity calculation use it) and
describes the target machine. While a real training ran on a MacBook, the dashboard
said "NVIDIA GeForce RTX 4060"; the machine has no such card.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from app.db.base import utcnow


async def _register_node(hostname: str, gpu_model: str, vram_mb: int) -> None:
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.infra import ComputeNode, ComputeProviderRecord
    from sqlalchemy import select

    async with session_scope() as db:
        record = (
            await db.execute(
                select(ComputeProviderRecord).where(
                    ComputeProviderRecord.kind == settings.compute_provider
                )
            )
        ).scalar_one_or_none()
        if record is None:
            record = ComputeProviderRecord(
                kind=settings.compute_provider, name=settings.compute_provider
            )
            db.add(record)
            await db.flush()
        db.add(
            ComputeNode(
                id=uuid.uuid4(),
                provider_id=record.id,
                hostname=hostname,
                gpu_model=gpu_model,
                vram_total_mb=vram_mb,
                last_heartbeat_at=utcnow(),
            )
        )


async def test_dashboard_reports_the_node_that_actually_reported_in(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    await _register_node("test-host.local", "Apple M4 Pro", 49152)

    body = (await client.get("/api/v1/dashboard", headers=researcher_headers)).json()
    gpu = body["gpu"]

    assert gpu["detected_name"] == "Apple M4 Pro"
    assert gpu["detected_vram_total_mb"] == 49152
    assert gpu["detected_hostname"] == "test-host.local"


async def test_dashboard_still_exposes_the_planning_budget_separately(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    """The budget must not disappear: preflight and capacity calculation rely on it."""
    from app.core.config import settings

    body = (await client.get("/api/v1/dashboard", headers=researcher_headers)).json()
    gpu = body["gpu"]

    assert gpu["name"] == settings.gpu_name
    assert gpu["vram_total_mb"] == settings.gpu_vram_total_mb
    assert gpu["provider"] == settings.compute_provider


async def test_dashboard_capacity_is_the_one_preflight_uses(
    client: Any, researcher_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The panel showed the configured value (8188) as the "planning budget";
    preflight uses the node's measured memory. Both now come from the same source."""
    from app.services import nodes, training_jobs

    class _Node:
        id = None
        backend = "mps"
        gpu_model = "Apple Test"
        vram_total_mb = 49152
        unified_memory = True

    async def current(_session: Any) -> _Node:
        return _Node()

    monkeypatch.setattr(nodes, "current_node", current)
    expected, source = await training_jobs._node_capacity_mb(_Node())
    body = (await client.get("/api/v1/dashboard", headers=researcher_headers)).json()
    assert body["gpu"]["capacity_mb"] == expected
    assert body["gpu"]["capacity_source"] == source == "node_unified_memory"
    assert expected != 8188


async def test_detected_fields_are_null_when_no_node_has_reported(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    """Without a node no estimate is produced; the fields stay empty."""
    from app.db.session import session_scope
    from app.models.infra import ComputeNode
    from sqlalchemy import delete

    async with session_scope() as db:
        await db.execute(delete(ComputeNode))

    body = (await client.get("/api/v1/dashboard", headers=researcher_headers)).json()
    assert body["gpu"]["detected_name"] is None
    assert body["gpu"]["detected_hostname"] is None


async def test_the_dashboard_only_shows_projects_the_user_can_see(
    client: Any,
    researcher_headers: dict[str, str],
    viewer_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    """The dashboard did not check project access: any user could pass another
    project's id and see its counts, and without picking a project saw the run
    names of ALL projects."""
    from .test_api_registry import _make_real_run

    created = await client.post(
        "/api/v1/projects",
        json={"name": f"gizli-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    private_id = created.json()["id"]
    run = await _make_real_run(uuid.UUID(private_id), {"eval/f1_macro": 0.9})

    denied = await client.get(
        "/api/v1/dashboard", params={"project_id": private_id}, headers=viewer_headers
    )
    assert denied.status_code == 403

    overview = (await client.get("/api/v1/dashboard", headers=viewer_headers)).json()
    assert run["run_id"] not in {item["run_id"] for item in overview["recent_runs"]}

    own = (
        await client.get(
            "/api/v1/dashboard", params={"project_id": private_id}, headers=researcher_headers
        )
    ).json()
    assert run["run_id"] in {item["run_id"] for item in own["recent_runs"]}
    recent = next(item for item in own["recent_runs"] if item["run_id"] == run["run_id"])
    # The primary metric is decided on the server.
    assert recent["primary_metric"]["key"] == "eval/f1_macro"


async def _new_project(client: Any, headers: dict[str, str]) -> str:
    created = await client.post(
        "/api/v1/projects",
        json={"name": f"pano-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=headers,
    )
    assert created.status_code == 201, created.text
    return str(created.json()["id"])


async def _add_job(project_id: str, status: str, **fields: Any) -> str:
    from app.db.session import session_scope
    from app.models.training import TrainingJob

    async with session_scope() as db:
        job = TrainingJob(
            project_id=uuid.UUID(project_id),
            name=f"pano-is-{uuid.uuid4().hex[:6]}",
            template_key="text-classification",
            template_version="1",
            config_json={},
            status=status,
            provider_kind="local-process",
            is_mock=False,
            **fields,
        )
        db.add(job)
        await db.flush()
        return str(job.id)


async def test_empty_project_roadmap_counts_are_all_zero(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    """The roadmap is computed from REAL counts; in an empty project they are all zero."""
    project_id = await _new_project(client, researcher_headers)
    body = (
        await client.get(
            "/api/v1/dashboard", params={"project_id": project_id}, headers=researcher_headers
        )
    ).json()
    assert body["lifecycle"] == {
        "ready_datasets": 0,
        "completed_runs": 0,
        "completed_evaluations": 0,
        "model_versions": 0,
        "completed_exports": 0,
    }
    attention = body["attention"]
    assert attention["failed_runs"] == []
    assert attention["pending_approvals"] == 0
    assert attention["checkpoint_heavy_runs"] == []


async def test_roadmap_counts_only_ready_datasets_and_completed_runs(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    from app.db.session import session_scope
    from app.models.dataset import Dataset, DatasetVersion

    from .test_api_registry import _make_real_run

    project_id = await _new_project(client, researcher_headers)
    async with session_scope() as db:
        for status in ("validating", "ready"):
            dataset = Dataset(
                project_id=uuid.UUID(project_id),
                name=f"pano-ds-{uuid.uuid4().hex[:6]}",
                modality="text",
                task_type="text-classification",
                dataset_format="text-classification",
                classification="internal",
            )
            db.add(dataset)
            await db.flush()
            db.add(DatasetVersion(dataset_id=dataset.id, version_no=1, status=status))
    await _make_real_run(uuid.UUID(project_id), {"eval/f1_macro": 0.8})
    await _add_job(project_id, "running")

    body = (
        await client.get(
            "/api/v1/dashboard", params={"project_id": project_id}, headers=researcher_headers
        )
    ).json()
    lifecycle = body["lifecycle"]
    # A dataset waiting for validation does not count as "ready": training cannot start with it.
    assert lifecycle["ready_datasets"] == 1
    # A running job does not count as completed.
    assert lifecycle["completed_runs"] == 1
    assert lifecycle["model_versions"] == 1
    assert lifecycle["completed_evaluations"] == 0
    # Reclaimable checkpoint space comes with the run name (disk threshold path).
    heavy = body["attention"]["checkpoint_heavy_runs"]
    assert heavy and heavy[0]["checkpoint_bytes"] == 1024


async def test_failed_runs_and_pending_approvals_need_attention(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    from app.db.session import session_scope
    from app.models.enterprise import ApprovalRequest

    project_id = await _new_project(client, researcher_headers)
    failed_id = await _add_job(
        project_id, "failed", error_code="oom", error_message="CUDA out of memory"
    )
    async with session_scope() as db:
        db.add(
            ApprovalRequest(
                project_id=uuid.UUID(project_id),
                action="model_version.promote",
                object_type="model_version",
                object_id=str(uuid.uuid4()),
                status="pending",
            )
        )

    body = (
        await client.get(
            "/api/v1/dashboard", params={"project_id": project_id}, headers=researcher_headers
        )
    ).json()
    attention = body["attention"]
    failed = {item["job_id"]: item for item in attention["failed_runs"]}
    assert failed_id in failed
    assert failed[failed_id]["error_code"] == "oom"
    assert attention["failed_runs_total"] == 1
    assert attention["pending_approvals"] == 1


async def test_pulse_is_light_and_project_scoped(
    client: Any, researcher_headers: dict[str, str], viewer_headers: dict[str, str]
) -> None:
    """Menu badges come from one light request and do not leak another project."""
    project_id = await _new_project(client, researcher_headers)
    await _add_job(project_id, "running")
    await _add_job(project_id, "queued")

    response = await client.get(
        "/api/v1/dashboard/pulse", params={"project_id": project_id}, headers=researcher_headers
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["running_jobs"] == 1
    assert body["queued_jobs"] == 1
    assert body["pending_approvals"] == 0
    assert body["queue_length"] >= 1
    assert set(body["disk"]) == {"used_percent", "threshold_percent", "over_threshold"}
    assert "vram" in body

    denied = await client.get(
        "/api/v1/dashboard/pulse", params={"project_id": project_id}, headers=viewer_headers
    )
    assert denied.status_code == 403
