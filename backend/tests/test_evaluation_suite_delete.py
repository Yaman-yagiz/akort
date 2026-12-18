"""Deleting an evaluation set: together with its runs, metrics and files.

There used to be no set delete endpoint: the copy "(yinelenen 2)" set left
behind by the index corruption and the dataset tied to it (its version is
tied to the set with RESTRICT) could never be deleted.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker
from .test_evaluation_split import _dataset_version

pytestmark = [pytest.mark.integration, requires_docker]


async def _suite(
    client: Any, headers: dict[str, str], project_id: Any, *, gold: bool = False
) -> dict[str, Any]:
    version_id = await _dataset_version(project_id, None)
    created = await client.post(
        "/api/v1/evaluation-suites",
        json={
            "project_id": str(project_id),
            "name": f"silinecek-{uuid.uuid4().hex[:6]}",
            "task_type": "text-classification",
            "dataset_version_id": str(version_id),
            "is_gold": gold,
        },
        headers=headers,
    )
    assert created.status_code == 201, created.text
    return {**created.json(), "version_id": version_id}


async def _run(suite: dict[str, Any], *, status: str = "completed") -> uuid.UUID:
    """Run + metric + the run's files (as the container writes them)."""
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.evaluation import EvaluationMetric, EvaluationRun
    from app.services import evaluation, storage

    async with session_scope() as session:
        run = EvaluationRun(
            suite_id=uuid.UUID(suite["id"]),
            project_id=uuid.UUID(suite["project_id"]),
            status=status,
            results_json={"accuracy": 0.9},
        )
        session.add(run)
        await session.flush()
        session.add(EvaluationMetric(eval_run_id=run.id, key="accuracy", value=0.9))
        run_id = run.id
    bucket = settings.s3_bucket_artifacts
    await storage.put_bytes(bucket, evaluation.predictions_key(run_id), b'{"tahmin": 1}\n')
    await storage.put_bytes(bucket, evaluation.judge_metadata_key(run_id), b"{}")
    return run_id


async def test_a_suite_goes_with_its_runs_metrics_and_files(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    import sqlalchemy as sa
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.dataset import DatasetVersion
    from app.models.evaluation import EvaluationMetric, EvaluationRun, EvaluationSuite
    from app.services import evaluation, storage

    suite = await _suite(client, researcher_headers, seeded["project_id"])
    run_id = await _run(suite)

    listed = await client.get(
        "/api/v1/evaluation-suites",
        params={"project_id": str(seeded["project_id"])},
        headers=researcher_headers,
    )
    row = next(s for s in listed.json() if s["id"] == suite["id"])
    assert row["run_count"] == 1

    path = f"/api/v1/evaluation-suites/{suite['id']}/delete"
    forbidden = await client.post(
        path, json={"confirm_name": suite["name"]}, headers=researcher_headers
    )
    assert forbidden.status_code == 403
    mismatch = await client.post(path, json={"confirm_name": "baska"}, headers=admin_headers)
    assert mismatch.status_code == 422
    assert mismatch.json()["code"] == "confirmation_mismatch"

    deleted = await client.post(
        path, json={"confirm_name": suite["name"], "reason": "kopya set"}, headers=admin_headers
    )
    assert deleted.status_code == 200, deleted.text
    assert deleted.json()["runs_deleted"] == 1
    assert deleted.json()["objects_deleted"] == 2

    async with session_scope() as session:
        assert await session.get(EvaluationSuite, uuid.UUID(suite["id"])) is None
        assert await session.get(EvaluationRun, run_id) is None
        metrics = await session.execute(
            sa.select(EvaluationMetric).where(EvaluationMetric.eval_run_id == run_id)
        )
        assert metrics.scalars().first() is None
        # The set's dataset version is NOT DELETED.
        assert await session.get(DatasetVersion, suite["version_id"]) is not None
    bucket = settings.s3_bucket_artifacts
    assert not await storage.object_exists(bucket, evaluation.predictions_key(run_id))

    audit = await client.get(
        "/api/v1/audit-logs",
        params={"action": "evaluation_suite.delete"},
        headers=admin_headers,
    )
    entry = next(r for r in audit.json()["items"] if r["object_id"] == suite["id"])
    assert entry["detail"]["name"] == suite["name"]
    assert entry["detail"]["runs_deleted"] == 1 and entry["detail"]["reason"] == "kopya set"


async def test_the_gold_suite_is_kept_until_unmarked(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    suite = await _suite(client, researcher_headers, seeded["project_id"], gold=True)
    path = f"/api/v1/evaluation-suites/{suite['id']}/delete"
    refused = await client.post(path, json={"confirm_name": suite["name"]}, headers=admin_headers)
    assert refused.status_code == 409
    assert refused.json()["code"] == "suite_is_gold"

    unmarked = await client.post(
        f"/api/v1/evaluation-suites/{suite['id']}/gold",
        params={"is_gold": "false"},
        headers=researcher_headers,
    )
    assert unmarked.status_code == 200 and unmarked.json()["is_gold"] is False
    deleted = await client.post(path, json={"confirm_name": suite["name"]}, headers=admin_headers)
    assert deleted.status_code == 200, deleted.text


async def test_a_suite_with_a_running_evaluation_is_kept(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    suite = await _suite(client, researcher_headers, seeded["project_id"])
    await _run(suite, status="running")
    refused = await client.post(
        f"/api/v1/evaluation-suites/{suite['id']}/delete",
        json={"confirm_name": suite["name"]},
        headers=admin_headers,
    )
    assert refused.status_code == 409
    assert refused.json()["code"] == "suite_runs_active"
    assert refused.json()["detail"]["active_runs"] == 1
