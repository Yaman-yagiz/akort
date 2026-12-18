"""Missing links of the model lifecycle: version from a run, evaluation list.

"Create version" and "Start evaluation" dialogs were added to the UI.
These tests pin the server behaviour those dialogs rely on:

  - A run with no model name written before training can also become a version
    (with `model_name` the model is created from the run's template).
  - Run, model and checkpoint must belong to the SAME place; another project's
    run/checkpoint cannot be bound to a model.
  - The evaluation list carries what was evaluated (version name) and the
    result (headline metric).
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


async def _completed_run_without_model(
    project_id: uuid.UUID, base_model_id: Any, *, template_key: str = "text-classification"
) -> dict[str, str]:
    """A completed run with NO model name written before training, with two checkpoints."""
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.enums import JobStatus, TrainingStage
    from app.models.outputs import Checkpoint
    from app.models.training import TrainingJob, TrainingRun

    async with session_scope() as session:
        job = TrainingJob(
            project_id=project_id,
            name=f"lifecycle-job-{uuid.uuid4().hex[:6]}",
            template_key=template_key,
            template_version="1",
            config_json={"seed": 42},
            status=str(JobStatus.COMPLETED),
            stage=str(TrainingStage.DONE),
            provider_kind="local-docker",
            is_mock=False,
            finished_at=utcnow(),
            base_model_id=base_model_id,
        )
        session.add(job)
        await session.flush()
        run = TrainingRun(
            job_id=job.id,
            project_id=project_id,
            seed=42,
            is_mock=False,
            final_metrics_json={"eval/f1_macro": 0.81, "eval/loss": 0.4},
            duration_seconds=60,
        )
        session.add(run)
        await session.flush()
        early = Checkpoint(
            run_id=run.id,
            step=50,
            s3_prefix=f"runs/{run.id}/checkpoints/step-50",
            size_bytes=1024,
            metric_key="eval/f1_macro",
            metric_value=0.7,
            is_best=False,
        )
        best = Checkpoint(
            run_id=run.id,
            step=100,
            s3_prefix=f"runs/{run.id}/checkpoints/step-100",
            size_bytes=1024,
            metric_key="eval/f1_macro",
            metric_value=0.81,
            is_best=True,
        )
        session.add_all([early, best])
        await session.flush()
        run.best_checkpoint_id = best.id
        return {
            "job_id": str(job.id),
            "run_id": str(run.id),
            "best_checkpoint_id": str(best.id),
            "early_checkpoint_id": str(early.id),
        }


async def _other_project(client: Any, headers: dict[str, str]) -> uuid.UUID:
    created = await client.post(
        "/api/v1/projects",
        json={"name": f"baska-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=headers,
    )
    assert created.status_code == 201, created.text
    return uuid.UUID(created.json()["id"])


async def test_version_from_run_without_model_creates_the_model(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """The run enters the registry even if no model name was written before training."""
    project_id = seeded["project_id"]
    run = await _completed_run_without_model(project_id, seeded["base_model_id"])
    name = f"sonradan-{uuid.uuid4().hex[:6]}"

    response = await client.post(
        "/api/v1/model-versions",
        json={"source_run_id": run["run_id"], "model_name": f"  {name}  "},
        headers=researcher_headers,
    )
    assert response.status_code == 201, response.text
    version = response.json()
    assert version["version_no"] == 1
    # Without a checkpoint the best checkpoint is picked.
    assert version["source_checkpoint_id"] == run["best_checkpoint_id"]

    model = (
        await client.get(
            f"/api/v1/models/{version['fine_tuned_model_id']}", headers=researcher_headers
        )
    ).json()
    # The name is trimmed; task type and base model come FROM THE RUN, not invented.
    assert model["name"] == name
    assert model["task_type"] == "text-classification"
    assert model["base_model_id"] == str(seeded["base_model_id"])

    # The same name a second time: not a new model, the second version of the SAME model.
    again = await client.post(
        "/api/v1/model-versions",
        json={
            "source_run_id": run["run_id"],
            "model_name": name,
            "source_checkpoint_id": run["early_checkpoint_id"],
        },
        headers=researcher_headers,
    )
    assert again.status_code == 201, again.text
    assert again.json()["fine_tuned_model_id"] == version["fine_tuned_model_id"]
    assert again.json()["version_no"] == 2
    assert again.json()["source_checkpoint_id"] == run["early_checkpoint_id"]


async def test_version_create_requires_exactly_one_model_reference(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    run = await _completed_run_without_model(seeded["project_id"], seeded["base_model_id"])

    neither = await client.post(
        "/api/v1/model-versions",
        json={"source_run_id": run["run_id"]},
        headers=researcher_headers,
    )
    assert neither.status_code == 422

    both = await client.post(
        "/api/v1/model-versions",
        json={
            "source_run_id": run["run_id"],
            "model_name": "x",
            "fine_tuned_model_id": str(uuid.uuid4()),
        },
        headers=researcher_headers,
    )
    assert both.status_code == 422

    blank = await client.post(
        "/api/v1/model-versions",
        json={"source_run_id": run["run_id"], "model_name": "   "},
        headers=researcher_headers,
    )
    assert blank.status_code == 422


async def test_checkpoint_must_belong_to_the_run(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Another run's checkpoint cannot be bound to a version."""
    project_id = seeded["project_id"]
    first = await _completed_run_without_model(project_id, seeded["base_model_id"])
    second = await _completed_run_without_model(project_id, seeded["base_model_id"])

    response = await client.post(
        "/api/v1/model-versions",
        json={
            "source_run_id": first["run_id"],
            "model_name": f"karisik-{uuid.uuid4().hex[:6]}",
            "source_checkpoint_id": second["best_checkpoint_id"],
        },
        headers=researcher_headers,
    )
    assert response.status_code == 422, response.text
    assert response.json()["code"] == "checkpoint_run_mismatch"


async def test_deleted_checkpoint_is_refused(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.outputs import Checkpoint
    from sqlalchemy import select

    run = await _completed_run_without_model(seeded["project_id"], seeded["base_model_id"])
    async with session_scope() as session:
        checkpoint = (
            await session.execute(
                select(Checkpoint).where(Checkpoint.id == uuid.UUID(run["early_checkpoint_id"]))
            )
        ).scalar_one()
        checkpoint.deleted_at = utcnow()

    response = await client.post(
        "/api/v1/model-versions",
        json={
            "source_run_id": run["run_id"],
            "model_name": f"silik-{uuid.uuid4().hex[:6]}",
            "source_checkpoint_id": run["early_checkpoint_id"],
        },
        headers=researcher_headers,
    )
    assert response.status_code == 409, response.text
    assert response.json()["code"] == "checkpoint_deleted"


async def test_model_of_another_project_is_refused(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Run in project A, model in project B: cannot be bound."""
    other = await _other_project(client, researcher_headers)
    foreign_model = await client.post(
        "/api/v1/models",
        json={
            "project_id": str(other),
            "name": f"yabanci-{uuid.uuid4().hex[:6]}",
            "task_type": "text-classification",
        },
        headers=researcher_headers,
    )
    assert foreign_model.status_code == 201, foreign_model.text
    run = await _completed_run_without_model(seeded["project_id"], seeded["base_model_id"])

    response = await client.post(
        "/api/v1/model-versions",
        json={"source_run_id": run["run_id"], "fine_tuned_model_id": foreign_model.json()["id"]},
        headers=researcher_headers,
    )
    assert response.status_code == 422, response.text
    assert response.json()["code"] == "run_project_mismatch"


async def test_registry_filters_by_source_run(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """This is how the "Next step" strip in the run detail finds the run's version."""
    project_id = seeded["project_id"]
    run = await _completed_run_without_model(project_id, seeded["base_model_id"])
    other = await _completed_run_without_model(project_id, seeded["base_model_id"])
    name = f"filtre-{uuid.uuid4().hex[:6]}"
    for source in (run, other):
        created = await client.post(
            "/api/v1/model-versions",
            json={"source_run_id": source["run_id"], "model_name": name},
            headers=researcher_headers,
        )
        assert created.status_code == 201, created.text

    listing = await client.get(
        "/api/v1/model-versions",
        params={"project_id": str(project_id), "source_run_id": run["run_id"]},
        headers=researcher_headers,
    )
    assert listing.status_code == 200, listing.text
    body = listing.json()
    assert body["total"] == 1
    assert body["items"][0]["source_run_id"] == run["run_id"]
    assert body["items"][0]["model_name"] == name


async def test_evaluation_list_names_the_version_and_its_headline(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """The list says what was evaluated and the result; same metric as the gate."""
    from app.db.session import session_scope
    from app.models.enums import EvaluationStatus
    from app.models.evaluation import EvaluationRun

    from .test_api_registry import _gold_suite_with_result, _make_real_run

    project_id = seeded["project_id"]
    created = await _make_real_run(project_id, {"eval/f1_macro": 0.8})
    suite_id = await _gold_suite_with_result(project_id, created["version_id"], 0.77)
    # A queued evaluation has no result: the headline metric is not
    # invented, it comes back empty.
    async with session_scope() as session:
        session.add(
            EvaluationRun(
                suite_id=suite_id,
                project_id=project_id,
                model_version_id=uuid.UUID(created["version_id"]),
                status=str(EvaluationStatus.QUEUED),
                results_json={},
                baseline_kind="majority",
            )
        )

    listing = await client.get(
        "/api/v1/evaluation-runs",
        params={"model_version_id": created["version_id"]},
        headers=researcher_headers,
    )
    assert listing.status_code == 200, listing.text
    items = listing.json()["items"]
    assert len(items) == 2
    completed = next(item for item in items if item["status"] == "completed")
    queued = next(item for item in items if item["status"] == "queued")
    assert completed["model_name"].endswith(" v1")
    assert completed["headline_metric"] == {
        "key": "f1_macro",
        "value": 0.77,
        "lower_is_better": False,
    }
    assert queued["headline_metric"] is None

    detail = await client.get(
        f"/api/v1/evaluation-runs/{completed['id']}", headers=researcher_headers
    )
    assert detail.json()["headline_metric"]["key"] == "f1_macro"
    assert detail.json()["model_name"] == completed["model_name"]


async def test_evaluating_a_version_of_another_project_is_refused(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """With a set you can access, another project's version cannot be evaluated."""
    from .test_api_registry import _gold_suite_with_result, _make_real_run

    project_id = seeded["project_id"]
    own = await _make_real_run(project_id, {"eval/f1_macro": 0.8})
    suite_id = await _gold_suite_with_result(project_id, own["version_id"], 0.8)

    other = await _other_project(client, researcher_headers)
    foreign = await _make_real_run(other, {"eval/f1_macro": 0.8})

    response = await client.post(
        "/api/v1/evaluation-runs",
        json={"suite_id": str(suite_id), "model_version_id": foreign["version_id"]},
        headers=researcher_headers,
    )
    assert response.status_code == 422, response.text
    assert response.json()["code"] == "target_project_mismatch"

    checkpoint = await client.post(
        "/api/v1/evaluation-runs",
        json={"suite_id": str(suite_id), "checkpoint_id": foreign["checkpoint_id"]},
        headers=researcher_headers,
    )
    assert checkpoint.status_code == 422, checkpoint.text
    assert checkpoint.json()["code"] == "target_project_mismatch"
