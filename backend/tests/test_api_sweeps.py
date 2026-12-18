"""Sweep: plan without creating, error in the value itself, shared cause, cancel and re-ranking.

The situations behind the "I could not run a sweep" complaint in a live trial:
an invalid range returned 500, the SHARED cause that failed every trial (no
dataset selected) did not show in the response, the default `eval/loss` metric
was never produced by the tabular template, and the only way to stop a sweep
was to cancel every trial one by one.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker
from .test_api_training import _ready_dataset, preview_fingerprint
from .test_training_pipeline_fixes import _EightGbCudaNode, _model_id

pytestmark = [pytest.mark.integration, requires_docker]

# Checkpointing on (platform default): Mistral 7B 4-bit with 256 tokens fits in 8 GB,
# 4096 tokens does not. It used to be written as off; 256 tokens only fit because
# the fictional "measurement" in the catalog pulled the estimate down.
BASE_CONFIG = {
    "quantization": "4bit-nf4",
    "per_device_batch_size": 1,
    "gradient_checkpointing": True,
    "num_epochs": 1,
}


@pytest.fixture
def eight_gb_node(monkeypatch: pytest.MonkeyPatch) -> None:
    """Capacity comes from the node taking the job; 8 GB CUDA regardless of the test machine."""
    from app.services import nodes, training_jobs

    async def fake_current_node(_session: Any) -> _EightGbCudaNode:
        return _EightGbCudaNode()

    monkeypatch.setattr(training_jobs, "_current_node", fake_current_node)
    monkeypatch.setattr(nodes, "current_node", fake_current_node)


async def _llm_body(client: Any, headers: dict[str, str], project_id: str) -> dict[str, Any]:
    version_id = await _ready_dataset(client, headers, project_id)
    mistral = await _model_id("mistral-7b-instruct-v0.3")
    return {
        "project_id": project_id,
        "name": f"sweep-{uuid.uuid4().hex[:6]}",
        "template_key": "llm-sft-lora",
        "base_config": BASE_CONFIG,
        "search_space": {"max_seq_length": [256, 4096]},
        "dataset_version_id": version_id,
        "base_model_id": mistral,
        "tokenization_preview_fingerprint": preview_fingerprint(BASE_CONFIG, version_id, mistral),
    }


async def _counts(name: str) -> tuple[int, int]:
    from app.db.session import session_scope
    from app.models.sweep import HyperparameterSweep
    from app.models.training import TrainingJob
    from sqlalchemy import func, select

    async with session_scope() as db_session:
        sweeps = (
            await db_session.execute(
                select(func.count(HyperparameterSweep.id)).where(HyperparameterSweep.name == name)
            )
        ).scalar_one()
        jobs = (
            await db_session.execute(
                select(func.count(TrainingJob.id)).where(TrainingJob.name.like(f"{name} #%"))
            )
        ).scalar_one()
    return int(sweeps), int(jobs)


async def test_the_plan_shows_every_trial_verdict_and_writes_nothing(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any], eight_gb_node: None
) -> None:
    body = await _llm_body(client, researcher_headers, str(seeded["project_id"]))
    response = await client.post(
        "/api/v1/training/sweeps/plan", json=body, headers=researcher_headers
    )
    assert response.status_code == 200, response.text
    plan = response.json()
    assert (plan["requested"], plan["viable"]) == (2, 1)
    fits, too_big = plan["trials"]
    assert fits["overrides"] == {"max_seq_length": 256} and fits["can_queue"] is True
    # Capacity comes from the node's memory (with the system share subtracted).
    assert 0 < fits["vram_mb"] <= fits["vram_capacity_mb"] <= 8188
    assert too_big["can_queue"] is False
    assert "vram_exceeded" in {issue["code"] for issue in too_big["issues"]}
    assert plan["common_issues"] == [], "a cause that fails only one trial is not common"
    assert plan["metric_key"] == "eval/loss" and plan["lower_is_better"] is True
    assert plan["metric_options"][0] == "eval/loss"
    assert plan["requires_tokenization_preview"] is True
    assert await _counts(body["name"]) == (0, 0), "plan must not write any record"


async def test_the_plan_names_a_problem_shared_by_every_trial_once(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any], eight_gb_node: None
) -> None:
    body = await _llm_body(client, researcher_headers, str(seeded["project_id"]))
    body["dataset_version_id"] = None
    body["search_space"] = {"max_seq_length": [128, 256]}
    plan = (
        await client.post("/api/v1/training/sweeps/plan", json=body, headers=researcher_headers)
    ).json()
    assert plan["viable"] == 0
    assert "dataset_required" in {issue["code"] for issue in plan["common_issues"]}

    # Creation carries the same shared cause in its response too.
    created = await client.post("/api/v1/training/sweeps", json=body, headers=researcher_headers)
    assert created.status_code == 409, created.text
    assert created.json()["code"] == "sweep_no_viable_trials"
    assert "dataset_required" in {issue["code"] for issue in created.json()["detail"]["issues"]}


async def test_a_stale_preview_approval_is_shown_in_the_plan(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any], eight_gb_node: None
) -> None:
    body = await _llm_body(client, researcher_headers, str(seeded["project_id"]))
    body["tokenization_preview_fingerprint"] = "bayat"
    plan = (
        await client.post("/api/v1/training/sweeps/plan", json=body, headers=researcher_headers)
    ).json()
    assert all(
        "tokenization_preview_invalid" in {issue["code"] for issue in trial["issues"]}
        for trial in plan["trials"]
    )


@pytest.mark.parametrize(
    ("space", "code"),
    [
        ({"learning_rate": ["hizli"]}, "sweep_value_invalid"),
        ({"lora_r": [0, 8]}, "sweep_value_invalid"),
        ({"learning_rate": {"min": 1e-5, "max": 1e-4, "count": "abc"}}, "sweep_range_invalid"),
        ({"learning_rate": {"min": "x", "max": 1e-4}}, "sweep_range_invalid"),
        ({"learning_rate": {"min": 1e-5, "max": 1e-4, "steps": 3}}, "sweep_space_invalid"),
        ({"learning_rate": [5e-5, 5e-5]}, "sweep_duplicate_values"),
        ({"packing": [True, False]}, "sweep_preview_bound_field"),
    ],
)
async def test_a_bad_value_is_named_before_anything_is_created(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    space: dict[str, Any],
    code: str,
) -> None:
    body = await _llm_body(client, researcher_headers, str(seeded["project_id"]))
    body["search_space"] = space
    for path in ("/api/v1/training/sweeps/plan", "/api/v1/training/sweeps"):
        response = await client.post(path, json=body, headers=researcher_headers)
        assert response.status_code == 422, (path, response.text)
        assert response.json()["code"] == code
    assert await _counts(body["name"]) == (0, 0)


async def test_the_metric_defaults_to_what_the_template_reports(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any], eight_gb_node: None
) -> None:
    body = await _llm_body(client, researcher_headers, str(seeded["project_id"]))
    body["search_space"] = {"learning_rate": [1e-4, 2e-4]}
    body["base_config"] = {**BASE_CONFIG, "max_seq_length": 256}
    body["tokenization_preview_fingerprint"] = preview_fingerprint(
        body["base_config"], body["dataset_version_id"], body["base_model_id"]
    )

    unknown = await client.post(
        "/api/v1/training/sweeps",
        json={**body, "metric_key": "accuracy"},
        headers=researcher_headers,
    )
    assert unknown.status_code == 422, unknown.text
    assert unknown.json()["code"] == "sweep_metric_unknown"

    created = await client.post("/api/v1/training/sweeps", json=body, headers=researcher_headers)
    assert created.status_code == 201, created.text
    assert created.json()["metric_key"] == "eval/loss"

    # `perplexity` and `eval/perplexity` are the same metric.
    renamed = await client.post(
        "/api/v1/training/sweeps",
        json={**body, "name": f"{body['name']}-p", "metric_key": "perplexity"},
        headers=researcher_headers,
    )
    assert renamed.json()["metric_key"] == "eval/perplexity"


async def test_a_sweep_is_cancelled_in_one_step_and_can_be_re_ranked(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any], eight_gb_node: None
) -> None:
    body = await _llm_body(client, researcher_headers, str(seeded["project_id"]))
    body["search_space"] = {"learning_rate": [1e-4, 2e-4]}
    body["base_config"] = {**BASE_CONFIG, "max_seq_length": 256}
    body["tokenization_preview_fingerprint"] = preview_fingerprint(
        body["base_config"], body["dataset_version_id"], body["base_model_id"]
    )
    sweep = (
        await client.post("/api/v1/training/sweeps", json=body, headers=researcher_headers)
    ).json()
    assert sweep["queued_trials"] == 2

    cancelled = await client.post(
        f"/api/v1/training/sweeps/{sweep['id']}/cancel",
        json={"reason": "yanlis arama uzayi"},
        headers=researcher_headers,
    )
    assert cancelled.status_code == 200, cancelled.text
    detail = cancelled.json()
    assert {trial["status"] for trial in detail["summary"]["trials"]} == {"cancelled"}
    assert detail["status"] == "failed", "decided without any trial completing"

    again = await client.post(
        f"/api/v1/training/sweeps/{sweep['id']}/cancel", json={}, headers=researcher_headers
    )
    assert again.status_code == 409
    assert again.json()["code"] == "sweep_not_active"

    re_ranked = await client.patch(
        f"/api/v1/training/sweeps/{sweep['id']}",
        json={"metric_key": "perplexity"},
        headers=researcher_headers,
    )
    assert re_ranked.status_code == 200, re_ranked.text
    assert re_ranked.json()["metric_key"] == "eval/perplexity"
    assert re_ranked.json()["summary"]["metric_key"] == "eval/perplexity"

    refused = await client.patch(
        f"/api/v1/training/sweeps/{sweep['id']}",
        json={"metric_key": "uydurma"},
        headers=researcher_headers,
    )
    assert refused.status_code == 422
    assert refused.json()["code"] == "sweep_metric_unknown"


async def test_a_trial_without_the_metric_is_reported_as_missing(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any], eight_gb_node: None
) -> None:
    """If an old sweep picked the wrong metric, the UI says so and offers the options."""
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.training import TrainingJob, TrainingRun
    from sqlalchemy import select

    body = await _llm_body(client, researcher_headers, str(seeded["project_id"]))
    body["search_space"] = {"learning_rate": [1e-4]}
    body["base_config"] = {**BASE_CONFIG, "max_seq_length": 256}
    body["tokenization_preview_fingerprint"] = preview_fingerprint(
        body["base_config"], body["dataset_version_id"], body["base_model_id"]
    )
    sweep = (
        await client.post("/api/v1/training/sweeps", json=body, headers=researcher_headers)
    ).json()
    async with session_scope() as db_session:
        job = (
            await db_session.execute(
                select(TrainingJob).where(TrainingJob.sweep_id == uuid.UUID(sweep["id"]))
            )
        ).scalar_one()
        job.status = "completed"
        job.finished_at = utcnow()
        db_session.add(
            TrainingRun(
                job_id=job.id,
                project_id=job.project_id,
                seed=42,
                is_mock=True,
                final_metrics_json={"eval_loss": 1.25, "eval/runtime": 3.0, "train/loss": 1.1},
            )
        )

    detail = (
        await client.get(f"/api/v1/training/sweeps/{sweep['id']}", headers=researcher_headers)
    ).json()
    # `eval_loss` (with an underscore) also counts as `eval/loss`: the trial is ranked.
    assert detail["summary"]["best"]["metric_value"] == 1.25
    assert detail["summary"]["metric_missing"] is False

    async with session_scope() as db_session:
        from app.models.sweep import HyperparameterSweep

        record = (
            await db_session.execute(
                select(HyperparameterSweep).where(HyperparameterSweep.id == uuid.UUID(sweep["id"]))
            )
        ).scalar_one()
        record.metric_key = "eval/accuracy"
    detail = (
        await client.get(f"/api/v1/training/sweeps/{sweep['id']}", headers=researcher_headers)
    ).json()
    assert detail["summary"]["metric_missing"] is True
    assert detail["summary"]["reported_metrics"] == [], (
        "only quality metrics with the `eval/` prefix"
    )
    assert "eval/loss" in detail["summary"]["metric_options"]


async def _sweep_with_trials(
    client: Any, headers: dict[str, str], project_id: str, **extra: Any
) -> dict[str, Any]:
    body = await _llm_body(client, headers, project_id)
    body["search_space"] = {"learning_rate": [1e-4, 2e-4]}
    body["base_config"] = {**BASE_CONFIG, "max_seq_length": 256}
    body["tokenization_preview_fingerprint"] = preview_fingerprint(
        body["base_config"], body["dataset_version_id"], body["base_model_id"]
    )
    body.update(extra)
    response = await client.post("/api/v1/training/sweeps", json=body, headers=headers)
    assert response.status_code == 201, response.text
    return response.json()


async def _jobs_of(sweep: dict[str, Any], client: Any, headers: dict[str, str]) -> list[str]:
    detail = (await client.get(f"/api/v1/training/sweeps/{sweep['id']}", headers=headers)).json()
    return [trial["job_id"] for trial in detail["summary"]["trials"]]


async def test_a_sweep_with_pending_trials_is_not_deleted(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
    eight_gb_node: None,
) -> None:
    sweep = await _sweep_with_trials(client, researcher_headers, str(seeded["project_id"]))
    path = f"/api/v1/training/sweeps/{sweep['id']}/delete"

    wrong = await client.post(path, json={"confirm_name": "baska"}, headers=admin_headers)
    assert wrong.status_code == 422
    assert wrong.json()["code"] == "confirmation_mismatch"

    # A queued trial would be left without an owner and run: it must be stopped first.
    active = await client.post(path, json={"confirm_name": sweep["name"]}, headers=admin_headers)
    assert active.status_code == 409, active.text
    assert active.json()["code"] == "sweep_active"
    assert active.json()["detail"]["active"] == 2


async def test_deleting_a_stopped_sweep_removes_trials_that_never_ran(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
    eight_gb_node: None,
) -> None:
    from app.db.session import session_scope
    from app.models.model import FineTunedModel
    from app.models.training import TrainingJob
    from sqlalchemy import func, select

    sweep = await _sweep_with_trials(client, researcher_headers, str(seeded["project_id"]))
    job_ids = await _jobs_of(sweep, client, researcher_headers)
    await client.post(
        f"/api/v1/training/sweeps/{sweep['id']}/cancel", json={}, headers=researcher_headers
    )

    deleted = await client.post(
        f"/api/v1/training/sweeps/{sweep['id']}/delete",
        json={"confirm_name": sweep["name"], "reason": "yanlis arama uzayi"},
        headers=admin_headers,
    )
    assert deleted.status_code == 200, deleted.text
    assert deleted.json() == {"deleted_trials": 2, "kept_trials": 0, "deleted_models": 1}

    gone = await client.get(f"/api/v1/training/sweeps/{sweep['id']}", headers=researcher_headers)
    assert gone.status_code == 404
    async with session_scope() as db_session:
        jobs = (
            await db_session.execute(
                select(func.count(TrainingJob.id)).where(
                    TrainingJob.id.in_([uuid.UUID(job_id) for job_id in job_ids])
                )
            )
        ).scalar_one()
        models = (
            await db_session.execute(
                select(func.count(FineTunedModel.id)).where(FineTunedModel.name == sweep["name"])
            )
        ).scalar_one()
    assert (jobs, models) == (0, 0), "no unrun trials and no empty model record may remain"


async def test_trials_that_ran_are_kept_as_ordinary_runs(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
    eight_gb_node: None,
) -> None:
    """A trial with a checkpoint, metrics or a version is not deleted; it leaves the sweep."""
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.training import TrainingJob, TrainingRun
    from sqlalchemy import select

    sweep = await _sweep_with_trials(client, researcher_headers, str(seeded["project_id"]))
    first, second = await _jobs_of(sweep, client, researcher_headers)
    async with session_scope() as db_session:
        job = (
            await db_session.execute(select(TrainingJob).where(TrainingJob.id == uuid.UUID(first)))
        ).scalar_one()
        job.status = "completed"
        job.finished_at = utcnow()
        db_session.add(
            TrainingRun(
                job_id=job.id,
                project_id=job.project_id,
                seed=42,
                is_mock=True,
                final_metrics_json={"eval/loss": 1.0},
            )
        )
    await client.post(f"/api/v1/training/jobs/{second}/cancel", json={}, headers=researcher_headers)

    deleted = await client.post(
        f"/api/v1/training/sweeps/{sweep['id']}/delete",
        json={"confirm_name": sweep["name"]},
        headers=admin_headers,
    )
    assert deleted.status_code == 200, deleted.text
    # The model record is kept because the remaining training is bound to it.
    assert deleted.json() == {"deleted_trials": 1, "kept_trials": 1, "deleted_models": 0}

    kept = await client.get(f"/api/v1/training/jobs/{first}", headers=researcher_headers)
    assert kept.status_code == 200
    assert kept.json()["run"]["final_metrics_json"] == {"eval/loss": 1.0}
    async with session_scope() as db_session:
        detached = (
            await db_session.execute(
                select(TrainingJob.sweep_id).where(TrainingJob.id == uuid.UUID(first))
            )
        ).scalar_one()
    assert detached is None, "the remaining training must not be linked to the deleted sweep"
    removed = await client.get(f"/api/v1/training/jobs/{second}", headers=researcher_headers)
    assert removed.status_code == 404


async def test_a_model_that_existed_before_the_sweep_is_kept(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
    eight_gb_node: None,
) -> None:
    project_id = str(seeded["project_id"])
    name = f"onceden-{uuid.uuid4().hex[:6]}"
    model = await client.post(
        "/api/v1/models",
        json={
            "project_id": project_id,
            "name": name,
            "task_type": "llm-sft",
            "modality": "text",
        },
        headers=researcher_headers,
    )
    assert model.status_code == 201, model.text
    sweep = await _sweep_with_trials(
        client, researcher_headers, project_id, fine_tuned_model_name=name
    )
    await client.post(
        f"/api/v1/training/sweeps/{sweep['id']}/cancel", json={}, headers=researcher_headers
    )
    deleted = await client.post(
        f"/api/v1/training/sweeps/{sweep['id']}/delete",
        json={"confirm_name": sweep["name"]},
        headers=admin_headers,
    )
    assert deleted.json()["deleted_models"] == 0
    still = await client.get(f"/api/v1/models/{model.json()['id']}", headers=researcher_headers)
    assert still.status_code == 200


async def test_a_downscaled_retry_stays_in_the_sweep_and_reopens_it(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any], eight_gb_node: None
) -> None:
    """A retry after OOM was not bound to the sweep and did not enter the ranking.

    While the verdict is written the sweep counts as "finished"; the retry reopens it.
    """
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.sweep import HyperparameterSweep
    from app.models.training import TrainingJob
    from app.services import sweeps as sweep_service
    from app.services.training_jobs import create_downscaled_retry
    from sqlalchemy import select

    body = await _llm_body(client, researcher_headers, str(seeded["project_id"]))
    body["search_space"] = {"learning_rate": [1e-4]}
    body["base_config"] = {**BASE_CONFIG, "max_seq_length": 256, "per_device_batch_size": 2}
    body["tokenization_preview_fingerprint"] = preview_fingerprint(
        body["base_config"], body["dataset_version_id"], body["base_model_id"]
    )
    created = await client.post("/api/v1/training/sweeps", json=body, headers=researcher_headers)
    assert created.status_code == 201, created.text
    sweep_id = uuid.UUID(created.json()["id"])

    async with session_scope() as db_session:
        job = (
            await db_session.execute(select(TrainingJob).where(TrainingJob.sweep_id == sweep_id))
        ).scalar_one()
        job.status = "failed"
        job.error_code = "oom"
        job.finished_at = utcnow()
        await db_session.flush()
        assert await sweep_service.refresh_status(db_session, sweep_id) == "failed"

        retry = await create_downscaled_retry(db_session, job)
        assert retry is not None
        assert retry.sweep_id == sweep_id
        assert await sweep_service.refresh_status(db_session, sweep_id) == "running"
        record = (
            await db_session.execute(
                select(HyperparameterSweep).where(HyperparameterSweep.id == sweep_id)
            )
        ).scalar_one()
        assert record.finished_at is None
        job_id, retry_id = str(job.id), str(retry.id)

    detail = (
        await client.get(f"/api/v1/training/sweeps/{sweep_id}", headers=researcher_headers)
    ).json()
    assert detail["status"] == "running"
    trials = {trial["job_id"]: trial for trial in detail["summary"]["trials"]}
    assert set(trials) == {job_id, retry_id}
    assert trials[retry_id]["retry_of_job_id"] == job_id
    assert trials[job_id]["retry_of_job_id"] is None
    assert trials[retry_id]["config"]["per_device_batch_size"] == 1
