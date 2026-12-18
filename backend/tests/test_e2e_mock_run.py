"""End-to-end test (Section 16).

Flow: upload dataset -> validate -> create job -> run with the mock runner ->
read metrics -> list checkpoints -> create model version -> export.

The mock runner uses the SAME contract as the real runner: it sends events
via `POST /internal/runs/{run_id}/events`. That is why a real uvicorn server
is started during the test.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


SFT_ROWS = [
    {
        "instruction": "Which attack type does this log line show?",
        "input": f"GET /admin?id={i} OR 1=1 HTTP/1.1 200",
        "output": "Verdict: SQL injection.",
    }
    for i in range(60)
] + [
    {
        "instruction": "Summarize this event.",
        "input": f"POST /login HTTP/1.1 401 attempt={i}",
        "output": "This looks like a brute-force attempt.",
    }
    for i in range(60)
]


async def _upload_dataset(client: Any, headers: dict[str, str], project_id: str) -> str:
    payload = {
        "project_id": project_id,
        "name": f"e2e-sft-{uuid.uuid4().hex[:6]}",
        "description": "End-to-end test dataset",
        "modality": "text",
        "task_type": "llm-sft",
        "dataset_format": "instruction",
        "classification": "internal",
        "tags": ["e2e"],
    }
    response = await client.post("/api/v1/datasets", json=payload, headers=headers)
    assert response.status_code == 201, response.text
    version_id = response.json()["latest_version"]["id"]

    content = "\n".join(json.dumps(row, ensure_ascii=False) for row in SFT_ROWS) + "\n"
    upload = await client.post(
        f"/api/v1/dataset-versions/{version_id}/files",
        files={"file": ("sft.jsonl", content.encode(), "application/x-ndjson")},
        data={"role": "raw"},
        headers=headers,
    )
    assert upload.status_code == 201, upload.text
    return version_id


async def test_end_to_end_dataset_to_export(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
    live_server: str,
) -> None:
    from app.services.dataset_pipeline import process_version

    project_id = str(seeded["project_id"])

    # 1) Upload the dataset --------------------------------------------------
    version_id = await _upload_dataset(client, researcher_headers, project_id)

    # 2) Run the validation pipeline (the CPU worker task itself) -------------
    validate = await client.post(
        f"/api/v1/dataset-versions/{version_id}/validate",
        json={
            "split_config": {
                "train_ratio": 0.8,
                "validation_ratio": 0.1,
                "test_ratio": 0.1,
                "seed": 42,
                "stratify_by": None,
                "group_by": None,
            },
            "leakage_threshold": 0.8,
        },
        headers=researcher_headers,
    )
    assert validate.status_code == 200, validate.text
    result = await process_version(uuid.UUID(version_id))
    assert result["status"] == "ready", result

    detail = await client.get(f"/api/v1/dataset-versions/{version_id}", headers=researcher_headers)
    body = detail.json()
    assert body["status"] == "ready"
    assert body["row_count"] == len(SFT_ROWS)
    assert body["content_hash"] and body["split_hash"]
    assert body["is_immutable"] is True
    split_counts = body["stats_json"]["split"]["counts"]
    assert split_counts["train"] > split_counts["test"] > 0

    # 3) Preflight check -----------------------------------------------------
    preflight = await client.post(
        "/api/v1/training/preflight",
        json={
            "project_id": project_id,
            "template_key": "llm-sft-lora",
            "config": {"max_seq_length": 512, "num_epochs": 1},
            "dataset_version_id": version_id,
            "base_model_id": str(seeded["base_model_id"]),
        },
        headers=researcher_headers,
    )
    assert preflight.status_code == 200, preflight.text
    assert preflight.json()["can_queue"] is True
    assert preflight.json()["vram"]["zone"] in {"green", "yellow"}

    # 4) Without preview approval the job is NOT QUEUED (Section 7.3b) --------
    blocked = await client.post(
        "/api/v1/training/jobs",
        json={
            "project_id": project_id,
            "name": "onizlemesiz",
            "template_key": "llm-sft-lora",
            "config": {"max_seq_length": 512, "num_epochs": 1},
            "dataset_version_id": version_id,
            "base_model_id": str(seeded["base_model_id"]),
        },
        headers=researcher_headers,
    )
    assert blocked.status_code == 409
    assert blocked.json()["code"] == "tokenization_preview_required"

    # 5) Create the job -------------------------------------------------------
    from app.services.training_jobs import preview_fingerprint_for_request

    job_config = {
        "max_seq_length": 512,
        "num_epochs": 1,
        "save_every_n_steps": 60,
        "sample_every_n_steps": 60,
    }
    # Preview approval is verified ON THE SERVER: a fingerprint generated from
    # the same inputs is required (an arbitrary string is rejected).
    fingerprint = preview_fingerprint_for_request(
        template_key="llm-sft-lora",
        raw_config=job_config,
        dataset_version_id=uuid.UUID(version_id),
        base_model_id=uuid.UUID(str(seeded["base_model_id"])),
        dataset_format="instruction",
    )
    created = await client.post(
        "/api/v1/training/jobs",
        json={
            "project_id": project_id,
            "name": f"e2e-run-{uuid.uuid4().hex[:6]}",
            "template_key": "llm-sft-lora",
            "config": job_config,
            "dataset_version_id": version_id,
            "base_model_id": str(seeded["base_model_id"]),
            "fine_tuned_model_name": f"e2e-model-{uuid.uuid4().hex[:6]}",
            "tokenization_preview_fingerprint": fingerprint,
        },
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    job = created.json()
    job_id = job["id"]
    assert job["status"] == "queued"
    assert job["is_mock"] is True

    # 6) Run with the mock runner (real worker code) -------------------------
    from app.workers.runner import run_training_job

    outcome = await run_training_job({}, job_id)
    assert outcome["status"] == "completed", outcome

    # 7) Metrics, logs and checkpoints ---------------------------------------
    job_detail = (
        await client.get(f"/api/v1/training/jobs/{job_id}", headers=researcher_headers)
    ).json()
    assert job_detail["status"] == "completed"
    run_id = job_detail["run"]["id"]

    metrics = (
        await client.get(f"/api/v1/runs/{run_id}/metrics", headers=researcher_headers)
    ).json()
    keys = {series["key"] for series in metrics}
    assert "train/loss" in keys
    loss_points = next(s for s in metrics if s["key"] == "train/loss")["points"]
    assert len(loss_points) > 5
    # A stream recorded from a real training run: the loss must go down.
    assert loss_points[-1]["value"] < loss_points[0]["value"]

    logs = (await client.get(f"/api/v1/runs/{run_id}/logs", headers=researcher_headers)).json()
    assert len(logs) > 0

    checkpoints = (
        await client.get(f"/api/v1/runs/{run_id}/checkpoints", headers=researcher_headers)
    ).json()
    assert len(checkpoints) >= 1
    assert any(checkpoint["is_best"] for checkpoint in checkpoints)

    samples = (
        await client.get(f"/api/v1/runs/{run_id}/samples", headers=researcher_headers)
    ).json()
    assert len(samples["samples"]) > 0
    # The sample artifacts carry the same English name the demo seed writes; the
    # endpoint above finds them by type and step, not by name.
    from app.db.session import session_scope
    from app.models.outputs import Artifact
    from app.services.events import samples_artifact_name
    from sqlalchemy import select

    async with session_scope() as session:
        sample_artifacts = (
            await session.execute(
                select(Artifact).where(
                    Artifact.run_id == uuid.UUID(run_id), Artifact.type == "samples"
                )
            )
        ).scalars()
        names = {
            artifact.name: samples_artifact_name(artifact.metadata_json["step"])
            for artifact in sample_artifacts
        }
    assert names
    assert all(name == expected for name, expected in names.items()), names
    assert all(name.endswith(" generation samples") for name in names), names

    # 8) Reproduction package ------------------------------------------------
    repro = await client.get(f"/api/v1/runs/{run_id}/repro-url", headers=researcher_headers)
    assert repro.status_code == 200
    assert repro.json()["url"].startswith("http")

    # 8b) Run report: combines the RECORDED values of five tabs --------------
    # It produces no new numbers; an unmeasured field says "not measured".
    report = await client.get(f"/api/v1/runs/{run_id}/report", headers=researcher_headers)
    assert report.status_code == 200, report.text
    markdown = report.json()["markdown"]
    assert markdown.startswith(f"# Run report — {job_detail['name']}\n")
    assert f"Run `{run_id}` · Status `completed`" in markdown
    for section in (
        "## Warnings",
        "## Results",
        "## Resource usage",
        "## Data",
        "## Configuration",
        "## Reproducibility",
    ):
        assert f"\n{section}\n" in markdown, section
    final_metrics = job_detail["run"]["final_metrics_json"]
    assert any(isinstance(v, int | float) for v in final_metrics.values())
    for key, value in final_metrics.items():
        if isinstance(value, int | float):
            assert f"| `{key}` | " in markdown, key
    best = next(checkpoint for checkpoint in checkpoints if checkpoint["is_best"])
    assert f"step {best['step']} ({best['metric_key']}=" in markdown
    dataset_version = (
        await client.get(f"/api/v1/dataset-versions/{version_id}", headers=researcher_headers)
    ).json()
    assert f"| Content hash | `{dataset_version['content_hash'][:16]}…` |" in markdown
    assert f"| Seed | {job_detail['run']['seed']} |" in markdown
    # The mock run has no MLflow record: no empty field is made up, "not measured" is written.
    assert "| MLflow run | not measured |" in markdown

    # 9) The model version was created automatically; being mock, it cannot be promoted --
    models = (
        await client.get(
            "/api/v1/models", params={"project_id": project_id}, headers=researcher_headers
        )
    ).json()
    model_id = next(item["id"] for item in models["items"] if item["name"].startswith("e2e-model-"))
    versions = (
        await client.get(f"/api/v1/models/{model_id}/versions", headers=researcher_headers)
    ).json()
    assert len(versions) == 1
    version = versions[0]
    assert version["status"] == "draft"
    assert version["is_mock"] is True

    gate = (
        await client.get(
            f"/api/v1/model-versions/{version['id']}/promote-gate", headers=researcher_headers
        )
    ).json()
    assert gate["allowed"] is False
    assert "cannot be promoted" in gate["reason"]

    # 10) A mock version cannot be exported (Section 6.6) -------------------
    export = await client.post(
        "/api/v1/exports",
        json={"model_version_id": version["id"], "target": "adapter-only", "config": {}},
        headers=researcher_headers,
    )
    assert export.status_code == 422
    assert export.json()["code"] == "mock_version_not_allowed"

    # 11) Audit log ---------------------------------------------------------
    audit = (
        await client.get(
            "/api/v1/audit-logs",
            params={"action": "training_job.create"},
            headers=admin_headers,
        )
    ).json()
    assert audit["total"] >= 1
