"""Export list: model name instead of a hash, and a downloadable main file.

The real problem: the list only gave the version UUID; the UI showed
`f42ff9e3` in the row and the user could not tell which model the export
was for. Downloading was only possible after opening the row and loading
the details.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker
from .test_api_registry import _make_real_run

pytestmark = [pytest.mark.integration, requires_docker]


async def _export_with_artifacts(project_id: uuid.UUID, version_id: str) -> str:
    from app.db.session import session_scope
    from app.models.outputs import Artifact, ExportJob

    async with session_scope() as db:
        job = ExportJob(
            project_id=project_id,
            model_version_id=uuid.UUID(version_id),
            target="ollama-modelfile",
            status="completed",
        )
        db.add(job)
        await db.flush()
        prefix = f"exports/x/ollama-modelfile/{job.id}"
        db.add_all(
            [
                Artifact(
                    export_job_id=job.id,
                    type="gguf",
                    name="model-Q4_K_M.gguf",
                    s3_key=f"{prefix}/model-Q4_K_M.gguf",
                    bucket="exports",
                    size_bytes=4000,
                ),
                Artifact(
                    export_job_id=job.id,
                    type="modelfile",
                    name="Modelfile",
                    s3_key=f"{prefix}/Modelfile",
                    bucket="exports",
                    size_bytes=100,
                ),
                # Directory output: cannot be downloaded as a single file.
                Artifact(
                    export_job_id=job.id,
                    type="merged-model",
                    name="merged",
                    s3_key=f"{prefix}/merged/_manifest.json",
                    bucket="exports",
                    size_bytes=90000,
                ),
            ]
        )
        return str(job.id)


async def test_export_list_names_the_model_and_offers_the_main_file(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    project_id = seeded["project_id"]
    run = await _make_real_run(project_id, {"eval/f1_macro": 0.9})
    export_id = await _export_with_artifacts(project_id, run["version_id"])

    response = await client.get(
        "/api/v1/exports",
        params={"project_id": str(project_id), "limit": 200},
        headers=researcher_headers,
    )
    assert response.status_code == 200, response.text
    item = next(row for row in response.json()["items"] if row["id"] == export_id)

    assert item["model_name"].startswith("registry-model-")
    assert item["version_no"] == 1
    assert item["artifact_count"] == 3
    assert item["directory_artifacts"] == 1
    assert item["total_size_bytes"] == 94100
    # Main file: not the directory manifest, the largest REAL file.
    assert item["download"]["name"] == "model-Q4_K_M.gguf"
    assert item["download"]["bucket"] == "exports"


async def test_export_without_artifacts_has_no_download(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.outputs import ExportJob

    project_id = seeded["project_id"]
    run = await _make_real_run(project_id, {"eval/f1_macro": 0.7})
    async with session_scope() as db:
        job = ExportJob(
            project_id=project_id,
            model_version_id=uuid.UUID(run["version_id"]),
            target="gguf",
            status="failed",
            error_code="runtime",
            error_message="convert_hf_to_gguf.py bulunamadi",
        )
        db.add(job)
        await db.flush()
        export_id = str(job.id)

    items = (
        await client.get(
            "/api/v1/exports",
            params={"project_id": str(project_id), "limit": 200},
            headers=researcher_headers,
        )
    ).json()["items"]
    item = next(row for row in items if row["id"] == export_id)
    assert item["download"] is None
    assert item["artifact_count"] == 0
    assert item["error_message"] == "convert_hf_to_gguf.py bulunamadi"
