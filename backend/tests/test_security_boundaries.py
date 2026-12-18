"""Project boundaries: list scope, cross-project references, download path.

In corporate, multi-team use a user must not see any record (not even the
name) of a project they are NOT A MEMBER of, and must not be able to read or
write its data by putting that project's IDs into their own requests.

Findings: BUG-perf-23, BUG-datasets-15, BUG-evalexp-5/6/7/8/17/25,
BUG-labeling-2, BUG-rag-9/11/16, BUG-datasets-10, BUG-perf-5.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

SECRET_MARKER = "GIZLI-ISARET-5521"
ROWS = [
    {"text": f"{SECRET_MARKER} yabanci projenin kaydi numara {i}.", "label": "a" if i % 2 else "b"}
    for i in range(40)
]

# World built once per module: two projects, datasets, versions.
_WORLD: dict[str, Any] = {}


async def _ready_dataset(
    client: Any,
    headers: dict[str, str],
    project_id: str,
    *,
    classification: str = "internal",
    rows: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    from app.services.dataset_pipeline import process_version

    created = await client.post(
        "/api/v1/datasets",
        json={
            "project_id": project_id,
            "name": f"sinir-{uuid.uuid4().hex[:6]}",
            "modality": "text",
            "task_type": "text-classification",
            "dataset_format": "text-classification",
            "classification": classification,
        },
        headers=headers,
    )
    assert created.status_code == 201, created.text
    version_id = created.json()["latest_version"]["id"]
    content = "\n".join(json.dumps(row, ensure_ascii=False) for row in (rows or ROWS)) + "\n"
    upload = await client.post(
        f"/api/v1/dataset-versions/{version_id}/files",
        files={"file": ("veri.jsonl", content.encode(), "application/x-ndjson")},
        data={"role": "raw"},
        headers=headers,
    )
    assert upload.status_code == 201, upload.text
    await client.post(
        f"/api/v1/dataset-versions/{version_id}/validate",
        json={"leakage_threshold": 0.95},
        headers=headers,
    )
    result = await process_version(uuid.UUID(version_id))
    assert result["status"] == "ready", result
    return {"dataset_id": created.json()["id"], "version_id": version_id}


@pytest.fixture
async def world(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
) -> dict[str, Any]:
    """Foreign project (opened by the admin, researcher/viewer NOT A MEMBER) and its content."""
    if _WORLD:
        return _WORLD
    from .test_api_registry import _make_real_run

    created = await client.post(
        "/api/v1/projects",
        json={"name": f"yabanci-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=admin_headers,
    )
    assert created.status_code == 201, created.text
    foreign_project = created.json()["id"]
    foreign_dataset = await _ready_dataset(client, admin_headers, foreign_project)
    foreign_run = await _make_real_run(uuid.UUID(foreign_project), {"eval/f1_macro": 0.9})

    own_project = str(seeded["project_id"])
    own_dataset = await _ready_dataset(
        client,
        researcher_headers,
        own_project,
        rows=[{**r, "text": f"kendi {i}"} for i, r in enumerate(ROWS)],
    )
    own_run = await _make_real_run(uuid.UUID(own_project), {"eval/f1_macro": 0.8})
    _WORLD.update(
        foreign_project=foreign_project,
        foreign_dataset=foreign_dataset,
        foreign_run=foreign_run,
        own_project=own_project,
        own_dataset=own_dataset,
        own_run=own_run,
    )
    return _WORLD


# --- 1) List endpoints ---------------------------------------------------------


async def test_unfiltered_lists_do_not_leak_foreign_projects(
    client: Any,
    world: dict[str, Any],
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    viewer_headers: dict[str, str],
) -> None:
    """List endpoints called without project_id return only visible projects."""
    from app.db.session import session_scope
    from app.models.enums import EvaluationStatus
    from app.models.evaluation import EvaluationRun, EvaluationSuite
    from app.models.outputs import ExportJob

    foreign = uuid.UUID(world["foreign_project"])
    async with session_scope() as session:
        suite = EvaluationSuite(
            project_id=foreign,
            name=f"yabanci-set-{uuid.uuid4().hex[:6]}",
            modality="text",
            task_type="text-classification",
            dataset_version_id=uuid.UUID(world["foreign_dataset"]["version_id"]),
            metric_config_json={},
        )
        session.add(suite)
        await session.flush()
        evaluation = EvaluationRun(
            suite_id=suite.id,
            project_id=foreign,
            model_version_id=uuid.UUID(world["foreign_run"]["version_id"]),
            status=str(EvaluationStatus.QUEUED),
            baseline_kind="none",
        )
        export = ExportJob(
            project_id=foreign,
            model_version_id=uuid.UUID(world["foreign_run"]["version_id"]),
            target="bundle-zip",
        )
        session.add_all([evaluation, export])
        await session.flush()
        evaluation_id, export_id = str(evaluation.id), str(export.id)

    checks = {
        "/api/v1/projects": world["foreign_project"],
        "/api/v1/datasets": world["foreign_dataset"]["dataset_id"],
        "/api/v1/training/jobs": None,
        "/api/v1/runs": world["foreign_run"]["run_id"],
        "/api/v1/models": world["foreign_run"]["model_id"],
        "/api/v1/exports": export_id,
        "/api/v1/evaluation-runs": evaluation_id,
    }
    for headers in (researcher_headers, viewer_headers):
        for path, foreign_id in checks.items():
            response = await client.get(path, params={"limit": 200}, headers=headers)
            assert response.status_code == 200, (path, response.text)
            items = response.json()["items"]
            projects = {item.get("project_id") for item in items} - {None}
            if path == "/api/v1/projects":
                projects = {item["id"] for item in items}
            assert world["foreign_project"] not in projects, path
            if foreign_id:
                assert foreign_id not in {item["id"] for item in items}, path
        # Records of their own project are still visible.
        own = await client.get("/api/v1/projects", headers=headers)
        assert world["own_project"] in {p["id"] for p in own.json()["items"]}

    # The admin (with a session) sees all of them.
    for path, foreign_id in checks.items():
        if not foreign_id:
            continue
        response = await client.get(path, params={"limit": 200}, headers=admin_headers)
        assert foreign_id in {item["id"] for item in response.json()["items"]}, path


async def test_project_filter_on_a_foreign_project_is_denied(
    client: Any, world: dict[str, Any], researcher_headers: dict[str, str]
) -> None:
    for path in (
        "/api/v1/datasets",
        "/api/v1/training/jobs",
        "/api/v1/runs",
        "/api/v1/models",
        "/api/v1/exports",
        "/api/v1/evaluation-runs",
    ):
        response = await client.get(
            path, params={"project_id": world["foreign_project"]}, headers=researcher_headers
        )
        assert response.status_code == 403, path


async def test_an_admins_api_token_is_not_an_admin_for_project_boundaries(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
) -> None:
    """A token is never an admin: the admin's token neither lists nor opens a
    project the admin is not a member of."""
    created = await client.post(
        "/api/v1/projects",
        json={"name": f"arastirmaci-ozel-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=researcher_headers,
    )
    private_project = created.json()["id"]
    token = await client.post(
        "/api/v1/api-tokens",
        json={"name": "sinir", "scopes": ["read"], "lifetime_days": 1},
        headers=admin_headers,
    )
    assert token.status_code == 201, token.text
    token_headers = {"Authorization": f"Bearer {token.json()['token']}"}

    listed = await client.get("/api/v1/projects", params={"limit": 200}, headers=token_headers)
    assert listed.status_code == 200
    assert private_project not in {p["id"] for p in listed.json()["items"]}
    detail = await client.get(f"/api/v1/projects/{private_project}", headers=token_headers)
    assert detail.status_code == 403
    # The same admin has access with a session.
    session_detail = await client.get(f"/api/v1/projects/{private_project}", headers=admin_headers)
    assert session_detail.status_code == 200


# --- 2) Cross-project references ---------------------------------------------------


async def test_cross_project_dataset_version_is_rejected_everywhere(
    client: Any,
    world: dict[str, Any],
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    """Another project's dataset version cannot be used with your own project's ID."""
    own, foreign_version = world["own_project"], world["foreign_dataset"]["version_id"]
    attempts = {
        "labeling": await client.post(
            "/api/v1/labeling/projects",
            json={
                "project_id": own,
                "name": "idor",
                "kind": "text-classification",
                "source_dataset_version_id": foreign_version,
                "label_schema": {"labels": ["a", "b"], "multi_label": False},
            },
            headers=researcher_headers,
        ),
        "chunk_preview": await client.post(
            "/api/v1/rag/chunk-preview",
            json={"project_id": own, "dataset_version_id": foreign_version},
            headers=researcher_headers,
        ),
        "corpus": await client.post(
            "/api/v1/rag/corpora",
            json={"project_id": own, "name": "idor", "dataset_version_id": foreign_version},
            headers=researcher_headers,
        ),
        "suite": await client.post(
            "/api/v1/evaluation-suites",
            json={
                "project_id": own,
                "name": f"idor-{uuid.uuid4().hex[:4]}",
                "task_type": "text-classification",
                "dataset_version_id": foreign_version,
            },
            headers=researcher_headers,
        ),
        "preflight": await client.post(
            "/api/v1/training/preflight",
            json={
                "project_id": own,
                "template_key": "text-classification",
                "config": {},
                "dataset_version_id": foreign_version,
                "base_model_id": str(seeded["base_model_id"]),
            },
            headers=researcher_headers,
        ),
        "job": await client.post(
            "/api/v1/training/jobs",
            json={
                "project_id": own,
                "name": "idor",
                "template_key": "text-classification",
                "config": {},
                "dataset_version_id": foreign_version,
                "base_model_id": str(seeded["base_model_id"]),
            },
            headers=researcher_headers,
        ),
    }
    for name, response in attempts.items():
        assert response.status_code == 403, (name, response.status_code, response.text[:300])
        assert SECRET_MARKER not in response.text, name


async def test_viewer_chunk_preview_cannot_read_foreign_text(
    client: Any, world: dict[str, Any], viewer_headers: dict[str, str]
) -> None:
    """BUG-rag-11: a viewer (endpoint CurrentUser) cannot read it the same way either."""
    response = await client.post(
        "/api/v1/rag/chunk-preview",
        json={
            "project_id": world["own_project"],
            "dataset_version_id": world["foreign_dataset"]["version_id"],
        },
        headers=viewer_headers,
    )
    assert response.status_code == 403
    assert SECRET_MARKER not in response.text
    own = await client.post(
        "/api/v1/rag/chunk-preview",
        json={
            "project_id": world["own_project"],
            "dataset_version_id": world["own_dataset"]["version_id"],
        },
        headers=viewer_headers,
    )
    assert own.status_code == 200, own.text


async def test_cross_project_model_references_are_rejected(
    client: Any, world: dict[str, Any], researcher_headers: dict[str, str]
) -> None:
    own_run, foreign_run = world["own_run"], world["foreign_run"]
    # BUG-evalexp-17: a foreign run cannot be attached to your own model as a version.
    stolen = await client.post(
        "/api/v1/model-versions",
        json={"fine_tuned_model_id": own_run["model_id"], "source_run_id": foreign_run["run_id"]},
        headers=researcher_headers,
    )
    assert stolen.status_code == 403, stolen.text

    # BUG-evalexp-7: a foreign version/checkpoint cannot be evaluated with your own suite.
    suite = await client.post(
        "/api/v1/evaluation-suites",
        json={
            "project_id": world["own_project"],
            "name": f"sinir-set-{uuid.uuid4().hex[:4]}",
            "task_type": "text-classification",
            "dataset_version_id": world["own_dataset"]["version_id"],
        },
        headers=researcher_headers,
    )
    assert suite.status_code == 201, suite.text
    for body in (
        {"model_version_id": foreign_run["version_id"]},
        {"checkpoint_id": foreign_run["checkpoint_id"]},
    ):
        response = await client.post(
            "/api/v1/evaluation-runs",
            json={"suite_id": suite.json()["id"], **body},
            headers=researcher_headers,
        )
        assert response.status_code == 403, (body, response.text)

    # BUG-evalexp-6: publish readiness is information of the project.
    readiness = await client.get(
        f"/api/v1/exports/publish-readiness/{foreign_run['version_id']}",
        headers=researcher_headers,
    )
    assert readiness.status_code == 403
    own_readiness = await client.get(
        f"/api/v1/exports/publish-readiness/{own_run['version_id']}", headers=researcher_headers
    )
    assert own_readiness.status_code == 200


async def test_rag_index_rejects_foreign_versions_and_host_paths(
    client: Any, world: dict[str, Any], researcher_headers: dict[str, str]
) -> None:
    corpus = await client.post(
        "/api/v1/rag/corpora",
        json={
            "project_id": world["own_project"],
            "name": f"sinir-korpus-{uuid.uuid4().hex[:4]}",
            "dataset_version_id": world["own_dataset"]["version_id"],
        },
        headers=researcher_headers,
    )
    assert corpus.status_code == 201, corpus.text
    path = f"/api/v1/rag/corpora/{corpus.json()['id']}/indexes"

    # BUG-rag-9: another project's model version.
    foreign = await client.post(
        path,
        json={"label": "yabanci", "model_version_id": world["foreign_run"]["version_id"]},
        headers=researcher_headers,
    )
    assert foreign.status_code == 403, foreign.text

    # BUG-rag-16: a free-form model_ref is only an HF ID; no paths and no internal refs.
    for bad in (
        "/Users/biri/modeller/wide-1600",
        "~/.cache/huggingface/hub/models--x",
        "../../volumes/workspaces/run/checkpoints",
        "./yerel-model",
        "C:\\modeller\\m",
        "a/b/c",
        f"model-version:{world['foreign_run']['version_id']}",
        "org/..",
    ):
        response = await client.post(
            path, json={"label": "yol", "model_ref": bad}, headers=researcher_headers
        )
        assert response.status_code == 422, (bad, response.text)
        assert response.json()["code"] == "invalid_model_ref", bad

    ok = await client.post(
        path,
        json={"label": "hub", "model_ref": "sentence-transformers/all-MiniLM-L6-v2"},
        headers=researcher_headers,
    )
    assert ok.status_code == 201, ok.text


async def test_same_user_on_both_projects_gets_a_clear_422(
    client: Any, researcher_headers: dict[str, str], world: dict[str, Any]
) -> None:
    """A user with access to both projects: no leak, but the cross reference is
    still rejected and the reason is spelled out."""
    second = await client.post(
        "/api/v1/projects",
        json={"name": f"ikinci-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=researcher_headers,
    )
    response = await client.post(
        "/api/v1/labeling/projects",
        json={
            "project_id": second.json()["id"],
            "name": "karisik",
            "kind": "text-classification",
            "source_dataset_version_id": world["own_dataset"]["version_id"],
            "label_schema": {"labels": ["a", "b"], "multi_label": False},
        },
        headers=researcher_headers,
    )
    assert response.status_code == 422, response.text
    assert response.json()["code"] == "dataset_version_project_mismatch"


async def test_admin_may_explicitly_cross_project_boundaries(
    client: Any, world: dict[str, Any], admin_headers: dict[str, str]
) -> None:
    """The admin (with a session) reaches both projects; cross references are EXPLICITLY allowed."""
    response = await client.post(
        "/api/v1/evaluation-suites",
        json={
            "project_id": world["foreign_project"],
            "name": f"yonetici-capraz-{uuid.uuid4().hex[:4]}",
            "task_type": "text-classification",
            "dataset_version_id": world["own_dataset"]["version_id"],
        },
        headers=admin_headers,
    )
    assert response.status_code == 201, response.text


async def test_label_export_cannot_write_into_a_foreign_project(
    client: Any, world: dict[str, Any], researcher_headers: dict[str, str]
) -> None:
    """A cross-project labeling project created before the fix: export writes to
    the SOURCE's project, so it also requires access to that project."""
    from app.db.session import session_scope
    from app.models.labeling import LabelProject

    async with session_scope() as session:
        legacy = LabelProject(
            project_id=uuid.UUID(world["own_project"]),
            name="eski-capraz",
            kind="text-classification",
            source_dataset_version_id=uuid.UUID(world["foreign_dataset"]["version_id"]),
            label_schema_json={"labels": ["a", "b"]},
            status="active",
        )
        session.add(legacy)
        await session.flush()
        legacy_id = str(legacy.id)

    response = await client.post(
        f"/api/v1/labeling/projects/{legacy_id}/export/dataset-version",
        headers=researcher_headers,
    )
    assert response.status_code == 403, response.text
    # Task payloads are also content of the source.
    for path in ("tasks", "export/label-studio"):
        read = await client.get(
            f"/api/v1/labeling/projects/{legacy_id}/{path}", headers=researcher_headers
        )
        assert read.status_code == 403, (path, read.text)


# --- 3) Download URL ---------------------------------------------------------------


async def test_version_download_url_is_limited_to_the_versions_own_objects(
    client: Any, world: dict[str, Any], researcher_headers: dict[str, str]
) -> None:
    """BUG-evalexp-8: arbitrary `path`/`bucket` is rejected; only the version's own
    checkpoint, artifacts and evaluation outputs can be downloaded."""
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.enums import EvaluationStatus
    from app.models.evaluation import EvaluationRun, EvaluationSuite
    from app.models.outputs import Artifact, ExportJob
    from app.services import storage

    own, foreign = world["own_run"], world["foreign_run"]
    artifacts = settings.s3_bucket_artifacts
    own_weights = f"runs/{own['run_id']}/checkpoints/step-100/model.safetensors"
    sibling = f"runs/{own['run_id']}/checkpoints/step-1000/model.safetensors"
    foreign_weights = f"runs/{foreign['run_id']}/checkpoints/step-100/model.safetensors"
    for key in (own_weights, sibling, foreign_weights):
        await storage.put_bytes(artifacts, key, b"agirlik")

    async with session_scope() as session:
        suite = EvaluationSuite(
            project_id=uuid.UUID(world["own_project"]),
            name=f"indirme-{uuid.uuid4().hex[:6]}",
            modality="text",
            task_type="text-classification",
            dataset_version_id=uuid.UUID(world["own_dataset"]["version_id"]),
            metric_config_json={},
        )
        session.add(suite)
        await session.flush()
        own_eval = EvaluationRun(
            suite_id=suite.id,
            project_id=suite.project_id,
            model_version_id=uuid.UUID(own["version_id"]),
            status=str(EvaluationStatus.COMPLETED),
            baseline_kind="none",
        )
        foreign_eval = EvaluationRun(
            suite_id=suite.id,
            project_id=suite.project_id,
            model_version_id=uuid.UUID(foreign["version_id"]),
            status=str(EvaluationStatus.COMPLETED),
            baseline_kind="none",
        )
        export_key = f"exports/{uuid.uuid4()}/model.zip"
        session.add_all(
            [
                own_eval,
                foreign_eval,
                Artifact(
                    model_version_id=uuid.UUID(own["version_id"]),
                    type="export",
                    name="model.zip",
                    s3_key=export_key,
                    bucket=settings.s3_bucket_exports,
                ),
            ]
        )
        await session.flush()
        own_predictions = f"evaluations/{own_eval.id}/predictions.jsonl"
        foreign_predictions = f"evaluations/{foreign_eval.id}/predictions.jsonl"
        # Export output folder: files are not registered one by one as artifacts.
        own_export = ExportJob(
            project_id=uuid.UUID(world["own_project"]),
            model_version_id=uuid.UUID(own["version_id"]),
            target="adapter-only",
            status="completed",
        )
        foreign_export = ExportJob(
            project_id=uuid.UUID(world["foreign_project"]),
            model_version_id=uuid.UUID(foreign["version_id"]),
            target="adapter-only",
            status="completed",
        )
        session.add_all([own_export, foreign_export])
        await session.flush()
        own_export_file = (
            f"exports/{own['version_id']}/adapter-only/{own_export.id}/adapter/LICENSE_NOTICE.txt"
        )
        foreign_export_file = (
            f"exports/{foreign['version_id']}/adapter-only/{foreign_export.id}/adapter/x.txt"
        )
        # Under my own version's path: ANOTHER version's job / wrong target.
        smuggled = f"exports/{own['version_id']}/adapter-only/{foreign_export.id}/adapter/x.txt"
        wrong_target = f"exports/{own['version_id']}/gguf/{own_export.id}/model.gguf"
    await storage.put_bytes(artifacts, own_predictions, b"{}\n")
    await storage.put_bytes(artifacts, foreign_predictions, b"{}\n")
    await storage.put_bytes(settings.s3_bucket_exports, export_key, b"zip")
    for key in (own_export_file, foreign_export_file, smuggled, wrong_target):
        await storage.put_bytes(settings.s3_bucket_exports, key, b"dosya")

    url = f"/api/v1/model-versions/{own['version_id']}/download-url"

    async def status(path: str, bucket: str = "artifacts") -> int:
        response = await client.get(
            url, params={"path": path, "bucket": bucket}, headers=researcher_headers
        )
        return int(response.status_code)

    assert await status(own_weights) == 200
    assert await status(own_predictions) == 200
    assert await status(export_key, settings.s3_bucket_exports) == 200
    # An unregistered file in the version's OWN export folder can be downloaded.
    assert await status(own_export_file, settings.s3_bucket_exports) == 200
    for other in (foreign_export_file, smuggled, wrong_target):
        assert await status(other, settings.s3_bucket_exports) == 404, other
    # Another project's weights and another version's predictions: NO.
    assert await status(foreign_weights) == 404
    assert await status(foreign_predictions) == 404
    # The "step-100" prefix does not cover "step-1000".
    assert await status(sibling) == 404
    # Path tricks.
    for tricky in (
        f"runs/{own['run_id']}/checkpoints/step-100/../../../{foreign['run_id']}/x",
        f"/runs/{own['run_id']}/checkpoints/step-100/model.safetensors",
        f"runs/{own['run_id']}/checkpoints/step-100//model.safetensors",
    ):
        assert await status(tricky) == 404, tricky
    # A registered artifact cannot be requested with the wrong bucket.
    assert await status(export_key, "artifacts") == 404
    bad_bucket = await client.get(
        url, params={"path": own_weights, "bucket": "datasets"}, headers=researcher_headers
    )
    assert bad_bucket.status_code == 422


# --- 4) Restricted data auditing ---------------------------------------------------------


async def test_restricted_preview_is_audited_but_internal_is_not(
    client: Any,
    world: dict[str, Any],
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
) -> None:
    """Guide 5.4: every access to a restricted dataset is audited (BUG-datasets-10)."""
    restricted = await _ready_dataset(
        client, researcher_headers, world["own_project"], classification="restricted"
    )
    for dataset in (restricted, world["own_dataset"]):
        response = await client.get(
            f"/api/v1/dataset-versions/{dataset['version_id']}/preview",
            headers=researcher_headers,
        )
        assert response.status_code == 200, response.text

    audit = await client.get(
        "/api/v1/audit-logs",
        params={"action": "dataset.preview", "limit": 500},
        headers=admin_headers,
    )
    objects = {row["object_id"] for row in audit.json()["items"]}
    assert restricted["version_id"] in objects
    assert world["own_dataset"]["version_id"] not in objects

    # A labeling task is also content of the source row.
    label_project = await client.post(
        "/api/v1/labeling/projects",
        json={
            "project_id": world["own_project"],
            "name": f"kisitli-etiket-{uuid.uuid4().hex[:4]}",
            "kind": "text-classification",
            "source_dataset_version_id": restricted["version_id"],
            "label_schema": {"labels": ["a", "b"], "multi_label": False},
        },
        headers=researcher_headers,
    )
    assert label_project.status_code == 201, label_project.text
    task = await client.get(
        f"/api/v1/labeling/projects/{label_project.json()['id']}/next-task",
        headers=researcher_headers,
    )
    assert task.status_code == 200 and task.json() is not None
    access = await client.get(
        "/api/v1/audit-logs",
        params={"action": "dataset.restricted_access", "object_id": restricted["version_id"]},
        headers=admin_headers,
    )
    vias = {row["detail"].get("via") for row in access.json()["items"]}
    assert "label_task" in vias, access.json()


# --- 5) Infrastructure endpoints -------------------------------------------------------------


async def test_infrastructure_endpoints_hide_foreign_job_names(
    client: Any,
    world: dict[str, Any],
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
) -> None:
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.enums import JobStatus
    from app.models.training import TrainingJob

    secret_name = f"gizli-is-{uuid.uuid4().hex[:6]}"
    async with session_scope() as session:
        for status in (JobStatus.QUEUED, JobStatus.ORPHANED):
            session.add(
                TrainingJob(
                    project_id=uuid.UUID(world["foreign_project"]),
                    name=f"{secret_name}-{status}",
                    template_key="text-classification",
                    template_version="1",
                    config_json={},
                    status=str(status),
                    stage="queued",
                    provider_kind="mock",
                    is_mock=True,
                    queued_at=utcnow(),
                )
            )

    for path in ("/api/v1/queue", "/api/v1/infrastructure", "/api/v1/infrastructure/orphans"):
        mine = await client.get(path, headers=researcher_headers)
        assert mine.status_code == 200, (path, mine.text)
        assert secret_name not in mine.text, path
    queue = (await client.get("/api/v1/queue", headers=researcher_headers)).json()
    assert any(entry.get("restricted") for entry in queue["queued"])
    # The admin sees the names.
    admin_queue = await client.get("/api/v1/queue", headers=admin_headers)
    assert secret_name in admin_queue.text


async def test_telemetry_run_id_is_validated_and_scoped(
    client: Any, world: dict[str, Any], viewer_headers: dict[str, str]
) -> None:
    """BUG-perf-5: an invalid run_id is 422, not 500; a foreign run is 403."""
    invalid = await client.get(
        "/api/v1/infrastructure/telemetry", params={"run_id": "gecersiz"}, headers=viewer_headers
    )
    assert invalid.status_code == 422
    foreign = await client.get(
        "/api/v1/infrastructure/telemetry",
        params={"run_id": world["foreign_run"]["run_id"]},
        headers=viewer_headers,
    )
    assert foreign.status_code == 403
    own = await client.get(
        "/api/v1/infrastructure/telemetry",
        params={"run_id": world["own_run"]["run_id"]},
        headers=viewer_headers,
    )
    assert own.status_code == 200


async def test_a_reference_into_an_archived_project_is_a_cross_project_refusal(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """A reference to an archived project's resource is rejected as "another project's" (422).

    Live (Spark, 2026-10-25): the resource's project was checked with the
    request's WRITE permission; the user got "Proje arsivlenmis" (409
    `project_archived`) even though they changed nothing in that project.
    """
    created = await client.post(
        "/api/v1/projects",
        json={"name": f"arsivlenecek-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    other = created.json()
    dataset = await _ready_dataset(client, researcher_headers, other["id"])
    archived = await client.post(
        f"/api/v1/projects/{other['id']}/archive",
        json={"confirm_name": other["name"]},
        headers=researcher_headers,
    )
    assert archived.status_code == 200, archived.text

    response = await client.post(
        "/api/v1/labeling/projects",
        json={
            "project_id": str(seeded["project_id"]),
            "name": "arsivli kaynak",
            "kind": "text-classification",
            "source_dataset_version_id": dataset["version_id"],
            "label_schema": {"labels": ["a", "b"], "multi_label": False},
        },
        headers=researcher_headers,
    )

    assert response.status_code == 422, response.text
    assert response.json()["code"] != "project_archived"
