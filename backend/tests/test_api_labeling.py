"""Labeling integration tests (Phase 6 acceptance criteria)."""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

RAW_ROWS = [
    {"text": f"Etiketlenecek kayit numarasi {i} icin ornek metin.", "label": "bilinmiyor"}
    for i in range(100)
]


async def _ready_classification_dataset(
    client: Any, headers: dict[str, str], project_id: str
) -> str:
    from app.services.dataset_pipeline import process_version

    created = await client.post(
        "/api/v1/datasets",
        json={
            "project_id": project_id,
            "name": f"etiket-{uuid.uuid4().hex[:6]}",
            "modality": "text",
            "task_type": "text-classification",
            "dataset_format": "text-classification",
            "classification": "internal",
        },
        headers=headers,
    )
    version_id = created.json()["latest_version"]["id"]
    content = "\n".join(json.dumps(row, ensure_ascii=False) for row in RAW_ROWS) + "\n"
    await client.post(
        f"/api/v1/dataset-versions/{version_id}/files",
        files={"file": ("ham.jsonl", content.encode(), "application/x-ndjson")},
        data={"role": "raw"},
        headers=headers,
    )
    await client.post(
        f"/api/v1/dataset-versions/{version_id}/validate",
        json={"leakage_threshold": 0.9},
        headers=headers,
    )
    assert (await process_version(uuid.UUID(version_id)))["status"] == "ready"
    return version_id


async def test_full_labeling_flow_produces_new_immutable_version(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Phase 6 acceptance: 100 rows are labeled, a new version is produced and used in training."""
    from app.services.dataset_pipeline import process_version

    project_id = str(seeded["project_id"])
    source_version_id = await _ready_classification_dataset(client, researcher_headers, project_id)

    created = await client.post(
        "/api/v1/labeling/projects",
        json={
            "project_id": project_id,
            "name": f"etiketleme-{uuid.uuid4().hex[:6]}",
            "kind": "text-classification",
            "source_dataset_version_id": source_version_id,
            "label_schema": {
                "labels": ["saldiri", "zararsiz"],
                "multi_label": False,
                "version": "1",
            },
        },
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    label_project = created.json()
    assert label_project["progress"]["total"] == len(RAW_ROWS)

    # Label all tasks.
    annotated = 0
    after_index: int | None = None
    while True:
        params = {"after_index": after_index} if after_index is not None else {}
        response = await client.get(
            f"/api/v1/labeling/projects/{label_project['id']}/next-task",
            params=params,
            headers=researcher_headers,
        )
        task = response.json()
        if not task:
            break
        label = "saldiri" if task["order_index"] % 2 == 0 else "zararsiz"
        annotate = await client.post(
            f"/api/v1/labeling/tasks/{task['id']}/annotate",
            json={"value": {"labels": [label]}, "duration_ms": 1200, "is_uncertain": False},
            headers=researcher_headers,
        )
        assert annotate.status_code == 200, annotate.text
        after_index = task["order_index"]
        annotated += 1
        if annotated > len(RAW_ROWS):
            pytest.fail("Labeling loop did not finish")

    assert annotated == len(RAW_ROWS)

    detail = (
        await client.get(
            f"/api/v1/labeling/projects/{label_project['id']}", headers=researcher_headers
        )
    ).json()
    assert detail["progress"]["annotated"] == len(RAW_ROWS)
    assert detail["progress"]["progress"] == 1.0

    # Label Studio JSON export (Section 10.3).
    exported = (
        await client.get(
            f"/api/v1/labeling/projects/{label_project['id']}/export/label-studio",
            headers=researcher_headers,
        )
    ).json()
    assert len(exported) == len(RAW_ROWS)
    assert exported[0]["annotations"][0]["result"][0]["value"]["choices"]

    # Import accepts the same format.
    imported = await client.post(
        f"/api/v1/labeling/projects/{label_project['id']}/import/label-studio",
        json={"tasks": exported},
        headers=researcher_headers,
    )
    assert imported.status_code == 200
    assert imported.json()["imported"] == len(RAW_ROWS)

    # The labeled output produces a NEW, immutable DatasetVersion.
    new_version = await client.post(
        f"/api/v1/labeling/projects/{label_project['id']}/export/dataset-version",
        headers=researcher_headers,
    )
    assert new_version.status_code == 201, new_version.text
    new_version_id = new_version.json()["id"]
    assert new_version.json()["derived_from_version_id"] == source_version_id

    assert (await process_version(uuid.UUID(new_version_id)))["status"] == "ready"
    detail = (
        await client.get(f"/api/v1/dataset-versions/{new_version_id}", headers=researcher_headers)
    ).json()
    assert detail["status"] == "ready"
    assert detail["is_immutable"] is True
    assert detail["row_count"] == len(RAW_ROWS)
    assert detail["lineage_json"]["label_project_id"] == label_project["id"]
    assert detail["stats_json"]["aggregate"]["label_count"] == 2

    # The source version did not change.
    source = (
        await client.get(
            f"/api/v1/dataset-versions/{source_version_id}", headers=researcher_headers
        )
    ).json()
    assert source["id"] == source_version_id
    assert source["stats_json"]["aggregate"]["label_count"] == 1

    # The training preflight passes with this version.
    preflight = await client.post(
        "/api/v1/training/preflight",
        json={
            "project_id": project_id,
            "template_key": "text-classification",
            "config": {"max_seq_length": 256, "num_epochs": 1},
            "dataset_version_id": new_version_id,
            "base_model_id": str(seeded["base_model_id"]),
        },
        headers=researcher_headers,
    )
    body = preflight.json()
    # Since the base model is an LLM we expect a format mismatch; what matters
    # is that the dataset counts as valid.
    assert not any(issue["code"] == "dataset_not_ready" for issue in body["issues"])


async def test_label_schema_is_validated(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    project_id = str(seeded["project_id"])
    version_id = await _ready_classification_dataset(client, researcher_headers, project_id)

    response = await client.post(
        "/api/v1/labeling/projects",
        json={
            "project_id": project_id,
            "name": "tek-etiketli-sema",
            "kind": "text-classification",
            "source_dataset_version_id": version_id,
            "label_schema": {"labels": ["tek"], "multi_label": False},
        },
        headers=researcher_headers,
    )
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_label_schema"


async def test_unknown_label_is_rejected(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    project_id = str(seeded["project_id"])
    version_id = await _ready_classification_dataset(client, researcher_headers, project_id)
    created = await client.post(
        "/api/v1/labeling/projects",
        json={
            "project_id": project_id,
            "name": f"sema-{uuid.uuid4().hex[:6]}",
            "kind": "text-classification",
            "source_dataset_version_id": version_id,
            "label_schema": {"labels": ["a", "b"], "multi_label": False},
        },
        headers=researcher_headers,
    )
    label_project_id = created.json()["id"]
    task = (
        await client.get(
            f"/api/v1/labeling/projects/{label_project_id}/next-task",
            headers=researcher_headers,
        )
    ).json()
    response = await client.post(
        f"/api/v1/labeling/tasks/{task['id']}/annotate",
        json={"value": {"labels": ["semada-yok"]}, "is_uncertain": False},
        headers=researcher_headers,
    )
    assert response.status_code == 422
    assert response.json()["code"] == "unknown_label"


# --- Guideline and golden examples (R10) -----------------------------------


async def test_the_guideline_travels_with_the_project(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """An unwritten guideline is a DIFFERENT guideline in each
    labeler's head."""
    project_id = str(seeded["project_id"])
    version_id = await _ready_classification_dataset(client, researcher_headers, project_id)
    guideline = "# Yonerge\n\nSpam = istenmeyen ticari ileti. Suphede kalirsan 'emin degilim'."
    created = await client.post(
        "/api/v1/labeling/projects",
        json={
            "project_id": project_id,
            "name": "yonergeli",
            "kind": "text-classification",
            "source_dataset_version_id": version_id,
            "label_schema": {"labels": ["spam", "ham"], "multi_label": False},
            "guideline_md": guideline,
        },
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    assert created.json()["guideline_md"] == guideline

    fetched = await client.get(
        f"/api/v1/labeling/projects/{created.json()['id']}", headers=researcher_headers
    )
    assert fetched.json()["guideline_md"] == guideline


async def test_golden_examples_measure_the_guideline_not_the_annotator(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Accuracy is measured on golden examples and the WRONG ones are returned one by one.

    A project where everyone gets the same golden example wrong points to an
    unclear GUIDELINE, not to bad labelers. This distinction can only be made
    if the wrong answers are seen one by one.
    """
    project_id = str(seeded["project_id"])
    version_id = await _ready_classification_dataset(client, researcher_headers, project_id)
    created = await client.post(
        "/api/v1/labeling/projects",
        json={
            "project_id": project_id,
            "name": "altin ornekli",
            "kind": "text-classification",
            "source_dataset_version_id": version_id,
            "label_schema": {"labels": ["spam", "ham"], "multi_label": False},
            "golden_examples": [
                {"source_row_index": 0, "expected": {"labels": ["spam"]}},
                {"source_row_index": 5, "expected": {"labels": ["ham"]}},
            ],
        },
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    label_project_id = created.json()["id"]
    assert created.json()["progress"]["golden"]["total"] == 2
    assert created.json()["progress"]["golden"]["measured"] is False

    tasks = (
        await client.get(
            f"/api/v1/labeling/projects/{label_project_id}/tasks",
            params={"limit": 10},
            headers=researcher_headers,
        )
    ).json()
    by_index = {task["order_index"]: task for task in tasks}

    # It must NOT BE VISIBLE that it is golden: otherwise the labeler would look
    # at it more carefully and the measurement would no longer be the attention
    # given to ordinary tasks.
    assert "is_golden" not in by_index[0]
    assert "expected_value_json" not in by_index[0]

    # Answer one correctly and the other wrongly.
    for index, labels in ((0, ["spam"]), (5, ["spam"])):
        response = await client.post(
            f"/api/v1/labeling/tasks/{by_index[index]['id']}/annotate",
            json={"value": {"labels": labels}, "duration_ms": 1200},
            headers=researcher_headers,
        )
        assert response.status_code == 200, response.text

    progress = (
        await client.get(
            f"/api/v1/labeling/projects/{label_project_id}", headers=researcher_headers
        )
    ).json()["progress"]["golden"]
    assert progress["measured"] is True
    assert progress["answered"] == 2
    assert progress["correct"] == 1
    assert progress["accuracy"] == 0.5
    assert [miss["order_index"] for miss in progress["misses"]] == [5]


async def test_a_golden_example_that_fails_the_schema_is_refused(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """A golden example that fails the schema would measure the labeler
    against a bar they could NEVER pass."""
    project_id = str(seeded["project_id"])
    version_id = await _ready_classification_dataset(client, researcher_headers, project_id)
    response = await client.post(
        "/api/v1/labeling/projects",
        json={
            "project_id": project_id,
            "name": "gecersiz altin",
            "kind": "text-classification",
            "source_dataset_version_id": version_id,
            "label_schema": {"labels": ["spam", "ham"], "multi_label": False},
            "golden_examples": [{"source_row_index": 0, "expected": {"labels": ["phishing"]}}],
        },
        headers=researcher_headers,
    )
    assert response.status_code == 422, response.text
    assert response.json()["code"] == "unknown_label"


async def test_a_golden_example_outside_the_source_is_refused(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    project_id = str(seeded["project_id"])
    version_id = await _ready_classification_dataset(client, researcher_headers, project_id)
    response = await client.post(
        "/api/v1/labeling/projects",
        json={
            "project_id": project_id,
            "name": "aralik disi",
            "kind": "text-classification",
            "source_dataset_version_id": version_id,
            "label_schema": {"labels": ["spam", "ham"], "multi_label": False},
            "golden_examples": [{"source_row_index": 9999, "expected": {"labels": ["spam"]}}],
        },
        headers=researcher_headers,
    )
    assert response.status_code == 422
    assert response.json()["code"] == "golden_example_out_of_range"


async def test_label_order_does_not_count_as_a_miss(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """`["a","b"]` and `["b","a"]` are the same answer.

    Plain equality would count this as wrong and show accuracy lower than
    it is.
    """
    project_id = str(seeded["project_id"])
    version_id = await _ready_classification_dataset(client, researcher_headers, project_id)
    created = await client.post(
        "/api/v1/labeling/projects",
        json={
            "project_id": project_id,
            "name": "cok etiketli altin",
            "kind": "text-classification",
            "source_dataset_version_id": version_id,
            "label_schema": {"labels": ["spam", "ham", "phishing"], "multi_label": True},
            "golden_examples": [
                {"source_row_index": 0, "expected": {"labels": ["spam", "phishing"]}}
            ],
        },
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    label_project_id = created.json()["id"]
    tasks = (
        await client.get(
            f"/api/v1/labeling/projects/{label_project_id}/tasks",
            params={"limit": 3},
            headers=researcher_headers,
        )
    ).json()
    await client.post(
        f"/api/v1/labeling/tasks/{tasks[0]['id']}/annotate",
        json={"value": {"labels": ["phishing", "spam"]}},
        headers=researcher_headers,
    )
    progress = (
        await client.get(
            f"/api/v1/labeling/projects/{label_project_id}", headers=researcher_headers
        )
    ).json()["progress"]["golden"]
    assert progress["correct"] == 1
    assert progress["accuracy"] == 1.0
