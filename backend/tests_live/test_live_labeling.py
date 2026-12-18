"""Labeling area: live end-to-end tests.

Scope: project creation rules, task flow (next task, save, skip, uncertain),
guideline and golden examples (accuracy measurement), Label Studio
export/import, labeled output becoming a new dataset version,
transcript correction (audio routing), role/membership checks and
performance on a large queue.

Run:
    cd backend && .venv/bin/python -m pytest tests_live/test_live_labeling.py -q
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from tests_live.conftest import Api
from tests_live.test_live_datasets import (
    DEMO,
    audit_items,
    dataset_with_rows,
    download,
    jsonl,
    make_dataset,
    record_metric,
    short,
    upload_ok,
    validate,
    wait_version,
    words,
)

LABELS = ["normal", "saldiri", "belirsiz_olay"]
# IDs shared between consecutive tests (file order is kept).
SHARED: dict[str, str] = {}


def source_rows(count: int, seed: int = 1) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return [
        {"text": f"olay {i:04d}: {words(rng, 10)}", "label": LABELS[i % 2]} for i in range(count)
    ]


def create_label_project(
    api: Api, project_id: str, version_id: str, **extra: Any
) -> httpx.Response:
    payload = {
        "project_id": project_id,
        "name": f"qa-etiket-{short()}",
        "kind": "text-classification",
        "source_dataset_version_id": version_id,
        "label_schema": {"labels": LABELS, "multi_label": False},
        **extra,
    }
    return api.post("/v1/labeling/projects", json=payload)


def next_task(api: Api, label_project_id: str, **params: Any) -> dict[str, Any] | None:
    response = api.get(f"/v1/labeling/projects/{label_project_id}/next-task", params=params)
    assert response.status_code == 200, response.text[:300]
    return response.json()


def annotate(api: Api, task_id: str, labels: list[str], **extra: Any) -> httpx.Response:
    return api.post(
        f"/v1/labeling/tasks/{task_id}/annotate", json={"value": {"labels": labels}, **extra}
    )


# --- Fixtures -----------------------------------------------------------------


@pytest.fixture(scope="module")
def project(
    qa_project: Callable[..., dict[str, Any]], researcher: Api, viewer: Api
) -> dict[str, Any]:
    created = qa_project("labeling")
    researcher.ok(
        researcher.post(f"/v1/projects/{created['id']}/members", json={"email": viewer.email}),
        (200, 201),
    )
    return created


@pytest.fixture(scope="module")
def source(researcher: Api, project: dict[str, Any]) -> dict[str, Any]:
    rows = source_rows(12)
    dataset, version = dataset_with_rows(researcher, project["id"], "text-classification", rows)
    assert version["status"] == "ready"
    return {**dataset, "version": version, "rows": rows}


@pytest.fixture(scope="module")
def foreign(admin: Api) -> dict[str, Any]:
    """The admin's project and a ready dataset: the researcher is NOT A MEMBER."""
    project = admin.ok(
        admin.post(
            "/v1/projects",
            json={
                "name": f"QA live labeling-foreign {short()}",
                "description": "Uyelik reddi (etiketleme).",
                "domain": "general",
            },
        ),
        201,
    )
    rows = [
        {"text": f"GIZLI KAYIT {i}: yalnizca yonetici gorebilir", "label": "gizli"}
        for i in range(6)
    ]
    rows += [{"text": f"gizli olmayan kayit {i} yonetici", "label": "acik"} for i in range(6)]
    dataset, version = dataset_with_rows(admin, project["id"], "text-classification", rows)
    assert version["status"] == "ready"
    label_project = admin.ok(create_label_project(admin, project["id"], version["id"]), 201)
    return {
        "project": project,
        "dataset": dataset,
        "version": version,
        "label_project": label_project,
    }


# --- Creation rules -----------------------------------------------------------


def test_create_validation_rules(
    researcher: Api, viewer: Api, project: dict[str, Any], source: dict[str, Any]
) -> None:
    version_id = source["version"]["id"]
    one_label = create_label_project(
        researcher, project["id"], version_id, label_schema={"labels": ["a"], "multi_label": False}
    )
    assert one_label.status_code == 422 and one_label.json()["code"] == "invalid_label_schema"
    many = create_label_project(
        researcher,
        project["id"],
        version_id,
        label_schema={"labels": [f"l{i}" for i in range(31)], "multi_label": False},
    )
    assert many.status_code == 422 and many.json()["code"] == "too_many_labels"
    no_multi = create_label_project(
        researcher, project["id"], version_id, label_schema={"labels": LABELS}
    )
    assert no_multi.status_code == 422
    out_of_range = create_label_project(
        researcher,
        project["id"],
        version_id,
        golden_examples=[{"source_row_index": 99, "expected": {"labels": ["normal"]}}],
    )
    assert out_of_range.status_code == 422
    assert out_of_range.json()["code"] == "golden_example_out_of_range"
    bad_gold = create_label_project(
        researcher,
        project["id"],
        version_id,
        golden_examples=[{"source_row_index": 0, "expected": {"labels": ["semada_yok"]}}],
    )
    assert bad_gold.status_code == 422 and bad_gold.json()["code"] == "unknown_label"
    malformed = create_label_project(
        researcher, project["id"], version_id, golden_examples=[{"row": 0}]
    )
    assert malformed.status_code == 422 and malformed.json()["code"] == "invalid_golden_example"

    pending = make_dataset(researcher, project["id"], "text-classification")
    not_ready = create_label_project(researcher, project["id"], pending["latest_version"]["id"])
    assert not_ready.status_code == 409 and not_ready.json()["code"] == "source_version_not_ready"

    assert create_label_project(viewer, project["id"], version_id).status_code == 403


# --- Main flow ----------------------------------------------------------------


@pytest.fixture(scope="module")
def flow(researcher: Api, project: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    guideline = "# Yonerge\nSaldiri belirtisi varsa 'saldiri', yoksa 'normal'."
    label_project = researcher.ok(
        create_label_project(
            researcher,
            project["id"],
            source["version"]["id"],
            guideline_md=guideline,
            golden_examples=[
                {"source_row_index": 1, "expected": {"labels": ["saldiri"]}},
                {"source_row_index": 3, "expected": {"labels": ["normal"]}},
            ],
        ),
        201,
    )
    return {"label_project": label_project, "guideline": guideline}


def test_task_flow_golden_and_progress(
    researcher: Api, viewer: Api, source: dict[str, Any], flow: dict[str, Any]
) -> None:
    lp = flow["label_project"]
    lp_id = lp["id"]
    assert lp["guideline_md"] == flow["guideline"]
    assert lp["status"] == "active"
    assert lp["progress"]["total"] == 12
    assert lp["progress"]["counts"] == {"pending": 12}
    assert lp["progress"]["golden"]["measured"] is False
    assert lp["progress"]["golden"]["total"] == 2
    assert lp["progress"]["golden"]["answered"] == 0

    tasks = researcher.ok(
        researcher.get(f"/v1/labeling/projects/{lp_id}/tasks", params={"limit": 200})
    )
    assert [t["order_index"] for t in tasks] == list(range(12))
    assert [t["payload_json"]["text"] for t in tasks] == [r["text"] for r in source["rows"]]
    # Golden examples look like ordinary ones: same fields, no is_golden/expected.
    assert all(set(t) == set(tasks[0]) for t in tasks)
    assert not any("is_golden" in t or "expected_value_json" in t for t in tasks)

    first = next_task(researcher, lp_id)
    assert first["order_index"] == 0
    saved = researcher.ok(annotate(researcher, first["id"], ["normal"], duration_ms=1200))
    assert saved["value_json"] == {"labels": ["normal"]} and saved["duration_ms"] == 1200

    golden_1 = next_task(researcher, lp_id)
    assert golden_1["order_index"] == 1
    researcher.ok(annotate(researcher, golden_1["id"], ["saldiri"]))

    skipped = next_task(researcher, lp_id)
    assert skipped["order_index"] == 2
    assert (
        researcher.ok(researcher.post(f"/v1/labeling/tasks/{skipped['id']}/skip"))["status"]
        == "skipped"
    )

    golden_2 = next_task(researcher, lp_id)
    assert golden_2["order_index"] == 3
    researcher.ok(annotate(researcher, golden_2["id"], ["saldiri"]))  # wrong on purpose

    unsure = next_task(researcher, lp_id)
    researcher.ok(annotate(researcher, unsure["id"], ["normal"], is_uncertain=True))
    assert next_task(researcher, lp_id, after_index=8)["order_index"] == 9

    # Invalid labels
    sixth = next_task(researcher, lp_id)
    two = annotate(researcher, sixth["id"], ["normal", "saldiri"])
    assert two.status_code == 422 and two.json()["code"] == "single_label_required"
    unknown = annotate(researcher, sixth["id"], ["yok"])
    assert unknown.status_code == 422 and unknown.json()["code"] == "unknown_label"
    assert annotate(researcher, sixth["id"], []).status_code == 422
    assert next_task(researcher, lp_id)["id"] == sixth["id"], (
        "an invalid record must not consume the task"
    )

    # A viewer (member) reads the project but cannot enter the labeling queue: next task
    # needs `labeling:annotate` (RBAC, 0037); the UI does not send this request for a viewer.
    assert viewer.ok(viewer.get(f"/v1/labeling/projects/{lp_id}"))["id"] == lp_id
    assert viewer.get(f"/v1/labeling/projects/{lp_id}/next-task").status_code == 403
    assert annotate(viewer, sixth["id"], ["normal"]).status_code == 403
    assert viewer.post(f"/v1/labeling/tasks/{sixth['id']}/skip").status_code == 403

    progress = researcher.ok(researcher.get(f"/v1/labeling/projects/{lp_id}"))["progress"]
    assert progress["counts"] == {"annotated": 3, "skipped": 1, "uncertain": 1, "pending": 7}
    assert progress["annotated"] == 4
    assert progress["progress"] == round(4 / 12, 4)
    golden = progress["golden"]
    assert golden["measured"] is True
    assert golden["answered"] == 2 and golden["correct"] == 1 and golden["accuracy"] == 0.5
    assert [m["order_index"] for m in golden["misses"]] == [3]
    assert golden["misses"][0]["expected"] == {"labels": ["normal"]}

    # Labeling again updates the existing record (no second record).
    again = researcher.ok(annotate(researcher, golden_2["id"], ["normal"]))
    assert again["value_json"] == {"labels": ["normal"]}
    progress = researcher.ok(researcher.get(f"/v1/labeling/projects/{lp_id}"))["progress"]
    assert progress["golden"]["accuracy"] == 1.0
    assert progress["counts"]["annotated"] == 3


def test_tasks_pagination_is_server_side(researcher: Api, flow: dict[str, Any]) -> None:
    lp_id = flow["label_project"]["id"]
    page = researcher.ok(
        researcher.get(f"/v1/labeling/projects/{lp_id}/tasks", params={"limit": 5, "offset": 5})
    )
    assert [t["order_index"] for t in page] == [5, 6, 7, 8, 9]
    pending = researcher.ok(
        researcher.get(f"/v1/labeling/projects/{lp_id}/tasks", params={"status": "skipped"})
    )
    assert [t["order_index"] for t in pending] == [2]


def test_label_studio_export_import(researcher: Api, admin: Api, flow: dict[str, Any]) -> None:
    """Runs AFTER the flow test (file order); uses the state it left behind."""
    lp_id = flow["label_project"]["id"]
    exported = researcher.ok(researcher.get(f"/v1/labeling/projects/{lp_id}/export/label-studio"))
    assert len(exported) == 12
    assert [item["id"] for item in exported] == list(range(1, 13))
    annotated = [item for item in exported if item["annotations"]]
    assert len(annotated) == 4  # 3 labeled + 1 uncertain; no record on the skipped task
    first = exported[0]["annotations"][0]["result"][0]
    assert first == {
        "from_name": "label",
        "to_name": "text",
        "type": "choices",
        "value": {"choices": ["normal"]},
    }
    assert exported[0]["annotations"][0]["lead_time"] == 1.2
    assert exported[2]["meta"]["status"] == "skipped"
    logged = audit_items(admin, action="label_project.export", object_id=lp_id)
    assert logged and logged[0]["detail"]["task_count"] == 12

    edited = json.loads(json.dumps(exported))
    edited[6]["annotations"] = [{"lead_time": 2.5, "result": [{"value": {"choices": ["saldiri"]}}]}]
    edited[7]["annotations"] = [{"result": [{"value": {"choices": ["semada_yok"]}}]}]
    edited.append({"id": 999, "annotations": [{"result": [{"value": {"choices": ["normal"]}}]}]})
    edited.append({"id": "abc"})
    payload = [edited[6], edited[7], edited[-2], edited[-1], edited[8]]  # task 9 has no annotation
    result = researcher.ok(
        researcher.post(
            f"/v1/labeling/projects/{lp_id}/import/label-studio", json={"tasks": payload}
        )
    )
    assert result["imported"] == 1
    assert result["skipped"] == 3
    assert len(result["errors"]) == 1 and result["errors"][0]["id"] == 8
    tasks = researcher.ok(
        researcher.get(f"/v1/labeling/projects/{lp_id}/tasks", params={"limit": 200})
    )
    assert tasks[6]["status"] == "annotated"
    logged = audit_items(admin, action="label_project.import", object_id=lp_id)
    assert logged and logged[0]["detail"]["imported"] == 1


def test_export_to_new_dataset_version(
    researcher: Api, source: dict[str, Any], flow: dict[str, Any]
) -> None:
    lp_id = flow["label_project"]["id"]
    before = researcher.ok(researcher.get(f"/v1/labeling/projects/{lp_id}/export/label-studio"))
    expected = {
        item["data"]["text"]: item["annotations"][0]["result"][0]["value"]["choices"][0]
        for item in before
        if item["annotations"] and item["meta"]["status"] == "annotated"
    }
    new = researcher.ok(
        researcher.post(f"/v1/labeling/projects/{lp_id}/export/dataset-version"), 201
    )
    assert new["derived_from_version_id"] == source["version"]["id"]
    assert new["version_no"] > source["version"]["version_no"]
    version = wait_version(researcher, new["id"])
    assert version["status"] == "ready", version["validation_errors_json"]
    assert version["row_count"] == len(expected)
    assert version["lineage_json"]["label_project_id"] == lp_id
    assert version["lineage_json"]["annotated_rows"] == len(expected)

    raw = next(f for f in version["files"] if f["role"] == "raw")
    rows = [
        json.loads(x) for x in download(researcher, new["id"], raw["id"]).decode().split("\n") if x
    ]
    assert {r["text"]: r["label"] for r in rows} == expected

    src = researcher.ok(researcher.get(f"/v1/dataset-versions/{source['version']['id']}"))
    assert src["status"] == "ready" and src["content_hash"] == source["version"]["content_hash"]

    lp = researcher.ok(researcher.get(f"/v1/labeling/projects/{lp_id}"))
    assert lp["status"] == "completed" and lp["exported_dataset_version_id"] == new["id"]
    closed = annotate(researcher, before[10]["meta"]["platform_task_id"], ["normal"])
    assert closed.status_code == 409 and closed.json()["code"] == "label_project_closed"

    sheet = researcher.ok(researcher.get(f"/v1/datasets/{source['id']}/datasheet"))
    assert sheet["labeling"]["measured"] is True
    assert sheet["labeling"]["guideline_written"] is True
    assert sheet["labeling"]["golden"]["measured"] is True


def test_completed_project_cannot_export_twice(
    researcher: Api, project: dict[str, Any], source: dict[str, Any]
) -> None:
    lp = researcher.ok(
        create_label_project(researcher, project["id"], source["version"]["id"]), 201
    )
    task = next_task(researcher, lp["id"])
    researcher.ok(annotate(researcher, task["id"], ["normal"]))
    path = f"/v1/labeling/projects/{lp['id']}/export/dataset-version"
    first = researcher.ok(researcher.post(path), 201)
    wait_version(researcher, first["id"])
    second = researcher.post(path)
    assert second.status_code == 409, (
        f"the second export produced v{second.json().get('version_no')}"
    )


def test_annotation_overwrite_no_multi_annotator(
    researcher: Api, admin: Api, project: dict[str, Any], source: dict[str, Any]
) -> None:
    """The second annotator OVERWRITES the first's record: no inter-annotator agreement.

    This test passing documents the current behaviour (missing feature is in the report).
    """
    lp = researcher.ok(
        create_label_project(researcher, project["id"], source["version"]["id"]), 201
    )
    task = next_task(researcher, lp["id"])
    first = researcher.ok(annotate(researcher, task["id"], ["normal"]))
    second = admin.ok(annotate(admin, task["id"], ["saldiri"]))
    assert second["id"] == first["id"]
    assert second["annotator_id"] == admin.user["id"]
    exported = researcher.ok(
        researcher.get(f"/v1/labeling/projects/{lp['id']}/export/label-studio")
    )
    assert len(exported[0]["annotations"]) == 1


def test_multi_label_export_is_valid(
    researcher: Api, project: dict[str, Any], source: dict[str, Any]
) -> None:
    lp = researcher.ok(
        create_label_project(
            researcher,
            project["id"],
            source["version"]["id"],
            label_schema={"labels": LABELS, "multi_label": True},
        ),
        201,
    )
    for _ in range(3):
        task = next_task(researcher, lp["id"])
        researcher.ok(annotate(researcher, task["id"], ["normal", "belirsiz_olay"]))
    new = researcher.ok(
        researcher.post(f"/v1/labeling/projects/{lp['id']}/export/dataset-version"), 201
    )
    version = wait_version(researcher, new["id"])
    assert version["status"] == "ready", version["validation_errors_json"][:2]


def test_cross_project_source_version_is_rejected(
    researcher: Api, project: dict[str, Any], foreign: dict[str, Any]
) -> None:
    """A researcher cannot use a NON-MEMBER project's version as a source in their own project."""
    assert researcher.get(f"/v1/dataset-versions/{foreign['version']['id']}").status_code == 403
    response = create_label_project(researcher, project["id"], foreign["version"]["id"])
    assert response.status_code in (
        403,
        404,
        422,
    ), f"{response.status_code}: rows of a project the user is not a member of were opened as tasks"


def test_foreign_label_project_is_denied(
    researcher: Api, viewer: Api, admin: Api, foreign: dict[str, Any]
) -> None:
    lp_id = foreign["label_project"]["id"]
    for api in (researcher, viewer):
        reads = [
            api.get(f"/v1/labeling/projects/{lp_id}"),
            api.get(f"/v1/labeling/projects/{lp_id}/tasks"),
            api.get(f"/v1/labeling/projects/{lp_id}/next-task"),
            api.get(f"/v1/labeling/projects/{lp_id}/export/label-studio"),
            api.get("/v1/labeling/projects", params={"project_id": foreign["project"]["id"]}),
        ]
        assert [r.status_code for r in reads] == [403] * len(reads), api.email
    assert foreign["label_project"]["progress"]["total"] == 12
    # It cannot be written even when the task ID is known.
    task = next_task(admin, lp_id)
    writes = [
        annotate(researcher, task["id"], ["normal"]),
        researcher.post(f"/v1/labeling/tasks/{task['id']}/skip"),
        researcher.post(f"/v1/labeling/projects/{lp_id}/import/label-studio", json={"tasks": []}),
        researcher.post(f"/v1/labeling/projects/{lp_id}/export/dataset-version"),
    ]
    assert [r.status_code for r in writes] == [403] * len(writes)
    assert researcher.get(f"/v1/labeling/tasks/{task['id']}/audio").status_code == 403


def test_kind_must_match_source_format(researcher: Api, project: dict[str, Any]) -> None:
    rng = random.Random(3)
    rows = [
        {"instruction": f"soru {i} {words(rng, 5)}", "input": None, "output": words(rng, 6)}
        for i in range(5)
    ]
    _, version = dataset_with_rows(researcher, project["id"], "instruction", rows)
    response = create_label_project(researcher, project["id"], version["id"])
    if response.status_code == 201:
        tasks = researcher.ok(
            researcher.get(f"/v1/labeling/projects/{response.json()['id']}/tasks")
        )
        texts = [t["payload_json"]["text"] for t in tasks]
        pytest.fail(f"{len(tasks)} tasks opened; texts: {texts}")
    assert response.status_code == 422


def test_transcript_correction_audio_redirect(researcher: Api, project: dict[str, Any]) -> None:
    manifest = [
        json.loads(x) for x in (DEMO / "security_asr_manifest.jsonl").read_text().split("\n") if x
    ][:4]
    dataset = make_dataset(researcher, project["id"], "asr-manifest")
    version_id = dataset["latest_version"]["id"]
    upload_ok(researcher, version_id, jsonl(manifest), "manifest.jsonl")
    wavs = {}
    for row in manifest:
        wavs[row["audio_path"]] = (DEMO / "audio" / row["audio_path"]).read_bytes()
        upload_ok(researcher, version_id, wavs[row["audio_path"]], row["audio_path"], "asset")
    assert validate(researcher, version_id)["status"] == "ready"

    lp = researcher.ok(
        create_label_project(
            researcher,
            project["id"],
            version_id,
            kind="transcript-correction",
            label_schema={"language": "tr"},
        ),
        201,
    )
    # Asset files (WAV) must not become tasks: only manifest rows.
    assert lp["progress"]["total"] == 4, lp["progress"]
    task = next_task(researcher, lp["id"])
    assert task["payload_json"]["audio_path"] == manifest[0]["audio_path"]
    assert task["payload_json"]["text"] == manifest[0]["text"]

    redirect = researcher.get(f"/v1/labeling/tasks/{task['id']}/audio", follow_redirects=False)
    assert redirect.status_code == 307
    audio = httpx.get(redirect.headers["location"], timeout=60)
    assert audio.status_code == 200 and audio.content == wavs[manifest[0]["audio_path"]]

    missing_text = researcher.post(f"/v1/labeling/tasks/{task['id']}/annotate", json={"value": {}})
    assert missing_text.status_code == 422 and missing_text.json()["code"] == "missing_text"
    researcher.ok(
        researcher.post(
            f"/v1/labeling/tasks/{task['id']}/annotate",
            json={"value": {"text": "Duzeltilmis transkript metni."}},
        )
    )
    SHARED["transcript_label_project"] = lp["id"]


def test_transcript_export_is_trainable(researcher: Api) -> None:
    lp_id = SHARED.get("transcript_label_project")
    if lp_id is None:
        pytest.skip("the previous test did not run")
    new = researcher.ok(
        researcher.post(f"/v1/labeling/projects/{lp_id}/export/dataset-version"), 201
    )
    version = wait_version(researcher, new["id"])
    assert version["status"] == "ready", [e["code"] for e in version["validation_errors_json"]][:3]


def test_large_queue_performance(researcher: Api, project: dict[str, Any]) -> None:
    rows = source_rows(20_000, seed=5)
    _, version = dataset_with_rows(researcher, project["id"], "text-classification", rows)
    assert version["status"] == "ready"
    started = time.perf_counter()
    lp = researcher.ok(create_label_project(researcher, project["id"], version["id"]), 201)
    record_metric("labeling_create_20k_tasks_seconds", round(time.perf_counter() - started, 2))
    assert lp["progress"]["total"] == 20_000

    def timed(path: str, **params: Any) -> float:
        samples = []
        for _ in range(5):
            begin = time.perf_counter()
            response = researcher.get(path, params=params)
            samples.append(time.perf_counter() - begin)
            assert response.status_code == 200
        return round(sorted(samples)[2] * 1000, 1)

    record_metric("labeling_next_task_20k_ms", timed(f"/v1/labeling/projects/{lp['id']}/next-task"))
    record_metric("labeling_detail_progress_20k_ms", timed(f"/v1/labeling/projects/{lp['id']}"))
    record_metric(
        "labeling_tasks_page_20k_ms",
        timed(f"/v1/labeling/projects/{lp['id']}/tasks", limit=50, offset=19_000),
    )
    started = time.perf_counter()
    exported = researcher.get(f"/v1/labeling/projects/{lp['id']}/export/label-studio")
    record_metric(
        "labeling_label_studio_export_20k_seconds", round(time.perf_counter() - started, 2)
    )
    record_metric("labeling_label_studio_export_20k_bytes", len(exported.content))
    assert exported.status_code == 200 and len(exported.json()) == 20_000
