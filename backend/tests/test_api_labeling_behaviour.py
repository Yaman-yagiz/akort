"""Behaviour of the labeling endpoints: project list, task skipping and audio redirect.

Skipping changes a task's status and moves the next task along; the audio endpoint
redirects to the task's OWN audio file with a time-limited address. The tests check
these effects and the permission boundaries.
"""

from __future__ import annotations

import json
import uuid
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


def _jsonl(rows: list[dict[str, Any]]) -> bytes:
    return ("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n").encode()


async def _project(client: Any, headers: dict[str, str]) -> str:
    response = await client.post(
        "/api/v1/projects",
        json={"name": f"etiket-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


async def _ready_version(
    client: Any,
    headers: dict[str, str],
    project_id: str,
    *,
    fmt: str = "text-classification",
    rows: list[dict[str, Any]] | None = None,
    assets: dict[str, bytes] | None = None,
    classification: str = "internal",
) -> str:
    from app.services.dataset_pipeline import process_version

    audio = fmt == "asr-manifest"
    created = await client.post(
        "/api/v1/datasets",
        json={
            "project_id": project_id,
            "name": f"etiket-ds-{uuid.uuid4().hex[:6]}",
            "modality": "audio" if audio else "text",
            "task_type": "asr" if audio else "text-classification",
            "dataset_format": fmt,
            "classification": classification,
        },
        headers=headers,
    )
    assert created.status_code == 201, created.text
    version_id = str(created.json()["latest_version"]["id"])
    rows = rows or [
        {"text": f"kayit {i} icin ornek metin", "label": "a" if i % 2 else "b"} for i in range(6)
    ]
    uploads = [("veri.jsonl", _jsonl(rows), "raw")]
    uploads += [(name, content, "asset") for name, content in (assets or {}).items()]
    for filename, content, role in uploads:
        response = await client.post(
            f"/api/v1/dataset-versions/{version_id}/files",
            files={"file": (filename, content, "application/octet-stream")},
            data={"role": role},
            headers=headers,
        )
        assert response.status_code == 201, response.text
    started = await client.post(
        f"/api/v1/dataset-versions/{version_id}/validate", json={}, headers=headers
    )
    assert started.status_code == 200, started.text
    assert (await process_version(uuid.UUID(version_id)))["status"] == "ready"
    return version_id


async def _label_project(
    client: Any,
    headers: dict[str, str],
    project_id: str,
    version_id: str,
    *,
    name: str | None = None,
    kind: str = "text-classification",
    schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    response = await client.post(
        "/api/v1/labeling/projects",
        json={
            "project_id": project_id,
            "name": name or f"lp-{uuid.uuid4().hex[:6]}",
            "kind": kind,
            "source_dataset_version_id": version_id,
            "label_schema": schema or {"labels": ["a", "b"], "multi_label": False},
        },
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return dict(response.json())


async def _next(client: Any, headers: dict[str, str], label_project_id: str) -> dict[str, Any]:
    response = await client.get(
        f"/api/v1/labeling/projects/{label_project_id}/next-task", headers=headers
    )
    assert response.status_code == 200, response.text
    return dict(response.json())


async def _progress(client: Any, headers: dict[str, str], label_project_id: str) -> dict[str, Any]:
    response = await client.get(f"/api/v1/labeling/projects/{label_project_id}", headers=headers)
    assert response.status_code == 200, response.text
    return dict(response.json()["progress"])


# --- GET /labeling/projects --------------------------------------------------------


async def test_label_projects_are_listed_per_project_newest_first(
    client: Any,
    researcher_headers: dict[str, str],
    viewer_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    project_id = await _project(client, researcher_headers)
    version_id = await _ready_version(client, researcher_headers, project_id)
    older = await _label_project(client, researcher_headers, project_id, version_id, name="eski")
    newer = await _label_project(client, researcher_headers, project_id, version_id, name="yeni")
    # A labeling project in another project does not enter the list.
    seeded_version = await _ready_version(client, researcher_headers, str(seeded["project_id"]))
    foreign = await _label_project(
        client, researcher_headers, str(seeded["project_id"]), seeded_version
    )

    listed = await client.get(
        "/api/v1/labeling/projects", params={"project_id": project_id}, headers=researcher_headers
    )
    assert listed.status_code == 200, listed.text
    rows = listed.json()
    assert [row["id"] for row in rows] == [newer["id"], older["id"]]
    assert foreign["id"] not in {row["id"] for row in rows}
    assert rows[0]["name"] == "yeni"
    assert rows[0]["project_id"] == project_id
    assert rows[0]["kind"] == "text-classification"
    assert rows[0]["status"] == "active"
    assert rows[0]["source_dataset_version_id"] == version_id
    assert rows[0]["label_schema_json"]["labels"] == ["a", "b"]
    assert rows[0]["exported_dataset_version_id"] is None

    first = await client.get(
        "/api/v1/labeling/projects",
        params={"project_id": project_id, "limit": 1},
        headers=researcher_headers,
    )
    assert [row["id"] for row in first.json()] == [newer["id"]]
    second = await client.get(
        "/api/v1/labeling/projects",
        params={"project_id": project_id, "limit": 1, "offset": 1},
        headers=researcher_headers,
    )
    assert [row["id"] for row in second.json()] == [older["id"]]

    # A non-member cannot see this project's list; picking a project is mandatory.
    outsider = await client.get(
        "/api/v1/labeling/projects", params={"project_id": project_id}, headers=viewer_headers
    )
    assert outsider.status_code == 403
    unscoped = await client.get("/api/v1/labeling/projects", headers=researcher_headers)
    assert unscoped.status_code == 422


# --- POST /labeling/tasks/{id}/skip ------------------------------------------------


async def test_skipping_a_task_marks_it_and_moves_the_queue_on(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    project_id = str(seeded["project_id"])
    version_id = await _ready_version(client, researcher_headers, project_id)
    label_project = await _label_project(client, researcher_headers, project_id, version_id)
    lp_id = label_project["id"]
    assert label_project["progress"]["total"] == 6

    first = await _next(client, researcher_headers, lp_id)
    assert first["status"] == "pending"
    skipped = await client.post(
        f"/api/v1/labeling/tasks/{first['id']}/skip", headers=researcher_headers
    )
    assert skipped.status_code == 200, skipped.text
    body = skipped.json()
    assert body["id"] == first["id"]
    assert body["status"] == "skipped"
    assert body["payload_json"] == first["payload_json"]

    # The next task is now a different one: the skipped task does not return to the queue.
    following = await _next(client, researcher_headers, lp_id)
    assert following["id"] != first["id"]
    assert following["order_index"] > first["order_index"]
    progress = await _progress(client, researcher_headers, lp_id)
    assert progress["counts"] == {"pending": 5, "skipped": 1}
    assert progress["annotated"] == 0
    listed = await client.get(
        f"/api/v1/labeling/projects/{lp_id}/tasks",
        params={"status": "skipped"},
        headers=researcher_headers,
    )
    assert [task["id"] for task in listed.json()] == [first["id"]]

    # A skipped task can still be labeled later.
    annotated = await client.post(
        f"/api/v1/labeling/tasks/{first['id']}/annotate",
        json={"value": {"labels": ["a"]}},
        headers=researcher_headers,
    )
    assert annotated.status_code == 200, annotated.text
    progress = await _progress(client, researcher_headers, lp_id)
    assert progress["counts"] == {"pending": 5, "annotated": 1}
    assert progress["annotated"] == 1


async def test_skip_is_limited_to_annotators_of_the_tasks_project(
    client: Any,
    researcher_headers: dict[str, str],
    viewer_headers: dict[str, str],
    admin_headers: dict[str, str],
) -> None:
    project_id = await _project(client, admin_headers)
    version_id = await _ready_version(client, admin_headers, project_id)
    lp_id = (await _label_project(client, admin_headers, project_id, version_id))["id"]
    task = await _next(client, admin_headers, lp_id)

    # A researcher who is not a project member and a read-only account cannot skip.
    outsider = await client.post(
        f"/api/v1/labeling/tasks/{task['id']}/skip", headers=researcher_headers
    )
    assert outsider.status_code == 403
    viewer = await client.post(f"/api/v1/labeling/tasks/{task['id']}/skip", headers=viewer_headers)
    assert viewer.status_code == 403
    missing = await client.post(
        f"/api/v1/labeling/tasks/{uuid.uuid4()}/skip", headers=admin_headers
    )
    assert missing.status_code == 404
    # The refusals did not change the task.
    assert (await _next(client, admin_headers, lp_id))["id"] == task["id"]


async def test_an_annotated_task_or_a_closed_project_cannot_be_skipped(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Skipping follows the same rules as labeling.

    A labeled task used to be skippable: progress counted it as "skipped" but
    the export still took its label. In a project closed after export, labeling
    was refused while skipping still changed tasks.
    """
    project_id = str(seeded["project_id"])
    version_id = await _ready_version(client, researcher_headers, project_id)
    lp_id = (await _label_project(client, researcher_headers, project_id, version_id))["id"]
    task = await _next(client, researcher_headers, lp_id)
    await client.post(
        f"/api/v1/labeling/tasks/{task['id']}/annotate",
        json={"value": {"labels": ["b"]}},
        headers=researcher_headers,
    )

    annotated = await client.post(
        f"/api/v1/labeling/tasks/{task['id']}/skip", headers=researcher_headers
    )
    assert annotated.status_code == 409
    assert annotated.json()["code"] == "task_already_annotated"
    assert (await _progress(client, researcher_headers, lp_id))["annotated"] == 1

    exported = await client.post(
        f"/api/v1/labeling/projects/{lp_id}/export/dataset-version", headers=researcher_headers
    )
    assert exported.status_code == 201, exported.text
    pending = await _next(client, researcher_headers, lp_id)
    closed = await client.post(
        f"/api/v1/labeling/tasks/{pending['id']}/skip", headers=researcher_headers
    )
    assert closed.status_code == 409
    assert closed.json()["code"] == "label_project_closed"
    progress = await _progress(client, researcher_headers, lp_id)
    assert progress["counts"] == {"pending": 5, "annotated": 1}


# --- GET /labeling/tasks/{id}/audio ------------------------------------------------


async def test_task_audio_redirects_to_a_short_lived_address_of_its_own_file(
    client: Any,
    researcher_headers: dict[str, str],
    viewer_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    import httpx
    from app.core.config import settings

    project_id = str(seeded["project_id"])
    rows = [
        {
            "audio_path": f"kayit_{i}.wav",
            "text": f"ham transkript {i}",
            "duration": 1.5,
            "sample_rate": 16000,
            "language": "tr",
        }
        for i in range(3)
    ]
    assets = {row["audio_path"]: f"RIFF-ses-{i}".encode() for i, row in enumerate(rows)}
    version_id = await _ready_version(
        client,
        researcher_headers,
        project_id,
        fmt="asr-manifest",
        rows=rows,
        assets=assets,
        classification="restricted",
    )
    lp_id = (
        await _label_project(
            client,
            researcher_headers,
            project_id,
            version_id,
            kind="transcript-correction",
            schema={"language": "tr"},
        )
    )["id"]
    # Second task: the redirect must go to the task's OWN file.
    first = await _next(client, researcher_headers, lp_id)
    task = (
        await client.get(
            f"/api/v1/labeling/projects/{lp_id}/next-task",
            params={"after_index": first["order_index"]},
            headers=researcher_headers,
        )
    ).json()
    audio_path = task["payload_json"]["audio_path"]
    assert audio_path != first["payload_json"]["audio_path"]

    response = await client.get(
        f"/api/v1/labeling/tasks/{task['id']}/audio", headers=researcher_headers
    )
    assert response.status_code == 307, response.text
    location = response.headers["location"]
    query = parse_qs(urlparse(location).query)
    # On restricted data the address is short-lived.
    assert query["X-Amz-Expires"] == [str(settings.presigned_url_ttl_restricted_seconds)]
    async with httpx.AsyncClient() as s3:
        audio = await s3.get(location)
    assert audio.status_code == 200
    assert audio.content == assets[audio_path]

    # Access to restricted content is written to the audit log.
    audit = (
        await client.get(
            "/api/v1/audit-logs",
            params={"action": "dataset.restricted_access", "object_id": version_id},
            headers=admin_headers,
        )
    ).json()
    vias = [(item["detail"]["via"], item["detail"].get("filename")) for item in audit["items"]]
    assert ("label_audio", audio_path) in vias

    # The project's viewer sees the task but cannot listen to the restricted audio.
    denied = await client.get(f"/api/v1/labeling/tasks/{task['id']}/audio", headers=viewer_headers)
    assert denied.status_code == 403
    assert denied.json()["detail"]["permission"] == "dataset:restricted"


async def test_a_task_without_audio_has_no_audio_address(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    project_id = str(seeded["project_id"])
    version_id = await _ready_version(client, researcher_headers, project_id)
    lp_id = (await _label_project(client, researcher_headers, project_id, version_id))["id"]
    task = await _next(client, researcher_headers, lp_id)

    response = await client.get(
        f"/api/v1/labeling/tasks/{task['id']}/audio", headers=researcher_headers
    )
    assert response.status_code == 404
    assert "audio" in response.json()["message"].lower()
    missing = await client.get(
        f"/api/v1/labeling/tasks/{uuid.uuid4()}/audio", headers=researcher_headers
    )
    assert missing.status_code == 404
