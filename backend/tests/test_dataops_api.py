"""Integration tests for the data pipeline, labeling, remote import and retention fixes.

Real PostgreSQL + MinIO (testcontainers). Queued jobs are not run here; the
pipeline (`process_version`) and the worker tasks are called directly.
Each test corresponds to a live QA finding (code in the comments).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


def _jsonl(rows: list[dict[str, Any]]) -> bytes:
    return ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode()


def _tc_rows(count: int, start: int = 0) -> list[dict[str, Any]]:
    return [
        {"text": f"kayit numarasi {start + i} icin ornek metin", "label": "a" if i % 2 else "b"}
        for i in range(count)
    ]


@pytest.fixture(autouse=True)
def _no_queue(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, tuple[Any, ...]]]:
    """Queue calls are recorded; no worker runs in tests."""
    calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fake_enqueue(function: str, *args: Any, **kwargs: Any) -> str:
        calls.append((function, args))
        return "test-job"

    import app.api.v1.datasets as datasets_api
    import app.api.v1.exports as exports_api
    import app.api.v1.labeling as labeling_api
    import app.services.queue as queue
    import app.workers.import_runner as import_runner

    for module in (datasets_api, exports_api, labeling_api, import_runner, queue):
        monkeypatch.setattr(module, "enqueue", fake_enqueue)
    return calls


async def _dataset(
    client: Any,
    headers: dict[str, str],
    project_id: str,
    fmt: str = "text-classification",
    **extra: Any,
) -> tuple[str, str]:
    modality = "audio" if fmt in {"asr-manifest", "audio-classification"} else "text"
    task_type = {
        "text-classification": "text-classification",
        "asr-manifest": "asr",
        "instruction": "llm-sft",
    }.get(fmt, "text-classification")
    response = await client.post(
        "/api/v1/datasets",
        json={
            "project_id": project_id,
            "name": extra.pop("name", f"dataops-{uuid.uuid4().hex[:8]}"),
            "modality": modality,
            "task_type": task_type,
            "dataset_format": fmt,
            **extra,
        },
        headers=headers,
    )
    assert response.status_code == 201, response.text
    body = response.json()
    return body["id"], body["latest_version"]["id"]


async def _upload(
    client: Any,
    headers: dict[str, str],
    version_id: str,
    content: bytes,
    filename: str = "veri.jsonl",
    role: str = "raw",
) -> Any:
    return await client.post(
        f"/api/v1/dataset-versions/{version_id}/files",
        files={"file": (filename, content, "application/octet-stream")},
        data={"role": role},
        headers=headers,
    )


async def _validate(
    client: Any, headers: dict[str, str], version_id: str, body: dict[str, Any] | None = None
) -> dict[str, Any]:
    from app.services.dataset_pipeline import process_version

    started = await client.post(
        f"/api/v1/dataset-versions/{version_id}/validate", json=body or {}, headers=headers
    )
    assert started.status_code == 200, started.text
    await process_version(uuid.UUID(version_id))
    return await _version(client, headers, version_id)


async def _version(client: Any, headers: dict[str, str], version_id: str) -> dict[str, Any]:
    response = await client.get(f"/api/v1/dataset-versions/{version_id}", headers=headers)
    assert response.status_code == 200, response.text
    return dict(response.json())


async def _ready_dataset(
    client: Any, headers: dict[str, str], project_id: str, rows: list[dict[str, Any]] | None = None
) -> tuple[str, str]:
    dataset_id, version_id = await _dataset(client, headers, project_id)
    assert (
        await _upload(client, headers, version_id, _jsonl(rows or _tc_rows(30)))
    ).status_code == 201
    assert (await _validate(client, headers, version_id))["status"] == "ready"
    return dataset_id, version_id


# --- Upload and validation --------------------------------------------------------


async def test_empty_file_is_invalid_with_a_reason(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """BUG-datasets-3."""
    _, version_id = await _dataset(client, researcher_headers, str(seeded["project_id"]))
    assert (
        await _upload(client, researcher_headers, version_id, b"", "bos.jsonl")
    ).status_code == 201
    version = await _validate(client, researcher_headers, version_id)
    assert version["status"] == "invalid"
    assert [e["code"] for e in version["validation_errors_json"]] == ["empty_file"]


async def test_reupload_with_the_same_name_replaces_the_file(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """BUG-datasets-5: two records pointed to the same object, rows were counted twice."""
    _, version_id = await _dataset(client, researcher_headers, str(seeded["project_id"]))
    await _upload(client, researcher_headers, version_id, _jsonl([{"text": "etiketsiz satir"}]))
    assert (await _validate(client, researcher_headers, version_id))["status"] == "invalid"
    fixed = _jsonl(_tc_rows(10))
    await _upload(client, researcher_headers, version_id, fixed)
    version = await _validate(client, researcher_headers, version_id)
    assert version["status"] == "ready"
    assert version["row_count"] == 10
    data_files = [f for f in version["files"] if f["role"] == "raw"]
    assert len(data_files) == 1
    # The size is not counted twice either: the old file's size is subtracted.
    assert version["size_bytes"] == len(fixed)


async def test_reserved_manifest_filename_is_refused(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """BUG-datasets-6: the user's `_splits.jsonl` file was overwritten by the manifest."""
    _, version_id = await _dataset(client, researcher_headers, str(seeded["project_id"]))
    response = await _upload(
        client, researcher_headers, version_id, _jsonl(_tc_rows(4)), "_splits.jsonl"
    )
    assert response.status_code == 422
    assert response.json()["code"] == "reserved_filename"
    chunked = await client.post(
        f"/api/v1/dataset-versions/{version_id}/uploads",
        json={"filename": "_SPLITS.jsonl", "total_chunks": 1},
        headers=researcher_headers,
    )
    assert chunked.status_code == 422


async def test_json_array_is_normalized_to_jsonl(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """BUG-datasets-7: a `.json` array becomes one form (JSON Lines); training reads it too."""
    from app.core.config import settings
    from app.models.dataset import DatasetFile
    from app.services import storage
    from app.services.dataset_validation import parse_rows
    from sqlalchemy import select

    _, version_id = await _dataset(client, researcher_headers, str(seeded["project_id"]))
    rows = _tc_rows(12)
    await _upload(client, researcher_headers, version_id, json.dumps(rows).encode(), "veri.json")
    version = await _validate(client, researcher_headers, version_id)
    assert version["status"] == "ready", version["validation_errors_json"]
    assert version["row_count"] == 12
    codes = {w["code"] for w in version["stats_json"]["warnings"]}
    assert {"normalized_to_jsonl", "non_jsonl_extension"} <= codes

    from app.db.session import session_scope

    async with session_scope() as session:
        file_row = (
            await session.execute(
                select(DatasetFile).where(
                    DatasetFile.dataset_version_id == uuid.UUID(version_id),
                    DatasetFile.filename == "veri.json",
                )
            )
        ).scalar_one()
        stored = await storage.get_bytes(settings.s3_bucket_datasets, file_row.s3_key)
        assert file_row.sha256 == hashlib.sha256(stored).hexdigest()
    parsed = parse_rows(stored)
    assert parsed.layout == "jsonl" and len(parsed.rows) == 12


async def test_split_config_given_at_version_creation_is_used(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """BUG-datasets-9."""
    dataset_id, _ = await _ready_dataset(client, researcher_headers, str(seeded["project_id"]))
    wanted = {"train_ratio": 0.5, "validation_ratio": 0.25, "test_ratio": 0.25, "seed": 7}
    created = await client.post(
        f"/api/v1/datasets/{dataset_id}/versions",
        json={"notes": "ozel split", "split_config": wanted},
        headers=researcher_headers,
    )
    assert created.status_code == 201
    new_id = created.json()["id"]
    await _upload(client, researcher_headers, new_id, _jsonl(_tc_rows(30)))
    version = await _validate(client, researcher_headers, new_id)  # the client sends no split
    config = version["stats_json"]["split"]["config"]
    assert config["seed"] == 7 and config["train_ratio"] == 0.5


async def test_a_new_version_inherits_the_split_of_the_last_ready_version(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """A version opened from the UI sends no split setting; it used to revert to the default."""
    dataset_id, first = await _dataset(client, researcher_headers, str(seeded["project_id"]))
    await _upload(client, researcher_headers, first, _jsonl(_tc_rows(30)))
    wanted = {
        "train_ratio": 0.6,
        "validation_ratio": 0.2,
        "test_ratio": 0.2,
        "seed": 11,
        "stratify_by": "label",
    }
    ready = await _validate(
        client,
        researcher_headers,
        first,
        {"split_config": wanted, "leakage_threshold": 0.9},
    )
    assert ready["status"] == "ready", ready["validation_errors_json"]

    created = await client.post(
        f"/api/v1/datasets/{dataset_id}/versions",
        json={"notes": "yeni dosya"},
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    second = created.json()["id"]
    await _upload(client, researcher_headers, second, _jsonl(_tc_rows(36)))
    version = await _validate(client, researcher_headers, second)  # the client sends no split
    config = version["stats_json"]["split"]["config"]
    assert {key: config[key] for key in wanted} == wanted
    assert version["split_config_json"]["leakage_threshold"] == 0.9

    # An explicitly given setting replaces the inherited one.
    explicit = await client.post(
        f"/api/v1/datasets/{dataset_id}/versions",
        json={"split_config": {"seed": 3}},
        headers=researcher_headers,
    )
    assert explicit.status_code == 201
    stored = (await _version(client, researcher_headers, explicit.json()["id"]))[
        "split_config_json"
    ]
    assert stored["seed"] == 3 and stored["stratify_by"] is None


async def test_without_a_ready_version_the_latest_split_is_inherited(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    dataset_id, _ = await _dataset(client, researcher_headers, str(seeded["project_id"]))
    custom = await client.post(
        f"/api/v1/datasets/{dataset_id}/versions",
        json={"split_config": {"train_ratio": 0.7, "validation_ratio": 0.2, "test_ratio": 0.1}},
        headers=researcher_headers,
    )
    assert custom.status_code == 201
    inherited = await client.post(
        f"/api/v1/datasets/{dataset_id}/versions", json={}, headers=researcher_headers
    )
    stored = (await _version(client, researcher_headers, inherited.json()["id"]))[
        "split_config_json"
    ]
    assert (stored["train_ratio"], stored["validation_ratio"], stored["test_ratio"]) == (
        0.7,
        0.2,
        0.1,
    )


async def test_archived_dataset_is_read_only_and_names_explain_themselves(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    """BUG-datasets-11/12/13."""
    project_id = str(seeded["project_id"])
    name = f"arsiv-{uuid.uuid4().hex[:6]}"
    dataset_id, version_id = await _dataset(client, researcher_headers, project_id, name=name)
    archived = await client.post(
        f"/api/v1/datasets/{dataset_id}/archive", json={"confirm_name": name}, headers=admin_headers
    )
    assert archived.status_code == 200
    late = await _upload(client, researcher_headers, version_id, _jsonl(_tc_rows(3)))
    assert late.status_code == 409 and late.json()["code"] == "dataset_archived"
    detail = (await client.get(f"/api/v1/datasets/{dataset_id}", headers=researcher_headers)).json()
    assert detail["archived_at"] is not None

    again = await client.post(
        "/api/v1/datasets",
        json={
            "project_id": project_id,
            "name": name,
            "task_type": "text-classification",
            "dataset_format": "text-classification",
        },
        headers=researcher_headers,
    )
    assert again.status_code == 409
    assert again.json()["detail"]["archived"] is True
    assert "ARCHIVED" in again.json()["message"]

    first, _ = await _dataset(client, researcher_headers, project_id)
    second, _ = await _dataset(client, researcher_headers, project_id)
    first_name = (await client.get(f"/api/v1/datasets/{first}", headers=researcher_headers)).json()[
        "name"
    ]
    renamed = await client.patch(
        f"/api/v1/datasets/{second}", json={"name": first_name}, headers=researcher_headers
    )
    assert renamed.status_code == 409, renamed.text


async def test_parallel_chunks_are_not_lost(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """BUG-datasets-17: parallel PUTs were lost in a read-modify-write race."""
    _, version_id = await _dataset(client, researcher_headers, str(seeded["project_id"]))
    part = 5 * 1024 * 1024
    line = json.dumps({"text": "paralel yukleme satiri " + "x" * 80, "label": "a"}) + "\n"
    content = (line * (2 * part // len(line) + 50)).encode()
    chunks = [content[i : i + part] for i in range(0, len(content), part)]
    assert len(chunks) == 3
    base = f"/api/v1/dataset-versions/{version_id}/uploads"
    record = (
        await client.post(
            base,
            json={"filename": "paralel.jsonl", "total_chunks": len(chunks)},
            headers=researcher_headers,
        )
    ).json()

    async def put(index: int) -> int:
        response = await client.put(
            f"{base}/{record['id']}/chunks/{index + 1}",
            files={"file": ("p.jsonl", chunks[index])},
            headers=researcher_headers,
        )
        return int(response.status_code)

    statuses = await asyncio.gather(*(put(i) for i in range(len(chunks))))
    assert statuses == [200, 200, 200]
    done = await client.post(f"{base}/{record['id']}/complete", headers=researcher_headers)
    assert done.status_code == 200, done.text
    assert done.json()["sha256"] == hashlib.sha256(content).hexdigest()
    again = await client.post(f"{base}/{record['id']}/complete", headers=researcher_headers)
    assert again.status_code == 409


async def test_preview_skips_media_and_labels_splits_per_file(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BUG-datasets-14/18, BUG-perf-10."""
    from app.services import storage
    from app.services.dataset_split import row_key

    _, version_id = await _dataset(client, researcher_headers, str(seeded["project_id"]))
    first, second = _tc_rows(30), _tc_rows(30, start=100)
    await _upload(client, researcher_headers, version_id, _jsonl(first), "bir.jsonl")
    await _upload(client, researcher_headers, version_id, _jsonl(second), "iki.jsonl")
    version = await _validate(client, researcher_headers, version_id)
    assert version["status"] == "ready"

    manifest_file = next(f for f in version["files"] if f["role"] == "manifest")
    del manifest_file
    from app.db.session import session_scope
    from app.services import datasets as dataset_service

    async with session_scope() as session:
        manifest = await dataset_service.read_split_manifest(
            session, await dataset_service.get_version(session, uuid.UUID(version_id))
        )
    split_by_key = {m["key"]: m["split"] for m in manifest}
    assert all("file" in m for m in manifest)

    opened: list[str] = []
    original = storage.iter_chunks

    def recording(bucket: str, key: str, **kwargs: Any) -> Any:
        opened.append(key)
        return original(bucket, key, **kwargs)

    monkeypatch.setattr(storage, "iter_chunks", recording)
    wrong = 0
    for split in ("train", "validation", "test"):
        body = (
            await client.get(
                f"/api/v1/dataset-versions/{version_id}/preview",
                params={"limit": 200, "split": split},
                headers=researcher_headers,
            )
        ).json()
        assert body["total"] == 60
        for row in body["rows"]:
            data = {"text": row["data"]["text"].strip(), "label": str(row["data"]["label"])}
            if split_by_key[row_key(data)] != split:
                wrong += 1
    assert wrong == 0
    assert not any(key.endswith("_splits.jsonl") for key in opened)

    # Image dataset: the preview does NOT OPEN media files.
    _, image_version = await _dataset(
        client, researcher_headers, str(seeded["project_id"]), "image-classification"
    )
    rows = [{"image_path": f"g_{i}.png", "label": "a" if i % 2 else "b"} for i in range(8)]
    await _upload(client, researcher_headers, image_version, _jsonl(rows))
    for row in rows:
        await _upload(client, researcher_headers, image_version, b"PNG", row["image_path"], "asset")
    assert (await _validate(client, researcher_headers, image_version))["status"] == "ready"
    opened.clear()
    preview = (
        await client.get(
            f"/api/v1/dataset-versions/{image_version}/preview",
            params={"limit": 3},
            headers=researcher_headers,
        )
    ).json()
    assert len(preview["rows"]) == 3 and preview["total"] == 8
    assert opened and not any(key.endswith(".png") for key in opened)


async def test_crash_marks_the_version_invalid_and_stuck_versions_recover(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BUG-datasets-4: unexpected error -> readable `invalid`; a stuck version is recovered."""
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.dataset import DatasetVersion
    from app.workers import tasks
    from sqlalchemy import update

    _, version_id = await _dataset(client, researcher_headers, str(seeded["project_id"]))
    await _upload(client, researcher_headers, version_id, _jsonl(_tc_rows(5)))
    started = await client.post(
        f"/api/v1/dataset-versions/{version_id}/validate", json={}, headers=researcher_headers
    )
    assert started.json()["status"] == "validating"

    async def boom(_: uuid.UUID) -> dict[str, Any]:
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(tasks, "process_version", boom)
    result = await tasks.validate_dataset_version({}, version_id)
    assert result["status"] == "invalid"
    version = await _version(client, researcher_headers, version_id)
    assert version["status"] == "invalid"
    assert version["validation_errors_json"][0]["code"] == "internal_error"
    assert "RecursionError" in version["validation_errors_json"][0]["message"]

    # A stuck version: `validating` and unchanged for a long time.
    async with session_scope() as session:
        await session.execute(
            update(DatasetVersion)
            .where(DatasetVersion.id == uuid.UUID(version_id))
            .values(status="validating", updated_at=utcnow() - timedelta(hours=1))
        )
    recovered = await client.post(
        f"/api/v1/dataset-versions/{version_id}/revalidate", headers=researcher_headers
    )
    assert recovered.status_code == 200, recovered.text
    assert recovered.json()["status"] == "validating"


async def test_audio_analysis_is_chained_and_catches_broken_wav(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    _no_queue: list[tuple[str, tuple[Any, ...]]],
) -> None:
    """BUG-datasets-8: analysis was never queued; a broken WAV went unnoticed."""
    from app.workers import tasks

    rows = [
        {
            "audio_path": f"kirik_{i}.wav",
            "text": f"bozuk ses dosyasi {i}",
            "duration": 2.0,
            "sample_rate": 16000,
            "language": "tr",
        }
        for i in range(3)
    ]
    _, version_id = await _dataset(
        client, researcher_headers, str(seeded["project_id"]), "asr-manifest"
    )
    await _upload(client, researcher_headers, version_id, _jsonl(rows), "manifest.jsonl")
    for row in rows:
        await _upload(
            client, researcher_headers, version_id, b"WAV degil", row["audio_path"], "asset"
        )
    await client.post(
        f"/api/v1/dataset-versions/{version_id}/validate", json={}, headers=researcher_headers
    )
    _no_queue.clear()
    result = await tasks.validate_dataset_version({}, version_id)
    assert result["status"] == "ready"
    assert ("analyze_audio_dataset", (version_id,)) in _no_queue
    await tasks.analyze_audio_dataset({}, version_id)
    stats = (await _version(client, researcher_headers, version_id))["stats_json"]
    assert stats["audio_analysis"]["broken_count"] == 3
    assert any(w["code"] == "broken_audio_files" for w in stats["warnings"])


async def test_audio_analysis_without_libsndfile_is_reported_not_crashed(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The package exists but the library does not (aarch64 wheel): import raises OSError.
    The analysis must not crash; it must be recorded as "not measured"."""
    import importlib.abc
    import sys

    from app.workers import tasks

    class _NoLibsndfile(importlib.abc.MetaPathFinder):
        def find_spec(self, name: str, path: Any = None, target: Any = None) -> None:
            if name == "soundfile":
                raise OSError("cannot load library 'libsndfile.so'")
            return None

    rows = [
        {
            "audio_path": "ses.wav",
            "text": "ses",
            "duration": 1.0,
            "sample_rate": 16000,
            "language": "tr",
        }
    ]
    _, version_id = await _dataset(
        client, researcher_headers, str(seeded["project_id"]), "asr-manifest"
    )
    await _upload(client, researcher_headers, version_id, _jsonl(rows), "manifest.jsonl")
    await _upload(client, researcher_headers, version_id, b"RIFF", "ses.wav", "asset")
    monkeypatch.delitem(sys.modules, "soundfile", raising=False)
    monkeypatch.setattr(sys, "meta_path", [_NoLibsndfile(), *sys.meta_path])

    await tasks.analyze_audio_dataset({}, version_id)
    stats = (await _version(client, researcher_headers, version_id))["stats_json"]
    assert stats["audio_analysis"]["measured"] is False
    assert "soundfile" in stats["audio_analysis"]["reason"]


# --- Labeling -------------------------------------------------------------------


async def _label_project(
    client: Any,
    headers: dict[str, str],
    project_id: str,
    version_id: str,
    *,
    kind: str = "text-classification",
    schema: dict[str, Any] | None = None,
) -> Any:
    return await client.post(
        "/api/v1/labeling/projects",
        json={
            "project_id": project_id,
            "name": f"lp-{uuid.uuid4().hex[:6]}",
            "kind": kind,
            "source_dataset_version_id": version_id,
            "label_schema": schema or {"labels": ["normal", "belirsiz_olay"], "multi_label": False},
        },
        headers=headers,
    )


async def _annotate_first(
    client: Any, headers: dict[str, str], lp_id: str, value: dict[str, Any], count: int = 1
) -> None:
    for _ in range(count):
        task = (
            await client.get(f"/api/v1/labeling/projects/{lp_id}/next-task", headers=headers)
        ).json()
        response = await client.post(
            f"/api/v1/labeling/tasks/{task['id']}/annotate", json={"value": value}, headers=headers
        )
        assert response.status_code == 200, response.text


async def test_multi_label_export_is_valid_and_second_export_is_refused(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """BUG-labeling-1 and BUG-labeling-5."""
    from app.services.dataset_pipeline import process_version

    project_id = str(seeded["project_id"])
    _, version_id = await _ready_dataset(client, researcher_headers, project_id)
    created = await _label_project(
        client,
        researcher_headers,
        project_id,
        version_id,
        schema={"labels": ["normal", "belirsiz_olay"], "multi_label": True},
    )
    assert created.status_code == 201, created.text
    lp_id = created.json()["id"]
    await _annotate_first(
        client, researcher_headers, lp_id, {"labels": ["normal", "belirsiz_olay"]}, 3
    )
    path = f"/api/v1/labeling/projects/{lp_id}/export/dataset-version"
    exported = await client.post(path, headers=researcher_headers)
    assert exported.status_code == 201, exported.text
    new_id = exported.json()["id"]
    assert (await process_version(uuid.UUID(new_id)))["status"] == "ready"
    version = await _version(client, researcher_headers, new_id)
    assert version["stats_json"]["aggregate"]["multi_label"] is True

    second = await client.post(path, headers=researcher_headers)
    assert second.status_code == 409
    assert second.json()["code"] == "label_project_already_exported"


async def test_kind_must_match_the_source_format(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """BUG-labeling-4: classification tasks with empty text were created from instruction data."""
    project_id = str(seeded["project_id"])
    _, version_id = await _dataset(client, researcher_headers, project_id, "instruction")
    rows = [{"instruction": f"soru {i}", "input": None, "output": f"cevap {i}"} for i in range(5)]
    await _upload(client, researcher_headers, version_id, _jsonl(rows))
    assert (await _validate(client, researcher_headers, version_id))["status"] == "ready"
    response = await _label_project(client, researcher_headers, project_id, version_id)
    assert response.status_code == 422
    assert response.json()["code"] == "kind_format_mismatch"


async def test_transcript_export_carries_the_audio_files(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """BUG-labeling-3: WAVs were not carried over to the new version; output: `asset_not_found`."""
    from app.services.dataset_pipeline import process_version

    project_id = str(seeded["project_id"])
    rows = [
        {
            "audio_path": f"ses_{i}.wav",
            "text": f"ham transkript {i}",
            "duration": 1.5,
            "sample_rate": 16000,
            "language": "tr",
        }
        for i in range(3)
    ]
    _, version_id = await _dataset(client, researcher_headers, project_id, "asr-manifest")
    await _upload(client, researcher_headers, version_id, _jsonl(rows), "manifest.jsonl")
    for row in rows:
        await _upload(client, researcher_headers, version_id, b"RIFF", row["audio_path"], "asset")
    assert (await _validate(client, researcher_headers, version_id))["status"] == "ready"
    created = await _label_project(
        client,
        researcher_headers,
        project_id,
        version_id,
        kind="transcript-correction",
        schema={"language": "tr"},
    )
    assert created.status_code == 201, created.text
    lp_id = created.json()["id"]
    await _annotate_first(client, researcher_headers, lp_id, {"text": "duzeltilmis metin"}, 2)
    exported = await client.post(
        f"/api/v1/labeling/projects/{lp_id}/export/dataset-version", headers=researcher_headers
    )
    assert exported.status_code == 201, exported.text
    new_id = exported.json()["id"]
    assert (await process_version(uuid.UUID(new_id)))["status"] == "ready"
    version = await _version(client, researcher_headers, new_id)
    assets = [f for f in version["files"] if f["role"] == "asset"]
    assert len(assets) == 2  # only the audio of the exported rows


async def test_the_transcript_player_gets_a_signed_audio_address(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """The player's `<audio src>` cannot send Authorization: the redirecting endpoint returned 401.

    The UI gets the address from `audio-url` with credentials; the audio is read directly from S3.
    """
    import httpx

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
    _, version_id = await _dataset(client, researcher_headers, project_id, "asr-manifest")
    await _upload(client, researcher_headers, version_id, _jsonl(rows), "manifest.jsonl")
    for row in rows:
        content = f"RIFF-{row['audio_path']}".encode()
        await _upload(client, researcher_headers, version_id, content, row["audio_path"], "asset")
    assert (await _validate(client, researcher_headers, version_id))["status"] == "ready"
    created = await _label_project(
        client,
        researcher_headers,
        project_id,
        version_id,
        kind="transcript-correction",
        schema={"language": "tr"},
    )
    assert created.status_code == 201, created.text
    task = (
        await client.get(
            f"/api/v1/labeling/projects/{created.json()['id']}/next-task",
            headers=researcher_headers,
        )
    ).json()

    # The browser's `<audio>` request: no auth header.
    assert (await client.get(f"/api/v1/labeling/tasks/{task['id']}/audio")).status_code == 401

    response = await client.get(
        f"/api/v1/labeling/tasks/{task['id']}/audio-url", headers=researcher_headers
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["expires_in"] > 0
    async with httpx.AsyncClient() as s3:
        audio = await s3.get(body["url"])
    assert audio.status_code == 200
    assert audio.content == f"RIFF-{task['payload_json']['audio_path']}".encode()


# --- Remote import -----------------------------------------------------------------


async def test_failed_import_keeps_its_reason_and_revalidate_retries_the_import(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    _no_queue: list[tuple[str, tuple[Any, ...]]],
) -> None:
    """BUG-import-4/5: missing split -> explicit error; 'revalidate' does not clear the reason."""
    from app.services import dataset_import
    from app.workers import import_runner

    async def fake_hf_get(client_: Any, path: str, token: str | None) -> dict[str, Any]:
        if path.startswith("/splits"):
            return {"splits": [{"config": "default", "split": "train"}]}
        raise AssertionError(path)

    monkeypatch.setattr(dataset_import, "_hf_get", fake_hf_get)
    created = await client.post(
        "/api/v1/datasets/import",
        json={
            "project_id": str(seeded["project_id"]),
            "name": f"hf-{uuid.uuid4().hex[:6]}",
            "source_type": "huggingface",
            "source_ref": "org/veri",
            "dataset_format": "instruction",
            "task_type": "llm-sft",
            "split": "validation",
            "mapping": {"instruction": "q", "output": "a"},
            "limit": 10,
        },
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    version_id = created.json()["latest_version"]["id"]
    await import_runner.import_remote_dataset({}, version_id)
    version = await _version(client, researcher_headers, version_id)
    assert version["status"] == "invalid"
    error = version["validation_errors_json"][0]
    assert error["code"] == "import_failed" and "validation" in error["message"]

    _no_queue.clear()
    retried = await client.post(
        f"/api/v1/dataset-versions/{version_id}/revalidate", headers=researcher_headers
    )
    assert retried.status_code == 200
    assert _no_queue == [("import_remote_dataset", (version_id,))]


async def test_malformed_source_ref_is_422_even_when_disk_is_full(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bad request must get 422 regardless of the source state. Credentials used to be
    checked AFTER the dataset was created: on a full disk it returned 507."""
    from app.core.errors import ResourceExhaustedError
    from app.services import datasets as dataset_service

    async def disk_full(*_args: Any, **_kwargs: Any) -> None:
        raise ResourceExhaustedError("disk full", code="disk_threshold_exceeded")

    monkeypatch.setattr(dataset_service, "assert_upload_capacity", disk_full)
    name = f"hf-bicimsiz-{uuid.uuid4().hex[:6]}"
    response = await client.post(
        "/api/v1/datasets/import",
        json={
            "project_id": str(seeded["project_id"]),
            "name": name,
            "source_type": "huggingface",
            "source_ref": "a b/c",
            "dataset_format": "instruction",
            "task_type": "llm-sft",
            "mapping": {"instruction": "q", "output": "a"},
        },
        headers=researcher_headers,
    )
    assert response.status_code == 422, response.text
    assert response.json()["code"] == "invalid_source_ref"
    listed = await client.get(
        "/api/v1/datasets",
        params={"project_id": str(seeded["project_id"]), "search": name},
        headers=researcher_headers,
    )
    assert listed.json()["total"] == 0


async def test_import_records_counts_and_provenance(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BUG-import-1/2: the source on the card, imported/skipped row counts in the API."""
    from app.services import dataset_import
    from app.services.dataset_pipeline import process_version
    from app.workers import import_runner

    rows = [{"q": f"soru numarasi {i}", "a": f"cevap {i}"} for i in range(6)] + [
        {"q": "", "a": "x"}
    ]

    async def fake_fetch(ref: str, **kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, str]]:
        return rows, {"config": "default", "split": "train"}

    monkeypatch.setattr(dataset_import, "fetch_huggingface_rows", fake_fetch)
    created = await client.post(
        "/api/v1/datasets/import",
        json={
            "project_id": str(seeded["project_id"]),
            "name": f"hf-{uuid.uuid4().hex[:6]}",
            "source_type": "huggingface",
            "source_ref": "kurum/sorular",
            "dataset_format": "instruction",
            "task_type": "llm-sft",
            "mapping": {"instruction": "q", "output": "a"},
            "limit": 10,
        },
        headers=researcher_headers,
    )
    body = created.json()
    await import_runner.import_remote_dataset({}, body["latest_version"]["id"])
    assert (await process_version(uuid.UUID(body["latest_version"]["id"])))["status"] == "ready"
    detail = (await client.get(f"/api/v1/datasets/{body['id']}", headers=researcher_headers)).json()
    assert detail["source_meta_json"]["imported_rows"] == 6
    assert detail["source_meta_json"]["skipped_rows"] == 1
    card = (
        await client.get(f"/api/v1/datasets/{body['id']}/card", headers=researcher_headers)
    ).json()
    assert "kurum/sorular" in card["generated_markdown"]
    assert "## Provenance" in card["generated_markdown"]


async def test_import_keeps_extra_columns_and_drops_duplicates(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RAG corpus: 12 questions, 3 law texts -> 3 rows; the source name stays on the row."""
    from app.core.config import settings
    from app.models.dataset import DatasetFile
    from app.services import dataset_import, storage
    from app.services.dataset_pipeline import process_version
    from app.workers import import_runner

    rows = [
        {
            "soru": f"S{i}",
            "context": f"Kanun metni {i % 3}: " + "madde " * 10,
            "kaynak": f"Kanun {i % 3}",
        }
        for i in range(12)
    ]

    async def fake_fetch(ref: str, **kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, str]]:
        return rows, {"file": "law.csv"}

    monkeypatch.setattr(dataset_import, "fetch_huggingface_rows", fake_fetch)
    payload = {
        "project_id": str(seeded["project_id"]),
        "name": f"kanunlar-{uuid.uuid4().hex[:6]}",
        "source_type": "huggingface",
        "source_ref": "kurum/kanunlar",
        "dataset_format": "raw-text",
        "task_type": "llm-pretrain",
        "mapping": {"text": "context"},
        "keep_columns": ["kaynak"],
        "drop_duplicates": True,
        "limit": 100,
    }
    refused = await client.post(
        "/api/v1/datasets/import",
        json={**payload, "keep_columns": ["context"]},
        headers=researcher_headers,
    )
    assert refused.status_code == 422 and refused.json()["code"] == "keep_column_mapped"

    body = (
        await client.post("/api/v1/datasets/import", json=payload, headers=researcher_headers)
    ).json()
    version_id = body["latest_version"]["id"]
    result = await import_runner.import_remote_dataset({}, version_id)
    assert result["rows"] == 3 and result["duplicates"] == 9
    assert (await process_version(uuid.UUID(version_id)))["status"] == "ready"

    from app.db.session import session_scope
    from sqlalchemy import select

    async with session_scope() as session:
        raw = (
            await session.execute(
                select(DatasetFile).where(
                    DatasetFile.dataset_version_id == uuid.UUID(version_id),
                    DatasetFile.role == "raw",
                )
            )
        ).scalar_one()
    content = await storage.get_bytes(settings.s3_bucket_datasets, raw.s3_key)
    lines = [line for line in content.decode().splitlines() if line.strip()]
    assert [json.loads(line) for line in lines] == [
        {"text": (f"Kanun metni {i}: " + "madde " * 10).strip(), "kaynak": f"Kanun {i}"}
        for i in range(3)
    ]
    card = (
        await client.get(f"/api/v1/datasets/{body['id']}/card", headers=researcher_headers)
    ).json()["generated_markdown"]
    assert "Removed duplicate rows" in card and "`kaynak`" in card


# --- Deletion and version diff ------------------------------------------------------


async def _object_count(prefix: str) -> int:
    from app.core.config import settings
    from app.services import storage

    return len(await storage.list_objects(settings.s3_bucket_datasets, prefix))


async def test_version_delete_rules_and_objects(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    project_id = str(seeded["project_id"])
    name = f"sil-{uuid.uuid4().hex[:6]}"
    dataset_id, v1 = await _dataset(client, researcher_headers, project_id, name=name)
    await _upload(client, researcher_headers, v1, _jsonl(_tc_rows(10)))
    assert (await _validate(client, researcher_headers, v1))["status"] == "ready"
    v2 = (
        await client.post(
            f"/api/v1/datasets/{dataset_id}/versions", json={}, headers=researcher_headers
        )
    ).json()["id"]
    await _upload(client, researcher_headers, v2, _jsonl(_tc_rows(12)))
    await _validate(client, researcher_headers, v2)

    prefix = f"projects/{project_id}/datasets/{dataset_id}/v2/"
    assert await _object_count(prefix) >= 2

    wrong = await client.post(
        f"/api/v1/dataset-versions/{v2}/delete", json={"confirm_name": "v2"}, headers=admin_headers
    )
    assert wrong.status_code == 422 and wrong.json()["detail"]["expected"] == f"{name} v2"
    by_researcher = await client.post(
        f"/api/v1/dataset-versions/{v2}/delete",
        json={"confirm_name": f"{name} v2"},
        headers=researcher_headers,
    )
    assert by_researcher.status_code == 403  # ready version: admin only

    # A version that is the source of a labeling project cannot be deleted (lineage).
    assert (await _label_project(client, researcher_headers, project_id, v1)).status_code == 201
    in_use = await client.post(
        f"/api/v1/dataset-versions/{v1}/delete",
        json={"confirm_name": f"{name} v1"},
        headers=admin_headers,
    )
    assert in_use.status_code == 409 and in_use.json()["code"] == "version_in_use"

    deleted = await client.post(
        f"/api/v1/dataset-versions/{v2}/delete",
        json={"confirm_name": f"{name} v2"},
        headers=admin_headers,
    )
    assert deleted.status_code == 200, deleted.text
    assert await _object_count(prefix) == 0
    # v1 stays untouched (the `.../v1` prefix does not cover `v1x`, nor the reverse).
    assert await _object_count(f"projects/{project_id}/datasets/{dataset_id}/v1/") >= 2
    assert (
        await client.get(f"/api/v1/dataset-versions/{v2}", headers=researcher_headers)
    ).status_code == 404
    last = await client.post(
        f"/api/v1/dataset-versions/{v1}/delete",
        json={"confirm_name": f"{name} v1"},
        headers=admin_headers,
    )
    assert last.status_code == 409


async def test_dataset_delete_purges_objects_and_frees_the_name(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    from app.db.session import session_scope
    from app.models.identity import AuditLog
    from sqlalchemy import select

    project_id = str(seeded["project_id"])
    name = f"purge-{uuid.uuid4().hex[:6]}"
    dataset_id, version_id = await _dataset(client, researcher_headers, project_id, name=name)
    await _upload(client, researcher_headers, version_id, _jsonl(_tc_rows(8)))
    await _validate(client, researcher_headers, version_id)
    await client.post(
        f"/api/v1/datasets/{dataset_id}/archive", json={"confirm_name": name}, headers=admin_headers
    )
    researcher_try = await client.post(
        f"/api/v1/datasets/{dataset_id}/delete",
        json={"confirm_name": name},
        headers=researcher_headers,
    )
    assert researcher_try.status_code == 403
    deleted = await client.post(
        f"/api/v1/datasets/{dataset_id}/delete", json={"confirm_name": name}, headers=admin_headers
    )
    assert deleted.status_code == 200, deleted.text
    assert deleted.json()["versions_removed"] == 1
    assert await _object_count(f"projects/{project_id}/datasets/{dataset_id}/") == 0
    assert (
        await client.get(f"/api/v1/datasets/{dataset_id}", headers=admin_headers)
    ).status_code == 404
    async with session_scope() as session:
        logged = (
            (
                await session.execute(
                    select(AuditLog).where(
                        AuditLog.object_id == dataset_id, AuditLog.action == "dataset.delete"
                    )
                )
            )
            .scalars()
            .all()
        )
    assert any(entry.detail_json.get("mode") == "purge" for entry in logged)
    # After permanent deletion the name can be reused.
    reused, _ = await _dataset(client, researcher_headers, project_id, name=name)
    assert reused != dataset_id


async def test_file_delete_on_a_draft_version(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    _, version_id = await _dataset(client, researcher_headers, str(seeded["project_id"]))
    uploaded = (
        await _upload(client, researcher_headers, version_id, _jsonl(_tc_rows(3)), "yanlis.jsonl")
    ).json()
    removed = await client.post(
        f"/api/v1/dataset-versions/{version_id}/files/{uploaded['id']}/delete",
        json={"confirm_name": "yanlis.jsonl"},
        headers=researcher_headers,
    )
    assert removed.status_code == 200, removed.text
    version = await _version(client, researcher_headers, version_id)
    assert version["files"] == [] and version["size_bytes"] == 0


async def test_version_diff(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    dataset_id, v1 = await _ready_dataset(
        client, researcher_headers, str(seeded["project_id"]), _tc_rows(20)
    )
    v2 = (
        await client.post(
            f"/api/v1/datasets/{dataset_id}/versions", json={}, headers=researcher_headers
        )
    ).json()["id"]
    rows = _tc_rows(20)[1:] + _tc_rows(3, start=500)  # 1 removed, 3 added
    await _upload(client, researcher_headers, v2, _jsonl(rows))
    assert (await _validate(client, researcher_headers, v2))["status"] == "ready"
    diff = await client.get(
        f"/api/v1/dataset-versions/{v2}/diff", params={"against": v1}, headers=researcher_headers
    )
    assert diff.status_code == 200, diff.text
    body = diff.json()
    assert body["added_rows"] == 3 and body["removed_rows"] == 1 and body["unchanged_rows"] == 19
    assert body["split_changes"]["moved_rows"] == 0  # shared rows stay in the same split
    assert len(body["examples"]["added"]) == 3 and len(body["examples"]["removed"]) == 1
    assert body["examples"]["removed"][0]["data"]["text"] == _tc_rows(1)[0]["text"]


# --- Quota --------------------------------------------------------------------------


async def test_dataset_uploads_count_toward_the_storage_quota(
    client: Any, admin_headers: dict[str, str]
) -> None:
    from app.db.session import session_scope
    from app.models.identity import Project
    from sqlalchemy import update

    project = (
        await client.post(
            "/api/v1/projects", json={"name": f"kota-{uuid.uuid4().hex[:6]}"}, headers=admin_headers
        )
    ).json()
    _, version_id = await _dataset(client, admin_headers, project["id"])
    assert (
        await _upload(client, admin_headers, version_id, _jsonl(_tc_rows(50)))
    ).status_code == 201
    quota = (
        await client.get(f"/api/v1/projects/{project['id']}/quota", headers=admin_headers)
    ).json()
    assert quota["storage_breakdown"]["dataset_bytes"] > 0
    async with session_scope() as session:
        await session.execute(
            update(Project)
            .where(Project.id == uuid.UUID(project["id"]))
            .values(quota_storage_gb=1e-6)
        )
    blocked = await _upload(client, admin_headers, version_id, _jsonl(_tc_rows(50)), "ikinci.jsonl")
    assert blocked.status_code == 409 and blocked.json()["code"] == "quota_exceeded"


async def test_uploads_are_refused_over_the_disk_threshold(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dataset uploads also count toward the disk threshold (only training was rejected before)."""
    from app.services import datasets as dataset_service

    class _Full:
        over_threshold = True
        used_percent = 91.0
        threshold_percent = 85

        def to_dict(self) -> dict[str, Any]:
            return {"used_percent": 91.0, "threshold_percent": 85, "over_threshold": True}

        def release_hint(self) -> str:
            return ""

    async def full(_session: Any) -> _Full:
        return _Full()

    monkeypatch.setattr(dataset_service, "_recent_disk_status", full)
    _, version_id = await _dataset(client, researcher_headers, str(seeded["project_id"]))
    response = await _upload(client, researcher_headers, version_id, _jsonl(_tc_rows(3)))
    assert response.status_code == 507
    assert response.json()["code"] == "disk_threshold_exceeded"


async def test_label_studio_export_is_paged(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """BUG-perf-2: the export of a project with 100k tasks can be paginated."""
    project_id = str(seeded["project_id"])
    _, version_id = await _ready_dataset(client, researcher_headers, project_id, _tc_rows(6))
    lp_id = (await _label_project(client, researcher_headers, project_id, version_id)).json()["id"]
    page = await client.get(
        f"/api/v1/labeling/projects/{lp_id}/export/label-studio",
        params={"limit": 2, "offset": 1},
        headers=researcher_headers,
    )
    assert page.status_code == 200
    assert [item["id"] for item in page.json()] == [2, 3]


def test_growing_list_endpoints_take_a_limit() -> None:
    """BUG-perf-2 (dataset/labeling endpoints)."""
    from app.main import create_app

    spec = create_app().openapi()
    for path in (
        "/api/v1/datasets/{dataset_id}/versions",
        "/api/v1/labeling/projects",
        "/api/v1/labeling/projects/{label_project_id}/export/label-studio",
    ):
        names = {p["name"] for p in spec["paths"][path]["get"]["parameters"]}
        assert {"limit", "offset"} <= names, path


# --- Export: deletion and cancellation ------------------------------------------------


@pytest.fixture
async def model_version_id(seeded: dict[str, Any]) -> uuid.UUID:
    from app.db.session import session_scope
    from app.models.model import FineTunedModel, ModelVersion

    async with session_scope() as session:
        model = FineTunedModel(
            project_id=seeded["project_id"],
            name=f"export-test-{uuid.uuid4().hex[:6]}",
            task_type="llm-sft",
            modality="text",
        )
        session.add(model)
        await session.flush()
        version = ModelVersion(fine_tuned_model_id=model.id, version_no=1, status="draft")
        session.add(version)
        await session.flush()
        return version.id


async def _export(
    project_id: uuid.UUID, version_id: uuid.UUID, *, target: str, status: str
) -> uuid.UUID:
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.outputs import ExportJob

    async with session_scope() as session:
        job = ExportJob(
            project_id=project_id,
            model_version_id=version_id,
            target=target,
            status=status,
            queued_at=utcnow(),
            config_json={},
        )
        session.add(job)
        await session.flush()
        return job.id


async def test_export_delete_removes_objects_and_is_audited(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
    model_version_id: uuid.UUID,
) -> None:
    """BUG-evalexp-20."""
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.identity import AuditLog
    from app.models.outputs import Artifact, ExportJob
    from app.services import storage
    from sqlalchemy import select

    export_id = await _export(
        seeded["project_id"], model_version_id, target="gguf", status="completed"
    )
    prefix = f"exports/{model_version_id}/gguf/{export_id}/"
    await storage.put_bytes(settings.s3_bucket_exports, f"{prefix}model-Q4_K_M.gguf", b"g" * 64)
    async with session_scope() as session:
        job = (
            await session.execute(select(ExportJob).where(ExportJob.id == export_id))
        ).scalar_one()
        session.add(
            Artifact(
                export_job_id=export_id,
                model_version_id=model_version_id,
                type="gguf",
                name="model-Q4_K_M.gguf",
                s3_key=f"{prefix}model-Q4_K_M.gguf",
                bucket=settings.s3_bucket_exports,
                size_bytes=64,
            )
        )
        del job

    expected = f"gguf-{str(export_id)[:8]}"
    wrong = await client.post(
        f"/api/v1/exports/{export_id}/delete",
        json={"confirm_name": "gguf"},
        headers=admin_headers,
    )
    assert wrong.status_code == 422 and wrong.json()["detail"]["expected"] == expected
    deleted = await client.post(
        f"/api/v1/exports/{export_id}/delete",
        json={"confirm_name": expected},
        headers=admin_headers,
    )
    assert deleted.status_code == 200, deleted.text
    assert deleted.json()["freed_bytes"] == 64
    assert await storage.list_objects(settings.s3_bucket_exports, prefix) == []
    assert (
        await client.get(f"/api/v1/exports/{export_id}", headers=researcher_headers)
    ).status_code == 404
    async with session_scope() as session:
        logged = (
            (await session.execute(select(AuditLog).where(AuditLog.action == "export.delete")))
            .scalars()
            .all()
        )
    assert any(entry.object_id == str(export_id) for entry in logged)

    running = await _export(seeded["project_id"], model_version_id, target="gguf", status="running")
    refused = await client.post(
        f"/api/v1/exports/{running}/delete",
        json={"confirm_name": f"gguf-{str(running)[:8]}"},
        headers=admin_headers,
    )
    assert refused.status_code == 409 and refused.json()["code"] == "export_running"

    published = await _export(
        seeded["project_id"], model_version_id, target="huggingface-hub", status="completed"
    )
    protected = await client.post(
        f"/api/v1/exports/{published}/delete",
        json={"confirm_name": f"huggingface-hub-{str(published)[:8]}"},
        headers=admin_headers,
    )
    assert (
        protected.status_code == 409 and protected.json()["code"] == "publication_record_protected"
    )


class _FakeProvider:
    """A container that runs until it is cancelled."""

    kind = "fake"

    def __init__(self) -> None:
        self.cancelled = asyncio.Event()
        self.cleaned = False

    async def launch(self, spec: Any) -> Any:
        from app.compute.base import LaunchResult

        return LaunchResult(container_id="fake-1", started=True)

    async def stream_logs(self, container_id: str) -> Any:
        yield "calisiyor"

    async def wait(self, container_id: str) -> Any:
        from app.compute.base import EXIT_CANCELLED, EXIT_CODE_TO_ERROR, RunOutcome

        await asyncio.wait_for(self.cancelled.wait(), timeout=30)
        code, message = EXIT_CODE_TO_ERROR[EXIT_CANCELLED]
        return RunOutcome(exit_code=EXIT_CANCELLED, error_code=code, error_message=message)

    async def cancel(self, container_id: str, *, grace_seconds: int) -> None:
        self.cancelled.set()

    async def cleanup(self, container_id: str) -> None:
        self.cleaned = True


async def test_cancelling_a_running_export_stops_it(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    model_version_id: uuid.UUID,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """BUG-evalexp-15: cancel was only a flag; the export ran to the end and became `completed`."""
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.outputs import ExportJob
    from app.services import exports as export_service
    from app.services import storage
    from app.workers import export_runner
    from sqlalchemy import select

    provider = _FakeProvider()

    async def fake_spec(session: Any, job: Any) -> dict[str, Any]:
        return {"output_prefix": f"exports/{job.model_version_id}/{job.target}/{job.id}"}

    monkeypatch.setattr(export_runner, "get_provider", lambda: provider)
    monkeypatch.setattr(export_runner, "CANCEL_POLL_SECONDS", 0.05)
    monkeypatch.setattr(export_service, "build_export_spec", fake_spec)
    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))

    export_id = await _export(
        seeded["project_id"], model_version_id, target="adapter-only", status="queued"
    )
    partial = f"exports/{model_version_id}/adapter-only/{export_id}/yarim.bin"
    task = asyncio.create_task(export_runner.run_export_job({}, str(export_id)))

    async def status() -> str:
        async with session_scope() as session:
            job = (
                await session.execute(select(ExportJob).where(ExportJob.id == export_id))
            ).scalar_one()
            return str(job.status)

    for _ in range(200):
        if await status() == "running":
            break
        await asyncio.sleep(0.02)
    await storage.put_bytes(settings.s3_bucket_exports, partial, b"yarim")
    cancelled = await client.post(f"/api/v1/exports/{export_id}/cancel", headers=researcher_headers)
    assert cancelled.status_code == 200
    result = await asyncio.wait_for(task, timeout=30)
    assert result["status"] == "cancelled"
    assert await status() == "cancelled"
    assert provider.cleaned
    assert not await storage.object_exists(settings.s3_bucket_exports, partial)
