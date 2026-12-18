"""Behaviour of the dataset endpoints: version list, multipart upload cancel, remote inspect.

These endpoints were either never called before or only went through the error path.
Here the effects are tested: ordering and counts, a cancelled upload also being
closed in the object store, an inspection leaving no record behind. The only thing
going out (the Hugging Face / Kaggle HTTP request) is answered by a fake transport;
the service's own code runs as is.
"""

from __future__ import annotations

import io
import json
import types
import uuid
import zipfile
from collections.abc import Callable
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

PART = 5 * 1024 * 1024 + 512


def _jsonl(rows: list[dict[str, Any]]) -> bytes:
    return ("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n").encode()


def _sft_rows(count: int) -> list[dict[str, Any]]:
    return [
        {"instruction": f"Soru {i} nedir?", "input": None, "output": f"Cevap metni {i}."}
        for i in range(count)
    ]


async def _project(client: Any, headers: dict[str, str]) -> str:
    response = await client.post(
        "/api/v1/projects",
        json={"name": f"veri-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


async def _dataset(client: Any, headers: dict[str, str], project_id: str) -> tuple[str, str]:
    response = await client.post(
        "/api/v1/datasets",
        json={
            "project_id": project_id,
            "name": f"ds-{uuid.uuid4().hex[:8]}",
            "modality": "text",
            "task_type": "llm-sft",
            "dataset_format": "instruction",
            "classification": "internal",
        },
        headers=headers,
    )
    assert response.status_code == 201, response.text
    body = response.json()
    return str(body["id"]), str(body["latest_version"]["id"])


async def _make_ready(
    client: Any, headers: dict[str, str], version_id: str, rows: list[dict[str, Any]]
) -> None:
    from app.services.dataset_pipeline import process_version

    uploaded = await client.post(
        f"/api/v1/dataset-versions/{version_id}/files",
        files={"file": ("veri.jsonl", _jsonl(rows), "application/x-ndjson")},
        data={"role": "raw"},
        headers=headers,
    )
    assert uploaded.status_code == 201, uploaded.text
    started = await client.post(
        f"/api/v1/dataset-versions/{version_id}/validate",
        json={"leakage_threshold": 0.9},
        headers=headers,
    )
    assert started.status_code == 200, started.text
    assert (await process_version(uuid.UUID(version_id)))["status"] == "ready"


# --- GET /datasets/{id}/versions ---------------------------------------------------


async def test_versions_are_listed_newest_first_with_their_own_counts(
    client: Any,
    researcher_headers: dict[str, str],
    viewer_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    project_id = str(seeded["project_id"])
    dataset_id, first_id = await _dataset(client, researcher_headers, project_id)
    await _make_ready(client, researcher_headers, first_id, _sft_rows(30))
    created = []
    for note in ("ikinci", "ucuncu"):
        response = await client.post(
            f"/api/v1/datasets/{dataset_id}/versions",
            json={"notes": note},
            headers=researcher_headers,
        )
        assert response.status_code == 201, response.text
        created.append(response.json()["id"])
    # Another dataset's versions do not get mixed into the list.
    await _dataset(client, researcher_headers, project_id)

    listed = await client.get(f"/api/v1/datasets/{dataset_id}/versions", headers=researcher_headers)
    assert listed.status_code == 200, listed.text
    rows = listed.json()
    assert [row["version_no"] for row in rows] == [3, 2, 1]
    assert [row["id"] for row in rows] == [created[1], created[0], first_id]
    assert {row["dataset_id"] for row in rows} == {dataset_id}
    ready, *_ = reversed(rows)
    assert ready["status"] == "ready"
    assert ready["row_count"] == 30
    assert ready["is_immutable"] is True
    assert ready["size_bytes"] > 0
    for row, note in zip(rows[:2], ("ucuncu", "ikinci"), strict=True):
        assert row["status"] == "uploading"
        assert row["row_count"] is None
        assert row["is_immutable"] is False
        assert row["notes"] == note

    # Pagination keeps the same ordering.
    page = await client.get(
        f"/api/v1/datasets/{dataset_id}/versions",
        params={"limit": 2},
        headers=researcher_headers,
    )
    assert [row["version_no"] for row in page.json()] == [3, 2]
    rest = await client.get(
        f"/api/v1/datasets/{dataset_id}/versions",
        params={"limit": 2, "offset": 2},
        headers=researcher_headers,
    )
    assert [row["version_no"] for row in rest.json()] == [1]

    # The project's viewer can read (read-only account).
    seen = await client.get(f"/api/v1/datasets/{dataset_id}/versions", headers=viewer_headers)
    assert seen.status_code == 200
    assert len(seen.json()) == 3


async def test_versions_of_a_foreign_project_are_not_listed(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
) -> None:
    foreign_project = await _project(client, admin_headers)
    dataset_id, _ = await _dataset(client, admin_headers, foreign_project)

    denied = await client.get(f"/api/v1/datasets/{dataset_id}/versions", headers=researcher_headers)
    assert denied.status_code == 403
    assert denied.json()["code"] == "forbidden"
    missing = await client.get(
        f"/api/v1/datasets/{uuid.uuid4()}/versions", headers=researcher_headers
    )
    assert missing.status_code == 404


# --- DELETE /dataset-versions/{id}/uploads/{upload_id} -----------------------------


async def _pending_multipart_keys(key: str) -> list[str]:
    from app.core.config import settings
    from app.services import storage

    async with storage.s3_client() as s3:
        listed = await s3.list_multipart_uploads(Bucket=settings.s3_bucket_datasets, Prefix=key)
    return [item["UploadId"] for item in listed.get("Uploads", [])]


async def test_aborting_a_multipart_upload_closes_it_in_storage_and_for_further_chunks(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    _, version_id = await _dataset(client, researcher_headers, str(seeded["project_id"]))
    init = await client.post(
        f"/api/v1/dataset-versions/{version_id}/uploads",
        json={"filename": "buyuk.jsonl", "role": "raw", "total_chunks": 2},
        headers=researcher_headers,
    )
    assert init.status_code == 201, init.text
    upload = init.json()
    base = f"/api/v1/dataset-versions/{version_id}/uploads/{upload['id']}"
    first = await client.put(
        f"{base}/chunks/1",
        files={"file": ("buyuk.jsonl", b"x" * PART, "application/x-ndjson")},
        headers=researcher_headers,
    )
    assert first.status_code == 200, first.text
    assert first.json()["received_chunks"] == [1]
    # There is an open multipart upload in the object store.
    assert len(await _pending_multipart_keys(upload["s3_key"])) == 1

    aborted = await client.delete(base, headers=researcher_headers)
    assert aborted.status_code == 200, aborted.text
    assert "cancelled" in aborted.json()["message"]

    # The half parts were deleted from the object store too.
    assert await _pending_multipart_keys(upload["s3_key"]) == []
    # A cancelled upload neither takes parts nor completes; no file record is created.
    late = await client.put(
        f"{base}/chunks/2",
        files={"file": ("buyuk.jsonl", b"son", "application/x-ndjson")},
        headers=researcher_headers,
    )
    assert late.status_code == 409
    assert late.json()["code"] == "upload_aborted"
    complete = await client.post(f"{base}/complete", headers=researcher_headers)
    assert complete.status_code == 409
    assert complete.json()["code"] == "upload_aborted"
    version = (
        await client.get(f"/api/v1/dataset-versions/{version_id}", headers=researcher_headers)
    ).json()
    assert version["files"] == []

    # Cancelling again is harmless.
    again = await client.delete(base, headers=researcher_headers)
    assert again.status_code == 200


async def test_an_upload_is_only_reachable_through_its_own_version_and_by_writers(
    client: Any,
    researcher_headers: dict[str, str],
    viewer_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    project_id = str(seeded["project_id"])
    _, version_id = await _dataset(client, researcher_headers, project_id)
    _, other_version_id = await _dataset(client, researcher_headers, project_id)
    upload = (
        await client.post(
            f"/api/v1/dataset-versions/{version_id}/uploads",
            json={"filename": "parca.jsonl", "role": "raw", "total_chunks": 2},
            headers=researcher_headers,
        )
    ).json()

    wrong_version = await client.delete(
        f"/api/v1/dataset-versions/{other_version_id}/uploads/{upload['id']}",
        headers=researcher_headers,
    )
    assert wrong_version.status_code == 404
    viewer = await client.delete(
        f"/api/v1/dataset-versions/{version_id}/uploads/{upload['id']}", headers=viewer_headers
    )
    assert viewer.status_code == 403
    # Both refusals left the upload open.
    assert len(await _pending_multipart_keys(upload["s3_key"])) == 1

    await client.delete(
        f"/api/v1/dataset-versions/{version_id}/uploads/{upload['id']}",
        headers=researcher_headers,
    )
    assert await _pending_multipart_keys(upload["s3_key"]) == []


async def test_a_completed_upload_cannot_be_aborted_and_keeps_its_file(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """A completed upload cannot be cancelled.

    The endpoint used to return 200 and say "cancelled and cleaned up"; the file
    record and the object stayed in place, and the upload record was marked both
    completed and cancelled.
    """
    _, version_id = await _dataset(client, researcher_headers, str(seeded["project_id"]))
    upload = (
        await client.post(
            f"/api/v1/dataset-versions/{version_id}/uploads",
            json={"filename": "tek.jsonl", "role": "raw", "total_chunks": 1},
            headers=researcher_headers,
        )
    ).json()
    base = f"/api/v1/dataset-versions/{version_id}/uploads/{upload['id']}"
    content = _jsonl(_sft_rows(3))
    await client.put(
        f"{base}/chunks/1",
        files={"file": ("tek.jsonl", content, "application/x-ndjson")},
        headers=researcher_headers,
    )
    done = await client.post(f"{base}/complete", headers=researcher_headers)
    assert done.status_code == 200, done.text

    refused = await client.delete(base, headers=researcher_headers)
    assert refused.status_code == 409
    assert refused.json()["code"] == "upload_completed"

    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.dataset import DatasetUpload
    from app.services import storage

    async with session_scope() as session:
        row = await session.get(DatasetUpload, uuid.UUID(upload["id"]))
        assert row is not None
        assert row.aborted_at is None
    files = (
        await client.get(f"/api/v1/dataset-versions/{version_id}", headers=researcher_headers)
    ).json()["files"]
    assert [item["filename"] for item in files] == ["tek.jsonl"]
    assert await storage.get_bytes(settings.s3_bucket_datasets, upload["s3_key"]) == content


async def test_a_single_chunk_upload_leaves_the_registered_file_alone_until_it_completes(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """A single-part upload stays at a temporary key until it completes.

    The bytes used to be written straight to the final key: the object of a stored
    file with the same name was overwritten before completion (the database kept the
    old sha and size), a cancel left that inconsistency behind, and the bytes of a
    cancelled upload stayed in the store.
    """
    from app.core.config import settings
    from app.services import storage

    bucket = settings.s3_bucket_datasets
    _, version_id = await _dataset(client, researcher_headers, str(seeded["project_id"]))
    uploads = f"/api/v1/dataset-versions/{version_id}/uploads"

    async def upload(content: bytes, *, complete: bool) -> tuple[dict[str, Any], str]:
        created = await client.post(
            uploads,
            json={"filename": "ayni.jsonl", "role": "raw", "total_chunks": 1},
            headers=researcher_headers,
        )
        assert created.status_code == 201, created.text
        base = f"{uploads}/{created.json()['id']}"
        put = await client.put(
            f"{base}/chunks/1",
            files={"file": ("ayni.jsonl", content, "application/x-ndjson")},
            headers=researcher_headers,
        )
        assert put.status_code == 200, put.text
        if complete:
            done = await client.post(f"{base}/complete", headers=researcher_headers)
            assert done.status_code == 200, done.text
        return created.json(), base

    async def registered() -> list[dict[str, Any]]:
        version = await client.get(
            f"/api/v1/dataset-versions/{version_id}", headers=researcher_headers
        )
        return list(version.json()["files"])

    first = _jsonl(_sft_rows(3))
    created, _ = await upload(first, complete=True)
    final_key = created["s3_key"]
    staging_root = f"{final_key.rpartition('/')[0]}/.uploads/"
    assert await storage.get_bytes(bucket, final_key) == first
    assert await storage.list_objects(bucket, staging_root) == []

    # Second upload with the same name: a part arrived, not completed; the stored file stays as is.
    _, pending = await upload(_jsonl(_sft_rows(5)), complete=False)
    assert await storage.get_bytes(bucket, final_key) == first
    assert len(await storage.list_objects(bucket, staging_root)) == 1

    aborted = await client.delete(pending, headers=researcher_headers)
    assert aborted.status_code == 200, aborted.text
    assert await storage.get_bytes(bucket, final_key) == first
    assert await storage.list_objects(bucket, staging_root) == []
    assert [(f["filename"], f["size_bytes"]) for f in await registered()] == [
        ("ayni.jsonl", len(first))
    ]

    # A completed re-upload replaces the file; no temporary object is left.
    third = _jsonl(_sft_rows(7))
    await upload(third, complete=True)
    assert await storage.get_bytes(bucket, final_key) == third
    assert await storage.list_objects(bucket, staging_root) == []
    assert [(f["filename"], f["size_bytes"]) for f in await registered()] == [
        ("ayni.jsonl", len(third))
    ]


# --- POST /datasets/import/inspect -------------------------------------------------


def _fake_remote(monkeypatch: pytest.MonkeyPatch, handler: Callable[[Any], Any]) -> list[Any]:
    """Replaces `dataset_import`'s outgoing HTTP client with a fake transport.

    Only the network layer changes: building requests, retrying, parsing and the
    mapping suggestion are the service's own code. The returned list keeps the requests made.
    """
    import httpx
    from app.services import dataset_import

    seen: list[httpx.Request] = []
    real_client = httpx.AsyncClient

    def recording(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        response: httpx.Response = handler(request)
        return response

    def client_factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(recording)
        return real_client(*args, **kwargs)

    fake = types.SimpleNamespace(
        **{name: getattr(httpx, name) for name in dir(httpx) if not name.startswith("_")}
    )
    fake.AsyncClient = client_factory
    monkeypatch.setattr(dataset_import, "httpx", fake)
    return seen


async def _persisted_counts() -> tuple[int, int, int]:
    from app.db.session import session_scope
    from app.models.dataset import Dataset, DatasetVersion
    from app.models.identity import AuditLog
    from sqlalchemy import func, select

    async with session_scope() as session:
        counts = []
        for column in (Dataset.id, DatasetVersion.id, AuditLog.id):
            counts.append(int((await session.execute(select(func.count(column)))).scalar_one()))
    return counts[0], counts[1], counts[2]


async def test_hugging_face_inspection_previews_the_chosen_split_without_saving_anything(
    client: Any, researcher_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    ref = f"akort-test/sorular-{uuid.uuid4().hex[:6]}"
    rows = [
        {
            "row_idx": i,
            "row": {"question": f"Soru {i}?", "answer": f"Cevap {i}.", "context": "baglam"},
        }
        for i in range(25)
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "datasets-server.huggingface.co"
        assert request.url.params["dataset"] == ref
        if request.url.path == "/splits":
            payload: dict[str, Any] = {
                "splits": [
                    {"dataset": ref, "config": "default", "split": "train"},
                    {"dataset": ref, "config": "default", "split": "test"},
                ]
            }
        elif request.url.path == "/first-rows":
            payload = {
                "features": [
                    {"feature_idx": 0, "name": "question", "type": {"dtype": "string"}},
                    {"feature_idx": 1, "name": "answer", "type": {"dtype": "string"}},
                    {"feature_idx": 2, "name": "context", "type": {"dtype": "string"}},
                ],
                "rows": rows,
            }
        elif request.url.path == "/size":
            payload = {
                "size": {
                    "splits": [
                        {"config": "default", "split": "train", "num_rows": 9000},
                        {"config": "default", "split": "test", "num_rows": 1234},
                    ]
                }
            }
        else:
            raise AssertionError(f"unexpected request: {request.url}")
        return httpx.Response(200, json=payload)

    seen = _fake_remote(monkeypatch, handler)
    before = await _persisted_counts()

    response = await client.post(
        "/api/v1/datasets/import/inspect",
        json={
            "source_type": "huggingface",
            "source_ref": ref,
            "split": "test",
            "dataset_format": "instruction",
        },
        headers=researcher_headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source_type"] == "huggingface"
    assert body["ref"] == ref
    assert (body["config"], body["split"]) == ("default", "test")
    assert body["available"] == [
        {"config": "default", "split": "train"},
        {"config": "default", "split": "test"},
    ]
    assert body["columns"] == ["question", "answer", "context"]
    # The preview is limited to the first 20 rows.
    assert len(body["rows"]) == 20
    assert body["rows"][0] == {"question": "Soru 0?", "answer": "Cevap 0.", "context": "baglam"}
    assert body["total_rows"] == 1234
    assert body["suggested_mapping"] == {
        "instruction": "question",
        "output": "answer",
        "input": "context",
    }
    assert body["required_fields"] == ["instruction", "output"]
    assert body["optional_fields"] == ["input", "system"]
    assert body["max_rows"] == 200_000

    # Only the preview endpoints were called; no row download (`/rows`).
    assert [request.url.path for request in seen] == ["/splits", "/first-rows", "/size"]
    first_rows = seen[1].url.params
    assert (first_rows["config"], first_rows["split"]) == ("default", "test")
    # No record (dataset, version, audit row) was created.
    assert await _persisted_counts() == before


async def test_kaggle_inspection_reads_the_first_csv_of_the_archive(
    client: Any, researcher_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    ref = f"akort-test/yorumlar-{uuid.uuid4().hex[:6]}"
    csv_text = "metin,etiket,puan\n" + "".join(
        f'"Yorum {i}, uzun",{"olumlu" if i % 2 else "olumsuz"},{i}\n' for i in range(30)
    )
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("README.md", "# aciklama")
        handle.writestr("veri/yorumlar.csv", csv_text)
        handle.writestr("veri/ek.csv", "a,b\n1,2\n")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == f"/api/v1/datasets/download/{ref}"
        return httpx.Response(200, content=archive.getvalue())

    seen = _fake_remote(monkeypatch, handler)
    before = await _persisted_counts()

    response = await client.post(
        "/api/v1/datasets/import/inspect",
        json={"source_type": "kaggle", "source_ref": ref, "dataset_format": "text-classification"},
        headers=researcher_headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["file"] == "veri/yorumlar.csv"
    assert body["available_files"] == ["README.md", "veri/yorumlar.csv", "veri/ek.csv"]
    assert body["columns"] == ["metin", "etiket", "puan"]
    assert body["total_rows"] == 30
    assert len(body["rows"]) == 20
    # A comma inside quotes does not split a column; a numeric column is converted to a number.
    assert body["rows"][1] == {"metin": "Yorum 1, uzun", "etiket": "olumlu", "puan": 1}
    # Turkish column names are mapped too.
    assert body["suggested_mapping"] == {"text": "metin", "label": "etiket"}
    assert body["required_fields"] == ["text", "label"]
    assert len(seen) == 1
    assert await _persisted_counts() == before


async def test_inspection_is_refused_before_any_network_call(
    client: Any,
    researcher_headers: dict[str, str],
    viewer_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no network request may be made: {request.url}")

    seen = _fake_remote(monkeypatch, handler)
    body = {
        "source_type": "huggingface",
        "source_ref": "akort-test/herhangi",
        "dataset_format": "instruction",
    }

    # A read-only account (viewer) holds `dataset:write` in no project.
    viewer = await client.post("/api/v1/datasets/import/inspect", json=body, headers=viewer_headers)
    assert viewer.status_code == 403
    # A format that a plain column mapping cannot produce is refused already at inspection.
    messages = await client.post(
        "/api/v1/datasets/import/inspect",
        json={**body, "dataset_format": "messages"},
        headers=researcher_headers,
    )
    assert messages.status_code == 422
    assert messages.json()["code"] == "format_not_importable"
    # Malformed source id.
    bad_ref = await client.post(
        "/api/v1/datasets/import/inspect",
        json={**body, "source_ref": "../../etc/passwd"},
        headers=researcher_headers,
    )
    assert bad_ref.status_code == 422
    assert bad_ref.json()["code"] == "invalid_source_ref"
    assert seen == []


async def test_a_missing_split_is_named_instead_of_silently_previewing_another(
    client: Any, researcher_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/splits":
            return httpx.Response(200, json={"splits": [{"config": "default", "split": "train"}]})
        raise AssertionError(f"rows must not be requested before a split is chosen: {request.url}")

    seen = _fake_remote(monkeypatch, handler)
    response = await client.post(
        "/api/v1/datasets/import/inspect",
        json={
            "source_type": "huggingface",
            "source_ref": "akort-test/tek-split",
            "split": "validation",
            "dataset_format": "instruction",
        },
        headers=researcher_headers,
    )
    assert response.status_code == 422
    assert response.json()["code"] == "split_not_found"
    assert response.json()["detail"]["available_splits"] == ["train"]
    assert [request.url.path for request in seen] == ["/splits"]
