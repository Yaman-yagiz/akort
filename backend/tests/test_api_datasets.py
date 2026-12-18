"""Data layer integration tests (Phase 2 acceptance criteria)."""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


def sft_rows(count: int = 500) -> list[dict[str, Any]]:
    return [
        {
            "instruction": f"Soru {i}: bu kayit hangi kategoriye girer?",
            "input": f"Kayit govdesi numara {i} ile ilgili ayrintilar.",
            "output": f"Kategori aciklamasi {i} icin uretilmis cevap metni.",
        }
        for i in range(count)
    ]


async def _create_dataset(
    client: Any, headers: dict[str, str], project_id: str, **overrides: Any
) -> tuple[str, str]:
    payload = {
        "project_id": project_id,
        "name": f"ds-{uuid.uuid4().hex[:8]}",
        "modality": "text",
        "task_type": "llm-sft",
        "dataset_format": "instruction",
        "classification": "internal",
        **overrides,
    }
    response = await client.post("/api/v1/datasets", json=payload, headers=headers)
    assert response.status_code == 201, response.text
    body = response.json()
    return body["id"], body["latest_version"]["id"]


async def _upload(
    client: Any, headers: dict[str, str], version_id: str, rows: list[dict[str, Any]]
) -> None:
    content = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
    response = await client.post(
        f"/api/v1/dataset-versions/{version_id}/files",
        files={"file": ("veri.jsonl", content.encode(), "application/x-ndjson")},
        data={"role": "raw"},
        headers=headers,
    )
    assert response.status_code == 201, response.text


async def test_500_row_sft_dataset_becomes_ready(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Phase 2 acceptance: a 500-row SFT JSONL is uploaded and becomes `ready`."""
    from app.services.dataset_pipeline import process_version

    project_id = str(seeded["project_id"])
    _, version_id = await _create_dataset(client, researcher_headers, project_id)
    await _upload(client, researcher_headers, version_id, sft_rows(500))
    await client.post(
        f"/api/v1/dataset-versions/{version_id}/validate",
        json={"leakage_threshold": 0.8},
        headers=researcher_headers,
    )
    assert (await process_version(uuid.UUID(version_id)))["status"] == "ready"

    detail = (
        await client.get(f"/api/v1/dataset-versions/{version_id}", headers=researcher_headers)
    ).json()
    assert detail["status"] == "ready"
    assert detail["row_count"] == 500
    stats = detail["stats_json"]
    assert stats["aggregate"]["char_length"]["p50"] > 0
    assert sum(stats["split"]["counts"].values()) == 500
    assert stats["split"]["counts"]["train"] == pytest.approx(400, abs=20)
    # Becomes immutable: no new file can be added.
    reupload = await client.post(
        f"/api/v1/dataset-versions/{version_id}/files",
        files={"file": ("x.jsonl", b'{"a":1}\n', "application/x-ndjson")},
        data={"role": "raw"},
        headers=researcher_headers,
    )
    assert reupload.status_code == 409


async def test_broken_file_becomes_invalid_with_details(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Phase 2 acceptance: a corrupt file becomes `invalid` and the error detail is shown."""
    from app.services.dataset_pipeline import process_version

    project_id = str(seeded["project_id"])
    _, version_id = await _create_dataset(client, researcher_headers, project_id)

    broken = (
        '{"instruction": "gecerli", "input": null, "output": "cevap"}\n'
        "BU SATIR JSON DEGIL\n"
        '{"instruction": "ciktisiz"}\n'
    )
    response = await client.post(
        f"/api/v1/dataset-versions/{version_id}/files",
        files={"file": ("bozuk.jsonl", broken.encode(), "application/x-ndjson")},
        data={"role": "raw"},
        headers=researcher_headers,
    )
    assert response.status_code == 201
    await client.post(
        f"/api/v1/dataset-versions/{version_id}/validate",
        json={"leakage_threshold": 0.8},
        headers=researcher_headers,
    )
    assert (await process_version(uuid.UUID(version_id)))["status"] == "invalid"

    detail = (
        await client.get(f"/api/v1/dataset-versions/{version_id}", headers=researcher_headers)
    ).json()
    assert detail["status"] == "invalid"
    codes = {error["code"] for error in detail["validation_errors_json"]}
    assert "invalid_json" in codes
    assert "missing_output" in codes
    assert all("line" in error for error in detail["validation_errors_json"])


async def test_injected_leakage_produces_warning(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Phase 2 acceptance: a deliberate train/test overlap produces a warning.

    Splits are given explicitly with file roles; near copies of the train
    records are placed in the test split.
    """
    from app.services.dataset_pipeline import process_version

    project_id = str(seeded["project_id"])
    _, version_id = await _create_dataset(client, researcher_headers, project_id)

    train_rows = sft_rows(80)
    # Near copy: only the trailing punctuation differs.
    near_duplicates = [
        {**row, "output": row["output"].rstrip(".") + " !"} for row in train_rows[:10]
    ]

    for filename, role, rows in (
        ("train.jsonl", "train", train_rows),
        ("test.jsonl", "test", near_duplicates),
    ):
        content = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
        response = await client.post(
            f"/api/v1/dataset-versions/{version_id}/files",
            files={"file": (filename, content.encode(), "application/x-ndjson")},
            data={"role": role},
            headers=researcher_headers,
        )
        assert response.status_code == 201, response.text

    await client.post(
        f"/api/v1/dataset-versions/{version_id}/validate",
        json={"leakage_threshold": 0.8},
        headers=researcher_headers,
    )
    await process_version(uuid.UUID(version_id))

    detail = (
        await client.get(f"/api/v1/dataset-versions/{version_id}", headers=researcher_headers)
    ).json()
    stats = detail["stats_json"]
    assert stats["split"]["source"] == "explicit_files"
    assert stats["leakage"]["pair_count"] >= 1
    assert stats["leakage"]["leaked_eval_ratio"] > 0
    codes = {warning["code"] for warning in stats["warnings"]}
    assert "split_leakage" in codes


async def test_dataset_card_is_generated(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.services.dataset_pipeline import process_version

    project_id = str(seeded["project_id"])
    dataset_id, version_id = await _create_dataset(
        client,
        researcher_headers,
        project_id,
        retention_note="Test verisi; 30 gun sonra silinir.",
        deidentified=True,
    )
    await _upload(client, researcher_headers, version_id, sft_rows(60))
    await client.post(
        f"/api/v1/dataset-versions/{version_id}/validate",
        json={"leakage_threshold": 0.8},
        headers=researcher_headers,
    )
    await process_version(uuid.UUID(version_id))

    card = (
        await client.get(f"/api/v1/datasets/{dataset_id}/card", headers=researcher_headers)
    ).json()
    markdown = card["generated_markdown"]
    assert "content_hash" in markdown
    assert "split_hash" in markdown
    assert "Test verisi" in markdown
    assert "De-identification" in markdown


async def test_restricted_dataset_gets_short_lived_url_and_audit(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    """Section 13.1: on a restricted dataset the download URL expires sooner, access is checked."""
    from app.core.config import settings

    project_id = str(seeded["project_id"])
    _, version_id = await _create_dataset(
        client, researcher_headers, project_id, classification="restricted"
    )
    await _upload(client, researcher_headers, version_id, sft_rows(10))

    detail = (
        await client.get(f"/api/v1/dataset-versions/{version_id}", headers=researcher_headers)
    ).json()
    file_id = detail["files"][0]["id"]

    response = await client.get(
        f"/api/v1/dataset-versions/{version_id}/files/{file_id}/download-url",
        headers=researcher_headers,
    )
    assert response.status_code == 200
    assert response.json()["expires_in"] == settings.presigned_url_ttl_restricted_seconds

    audit = (
        await client.get(
            "/api/v1/audit-logs",
            params={"action": "dataset.download_url"},
            headers=admin_headers,
        )
    ).json()
    assert audit["total"] >= 1
    assert audit["items"][0]["detail"]["classification"] == "restricted"


async def test_chunked_upload_flow(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Multipart upload: every part except the last must be >= 5 MiB."""
    project_id = str(seeded["project_id"])
    _, version_id = await _create_dataset(client, researcher_headers, project_id)

    init = await client.post(
        f"/api/v1/dataset-versions/{version_id}/uploads",
        json={"filename": "buyuk.jsonl", "role": "raw", "total_chunks": 2},
        headers=researcher_headers,
    )
    assert init.status_code == 201, init.text
    upload_id = init.json()["id"]

    padding_row = {
        "instruction": "dolgu",
        "input": "x" * 900,
        "output": "dolgu cevabi",
    }
    line = json.dumps(padding_row, ensure_ascii=False) + "\n"
    first_chunk = (line * 7000).encode()  # > 5 MiB
    assert len(first_chunk) > 5 * 1024 * 1024

    response = await client.put(
        f"/api/v1/dataset-versions/{version_id}/uploads/{upload_id}/chunks/1",
        files={"file": ("buyuk.jsonl", first_chunk, "application/x-ndjson")},
        headers=researcher_headers,
    )
    assert response.status_code == 200, response.text

    second_chunk = (line * 10).encode()
    response = await client.put(
        f"/api/v1/dataset-versions/{version_id}/uploads/{upload_id}/chunks/2",
        files={"file": ("buyuk.jsonl", second_chunk, "application/x-ndjson")},
        headers=researcher_headers,
    )
    assert response.status_code == 200, response.text

    complete = await client.post(
        f"/api/v1/dataset-versions/{version_id}/uploads/{upload_id}/complete",
        headers=researcher_headers,
    )
    assert complete.status_code == 200, complete.text
    assert complete.json()["size_bytes"] == len(first_chunk) + len(second_chunk)
    assert complete.json()["sha256"]


async def test_small_chunk_is_rejected(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    project_id = str(seeded["project_id"])
    _, version_id = await _create_dataset(client, researcher_headers, project_id)
    init = await client.post(
        f"/api/v1/dataset-versions/{version_id}/uploads",
        json={"filename": "kucuk.jsonl", "role": "raw", "total_chunks": 3},
        headers=researcher_headers,
    )
    upload_id = init.json()["id"]
    response = await client.put(
        f"/api/v1/dataset-versions/{version_id}/uploads/{upload_id}/chunks/1",
        files={"file": ("k.jsonl", b"kucuk parca", "application/x-ndjson")},
        headers=researcher_headers,
    )
    assert response.status_code == 422
    assert response.json()["code"] == "chunk_too_small"
