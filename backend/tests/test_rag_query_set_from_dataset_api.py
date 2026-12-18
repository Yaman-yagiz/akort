"""Query set from a dataset: relevance from the source text, questions from the chosen split.

A scaled-down legal scenario: law texts are the corpus (deduplicated, `kaynak` as
the context prefix), questions are a separate dataset (`context` extra column).
The query set is built only from the test split, and each question's relevant
chunks are the chunks of its own law text.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

LAWS = {
    f"Kanun {i}": f"Kanun {i} madde metni. " + f"Bu kanunun {i}. hukmu sudur. " * 40
    for i in range(3)
}


async def _ready_version(
    client: Any,
    headers: dict[str, str],
    project_id: str,
    *,
    dataset_format: str,
    task_type: str,
    rows: list[dict[str, Any]],
) -> str:
    from app.services.dataset_pipeline import process_version

    created = await client.post(
        "/api/v1/datasets",
        json={
            "project_id": project_id,
            "name": f"rag-sorgu-{uuid.uuid4().hex[:6]}",
            "modality": "text",
            "task_type": task_type,
            "dataset_format": dataset_format,
        },
        headers=headers,
    )
    assert created.status_code == 201, created.text
    version_id = created.json()["latest_version"]["id"]
    content = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
    upload = await client.post(
        f"/api/v1/dataset-versions/{version_id}/files",
        files={"file": ("veri.jsonl", content.encode(), "application/x-ndjson")},
        data={"role": "raw"},
        headers=headers,
    )
    assert upload.status_code == 201, upload.text
    await client.post(f"/api/v1/dataset-versions/{version_id}/validate", json={}, headers=headers)
    assert (await process_version(uuid.UUID(version_id)))["status"] == "ready"
    return version_id


async def test_a_query_set_is_built_from_the_test_split_with_source_text_relevance(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    project_id = str(seeded["project_id"])
    corpus_version = await _ready_version(
        client,
        researcher_headers,
        project_id,
        dataset_format="raw-text",
        task_type="llm-pretrain",
        rows=[{"text": text, "kaynak": name} for name, text in LAWS.items()],
    )
    corpus = await client.post(
        "/api/v1/rag/corpora",
        json={
            "project_id": project_id,
            "name": f"kanunlar-{uuid.uuid4().hex[:6]}",
            "dataset_version_id": corpus_version,
            "text_field": "text",
            "chunk_size": 400,
            "chunk_overlap": 40,
            "context_fields": ["kaynak"],
        },
        headers=researcher_headers,
    )
    assert corpus.status_code == 201, corpus.text
    corpus_id = corpus.json()["id"]
    chunks = (
        await client.get(
            f"/api/v1/rag/corpora/{corpus_id}/chunks",
            params={"limit": 200},
            headers=researcher_headers,
        )
    ).json()
    items = chunks["items"] if isinstance(chunks, dict) else chunks
    by_law: dict[int, list[int]] = {}
    for chunk in items:
        by_law.setdefault(chunk["source_row"], []).append(chunk["ordinal"])

    names = list(LAWS)
    questions = [
        {
            "instruction": f"{names[i % 3]} hakkinda soru {i}?",
            "output": f"Cevap {i}.",
            "context": LAWS[names[i % 3]],
        }
        for i in range(90)
    ]
    question_version = await _ready_version(
        client,
        researcher_headers,
        project_id,
        dataset_format="instruction",
        task_type="llm-sft",
        rows=questions,
    )
    built = await client.post(
        f"/api/v1/rag/corpora/{corpus_id}/query-sets/from-dataset",
        json={
            "name": "test-sorulari",
            "dataset_version_id": question_version,
            "split": "test",
            "query_field": "instruction",
            "source_field": "context",
            "reference_field": "output",
        },
        headers=researcher_headers,
    )
    assert built.status_code == 201, built.text
    body = built.json()
    stats = body["stats"]
    assert 0 < stats["used"] < 90, "yalnizca test bolumu"
    assert stats["unmatched"] == 0 and stats["documents"] == 3
    assert body["query_set"]["query_count"] == stats["used"]

    from app.db.session import session_scope
    from app.models.rag import RagQuerySet

    async with session_scope() as session:
        stored = await session.get(RagQuerySet, uuid.UUID(body["query_set"]["id"]))
        assert stored is not None
        queries = stored.queries_json
    for entry in queries:
        law = int(entry["query"].split()[1])
        assert entry["relevant_chunk_ordinals"] == sorted(by_law[law])
        assert entry["reference_answer"].startswith("Cevap")

    unmatched = await client.post(
        f"/api/v1/rag/corpora/{corpus_id}/query-sets/from-dataset",
        json={
            "name": "eslesmeyen",
            "dataset_version_id": question_version,
            "query_field": "instruction",
            "source_field": "output",  # not the source text
        },
        headers=researcher_headers,
    )
    assert unmatched.status_code == 422
    assert unmatched.json()["code"] == "no_matching_queries"
