"""Behaviour of the RAG endpoints: corpus list, detail and delete; query sets; evaluations.

Deleting a corpus is irreversible: chunks, indexes, embeddings, query sets and
evaluations go from the database, index and evaluation objects from the object
store; another corpus in the same project is not touched. Deletion needs
`dataset:delete` (maintainer, owner); a contributor gets 403. An evaluation enters
the queue with the right index and query set (the queue call is recorded, the job
is not run). The comparison gives only numeric metrics present in BOTH. A user
without access to the project can see no record; the error message does not leak
the record's state either.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from .conftest import requires_docker
from .test_api_checkpoints_behaviour import _user

pytestmark = [pytest.mark.integration, requires_docker]

CHUNKS = 6
DIMS = 4


async def _project(client: Any, headers: dict[str, str]) -> str:
    response = await client.post(
        "/api/v1/projects",
        json={"name": f"rag-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


async def _team(client: Any, admin: dict[str, str]) -> dict[str, Any]:
    """Owner, maintainer, contributor, project viewer and a researcher who is not a member."""
    team: dict[str, Any] = {}
    for role in ("owner", "maintainer", "contributor", "viewer", "outsider"):
        team[f"{role}_email"], team[role] = await _user(client, admin)
    team["project_id"] = await _project(client, team["owner"])
    for role in ("maintainer", "contributor", "viewer"):
        added = await client.post(
            f"/api/v1/projects/{team['project_id']}/members",
            json={"email": team[f"{role}_email"], "role": role},
            headers=team["owner"],
        )
        assert added.status_code == 201, added.text
    return team


def _vector(ordinal: int) -> list[float]:
    from app.services.rag import pad_vector

    raw = [0.0] * DIMS
    raw[ordinal % DIMS] = 1.0
    return pad_vector(raw)


async def _corpus(
    project_id: str,
    *,
    name: str | None = None,
    index_status: str = "ready",
    created_at: datetime | None = None,
) -> dict[str, Any]:
    """A corpus with chunks, a ready index (with its embeddings) and a query set."""
    from app.db.session import session_scope
    from app.models.rag import RagChunk, RagCorpus, RagEmbedding, RagIndex, RagQuerySet

    async with session_scope() as session:
        corpus = RagCorpus(
            project_id=uuid.UUID(project_id),
            name=name or f"korpus-{uuid.uuid4().hex[:8]}",
            text_field="text",
            chunk_size=256,
            chunk_overlap=0,
            chunk_count=CHUNKS,
            context_fields=["baslik"],
            **({"created_at": created_at} if created_at else {}),
        )
        session.add(corpus)
        await session.flush()
        chunks = [
            RagChunk(corpus_id=corpus.id, ordinal=i, text=f"madde {i}", token_estimate=2)
            for i in range(CHUNKS)
        ]
        session.add_all(chunks)
        index = RagIndex(
            corpus_id=corpus.id,
            label="e5",
            model_ref="intfloat/multilingual-e5-small",
            dimensions=DIMS,
            status=index_status,
            embedded_count=CHUNKS if index_status == "ready" else 0,
        )
        session.add(index)
        await session.flush()
        if index_status == "ready":
            session.add_all(
                [
                    RagEmbedding(index_id=index.id, chunk_id=c.id, embedding=_vector(c.ordinal))
                    for c in chunks
                ]
            )
        query_set = RagQuerySet(
            corpus_id=corpus.id,
            name="altin",
            query_count=1,
            queries_json=[{"query": "madde 1 nedir", "relevant_chunk_ordinals": [1]}],
        )
        session.add(query_set)
        await session.flush()
        return {
            "corpus_id": str(corpus.id),
            "name": corpus.name,
            "index_id": str(index.id),
            "query_set_id": str(query_set.id),
        }


async def _evaluation(
    project_id: str,
    built: dict[str, Any],
    *,
    status: str = "completed",
    results: dict[str, Any] | None = None,
    created_at: datetime | None = None,
    query_set_id: str | None = None,
) -> str:
    from app.db.session import session_scope
    from app.models.rag import RagEvaluation

    async with session_scope() as session:
        evaluation = RagEvaluation(
            project_id=uuid.UUID(project_id),
            index_id=uuid.UUID(built["index_id"]),
            query_set_id=uuid.UUID(query_set_id or built["query_set_id"]),
            top_k=5,
            retrieval_mode="vector",
            status=status,
            results_json=results or {},
            per_query_json=[{"query": "madde 1 nedir", "retrieved": [1, 0]}],
            **({"created_at": created_at} if created_at else {}),
        )
        session.add(evaluation)
        await session.flush()
        return str(evaluation.id)


async def _query_set(corpus_id: str, name: str) -> str:
    from app.db.session import session_scope
    from app.models.rag import RagQuerySet

    async with session_scope() as session:
        row = RagQuerySet(
            corpus_id=uuid.UUID(corpus_id),
            name=name,
            query_count=1,
            queries_json=[{"query": "q", "relevant_chunk_ordinals": [0]}],
        )
        session.add(row)
        await session.flush()
        return str(row.id)


async def _audit(action: str, object_id: str) -> list[Any]:
    from app.db.session import session_scope
    from app.models.identity import AuditLog
    from sqlalchemy import select

    async with session_scope() as session:
        return list(
            (
                await session.execute(
                    select(AuditLog).where(
                        AuditLog.action == action, AuditLog.object_id == object_id
                    )
                )
            ).scalars()
        )


# --- GET /rag/corpora, GET /rag/corpora/{id} ----------------------------------------


async def test_corpora_are_listed_newest_first_with_a_total_for_members_only(
    client: Any, admin_headers: dict[str, str]
) -> None:
    team = await _team(client, admin_headers)
    project_id = team["project_id"]
    start = datetime(2026, 1, 1, tzinfo=UTC)
    names = []
    for offset in range(3):
        built = await _corpus(
            project_id,
            name=f"liste-{offset}-{uuid.uuid4().hex[:4]}",
            created_at=start + timedelta(minutes=offset),
        )
        names.append(built["name"])
    # Another project's corpus does not enter the list.
    foreign = await _corpus(await _project(client, admin_headers), name="yabanci-korpus")

    url = "/api/v1/rag/corpora"
    listed = await client.get(url, params={"project_id": project_id}, headers=team["owner"])
    assert listed.status_code == 200, listed.text
    page = listed.json()
    assert [item["name"] for item in page["items"]] == list(reversed(names))
    assert page["total"] == 3 and page["limit"] == 50 and page["offset"] == 0
    assert foreign["corpus_id"] not in {item["id"] for item in page["items"]}

    window = await client.get(
        url, params={"project_id": project_id, "limit": 1, "offset": 1}, headers=team["owner"]
    )
    assert [item["name"] for item in window.json()["items"]] == [names[1]]
    assert window.json()["total"] == 3

    # A read-only role in the project sees the list; a non-member does not.
    viewer = await client.get(url, params={"project_id": project_id}, headers=team["viewer"])
    assert viewer.status_code == 200
    assert len(viewer.json()["items"]) == 3
    outsider = await client.get(url, params={"project_id": project_id}, headers=team["outsider"])
    assert outsider.status_code == 403
    assert not any(name in outsider.text for name in names)
    assert (await client.get(url, headers=team["owner"])).status_code == 422


async def test_a_corpus_detail_is_shown_to_members_and_refused_to_outsiders(
    client: Any, admin_headers: dict[str, str]
) -> None:
    team = await _team(client, admin_headers)
    built = await _corpus(team["project_id"])
    url = f"/api/v1/rag/corpora/{built['corpus_id']}"

    response = await client.get(url, headers=team["viewer"])
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["id"] == built["corpus_id"]
    assert body["project_id"] == team["project_id"]
    assert body["name"] == built["name"]
    assert (body["text_field"], body["chunk_size"], body["chunk_overlap"]) == ("text", 256, 0)
    assert body["chunk_count"] == CHUNKS
    assert body["context_fields"] == ["baslik"]
    assert body["source_dataset_version_id"] is None

    outsider = await client.get(url, headers=team["outsider"])
    assert outsider.status_code == 403
    assert built["name"] not in outsider.text
    missing = await client.get(f"/api/v1/rag/corpora/{uuid.uuid4()}", headers=team["owner"])
    assert missing.status_code == 404


# --- DELETE /rag/corpora/{id} --------------------------------------------------------


async def _row_counts(built: dict[str, Any], evaluation_id: str) -> dict[str, int]:
    from app.db.session import session_scope
    from app.models.rag import (
        RagChunk,
        RagCorpus,
        RagEmbedding,
        RagEvaluation,
        RagIndex,
        RagQuerySet,
    )
    from sqlalchemy import func, select

    corpus_id = uuid.UUID(built["corpus_id"])
    index_id = uuid.UUID(built["index_id"])
    queries = {
        "corpus": select(func.count()).select_from(RagCorpus).where(RagCorpus.id == corpus_id),
        "chunks": select(func.count()).select_from(RagChunk).where(RagChunk.corpus_id == corpus_id),
        "indexes": select(func.count())
        .select_from(RagIndex)
        .where(RagIndex.corpus_id == corpus_id),
        "embeddings": select(func.count())
        .select_from(RagEmbedding)
        .where(RagEmbedding.index_id == index_id),
        "query_sets": select(func.count())
        .select_from(RagQuerySet)
        .where(RagQuerySet.corpus_id == corpus_id),
        "evaluations": select(func.count())
        .select_from(RagEvaluation)
        .where(RagEvaluation.id == uuid.UUID(evaluation_id)),
    }
    async with session_scope() as session:
        return {key: int((await session.execute(q)).scalar_one()) for key, q in queries.items()}


async def _put_objects(*prefixes: str) -> dict[str, list[str]]:
    from app.core.config import settings
    from app.services import storage

    written: dict[str, list[str]] = {}
    for prefix in prefixes:
        keys = [f"{prefix}/vectors.npy", f"{prefix}/report/summary.json"]
        for key in keys:
            await storage.put_bytes(settings.s3_bucket_artifacts, key, f"icerik {key}".encode())
        written[prefix] = sorted(keys)
    return written


async def _objects(prefix: str) -> list[str]:
    from app.core.config import settings
    from app.services import storage

    found = await storage.list_objects(settings.s3_bucket_artifacts, f"{prefix}/")
    return sorted(item["key"] for item in found)


async def test_deleting_a_corpus_needs_its_exact_name_and_removes_its_rows_and_objects(
    client: Any, admin_headers: dict[str, str]
) -> None:
    team = await _team(client, admin_headers)
    built = await _corpus(team["project_id"])
    await _query_set(built["corpus_id"], "elle-etiketlenen")
    evaluation_id = await _evaluation(team["project_id"], built)
    neighbour = await _corpus(team["project_id"])
    neighbour_evaluation = await _evaluation(team["project_id"], neighbour)
    own = await _put_objects(f"rag/{built['index_id']}", f"rag/{evaluation_id}")
    kept = await _put_objects(f"rag/{neighbour['index_id']}", f"rag/{neighbour_evaluation}")
    before = await _row_counts(built, evaluation_id)
    assert before == {
        "corpus": 1,
        "chunks": CHUNKS,
        "indexes": 1,
        "embeddings": CHUNKS,
        "query_sets": 2,
        "evaluations": 1,
    }
    url = f"/api/v1/rag/corpora/{built['corpus_id']}"

    async def delete(headers: dict[str, str], name: str) -> Any:
        return await client.request(
            "DELETE", url, json={"confirm_name": name, "reason": "deneme bitti"}, headers=headers
        )

    wrong = await delete(team["maintainer"], built["name"] + "x")
    assert wrong.status_code == 422
    assert wrong.json()["code"] == "confirmation_mismatch"
    contributor = await delete(team["contributor"], built["name"])
    assert contributor.status_code == 403
    assert contributor.json()["code"] == "permission_denied"
    assert contributor.json()["detail"]["permission"] == "dataset:delete"
    outsider = await delete(team["outsider"], built["name"])
    assert outsider.status_code == 403
    # After the refused requests nothing is missing.
    assert await _row_counts(built, evaluation_id) == before
    for prefix, keys in own.items():
        assert await _objects(prefix) == keys

    deleted = await delete(team["maintainer"], built["name"])
    assert deleted.status_code == 200, deleted.text
    assert await _row_counts(built, evaluation_id) == dict.fromkeys(before, 0)
    for prefix in own:
        assert await _objects(prefix) == [], prefix
    # The neighbouring corpus's records and objects in the same project are in place.
    for prefix, keys in kept.items():
        assert await _objects(prefix) == keys
    assert (
        await client.get(f"/api/v1/rag/corpora/{neighbour['corpus_id']}", headers=team["owner"])
    ).status_code == 200
    assert (await client.get(url, headers=team["owner"])).status_code == 404

    records = await _audit("rag_corpus.delete", built["corpus_id"])
    assert len(records) == 1
    detail = records[0].detail_json
    assert records[0].actor_email == team["maintainer_email"]
    assert detail["name"] == built["name"] and detail["reason"] == "deneme bitti"
    # The audit record counts EVERYTHING lost, hand-made query sets included.
    assert detail["destroyed"] == {
        "chunks": CHUNKS,
        "indexes": 1,
        "embeddings": CHUNKS,
        "evaluations": 1,
        "query_sets": 2,
    }


# --- GET/POST /rag/corpora/{id}/query-sets ------------------------------------------


async def _stored_queries(query_set_id: str) -> list[dict[str, Any]]:
    from app.db.session import session_scope
    from app.models.rag import RagQuerySet

    async with session_scope() as session:
        row = await session.get(RagQuerySet, uuid.UUID(query_set_id))
        assert row is not None
        return list(row.queries_json)


async def test_a_query_set_is_cleaned_and_checked_against_the_corpus_chunks(
    client: Any, admin_headers: dict[str, str]
) -> None:
    team = await _team(client, admin_headers)
    built = await _corpus(team["project_id"])
    url = f"/api/v1/rag/corpora/{built['corpus_id']}/query-sets"

    created = await client.post(
        url,
        json={
            "name": "elle",
            "description": "iki soru",
            "queries": [
                {
                    "query": "  madde 3 ne diyor  ",
                    "relevant_chunk_ordinals": [3, 1, 3],
                    "note": "  ikinci gorus ",
                    "reference_answer": "   ",
                },
                {"query": "ilgisiz soru", "reference_answer": "  Cevap. "},
            ],
        },
        headers=team["contributor"],
    )
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["corpus_id"] == built["corpus_id"]
    assert (body["name"], body["description"], body["query_count"]) == ("elle", "iki soru", 2)
    # Ordinals are deduplicated and sorted; whitespace is trimmed; a blank answer is None.
    assert await _stored_queries(body["id"]) == [
        {
            "query": "madde 3 ne diyor",
            "relevant_chunk_ordinals": [1, 3],
            "note": "ikinci gorus",
            "reference_answer": None,
        },
        {
            "query": "ilgisiz soru",
            "relevant_chunk_ordinals": [],
            "note": None,
            "reference_answer": "Cevap.",
        },
    ]
    records = await _audit("rag_query_set.create", body["id"])
    assert [r.detail_json for r in records] == [{"source": "manual", "queries": 2}]

    async def refused(payload: dict[str, Any], headers: dict[str, str]) -> Any:
        return await client.post(url, json=payload, headers=headers)

    # The corpus has 6 chunks (0-5): 6 and -1 are chunks that do not exist.
    for ordinals in ([2, CHUNKS], [-1]):
        bad = await refused(
            {
                "name": f"tasan-{ordinals[-1]}",
                "queries": [{"query": "q", "relevant_chunk_ordinals": ordinals}],
            },
            team["contributor"],
        )
        assert bad.status_code == 422, bad.text
        assert bad.json()["code"] == "ordinal_out_of_range"
    blank = await refused(
        {"name": "bos", "queries": [{"query": "ok"}, {"query": "   "}]}, team["contributor"]
    )
    assert blank.status_code == 422 and blank.json()["code"] == "empty_query"
    duplicate = await refused({"name": "elle", "queries": [{"query": "q"}]}, team["owner"])
    assert duplicate.status_code == 409 and duplicate.json()["code"] == "query_set_exists"
    viewer = await refused({"name": "izleyici", "queries": [{"query": "q"}]}, team["viewer"])
    assert viewer.status_code == 403 and viewer.json()["code"] == "permission_denied"
    outsider = await refused({"name": "yabanci", "queries": [{"query": "q"}]}, team["outsider"])
    assert outsider.status_code == 403

    listed = await client.get(url, headers=team["viewer"])
    assert listed.status_code == 200
    # Only the valid requests left a record (the setup's "altin" and "elle").
    assert [row["name"] for row in listed.json()] == ["altin", "elle"]


async def test_query_sets_are_listed_per_corpus_in_creation_order_for_members_only(
    client: Any, admin_headers: dict[str, str]
) -> None:
    team = await _team(client, admin_headers)
    built = await _corpus(team["project_id"])
    other = await _corpus(team["project_id"])
    second = await _query_set(built["corpus_id"], "ikinci")
    third = await _query_set(built["corpus_id"], "ucuncu")
    await _query_set(other["corpus_id"], "komsu")
    url = f"/api/v1/rag/corpora/{built['corpus_id']}/query-sets"

    listed = await client.get(url, headers=team["owner"])
    assert listed.status_code == 200, listed.text
    rows = listed.json()
    assert [row["id"] for row in rows] == [built["query_set_id"], second, third]
    assert {row["corpus_id"] for row in rows} == {built["corpus_id"]}
    assert rows[0]["query_count"] == 1
    # The queries themselves (relevance labels) are not in the list.
    assert "queries_json" not in rows[0]

    outsider = await client.get(url, headers=team["outsider"])
    assert outsider.status_code == 403
    assert "ikinci" not in outsider.text
    missing = await client.get(
        f"/api/v1/rag/corpora/{uuid.uuid4()}/query-sets", headers=team["owner"]
    )
    assert missing.status_code == 404


# --- POST /rag/evaluations -----------------------------------------------------------


@pytest.fixture
def queued(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, tuple[Any, ...], dict[str, Any]]]:
    """Queue calls are recorded; the job is not run. The lane is fixed: a single lane (GPU)."""
    from app.api.v1 import rag as rag_api
    from app.core.config import settings

    monkeypatch.setattr(settings, "unified_memory_single_lane", True)
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    async def fake_enqueue(function: str, *args: Any, **kwargs: Any) -> str:
        calls.append((function, args, kwargs))
        return "test"

    monkeypatch.setattr(rag_api, "enqueue", fake_enqueue)
    return calls


async def _evaluation_ids(index_id: str) -> list[str]:
    from app.db.session import session_scope
    from app.models.rag import RagEvaluation
    from sqlalchemy import select

    async with session_scope() as session:
        return [
            str(row)
            for row in (
                await session.execute(
                    select(RagEvaluation.id).where(RagEvaluation.index_id == uuid.UUID(index_id))
                )
            ).scalars()
        ]


async def test_an_evaluation_is_queued_with_the_index_and_query_set_it_names(
    client: Any,
    admin_headers: dict[str, str],
    queued: list[tuple[str, tuple[Any, ...], dict[str, Any]]],
) -> None:
    from app.services.queue import QUEUE_GPU

    team = await _team(client, admin_headers)
    built = await _corpus(team["project_id"])
    response = await client.post(
        "/api/v1/rag/evaluations",
        json={
            "index_id": built["index_id"],
            "query_set_id": built["query_set_id"],
            "top_k": 3,
            "rerank_top_n": 5,
            "retrieval_mode": "hybrid",
        },
        headers=team["contributor"],
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["status"] == "queued"
    assert (body["index_id"], body["query_set_id"]) == (built["index_id"], built["query_set_id"])
    assert (body["top_k"], body["rerank_top_n"], body["retrieval_mode"]) == (3, 5, "hybrid")
    assert body["reranker_model_ref"] is None
    # No session given: only retrieval is measured, no generation setting is written.
    assert body["inference_session_id"] is None and body["generation_json"] == {}
    assert body["results_json"] == {} and body["started_at"] is None
    assert queued == [("run_rag_evaluation", (body["id"],), {"queue": QUEUE_GPU})]
    assert await _evaluation_ids(built["index_id"]) == [body["id"]]
    records = await _audit("rag_evaluation.create", body["id"])
    assert len(records) == 1
    assert str(records[0].project_id) == team["project_id"]
    assert records[0].actor_email == team["contributor_email"]
    assert records[0].detail_json["queue"] == QUEUE_GPU
    assert records[0].detail_json["lane_reason"] == "single_lane"

    listed = await client.get(
        "/api/v1/rag/evaluations", params={"project_id": team["project_id"]}, headers=team["viewer"]
    )
    assert [row["id"] for row in listed.json()] == [body["id"]]


async def test_an_evaluation_whose_inputs_do_not_fit_is_refused_before_queueing(
    client: Any,
    admin_headers: dict[str, str],
    queued: list[tuple[str, tuple[Any, ...], dict[str, Any]]],
) -> None:
    team = await _team(client, admin_headers)
    built = await _corpus(team["project_id"])
    pending = await _corpus(team["project_id"], index_status="pending")
    other = await _corpus(team["project_id"])
    foreign = await _corpus(await _project(client, admin_headers))
    base = {"index_id": built["index_id"], "query_set_id": built["query_set_id"], "top_k": 5}

    async def post(payload: dict[str, Any], headers: dict[str, str]) -> Any:
        return await client.post("/api/v1/rag/evaluations", json=payload, headers=headers)

    cases = [
        (
            {"index_id": pending["index_id"], "query_set_id": pending["query_set_id"]},
            409,
            "index_not_ready",
        ),
        # Another corpus's query set: the chunk ordinals point to other texts.
        ({**base, "query_set_id": other["query_set_id"]}, 422, "corpus_mismatch"),
        ({**base, "rerank_top_n": 3}, 422, "invalid_rerank_top_n"),
        ({**base, "index_id": str(uuid.uuid4())}, 404, "not_found"),
    ]
    for payload, status, code in cases:
        response = await post(payload, team["contributor"])
        assert response.status_code == status, (payload, response.text)
        assert response.json()["code"] == code
    viewer = await post(base, team["viewer"])
    assert viewer.status_code == 403 and viewer.json()["code"] == "permission_denied"
    outsider = await post(
        {"index_id": foreign["index_id"], "query_set_id": foreign["query_set_id"]},
        team["contributor"],
    )
    assert outsider.status_code == 403

    assert queued == []
    for corpus in (built, pending, foreign):
        assert await _evaluation_ids(corpus["index_id"]) == []


async def _session(project_id: str, *, engine: str = "transformers", status: str = "ready") -> str:
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.inference import InferenceSession
    from app.schemas.inference import SessionConfig

    async with session_scope() as session:
        record = InferenceSession(
            project_id=uuid.UUID(project_id),
            name=f"oturum-{uuid.uuid4().hex[:6]}",
            source_json={"kind": "base_model", "label": "Qwen", "base_model_ref": "q"},
            engine=engine,
            provider_kind="local-process",
            config_json=SessionConfig(max_model_len=2048).model_dump(),
            served_model_name="qwen-test",
            status=status,
            ttl_minutes=60,
            ready_at=utcnow(),
            endpoint_port=1,
            container_id="process-1",
        )
        session.add(record)
        await session.flush()
        return str(record.id)


async def _stop_sessions(session_ids: list[str]) -> None:
    """A session left open would show the GPU lane and memory share as taken."""
    from app.db.session import session_scope
    from app.models.inference import InferenceSession
    from sqlalchemy import update

    async with session_scope() as session:
        await session.execute(
            update(InferenceSession)
            .where(InferenceSession.id.in_([uuid.UUID(s) for s in session_ids]))
            .values(status="stopped")
        )


async def test_an_end_to_end_evaluation_takes_the_generation_settings_of_a_ready_session(
    client: Any,
    admin_headers: dict[str, str],
    queued: list[tuple[str, tuple[Any, ...], dict[str, Any]]],
) -> None:
    team = await _team(client, admin_headers)
    project_id = team["project_id"]
    built = await _corpus(project_id)
    chat = await _session(project_id)
    pooling = await _session(project_id, engine="pooling")
    starting = await _session(project_id, status="starting")
    foreign = await _session(await _project(client, admin_headers))
    base = {"index_id": built["index_id"], "query_set_id": built["query_set_id"], "top_k": 5}
    try:
        default = await client.post(
            "/api/v1/rag/evaluations",
            json={**base, "inference_session_id": chat},
            headers=team["contributor"],
        )
        assert default.status_code == 201, default.text
        assert default.json()["inference_session_id"] == chat
        assert default.json()["generation_json"] == {
            "context_top_n": 5,
            "max_tokens": 256,
            "system_prompt": None,
        }
        chosen = await client.post(
            "/api/v1/rag/evaluations",
            json={
                **base,
                "inference_session_id": chat,
                "generation": {"context_top_n": 0, "max_tokens": 64, "system_prompt": "Kisa."},
            },
            headers=team["contributor"],
        )
        assert chosen.status_code == 201, chosen.text
        # 0: closed-book baseline; not silently turned into 5.
        assert chosen.json()["generation_json"] == {
            "context_top_n": 0,
            "max_tokens": 64,
            "system_prompt": "Kisa.",
        }

        cases = [
            (
                {"inference_session_id": chat, "generation": {"context_top_n": 6}},
                422,
                "invalid_context_top_n",
            ),
            ({"inference_session_id": pooling}, 409, "inference_wrong_engine"),
            ({"inference_session_id": starting}, 409, "inference_not_ready"),
            ({"inference_session_id": foreign}, 422, "target_project_mismatch"),
            ({"inference_session_id": str(uuid.uuid4())}, 404, "inference_session_not_found"),
        ]
        for extra, status, code in cases:
            response = await client.post(
                "/api/v1/rag/evaluations", json={**base, **extra}, headers=team["contributor"]
            )
            assert response.status_code == status, (extra, response.text)
            assert response.json()["code"] == code
        assert sorted(await _evaluation_ids(built["index_id"])) == sorted(
            [default.json()["id"], chosen.json()["id"]]
        )
        assert [call[1] for call in queued] == [(default.json()["id"],), (chosen.json()["id"],)]
    finally:
        await _stop_sessions([chat, pooling, starting, foreign])


# --- GET /rag/evaluations ------------------------------------------------------------


async def test_evaluations_are_listed_newest_first_without_the_per_query_dump(
    client: Any, admin_headers: dict[str, str]
) -> None:
    team = await _team(client, admin_headers)
    project_id = team["project_id"]
    built = await _corpus(project_id)
    start = datetime(2026, 2, 1, tzinfo=UTC)
    ids = [
        await _evaluation(
            project_id,
            built,
            results={"recall@5": [0.1, 0.2, 0.3][offset]},
            created_at=start + timedelta(minutes=offset),
        )
        for offset in range(3)
    ]
    foreign_project = await _project(client, admin_headers)
    foreign = await _evaluation(foreign_project, await _corpus(foreign_project))
    url = "/api/v1/rag/evaluations"

    listed = await client.get(url, params={"project_id": project_id}, headers=team["viewer"])
    assert listed.status_code == 200, listed.text
    rows = listed.json()
    assert [row["id"] for row in rows] == list(reversed(ids))
    assert foreign not in {row["id"] for row in rows}
    assert rows[0]["results_json"] == {"recall@5": 0.3}
    assert rows[0]["status"] == "completed"
    assert "per_query_json" not in rows[0]

    limited = await client.get(
        url, params={"project_id": project_id, "limit": 2}, headers=team["owner"]
    )
    assert [row["id"] for row in limited.json()] == [ids[2], ids[1]]
    outsider = await client.get(url, params={"project_id": project_id}, headers=team["outsider"])
    assert outsider.status_code == 403
    assert ids[0] not in outsider.text


# --- POST /rag/evaluations/compare --------------------------------------------------

BASELINE = {
    "evaluated_queries": 3.0,
    "recall@1": 0.5,
    "mrr@3": 0.4,
    "ndcg@3": 0.0,
    "yalniz_tabanda": 1.0,
    "bayrak": True,
    "answers": {"answer_rouge_l": 0.3, "answer_latency_ms_p50": 120.0},
}
CANDIDATE = {
    "evaluated_queries": 3.0,
    "recall@1": 0.75,
    "mrr@3": 0.3,
    "ndcg@3": 0.2,
    "yalniz_adayda": 0.9,
    "bayrak": False,
    "answers": {"answer_rouge_l": 0.45, "answer_latency_ms_p50": 90.0},
}


async def test_two_finished_evaluations_are_compared_on_the_metrics_both_have(
    client: Any, admin_headers: dict[str, str]
) -> None:
    team = await _team(client, admin_headers)
    project_id = team["project_id"]
    built = await _corpus(project_id)
    baseline = await _evaluation(project_id, built, results=BASELINE)
    candidate = await _evaluation(project_id, built, results=CANDIDATE)

    response = await client.post(
        "/api/v1/rag/evaluations/compare",
        json={"baseline_evaluation_id": baseline, "candidate_evaluation_id": candidate},
        headers=team["viewer"],
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["baseline"] == {"id": baseline, "metrics": BASELINE}
    assert body["candidate"] == {"id": candidate, "metrics": CANDIDATE}
    # Only numbers present in both; query count, flags and latency are left out.
    assert body["comparison"] == {
        "recall@1": {"baseline": 0.5, "candidate": 0.75, "delta": 0.25, "relative": 0.5},
        "mrr@3": {"baseline": 0.4, "candidate": 0.3, "delta": -0.1, "relative": -0.25},
        # When the baseline is zero the relative change is undefined; 0 is written.
        "ndcg@3": {"baseline": 0.0, "candidate": 0.2, "delta": 0.2, "relative": 0.0},
        "answer_rouge_l": {"baseline": 0.3, "candidate": 0.45, "delta": 0.15, "relative": 0.5},
    }


async def test_a_comparison_needs_finished_evaluations_of_one_query_set(
    client: Any, admin_headers: dict[str, str]
) -> None:
    team = await _team(client, admin_headers)
    project_id = team["project_id"]
    built = await _corpus(project_id)
    done = await _evaluation(project_id, built, results=BASELINE)
    running = await _evaluation(project_id, built, status="running")
    other_set = await _query_set(built["corpus_id"], "baska-kume")
    other = await _evaluation(project_id, built, results=CANDIDATE, query_set_id=other_set)
    url = "/api/v1/rag/evaluations/compare"

    async def compare(baseline: str, candidate: str, headers: dict[str, str]) -> Any:
        return await client.post(
            url,
            json={"baseline_evaluation_id": baseline, "candidate_evaluation_id": candidate},
            headers=headers,
        )

    unfinished = await compare(done, running, team["owner"])
    assert unfinished.status_code == 422
    assert unfinished.json()["code"] == "evaluation_not_completed"
    assert "running" in unfinished.json()["message"]
    mismatch = await compare(done, other, team["owner"])
    assert mismatch.status_code == 422 and mismatch.json()["code"] == "query_set_mismatch"
    missing = await compare(done, str(uuid.uuid4()), team["owner"])
    assert missing.status_code == 404


async def test_an_outsider_learns_nothing_about_evaluations_from_a_comparison(
    client: Any, admin_headers: dict[str, str]
) -> None:
    team = await _team(client, admin_headers)
    project_id = team["project_id"]
    built = await _corpus(project_id)
    done = await _evaluation(project_id, built, results=BASELINE)
    failed = await _evaluation(project_id, built, status="failed")
    outsider_project = await _project(client, team["outsider"])
    own_built = await _corpus(outsider_project)
    own = await _evaluation(outsider_project, own_built, results=CANDIDATE)
    url = "/api/v1/rag/evaluations/compare"

    for baseline, candidate in ((done, done), (own, done), (done, failed), (failed, own)):
        response = await client.post(
            url,
            json={"baseline_evaluation_id": baseline, "candidate_evaluation_id": candidate},
            headers=team["outsider"],
        )
        # Access is checked before status: "failed" or the metrics do not leak.
        assert response.status_code == 403, (baseline, candidate, response.text)
        assert "failed" not in response.text and "recall" not in response.text
    # They can compare two evaluations in their own project.
    second = await _evaluation(outsider_project, own_built, results=BASELINE)
    allowed = await client.post(
        url,
        json={"baseline_evaluation_id": second, "candidate_evaluation_id": own},
        headers=team["outsider"],
    )
    assert allowed.status_code == 200, allowed.text
