"""Chat with documents: live search in a RAG index (ADR-0016).

The query is embedded in an embedding session that serves the SAME model that
built the index (training/rag_index/serve_pooling.py; same library as the
index). Another model's vector cannot be compared with the index: the search
does not fail but returns meaningless results. So a non-matching session is
rejected.

Search paths are the same as in RAG evaluation (`services/rag.py`): exact
vector search, Postgres full-text search and hybrid with RRF. Optionally the
candidates are scored in a reranking session. Best measured setup (law
corpus, 1,392 questions): hybrid + bge-reranker-v2-m3, 30 candidates;
hit@1 0.879, hit@5 0.968.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.models.inference import InferenceSession
from app.models.model import BaseModelCatalog
from app.models.rag import RagChunk, RagCorpus, RagIndex
from app.services import inference, rag_answers
from app.services import rag as rag_service

TIMEOUT = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=30.0)


@dataclass(frozen=True)
class SearchHit:
    ordinal: int
    score: float
    text: str
    context: str | None
    source_row: int | None


def _ready_pooling(rows: list[InferenceSession], mode: str) -> list[InferenceSession]:
    return [
        row
        for row in rows
        if row.engine == inference.POOLING_ENGINE
        and row.status == inference.READY
        and (row.source_json or {}).get("pooling_mode") == mode
    ]


async def _index_hf_id(session: AsyncSession, index: RagIndex) -> str | None:
    if index.base_model_id is not None:
        base = await session.get(BaseModelCatalog, index.base_model_id)
        return base.hf_id if base is not None else None
    if index.model_version_id is None and not index.model_ref.startswith("model-version:"):
        return index.model_ref
    return None


def serves_index(record: InferenceSession, index: RagIndex, hf_id: str | None) -> bool:
    """Whether the session serves the model that built the index (version, catalog or Hub id)."""
    source = record.source_json or {}
    if index.model_version_id is not None:
        return str(record.model_version_id) == str(index.model_version_id)
    if index.base_model_id is not None and record.base_model_id == index.base_model_id:
        return True
    return bool(hf_id) and source.get("hf_id") == hf_id


async def embedding_session_for(
    session: AsyncSession,
    *,
    index: RagIndex,
    project_id: uuid.UUID,
    requested: uuid.UUID | None,
) -> InferenceSession:
    """Ready embedding session serving the index's model; otherwise 409 with the reason."""
    hf_id = await _index_hf_id(session, index)
    if requested is not None:
        record = await session.get(InferenceSession, requested)
        if record is None or record.project_id != project_id:
            raise NotFoundError("Embedding session not found.", code="inference_session_not_found")
        if not _ready_pooling([record], "embed"):
            raise ConflictError(
                "The selected session is not a ready embedding session.",
                code="rag_embedding_session_not_ready",
            )
        if not serves_index(record, index, hf_id):
            raise ConflictError(
                f"The selected session serves '{(record.source_json or {}).get('label')}'; "
                f"the index was built with '{index.model_ref}'. Another model's vectors are "
                "meaningless in this index.",
                code="rag_embedding_session_mismatch",
                detail={"index_model": index.model_ref},
            )
        return record
    rows = list(
        (
            await session.execute(
                select(InferenceSession)
                .where(
                    InferenceSession.project_id == project_id,
                    InferenceSession.status == inference.READY,
                )
                .order_by(InferenceSession.ready_at.desc())
            )
        ).scalars()
    )
    for record in _ready_pooling(rows, "embed"):
        if serves_index(record, index, hf_id):
            return record
    raise ConflictError(
        f"No ready embedding session serves this index's model ({index.model_ref}). "
        "Start a session with this model on the Sessions page.",
        code="rag_embedding_session_required",
        detail={
            "index_model": index.model_ref,
            "base_model_id": str(index.base_model_id) if index.base_model_id else None,
            "model_version_id": str(index.model_version_id) if index.model_version_id else None,
        },
    )


async def rerank_session_for(
    session: AsyncSession, *, project_id: uuid.UUID, requested: uuid.UUID | None
) -> InferenceSession:
    if requested is not None:
        record = await session.get(InferenceSession, requested)
        if record is None or record.project_id != project_id:
            raise NotFoundError("Reranking session not found.", code="inference_session_not_found")
        if not _ready_pooling([record], "rerank"):
            raise ConflictError(
                "The selected session is not a ready reranking session.",
                code="rag_rerank_session_not_ready",
            )
        return record
    rows = list(
        (
            await session.execute(
                select(InferenceSession)
                .where(
                    InferenceSession.project_id == project_id,
                    InferenceSession.status == inference.READY,
                )
                .order_by(InferenceSession.ready_at.desc())
            )
        ).scalars()
    )
    found = _ready_pooling(rows, "rerank")
    if not found:
        raise ConflictError(
            "There is no ready reranking session (e.g. bge-reranker-v2-m3). Start one on "
            "the Sessions page or turn reranking off.",
            code="rag_rerank_session_required",
        )
    return found[0]


async def _engine_post(record: InferenceSession, path: str, body: dict[str, Any]) -> dict[str, Any]:
    url = f"{inference.api_base_url(record)}{path}"
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            payload = {**body, "model": record.served_model_name}
            try:
                response = await client.post(url, json=payload)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                # Live (2026-10-04, Mac): once in 900 searches the connection could not be
                # opened within 10 s although the engine was healthy. The request was not
                # sent yet and embedding / scoring has no side effects; retried once.
                response = await client.post(url, json=payload)
    except httpx.HTTPError as exc:
        raise ConflictError(
            f"Could not reach the engine of session '{record.name}'; the session may have stopped.",
            code="inference_unreachable",
            detail={"error": type(exc).__name__},
        ) from exc
    if response.status_code != 200:
        raise ConflictError(
            f"Session '{record.name}' rejected the request: HTTP {response.status_code}.",
            code="inference_request_failed",
            detail={"status": response.status_code, "body": response.text[:300]},
        )
    data: dict[str, Any] = response.json()
    return data


async def embed_query(record: InferenceSession, index: RagIndex, query: str) -> list[float]:
    """With the index's query prefix and normalization (same rule as indexing)."""
    prefix = str((index.embedding_info or {}).get("query_prefix") or "")
    data = await _engine_post(
        record, "/v1/embeddings", {"input": [f"{prefix}{query}"], "normalize": index.normalized}
    )
    vector = ((data.get("data") or [{}])[0]).get("embedding")
    if not isinstance(vector, list) or not vector:
        raise ConflictError(
            "The embedding session returned no vector.", code="inference_request_failed"
        )
    if index.dimensions and len(vector) != index.dimensions:
        raise ConflictError(
            f"Embedding dimension is {len(vector)} but the index has {index.dimensions}: "
            "the session does not serve the model that built the index.",
            code="rag_embedding_session_mismatch",
            detail={"session_dim": len(vector), "index_dim": index.dimensions},
        )
    return [float(v) for v in vector]


async def search(
    session: AsyncSession,
    *,
    index_id: uuid.UUID,
    project_id: uuid.UUID,
    query: str,
    top_k: int,
    retrieval_mode: str,
    embedding_session_id: uuid.UUID | None,
    rerank: bool,
    rerank_session_id: uuid.UUID | None,
    rerank_top_n: int,
) -> dict[str, Any]:
    started = time.monotonic()
    index = await session.get(RagIndex, index_id)
    if index is None:
        raise NotFoundError("Index not found.", code="rag_index_not_found")
    corpus = await session.get(RagCorpus, index.corpus_id)
    if corpus is None or corpus.project_id != project_id:
        raise NotFoundError("Index not found.", code="rag_index_not_found")
    if index.status != "ready":
        raise ValidationError(
            f"The index is '{index.status}'; it must be ready to be searched.",
            code="rag_index_not_ready",
        )

    window = max(top_k, rerank_top_n) if rerank else top_k
    embedder: InferenceSession | None = None
    if retrieval_mode in ("vector", "hybrid"):
        embedder = await embedding_session_for(
            session, index=index, project_id=project_id, requested=embedding_session_id
        )
    reranker = (
        await rerank_session_for(session, project_id=project_id, requested=rerank_session_id)
        if rerank
        else None
    )

    if retrieval_mode == "keyword":
        ranked = await rag_service.keyword_search(
            session, corpus_id=corpus.id, query=query, top_k=window
        )
    else:
        assert embedder is not None
        vector = await embed_query(embedder, index, query)
        if retrieval_mode == "vector":
            ranked = await rag_service.search(
                session, index_id=index.id, query_vector=vector, top_k=window
            )
        else:
            ranked = await rag_service.hybrid_search(
                session,
                index_id=index.id,
                corpus_id=corpus.id,
                query_vector=vector,
                query_text=query,
                top_k=window,
            )

    ordinals = [ordinal for ordinal, _ in ranked]
    rows = {
        int(row.ordinal): row
        for row in (
            await session.execute(
                select(RagChunk).where(
                    RagChunk.corpus_id == corpus.id, RagChunk.ordinal.in_(ordinals or [-1])
                )
            )
        ).scalars()
    }
    scored = [(ordinal, score) for ordinal, score in ranked if ordinal in rows]
    if reranker is not None and scored:
        result = await _engine_post(
            reranker,
            "/v1/rerank",
            {"query": query, "documents": [rows[o].text for o, _ in scored]},
        )
        order = [
            (scored[int(item["index"])][0], round(float(item["relevance_score"]), 6))
            for item in result.get("results") or []
            if 0 <= int(item.get("index", -1)) < len(scored)
        ]
        scored = order
    hits = [
        SearchHit(
            ordinal=ordinal,
            score=score,
            text=rows[ordinal].text,
            context=rows[ordinal].context,
            source_row=rows[ordinal].source_row,
        )
        for ordinal, score in scored[:top_k]
    ]
    # The prompt comes from the SAME function as in end-to-end evaluation: behaviour
    # seen in chat is the same as the measured behaviour.
    messages = rag_answers.build_messages(query, [hit.text for hit in hits], None)
    return {
        "hits": [hit.__dict__ for hit in hits],
        "prompt": {"system": messages[0]["content"], "user": messages[1]["content"]},
        "retrieval_mode": retrieval_mode,
        "reranked": reranker is not None,
        "embedding_session_id": str(embedder.id) if embedder else None,
        "rerank_session_id": str(reranker.id) if reranker else None,
        "index_id": str(index.id),
        "corpus_id": str(corpus.id),
        "latency_ms": round((time.monotonic() - started) * 1000, 1),
    }
