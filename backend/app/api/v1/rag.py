"""Retrieval evaluation API (ADR-0012).

The question it answers: "Does the embedding model I fine-tuned really retrieve
better?" There is NO chat or generation endpoint; the platform does not serve.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from fastapi import APIRouter, Query, Request
from sqlalchemy import func, select
from sqlalchemy.orm import defer

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    assert_dataset_version_in_project,
    assert_same_project,
    client_ip,
    get_project_for_user,
    model_version_project_id,
)
from app.core.config import settings
from app.core.errors import NotFoundError, ValidationError
from app.models.dataset import DatasetFile, DatasetVersion
from app.models.enums import DatasetFileRole
from app.models.model import BaseModelCatalog, ModelVersion
from app.models.rag import RagChunk, RagCorpus, RagEvaluation, RagIndex, RagQuerySet
from app.schemas.common import DeleteConfirmation, MessageResponse, Page
from app.schemas.rag import (
    ChunkOut,
    ChunkPreviewOut,
    ChunkPreviewRequest,
    ComparisonRequest,
    CorpusCreate,
    CorpusOut,
    EvaluationCreate,
    EvaluationDetail,
    EvaluationOut,
    GenerationConfig,
    GroundingOut,
    GroundingRequest,
    IndexCreate,
    IndexOut,
    QuerySetBuildOut,
    QuerySetCreate,
    QuerySetFromDataset,
    QuerySetOut,
    RagSearchOut,
    RagSearchRequest,
)
from app.services import rag as service
from app.services import rag_query_sets, storage
from app.services.audit import AuditAction, record_audit
from app.services.dataset_validation import split_jsonl_lines
from app.services.queue import enqueue

router = APIRouter(prefix="/rag", tags=["rag"])


# Hugging Face repo id: `name` or `owner/name`. Each part starts with a letter or
# digit; only letters, digits, `.`, `_`, `-`. An absolute/relative file path
# (starting with `/`, `~`, `.`, `..`, a backslash, more than two parts) and
def _hub_model_ref(value: str | None, *, field: str) -> str | None:
    """Validate a free-form model reference (BUG-rag-16); the rule is in one place.

    The worker passes this string to `SentenceTransformer`/`CrossEncoder`; these
    try a LOCAL path first. When a host path was accepted, every directory the
    worker can read (including other projects' checkpoints) could be loaded from
    outside the project boundary. If a local model is needed, an admin adds it to
    the catalog (`local_path`) and it is chosen with `base_model_id`.
    """
    if value is None or not value.strip():
        return None
    service.validate_model_ref(value, field_name=field)
    return value


# --- Corpus ------------------------------------------------------------------


async def _load_version_rows(
    session: Any, dataset_version_id: uuid.UUID
) -> tuple[DatasetVersion, list[dict]]:
    """Read the JSONL rows of a validated version.

    Both corpus creation and the chunking preview see the same rows; they go
    through a single code path so that the preview does not drift from the real
    result. Media assets and the manifest are skipped.
    """
    version = (
        await session.execute(select(DatasetVersion).where(DatasetVersion.id == dataset_version_id))
    ).scalar_one_or_none()
    if version is None:
        raise NotFoundError("Dataset version not found.")
    if version.status != "ready":
        raise ValidationError(
            "A corpus can be created only from a validated (ready) version.",
            code="version_not_ready",
        )

    files = list(
        (
            await session.execute(
                select(DatasetFile).where(
                    DatasetFile.dataset_version_id == version.id,
                    DatasetFile.role != str(DatasetFileRole.MANIFEST),
                    DatasetFile.role != str(DatasetFileRole.ASSET),
                )
            )
        ).scalars()
    )
    rows: list[dict] = []
    for file_row in files:
        content = await storage.get_bytes(settings.s3_bucket_datasets, file_row.s3_key)
        for line in split_jsonl_lines(content.decode("utf-8")):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return version, rows


@router.post(
    "/chunk-preview",
    response_model=ChunkPreviewOut,
    summary="Try chunking settings without creating a corpus",
    # Read only (writes no record): a viewer can also try it in their own project.
    dependencies=[Allow("project:read")],
)
async def chunk_preview(
    payload: ChunkPreviewRequest, session: DbSession, user: CurrentUser
) -> ChunkPreviewOut:
    """Show what the settings would produce; NOTHING IS SAVED.

    Chunking is a decision that cannot be undone (embeddings are produced from
    the corpus, evaluation is tied to it). Trying the settings here first also
    prevents building an empty corpus with the wrong `text_field`.
    """
    await get_project_for_user(session, payload.project_id, user)
    # The version must belong to this project (BUG-rag-11): otherwise the text of an
    # inaccessible project was returned in the preview.
    await assert_dataset_version_in_project(
        session, user, project_id=payload.project_id, version_id=payload.dataset_version_id
    )
    _, rows = await _load_version_rows(session, payload.dataset_version_id)
    return ChunkPreviewOut.model_validate(
        service.preview_chunks(
            rows,
            text_field=payload.text_field,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
            sample_rows=payload.sample_rows,
            preview_chunks=payload.preview_chunks,
            context_fields=payload.context_fields,
            context_from_heading=payload.context_from_heading,
        )
    )


@router.post(
    "/corpora",
    response_model=CorpusOut,
    status_code=201,
    summary="Create a corpus",
    dependencies=[Allow("rag:run")],
)
async def create_corpus(
    payload: CorpusCreate, request: Request, session: DbSession, user: CurrentUser
) -> CorpusOut:
    await get_project_for_user(session, payload.project_id, user)
    await assert_dataset_version_in_project(
        session, user, project_id=payload.project_id, version_id=payload.dataset_version_id
    )

    version, rows = await _load_version_rows(session, payload.dataset_version_id)

    corpus = await service.create_corpus(
        session,
        project_id=payload.project_id,
        name=payload.name,
        description=payload.description,
        rows=rows,
        text_field=payload.text_field,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
        context_fields=payload.context_fields,
        context_from_heading=payload.context_from_heading,
        source_dataset_version_id=version.id,
        user_id=user.id,
    )
    await record_audit(
        session,
        action=AuditAction.RAG_CORPUS_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="rag_corpus",
        object_id=corpus.id,
        project_id=payload.project_id,
        ip=client_ip(request),
        detail={"chunks": corpus.chunk_count, "text_field": payload.text_field},
    )
    return CorpusOut.model_validate(corpus)


@router.get(
    "/corpora",
    response_model=Page[CorpusOut],
    summary="List corpora",
    dependencies=[Allow("project:read")],
)
async def list_corpora(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID = Query(),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Page[CorpusOut]:
    await get_project_for_user(session, project_id, user)
    total = int(
        (
            await session.execute(
                select(func.count(RagCorpus.id)).where(RagCorpus.project_id == project_id)
            )
        ).scalar_one()
    )
    rows = list(
        (
            await session.execute(
                select(RagCorpus)
                .where(RagCorpus.project_id == project_id)
                .order_by(RagCorpus.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
        ).scalars()
    )
    return Page(
        items=[CorpusOut.model_validate(row) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/corpora/{corpus_id}",
    response_model=CorpusOut,
    summary="Corpus detail",
    dependencies=[Allow("project:read")],
)
async def get_corpus(corpus_id: uuid.UUID, session: DbSession, user: CurrentUser) -> CorpusOut:
    corpus = await service.get_corpus(session, corpus_id)
    await get_project_for_user(session, corpus.project_id, user)
    return CorpusOut.model_validate(corpus)


@router.get(
    "/corpora/{corpus_id}/chunks",
    response_model=list[ChunkOut],
    summary="Preview chunks",
    dependencies=[Allow("project:read")],
)
async def list_chunks(
    corpus_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    ordinals: list[int] | None = Query(
        default=None,
        description="Only the chunks at these positions. The evaluation breakdown uses "
        "it to show the TEXT of the retrieved and relevant chunks.",
    ),
) -> list[ChunkOut]:
    corpus = await service.get_corpus(session, corpus_id)
    await get_project_for_user(session, corpus.project_id, user)
    stmt = select(RagChunk).where(RagChunk.corpus_id == corpus_id)
    if ordinals:
        # When specific ordinals are requested, pagination is meaningless: the
        # requested set is already bounded and is returned in full.
        stmt = stmt.where(RagChunk.ordinal.in_(ordinals[:200]))
    else:
        stmt = stmt.limit(limit).offset(offset)
    rows = list((await session.execute(stmt.order_by(RagChunk.ordinal))).scalars())
    return [ChunkOut.model_validate(row) for row in rows]


# --- Index -------------------------------------------------------------------


@router.post(
    "/corpora/{corpus_id}/indexes",
    response_model=IndexOut,
    status_code=201,
    summary="Create an index and queue it",
    dependencies=[Allow("rag:run")],
)
async def create_index(
    corpus_id: uuid.UUID,
    payload: IndexCreate,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> IndexOut:
    # Input validation BEFORE the record lookup: a free-form `model_ref` may ONLY
    # be a Hugging Face id (BUG-rag-16: a host file path was accepted too). The
    # model can also come from the catalog or a registered version.
    model_ref = _hub_model_ref(payload.model_ref, field="model_ref")
    corpus = await service.get_corpus(session, corpus_id)
    await get_project_for_user(session, corpus.project_id, user)
    if payload.base_model_id is not None:
        base = (
            await session.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.id == payload.base_model_id)
            )
        ).scalar_one_or_none()
        if base is None:
            raise NotFoundError("Base model not found.")
        if base.weights_format == "gguf":
            # Embeddings are produced with `sentence-transformers`; only llama.cpp opens GGUF.
            raise ValidationError(
                f"'{base.display_name}' is a GGUF model; for an index, choose an embedding "
                "model with a Hugging Face folder (safetensors).",
                code="gguf_not_embeddable",
            )
        model_ref = base.hf_id or base.local_path
    elif payload.model_version_id is not None:
        version = (
            await session.execute(
                select(ModelVersion).where(ModelVersion.id == payload.model_version_id)
            )
        ).scalar_one_or_none()
        if version is None:
            raise NotFoundError("Model version not found.")
        # The version must be in the corpus's project (BUG-rag-9).
        await assert_same_project(
            session,
            user,
            project_id=corpus.project_id,
            ref_project_id=await model_version_project_id(session, version.id),
            code="model_version_project_mismatch",
            message="The model version does not belong to this project.",
        )
        if version.is_mock:
            raise ValidationError(
                "DEMO (mock) versions cannot be indexed.", code="mock_version_not_allowed"
            )
        # Weights and template are checked BEFORE queueing (BUG-rag-8).
        await service.model_version_weights(session, version.id, purpose="embed")
        model_ref = f"{service.MODEL_VERSION_REF_PREFIX}{version.id}"
    if not model_ref:
        raise ValidationError(
            "One of base_model_id, model_version_id or model_ref must be given.",
            code="model_reference_required",
        )
    # With network egress off, the index is not queued if the hub model is not cached.
    # A model version's weights come from the object store; the gate does not apply.
    if service.model_version_id_from_ref(model_ref) is None:
        from app.services import egress_gate

        local = base.local_path if payload.base_model_id is not None and base else None
        hub = None if local else model_ref
        await egress_gate.assert_models_available_offline([(hub, local)], purpose="rag_index")

    index = await service.create_index(
        session,
        corpus_id=corpus_id,
        label=payload.label,
        model_ref=model_ref,
        # The real dimension is read from the model during indexing; a placeholder is
        # written here and the worker updates it.
        dimensions=384,
        base_model_id=payload.base_model_id,
        model_version_id=payload.model_version_id,
        normalized=payload.normalized,
        user_id=user.id,
    )
    # Starts the embedding container: there if the GPU lane is free (gets the GPU),
    # on Spark in the same single lane as training (services/rag.rag_queue).
    queue, lane_reason = await service.rag_queue(session)
    await session.commit()
    await enqueue("build_rag_index", str(index.id), queue=queue)
    await record_audit(
        session,
        action=AuditAction.RAG_INDEX_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="rag_index",
        object_id=index.id,
        project_id=corpus.project_id,
        ip=client_ip(request),
        detail={
            "model_ref": model_ref,
            "label": payload.label,
            "queue": queue,
            "lane_reason": lane_reason,
        },
    )
    return IndexOut.model_validate(index)


@router.post(
    "/indexes/{index_id}/cancel",
    response_model=MessageResponse,
    summary="Cancel indexing",
    dependencies=[Allow("rag:run", archived_ok=True)],
)
async def cancel_index(
    index_id: uuid.UUID, request: Request, session: DbSession, user: CurrentUser
) -> MessageResponse:
    index = await session.get(RagIndex, index_id)
    if index is None:
        raise NotFoundError("Index not found.")
    corpus = await service.get_corpus(session, index.corpus_id)
    await get_project_for_user(session, corpus.project_id, user)
    running = service.request_index_cancel(index)
    await record_audit(
        session,
        action=AuditAction.RAG_INDEX_CANCEL,
        user_id=user.id,
        actor_email=user.email,
        object_type="rag_index",
        object_id=index.id,
        project_id=corpus.project_id,
        ip=client_ip(request),
        detail={"label": index.label, "was_running": running},
    )
    await session.commit()
    if running:
        return MessageResponse(
            message=(
                "Cancel request received; the running container is being stopped "
                "and no vectors will be written."
            )
        )
    return MessageResponse(message="The queued indexing was cancelled.")


@router.get(
    "/corpora/{corpus_id}/indexes",
    response_model=list[IndexOut],
    summary="List indexes",
    dependencies=[Allow("project:read")],
)
async def list_indexes(
    corpus_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> list[IndexOut]:
    corpus = await service.get_corpus(session, corpus_id)
    await get_project_for_user(session, corpus.project_id, user)
    rows = list(
        (
            await session.execute(
                select(RagIndex)
                .where(RagIndex.corpus_id == corpus_id)
                .order_by(RagIndex.created_at)
            )
        ).scalars()
    )
    return [IndexOut.model_validate(row) for row in rows]


# --- Query set ---------------------------------------------------------------


@router.post(
    "/corpora/{corpus_id}/query-sets",
    response_model=QuerySetOut,
    status_code=201,
    summary="Create a query set",
    dependencies=[Allow("rag:run")],
)
async def create_query_set(
    corpus_id: uuid.UUID,
    payload: QuerySetCreate,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> QuerySetOut:
    corpus = await service.get_corpus(session, corpus_id)
    await get_project_for_user(session, corpus.project_id, user)
    query_set = await service.create_query_set(
        session,
        corpus_id=corpus_id,
        name=payload.name,
        description=payload.description,
        queries=[entry.model_dump() for entry in payload.queries],
        user_id=user.id,
    )
    await record_audit(
        session,
        action=AuditAction.RAG_QUERY_SET_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="rag_query_set",
        object_id=query_set.id,
        project_id=corpus.project_id,
        ip=client_ip(request),
        detail={"source": "manual", "queries": query_set.query_count},
    )
    return QuerySetOut.model_validate(query_set)


@router.post(
    "/indexes/{index_id}/search",
    response_model=RagSearchOut,
    summary="Chat with documents: live search in the index",
    dependencies=[Allow("rag:run")],
)
async def search_index(
    index_id: uuid.UUID,
    payload: RagSearchRequest,
    session: DbSession,
    user: CurrentUser,
) -> RagSearchOut:
    """The query is embedded in the embedding session serving the model that built the
    index; candidates are reranked if requested. For development (ADR-0016)."""
    from app.services import rag_search

    index = await session.get(RagIndex, index_id)
    if index is None:
        raise NotFoundError("Index not found.", code="rag_index_not_found")
    corpus = await service.get_corpus(session, index.corpus_id)
    await get_project_for_user(session, corpus.project_id, user)
    result = await rag_search.search(
        session,
        index_id=index_id,
        project_id=corpus.project_id,
        query=payload.query,
        top_k=payload.top_k,
        retrieval_mode=payload.retrieval_mode,
        embedding_session_id=payload.embedding_session_id,
        rerank=payload.rerank,
        rerank_session_id=payload.rerank_session_id,
        rerank_top_n=payload.rerank_top_n,
    )
    return RagSearchOut.model_validate(result)


@router.post(
    "/grounding",
    response_model=GroundingOut,
    summary="Is the answer grounded in the chunks (word support, numbers not in the source)",
    dependencies=[Allow("rag:run")],
)
async def check_grounding(payload: GroundingRequest, user: CurrentUser) -> GroundingOut:
    """Stateless: chat with documents checks every RAG answer with this.

    The end-to-end evaluation uses the same function (rag_runner); the indicator
    seen in chat is the same as the measured indicator.
    """
    from app.services import rag_grounding

    del user
    return GroundingOut.model_validate(rag_grounding.grounding(payload.answer, payload.contexts))


@router.post(
    "/corpora/{corpus_id}/query-sets/from-dataset",
    response_model=QuerySetBuildOut,
    status_code=201,
    summary="Create a query set from the columns of a dataset",
    dependencies=[Allow("rag:run")],
)
async def create_query_set_from_dataset(
    corpus_id: uuid.UUID,
    payload: QuerySetFromDataset,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> QuerySetBuildOut:
    """The relevant chunks of each question are the chunks of its source text in the corpus.

    Preparing relevance labels by hand is the most laborious step of RAG; QA
    datasets often also carry the text the question was generated from (legal:
    `context`).
    """
    from app.services.datasets import iter_rows_with_split

    corpus = await service.get_corpus(session, corpus_id)
    await get_project_for_user(session, corpus.project_id, user)
    await assert_dataset_version_in_project(
        session, user, project_id=corpus.project_id, version_id=payload.dataset_version_id
    )
    if corpus.source_dataset_version_id is None:
        raise ValidationError(
            "The corpus has no source version; relevance cannot be matched to the source text.",
            code="corpus_source_missing",
        )
    query_version, _ = await _load_version_rows(session, payload.dataset_version_id)
    _, corpus_rows = await _load_version_rows(session, corpus.source_dataset_version_id)
    chunks = [
        rag_query_sets.CorpusChunkRef(ordinal, source_row, text, context)
        for ordinal, source_row, text, context in (
            await session.execute(
                select(RagChunk.ordinal, RagChunk.source_row, RagChunk.text, RagChunk.context)
                .where(RagChunk.corpus_id == corpus.id)
                .order_by(RagChunk.ordinal)
            )
        ).all()
    ]
    documents = rag_query_sets.document_ordinals(corpus_rows, chunks, text_field=corpus.text_field)

    rows: list[dict[str, Any]] = []
    stream = iter_rows_with_split(session, query_version)
    async for _file, _line, row, row_split in stream:
        if payload.split is None or row_split == payload.split:
            rows.append(row)
    queries, stats = rag_query_sets.build_queries(
        rows,
        documents,
        query_field=payload.query_field,
        source_field=payload.source_field,
        reference_field=payload.reference_field,
        limit=payload.limit,
        seed=payload.seed,
    )
    if not queries:
        raise ValidationError(
            "No row's source text matched a document in the corpus. Check that the source "
            "column holds the text the corpus was built from.",
            code="no_matching_queries",
            detail=stats.to_dict(),
        )
    query_set = await service.create_query_set(
        session,
        corpus_id=corpus_id,
        name=payload.name,
        description=payload.description,
        queries=queries,
        user_id=user.id,
    )
    await record_audit(
        session,
        action=AuditAction.RAG_QUERY_SET_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="rag_query_set",
        object_id=query_set.id,
        project_id=corpus.project_id,
        ip=client_ip(request),
        detail={
            "source": "dataset",
            "dataset_version_id": str(payload.dataset_version_id),
            "split": payload.split,
            **{k: v for k, v in stats.to_dict().items() if k != "unmatched_examples"},
        },
    )
    return QuerySetBuildOut(query_set=QuerySetOut.model_validate(query_set), stats=stats.to_dict())


@router.get(
    "/corpora/{corpus_id}/query-sets",
    response_model=list[QuerySetOut],
    summary="List query sets",
    dependencies=[Allow("project:read")],
)
async def list_query_sets(
    corpus_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> list[QuerySetOut]:
    corpus = await service.get_corpus(session, corpus_id)
    await get_project_for_user(session, corpus.project_id, user)
    rows = list(
        (
            await session.execute(
                select(RagQuerySet)
                .where(RagQuerySet.corpus_id == corpus_id)
                .order_by(RagQuerySet.created_at)
            )
        ).scalars()
    )
    return [QuerySetOut.model_validate(row) for row in rows]


# --- Evaluation --------------------------------------------------------------


@router.post(
    "/evaluations",
    response_model=EvaluationOut,
    status_code=201,
    summary="Start an evaluation",
    dependencies=[Allow("rag:run")],
)
async def create_evaluation(
    payload: EvaluationCreate,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> EvaluationOut:
    # Input validation BEFORE the record lookup (BUG-rag-16).
    reranker_ref = _hub_model_ref(payload.reranker_model_ref, field="reranker_model_ref")
    index = (
        await session.execute(select(RagIndex).where(RagIndex.id == payload.index_id))
    ).scalar_one_or_none()
    if index is None:
        raise NotFoundError("Index not found.")
    corpus = await service.get_corpus(session, index.corpus_id)
    await get_project_for_user(session, corpus.project_id, user)

    if payload.reranker_model_version_id is not None:
        version = (
            await session.execute(
                select(ModelVersion).where(ModelVersion.id == payload.reranker_model_version_id)
            )
        ).scalar_one_or_none()
        if version is None:
            raise NotFoundError("Reranker model version not found.")
        await assert_same_project(
            session,
            user,
            project_id=corpus.project_id,
            ref_project_id=await model_version_project_id(session, version.id),
            code="model_version_project_mismatch",
            message="The reranker model version does not belong to this project.",
        )
        await service.model_version_weights(session, version.id, purpose="rerank")
        reranker_ref = f"{service.MODEL_VERSION_REF_PREFIX}{version.id}"
    if reranker_ref and service.model_version_id_from_ref(reranker_ref) is None:
        from app.services import egress_gate

        await egress_gate.assert_models_available_offline(
            [(reranker_ref, None)], purpose="rag_reranker"
        )

    evaluation = await service.create_evaluation(
        session,
        project_id=corpus.project_id,
        index_id=payload.index_id,
        query_set_id=payload.query_set_id,
        top_k=payload.top_k,
        retrieval_mode=payload.retrieval_mode,
        rerank_top_n=payload.rerank_top_n,
        reranker_model_version_id=payload.reranker_model_version_id,
        reranker_model_ref=reranker_ref,
        user_id=user.id,
        inference_session_id=payload.inference_session_id,
        generation=(
            (payload.generation or GenerationConfig()).model_dump()
            if payload.inference_session_id
            else None
        ),
    )
    queue, lane_reason = await service.rag_queue(session)
    await session.commit()
    await enqueue("run_rag_evaluation", str(evaluation.id), queue=queue)
    await record_audit(
        session,
        action=AuditAction.RAG_EVALUATION_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="rag_evaluation",
        object_id=evaluation.id,
        project_id=corpus.project_id,
        ip=client_ip(request),
        detail={
            "top_k": payload.top_k,
            "reranker": reranker_ref,
            "queue": queue,
            "lane_reason": lane_reason,
        },
    )
    return EvaluationOut.model_validate(evaluation)


@router.post(
    "/evaluations/{evaluation_id}/cancel",
    response_model=MessageResponse,
    summary="Cancel a RAG evaluation",
    dependencies=[Allow("rag:run", archived_ok=True)],
)
async def cancel_evaluation(
    evaluation_id: uuid.UUID, request: Request, session: DbSession, user: CurrentUser
) -> MessageResponse:
    evaluation = await session.get(RagEvaluation, evaluation_id)
    if evaluation is None:
        raise NotFoundError("Evaluation not found.")
    await get_project_for_user(session, evaluation.project_id, user)
    running = service.request_evaluation_cancel(evaluation)
    await record_audit(
        session,
        action=AuditAction.RAG_EVALUATION_CANCEL,
        user_id=user.id,
        actor_email=user.email,
        object_type="rag_evaluation",
        object_id=evaluation.id,
        project_id=evaluation.project_id,
        ip=client_ip(request),
        detail={"was_running": running},
    )
    await session.commit()
    if running:
        return MessageResponse(
            message=(
                "Cancel request received; the running container is being stopped "
                "and no result will be written."
            )
        )
    return MessageResponse(message="The queued evaluation was cancelled.")


@router.get(
    "/evaluations",
    response_model=list[EvaluationOut],
    summary="List evaluations",
    dependencies=[Allow("project:read")],
)
async def list_evaluations(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID = Query(),
    limit: int = Query(default=50, ge=1, le=200),
) -> list[EvaluationOut]:
    await get_project_for_user(session, project_id, user)
    rows = list(
        (
            await session.execute(
                select(RagEvaluation)
                # The per-query breakdown (~50 KB/row at 1000 queries) is not in the list;
                # the screen polls this list every 4 s.
                .options(defer(RagEvaluation.per_query_json))
                .where(RagEvaluation.project_id == project_id)
                .order_by(RagEvaluation.created_at.desc())
                .limit(limit)
            )
        ).scalars()
    )
    return [EvaluationOut.model_validate(row) for row in rows]


@router.get(
    "/evaluations/{evaluation_id}",
    response_model=EvaluationDetail,
    summary="Evaluation detail",
    dependencies=[Allow("project:read")],
)
async def get_evaluation(
    evaluation_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> EvaluationDetail:
    evaluation = (
        await session.execute(select(RagEvaluation).where(RagEvaluation.id == evaluation_id))
    ).scalar_one_or_none()
    if evaluation is None:
        raise NotFoundError("Evaluation not found.")
    await get_project_for_user(session, evaluation.project_id, user)
    detail = EvaluationDetail.model_validate(evaluation)
    index = (
        await session.execute(select(RagIndex).where(RagIndex.id == evaluation.index_id))
    ).scalar_one_or_none()
    detail.corpus_id = index.corpus_id if index else None
    return detail


@router.post(
    "/evaluations/compare",
    summary="Compare two evaluations",
    dependencies=[Allow("project:read")],
)
async def compare(
    payload: ComparisonRequest, session: DbSession, user: CurrentUser
) -> dict[str, object]:
    """Put the base model and the fine-tuned model side by side.

    This is the whole point of this endpoint: the platform trains a retriever,
    and this is the only place that says whether it is really better.
    """
    evaluations = {}
    for role, identifier in (
        ("baseline", payload.baseline_evaluation_id),
        ("candidate", payload.candidate_evaluation_id),
    ):
        row = (
            await session.execute(select(RagEvaluation).where(RagEvaluation.id == identifier))
        ).scalar_one_or_none()
        if row is None:
            raise NotFoundError(f"Evaluation not found: {role}")
        # Project access is checked BEFORE the status (the response carries the results
        # of both). The status used to be read first: a non-member user saw 422 instead
        # of 403 for another project's unfinished evaluation, and the record's status
        # ("failed", "running") in the message.
        await get_project_for_user(session, row.project_id, user)
        if row.status != "completed":
            raise ValidationError(
                f"The '{role}' evaluation is not completed (status: {row.status}).",
                code="evaluation_not_completed",
            )
        evaluations[role] = row

    baseline, candidate = evaluations["baseline"], evaluations["candidate"]
    if baseline.query_set_id != candidate.query_set_id:
        raise ValidationError(
            "Both evaluations must use the same query set; otherwise the numbers "
            "are not comparable.",
            code="query_set_mismatch",
        )

    return {
        "baseline": {"id": str(baseline.id), "metrics": baseline.results_json},
        "candidate": {"id": str(candidate.id), "metrics": candidate.results_json},
        "comparison": service.compare_metrics(
            baseline.results_json or {}, candidate.results_json or {}
        ),
    }


@router.delete(
    "/corpora/{corpus_id}",
    response_model=MessageResponse,
    summary="Delete a corpus (requires name confirmation)",
    dependencies=[Allow("dataset:delete", archived_ok=True)],
)
async def delete_corpus(
    corpus_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> MessageResponse:
    """Permanently delete the corpus and EVERYTHING tied to it.

    This endpoint was the platform's most destructive delete and the least
    protected: archiving a project, archiving a dataset, archiving a model version
    and deleting a checkpoint require typing the name exactly, while here there was
    no confirmation at all. In the end-to-end test a corpus was deleted with the
    wrong `confirm_name` and 200 came back - because the field was never read.

    On top of that, the others ARCHIVE (can be undone), this one DELETES: chunks,
    indexes, embeddings and evaluations go with the cascade. An operation that
    cannot be undone needs MORE confirmation, not less.
    """
    corpus = await service.get_corpus(session, corpus_id)
    await get_project_for_user(session, corpus.project_id, user)
    if payload.confirm_name != corpus.name:
        raise ValidationError(
            "To confirm, you must type the corpus name exactly.",
            code="confirmation_mismatch",
            detail={"expected": corpus.name},
        )
    # So the user sees what was lost in the audit record, not after the fact.
    destroyed = await service.count_corpus_dependents(session, corpus_id)
    await service.purge_corpus_artifacts(session, corpus_id)
    await session.delete(corpus)
    await record_audit(
        session,
        action=AuditAction.RAG_CORPUS_DELETE,
        user_id=user.id,
        actor_email=user.email,
        object_type="rag_corpus",
        object_id=corpus_id,
        project_id=corpus.project_id,
        ip=client_ip(request),
        detail={"name": corpus.name, "destroyed": destroyed, "reason": payload.reason},
    )
    return MessageResponse(message="The corpus and all linked records were deleted.")
