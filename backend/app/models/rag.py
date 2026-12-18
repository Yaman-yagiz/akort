"""Retrieval evaluation data model (ADR-0012).

The platform trains both retrieval components (bi-encoder and cross-encoder)
but could not measure whether the trained model REALLY retrieves better.
This module closes that gap.

Out of scope: chat, generation, a live query service. The contract
§18 leaves serving out; this is an EVALUATION path.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin

# The largest supported embedding size. The pgvector column needs a fixed size;
# vectors of smaller models are ZERO-PADDED to this size (cosine is preserved
# exactly, see `services.rag.pad_vector`) and the `dimensions` field carries
# the real size. Comparison is always made between the vectors of a SINGLE index,
# that is, of the same model.
MAX_EMBEDDING_DIM = 1536


class RagCorpus(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Document set on which retrieval is measured."""

    __tablename__ = "rag_corpora"
    __table_args__ = (UniqueConstraint("project_id", "name", name="uq_rag_corpora_project_id"),)

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    # The corpus is derived from a dataset version: provenance stays traceable.
    source_dataset_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("dataset_versions.id", ondelete="SET NULL")
    )
    text_field: Mapped[str] = mapped_column(String(80), nullable=False, default="text")
    chunk_size: Mapped[int] = mapped_column(Integer, nullable=False, default=512)
    chunk_overlap: Mapped[int] = mapped_column(Integer, nullable=False, default=64)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # Parent context to add to each chunk. If empty and False, behaviour does not change.
    context_fields: Mapped[list[Any]] = mapped_column(default=list)
    context_from_heading: Mapped[bool] = mapped_column(nullable=False, default=False)
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )

    chunks: Mapped[list[RagChunk]] = relationship(
        back_populates="corpus", cascade="all, delete-orphan"
    )


class RagChunk(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """A single chunk of the corpus. The text is here, the vector in `RagEmbedding`."""

    __tablename__ = "rag_chunks"
    __table_args__ = (
        UniqueConstraint("corpus_id", "ordinal", name="uq_rag_chunks_corpus_id"),
        Index("ix_rag_chunks_corpus_id_ordinal", "corpus_id", "ordinal"),
    )

    corpus_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("rag_corpora.id", ondelete="CASCADE"), index=True
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    # Which source row it came from: to trace a result back to the document.
    source_row: Mapped[int | None] = mapped_column(Integer)
    token_estimate: Mapped[int | None] = mapped_column(Integer)
    # `text` = context + body (what goes to embedding). `context` is kept separately
    # so the UI can mark the added part.
    context: Mapped[str | None] = mapped_column(Text)
    meta_json: Mapped[dict[str, Any]] = mapped_column(default=dict)

    corpus: Mapped[RagCorpus] = relationship(back_populates="chunks")


class RagIndex(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """The embedding set of a corpus produced with a SPECIFIC model.

    The same corpus can be indexed with more than one model; that is the
    whole point of the comparison.
    """

    __tablename__ = "rag_indexes"
    __table_args__ = (UniqueConstraint("corpus_id", "label", name="uq_rag_indexes_corpus_id"),)

    corpus_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("rag_corpora.id", ondelete="CASCADE"), index=True
    )
    # Name given by the user: such as "base model", "v3 fine-tuned".
    label: Mapped[str] = mapped_column(String(120), nullable=False)
    # Either a base model from the catalog or a version produced on the platform.
    base_model_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("base_models.id", ondelete="SET NULL")
    )
    model_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("model_versions.id", ondelete="SET NULL")
    )
    model_ref: Mapped[str] = mapped_column(String(300), nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    normalized: Mapped[bool] = mapped_column(nullable=False, default=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    embedded_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_message: Mapped[str | None] = mapped_column(Text)
    # Last lines of the container's raw output. RAG jobs do not report events
    # (see RunSpec.reports_events); what the container says stays only
    # here - on both successful and failed runs.
    container_log: Mapped[str | None] = mapped_column(Text)
    # HOW the vectors were produced (migration 0018): the prefix policy applied
    # (e5 "passage: "/"query: ") and the number of chunks TRUNCATED for exceeding
    # the model's maximum sequence length. Empty dict = not measured (index
    # built before this version).
    embedding_info: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # Cancel request for a running indexing (migration 0033).
    cancel_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Device the container reported: `cuda` / `cpu`. Empty = unknown (old record).
    device: Mapped[str | None] = mapped_column(String(8))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )

    # Measurements shown at the top level of the API response (`IndexOut`). Values
    # are read from `embedding_info`; None if not measured.
    @property
    def prefix_policy(self) -> str | None:
        value = (self.embedding_info or {}).get("prefix_policy")
        return str(value) if value is not None else None

    @property
    def max_seq_length(self) -> int | None:
        value = (self.embedding_info or {}).get("max_seq_length")
        return int(value) if value is not None else None

    @property
    def truncated_chunk_count(self) -> int | None:
        value = (self.embedding_info or {}).get("truncated_chunk_count")
        return int(value) if value is not None else None

    @property
    def truncated_ratio(self) -> float | None:
        value = (self.embedding_info or {}).get("truncated_ratio")
        return float(value) if value is not None else None


class RagEmbedding(UUIDPrimaryKeyMixin, Base):
    """The vector of a single chunk in a single index."""

    __tablename__ = "rag_embeddings"
    __table_args__ = (UniqueConstraint("index_id", "chunk_id", name="uq_rag_embeddings_index_id"),)

    index_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("rag_indexes.id", ondelete="CASCADE"), index=True
    )
    chunk_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("rag_chunks.id", ondelete="CASCADE"), index=True
    )
    embedding: Mapped[Any] = mapped_column(Vector(MAX_EMBEDDING_DIM), nullable=False)


class RagQuerySet(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Set of queries and expected results (gold set)."""

    __tablename__ = "rag_query_sets"
    __table_args__ = (UniqueConstraint("corpus_id", "name", name="uq_rag_query_sets_corpus_id"),)

    corpus_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("rag_corpora.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    query_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # [{"query": str, "relevant_chunk_ordinals": [int], "note": str|null}]
    queries_json: Mapped[list[Any]] = mapped_column(default=list)
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )


class RagEvaluation(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Retrieval quality measured on one index + one query set."""

    __tablename__ = "rag_evaluations"

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    index_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("rag_indexes.id", ondelete="CASCADE"), index=True
    )
    query_set_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("rag_query_sets.id", ondelete="CASCADE"), index=True
    )
    # If reranking was applied, with which model: the reranker's CONTRIBUTION is
    # measured separately, because whether its cost is really worth it must be
    # answered with a number.
    reranker_model_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("model_versions.id", ondelete="SET NULL")
    )
    reranker_model_ref: Mapped[str | None] = mapped_column(String(300))
    top_k: Mapped[int] = mapped_column(Integer, nullable=False, default=10)
    # vector | keyword | hybrid. If the search strategy it was measured with is
    # not recorded, two evaluations cannot be compared.
    retrieval_mode: Mapped[str] = mapped_column(String(16), nullable=False, default="vector")
    rerank_top_n: Mapped[int | None] = mapped_column(Integer)
    # End-to-end measurement: an inference session generates an ANSWER from the
    # retrieved chunks. Empty: only retrieval is measured.
    inference_session_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("inference_sessions.id", ondelete="SET NULL")
    )
    generation_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued")
    results_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    per_query_json: Mapped[list[Any]] = mapped_column(default=list)
    error_message: Mapped[str | None] = mapped_column(Text)
    # Last lines of the container's raw output. RAG jobs do not report events
    # (see RunSpec.reports_events); what the container says stays only
    # here - on both successful and failed runs.
    container_log: Mapped[str | None] = mapped_column(Text)
    cancel_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    device: Mapped[str | None] = mapped_column(String(8))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
