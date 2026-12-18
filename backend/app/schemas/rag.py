"""Retrieval evaluation schema (ADR-0012)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

from app.schemas.failure import FailureOut, failure_out
from app.services.failure_text import RAG_EVALUATION, RAG_INDEX


class CorpusCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: uuid.UUID
    name: str = Field(min_length=2, max_length=160)
    description: str | None = Field(default=None, max_length=2000)
    dataset_version_id: uuid.UUID
    text_field: str = Field(default="text", max_length=80)
    chunk_size: int = Field(default=512, ge=64, le=4000)
    chunk_overlap: int = Field(default=64, ge=0, le=1000)
    # Parent context to add to each chunk. If left empty, behaviour does not change.
    context_fields: list[str] = Field(default_factory=list, max_length=5)
    # For datasets without a separate heading field: the first line of the document.
    context_from_heading: bool = False


class CorpusOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    description: str | None
    source_dataset_version_id: uuid.UUID | None
    text_field: str
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    context_fields: list[str] = Field(default_factory=list)
    context_from_heading: bool = False
    created_at: datetime


class ChunkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    ordinal: int
    # Text sent to embedding: context + body.
    text: str
    # The added parent context; None if absent.
    context: str | None = None
    source_row: int | None
    token_estimate: int | None


class ChunkPreviewRequest(BaseModel):
    """To try chunking settings WITHOUT CREATING a corpus."""

    model_config = ConfigDict(extra="forbid")

    project_id: uuid.UUID
    dataset_version_id: uuid.UUID
    text_field: str = Field(default="text", max_length=80)
    chunk_size: int = Field(default=512, ge=64, le=4000)
    chunk_overlap: int = Field(default=0, ge=0, le=1000)
    # Parent context to add to each chunk. If left empty, behaviour does not change.
    context_fields: list[str] = Field(default_factory=list, max_length=5)
    # For datasets without a separate heading field: the first line of the document.
    context_from_heading: bool = False
    sample_rows: int = Field(default=200, ge=1, le=2000)
    preview_chunks: int = Field(default=8, ge=1, le=50)


class PreviewWarning(BaseModel):
    """Preview warning: machine code + readable explanation."""

    code: str
    message: str


class ChunkPreviewOut(BaseModel):
    """Result of the settings. If sampling was done, this is stated EXPLICITLY."""

    total_rows: int
    sampled_rows: int
    # The REAL number of chunks produced from the sample.
    chunks_from_sample: int
    # Linear extrapolation to the whole dataset. Exact if sampled == total.
    estimated_total_chunks: int
    is_estimate: bool
    # Rows where `text_field` is missing or not text: if a wrong field name was
    # chosen, the corpus would silently stay empty.
    rows_missing_text_field: int
    # In how many consecutive chunks of the same document the overlap was really
    # applied (0-1). Boundaries between documents and the context prefix are not counted.
    overlap_effective_ratio: float = 0.0
    # Smallest overlap budget applied. It can be smaller than the requested
    # overlap when the context prefix narrows the chunk budget.
    effective_overlap_min: int = 0
    # Share of the context prefix in the chunk text. If high, embeddings converge.
    context_ratio: float = 0.0
    available_fields: list[str] = Field(default_factory=list)
    chunk_chars_min: int = 0
    chunk_chars_mean: float = 0.0
    chunk_chars_max: int = 0
    estimated_tokens_per_chunk: int = 0
    chunks: list[ChunkOut] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    # In the same order as `warnings`; a readable explanation of each code.
    warning_details: list[PreviewWarning] = Field(default_factory=list)


class IndexCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=120)
    base_model_id: uuid.UUID | None = None
    model_version_id: uuid.UUID | None = None
    model_ref: str | None = Field(
        default=None,
        max_length=300,
        description=(
            "Hugging Face repository ID ('org/model'). A file path or URL is not "
            "accepted. Derived from base_model_id or model_version_id when given."
        ),
    )
    normalized: bool = True


class IndexOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    corpus_id: uuid.UUID
    label: str
    model_ref: str
    dimensions: int
    normalized: bool
    status: str
    embedded_count: int
    error_message: str | None
    # Output of the embedding container. RAG jobs do not report events; what the
    # container says is kept nowhere else.
    container_log: str | None = None
    # How the vectors were produced: prefix policy, truncation measurement. Empty =
    # not measured (index built before this feature or not built yet).
    embedding_info: dict[str, Any] = Field(default_factory=dict)
    # Prefix policy applied: "e5" ("passage: "/"query: ") or "none".
    prefix_policy: str | None = None
    # The model's maximum sequence length (tokens) and the number of chunks TRUNCATED
    # for exceeding it. The end of a truncated chunk never gets into the embedding;
    # None = not measured.
    max_seq_length: int | None = None
    truncated_chunk_count: int | None = None
    truncated_ratio: float | None = None
    cancel_requested_at: datetime | None = None
    # Device the embedding ran on (`cuda` / `cpu`); None = unknown.
    device: str | None = None
    started_at: datetime | None
    finished_at: datetime | None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failure(self) -> FailureOut | None:
        """Code of the error summary and the SEPARATE raw output (`error_message` is unchanged)."""
        return failure_out(RAG_INDEX, self.error_message)


class QueryEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    relevant_chunk_ordinals: list[int] = Field(default_factory=list, max_length=200)
    note: str | None = Field(default=None, max_length=500)
    # End-to-end measurement: the answer the session generates is scored against this
    # (ROUGE-L, exact match). Empty: the answer is stored but not scored.
    reference_answer: str | None = Field(default=None, max_length=8000)


class QuerySetCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=2, max_length=160)
    description: str | None = Field(default=None, max_length=2000)
    queries: list[QueryEntry] = Field(min_length=1, max_length=2000)


class RagSearchRequest(BaseModel):
    """Chat with documents: live search in the index (ADR-0016)."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    # Without reranking, the best measured path is vector (legal corpus: hit@5 0.914,
    # hybrid 0.898); hybrid came first only with reranking (0.968).
    retrieval_mode: Literal["vector", "keyword", "hybrid"] = "vector"
    # Empty: a ready embedding session serving the index's model is chosen automatically.
    embedding_session_id: uuid.UUID | None = None
    rerank: bool = False
    rerank_session_id: uuid.UUID | None = None
    rerank_top_n: int = Field(default=30, ge=5, le=100)


class RagSearchHit(BaseModel):
    ordinal: int
    score: float
    text: str
    context: str | None = None
    source_row: int | None = None


class RagSearchPrompt(BaseModel):
    """End-to-end evaluation prompt: the default system prompt and the question with context."""

    system: str
    user: str


class RagSearchOut(BaseModel):
    hits: list[RagSearchHit]
    prompt: RagSearchPrompt
    retrieval_mode: str
    reranked: bool
    embedding_session_id: uuid.UUID | None = None
    rerank_session_id: uuid.UUID | None = None
    index_id: uuid.UUID
    corpus_id: uuid.UUID
    latency_ms: float


class QuerySetFromDataset(BaseModel):
    """Relevance labels are built from the question's SOURCE TEXT column
    (services/rag_query_sets.py)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=2, max_length=160)
    description: str | None = Field(default=None, max_length=2000)
    dataset_version_id: uuid.UUID
    # Empty: all splits. `test` should be chosen when measuring a fine-tuned model:
    # questions seen in training are answered from memory and the measurement is inflated.
    split: Literal["train", "validation", "test"] | None = "test"
    query_field: str = Field(min_length=1, max_length=80)
    # Column carrying the SAME text as the corpus source row (e.g. `context`).
    source_field: str = Field(min_length=1, max_length=80)
    reference_field: str | None = Field(default=None, max_length=80)
    limit: int = Field(default=2000, ge=1, le=2000)
    seed: int = 42


class QuerySetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    corpus_id: uuid.UUID
    name: str
    description: str | None
    query_count: int
    created_at: datetime


class QuerySetBuildOut(BaseModel):
    query_set: QuerySetOut
    # rows, matched, unmatched, empty, oversized, used, documents, unmatched_examples
    stats: dict[str, Any]


class EvaluationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index_id: uuid.UUID
    query_set_id: uuid.UUID
    top_k: int = Field(default=10, ge=1, le=100)
    rerank_top_n: int | None = Field(
        default=None,
        ge=1,
        le=200,
        description=(
            "Number of candidates that go into reranking. This way the reranker's "
            "CONTRIBUTION is measured separately."
        ),
    )
    reranker_model_version_id: uuid.UUID | None = None
    reranker_model_ref: str | None = Field(
        default=None,
        max_length=300,
        description=(
            "Hugging Face repository ID ('org/model'). A file path or URL is not accepted."
        ),
    )
    # Explicit choice, so that different strategies can be measured on the same
    # index: semantic only, keyword only, or both.
    retrieval_mode: Literal["vector", "keyword", "hybrid"] = "vector"
    # End-to-end: this inference session generates an answer from the top N retrieved chunks.
    inference_session_id: uuid.UUID | None = None
    generation: GenerationConfig | None = None


class GenerationConfig(BaseModel):
    """Answer generation in the end-to-end measurement."""

    model_config = ConfigDict(extra="forbid")

    # 0: closed-book baseline - the question is asked without context, and with the
    # same queries and the same scoring "what RAG adds" is measured.
    context_top_n: int = Field(default=5, ge=0, le=50)
    max_tokens: int = Field(default=256, ge=1, le=8192)
    system_prompt: str | None = Field(default=None, max_length=4000)


class EvaluationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    index_id: uuid.UUID
    query_set_id: uuid.UUID
    top_k: int
    retrieval_mode: str = "vector"
    rerank_top_n: int | None
    reranker_model_ref: str | None
    inference_session_id: uuid.UUID | None = None
    generation_json: dict[str, Any] = Field(default_factory=dict)
    status: str
    results_json: dict[str, Any]
    error_message: str | None
    cancel_requested_at: datetime | None = None
    device: str | None = None
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failure(self) -> FailureOut | None:
        """Code of the error summary and the SEPARATE raw output (`error_message` is unchanged)."""
        return failure_out(RAG_EVALUATION, self.error_message)


class EvaluationDetail(EvaluationOut):
    per_query_json: list[Any] = Field(default_factory=list)
    # Output of the embedding and (if any) reranking containers.
    container_log: str | None = None
    # To show the TEXT of the retrieved chunks, the breakdown must know the corpus.
    # The "active corpus" chosen in the UI may differ from this evaluation's;
    # then chunks would be requested from the wrong corpus.
    corpus_id: uuid.UUID | None = None


class ComparisonRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline_evaluation_id: uuid.UUID
    candidate_evaluation_id: uuid.UUID


class GroundingRequest(BaseModel):
    """Whether the answer is grounded in the retrieved chunks (services/rag_grounding.py)."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(max_length=20_000)
    contexts: list[str] = Field(min_length=1, max_length=20)

    @field_validator("contexts")
    @classmethod
    def _bounded(cls, value: list[str]) -> list[str]:
        if any(len(text) > 16_000 for text in value):
            raise ValueError("Each chunk can be at most 16,000 characters.")
        return value


class GroundingOut(BaseModel):
    support: float | None
    content_words: int
    unsupported_numbers: list[str]
