"""retrieval evaluation (RAG) tables

The platform trains both retrieval components (bi-encoder, cross-encoder)
but could not measure whether the trained model actually retrieves better.
This migration sets up the data model for that measurement (ADR-0012).

Vectors are kept in the existing PostgreSQL with the pgvector extension
instead of a separate service. The extension is created in this migration; the
Postgres image must be `pgvector/pgvector:pg16`.

Reversible: all tables and the extension are dropped. `DROP EXTENSION vector`
only succeeds if nothing else uses it; that is why it is called with IF EXISTS
and AFTER the tables are dropped.

Revision ID: 0004_rag
Revises: 0003_secrets
Create Date: 2026-09-19 15:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision: str = "0004_rag"
down_revision: str | None = "0003_secrets"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

MAX_DIM = 1536


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "rag_corpora",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("project_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=160), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("source_dataset_version_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column("text_field", sa.String(length=80), nullable=False, server_default="text"),
        sa.Column("chunk_size", sa.Integer(), nullable=False, server_default="512"),
        sa.Column("chunk_overlap", sa.Integer(), nullable=False, server_default="64"),
        sa.Column("chunk_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_by_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["source_dataset_version_id"], ["dataset_versions.id"], ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(["created_by_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("project_id", "name", name="uq_rag_corpora_project_id"),
    )
    op.create_index("ix_rag_corpora_project_id", "rag_corpora", ["project_id"])

    op.create_table(
        "rag_chunks",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("corpus_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("source_row", sa.Integer(), nullable=True),
        sa.Column("token_estimate", sa.Integer(), nullable=True),
        sa.Column(
            "meta_json",
            sa.JSON().with_variant(sa.dialects.postgresql.JSONB(), "postgresql"),
            nullable=False,
            server_default="{}",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["corpus_id"], ["rag_corpora.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("corpus_id", "ordinal", name="uq_rag_chunks_corpus_id"),
    )
    op.create_index("ix_rag_chunks_corpus_id", "rag_chunks", ["corpus_id"])
    op.create_index("ix_rag_chunks_corpus_id_ordinal", "rag_chunks", ["corpus_id", "ordinal"])

    op.create_table(
        "rag_indexes",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("corpus_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("label", sa.String(length=120), nullable=False),
        sa.Column("base_model_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column("model_version_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column("model_ref", sa.String(length=300), nullable=False),
        sa.Column("dimensions", sa.Integer(), nullable=False),
        sa.Column("normalized", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("status", sa.String(length=20), nullable=False, server_default="pending"),
        sa.Column("embedded_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_by_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["corpus_id"], ["rag_corpora.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["base_model_id"], ["base_models.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["model_version_id"], ["model_versions.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["created_by_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("corpus_id", "label", name="uq_rag_indexes_corpus_id"),
    )
    op.create_index("ix_rag_indexes_corpus_id", "rag_indexes", ["corpus_id"])

    op.create_table(
        "rag_embeddings",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("index_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("chunk_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("embedding", Vector(MAX_DIM), nullable=False),
        sa.ForeignKeyConstraint(["index_id"], ["rag_indexes.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["chunk_id"], ["rag_chunks.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("index_id", "chunk_id", name="uq_rag_embeddings_index_id"),
    )
    op.create_index("ix_rag_embeddings_index_id", "rag_embeddings", ["index_id"])
    op.create_index("ix_rag_embeddings_chunk_id", "rag_embeddings", ["chunk_id"])
    # HNSW index for cosine distance. On small corpora the planner may still
    # choose a full scan; that is the correct behaviour, ANN only pays off on
    # large sets.
    op.execute(
        "CREATE INDEX ix_rag_embeddings_vector ON rag_embeddings "
        "USING hnsw (embedding vector_cosine_ops)"
    )

    op.create_table(
        "rag_query_sets",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("corpus_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=160), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("query_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "queries_json",
            sa.JSON().with_variant(sa.dialects.postgresql.JSONB(), "postgresql"),
            nullable=False,
            server_default="[]",
        ),
        sa.Column("created_by_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["corpus_id"], ["rag_corpora.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["created_by_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("corpus_id", "name", name="uq_rag_query_sets_corpus_id"),
    )
    op.create_index("ix_rag_query_sets_corpus_id", "rag_query_sets", ["corpus_id"])

    op.create_table(
        "rag_evaluations",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("project_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("index_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("query_set_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("reranker_model_version_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column("reranker_model_ref", sa.String(length=300), nullable=True),
        sa.Column("top_k", sa.Integer(), nullable=False, server_default="10"),
        sa.Column("rerank_top_n", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False, server_default="queued"),
        sa.Column(
            "results_json",
            sa.JSON().with_variant(sa.dialects.postgresql.JSONB(), "postgresql"),
            nullable=False,
            server_default="{}",
        ),
        sa.Column(
            "per_query_json",
            sa.JSON().with_variant(sa.dialects.postgresql.JSONB(), "postgresql"),
            nullable=False,
            server_default="[]",
        ),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_by_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["index_id"], ["rag_indexes.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["query_set_id"], ["rag_query_sets.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["reranker_model_version_id"], ["model_versions.id"], ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(["created_by_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_rag_evaluations_project_id", "rag_evaluations", ["project_id"])
    op.create_index("ix_rag_evaluations_index_id", "rag_evaluations", ["index_id"])
    op.create_index("ix_rag_evaluations_query_set_id", "rag_evaluations", ["query_set_id"])


def downgrade() -> None:
    op.drop_table("rag_evaluations")
    op.drop_table("rag_query_sets")
    op.drop_table("rag_embeddings")
    op.drop_table("rag_indexes")
    op.drop_table("rag_chunks")
    op.drop_table("rag_corpora")
    # The extension is not dropped if something else uses it; this is intentional.
    op.execute("DROP EXTENSION IF EXISTS vector")
