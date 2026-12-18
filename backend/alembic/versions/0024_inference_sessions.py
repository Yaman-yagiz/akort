"""Development inference: sessions, capacity measurements and session-targeted measurements.

- `inference_sessions`: opens a model on a temporary OpenAI-compatible server
  (vLLM on NVIDIA, transformers on Mac). It is not serving for organizations.
- `inference_benchmarks`: the session's latency and throughput per concurrency level.
- `evaluation_runs.inference_session_id` / `target_json`: an evaluation can
  measure predictions produced from a session's endpoint.
- `rag_evaluations.inference_session_id` / `generation_json`: a RAG measurement
  can also generate an answer from the retrieved chunks (end to end).

Revision ID: 0024_inference_sessions
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0024_inference_sessions"
down_revision: str | None = "0023_user_sessions_revoked_at"
branch_labels = None
depends_on = None


def _json() -> sa.types.TypeEngine:
    return sa.JSON().with_variant(sa.dialects.postgresql.JSONB(), "postgresql")


def _timestamps() -> list[sa.Column]:
    return [
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    ]


def upgrade() -> None:
    op.create_table(
        "inference_sessions",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "project_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("name", sa.String(160), nullable=False),
        sa.Column(
            "base_model_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("base_models.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "model_version_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("model_versions.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("source_json", _json(), nullable=False),
        sa.Column("engine", sa.String(20), nullable=False),
        sa.Column("provider_kind", sa.String(40), nullable=False),
        sa.Column("config_json", _json(), nullable=False),
        sa.Column("served_model_name", sa.String(200), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("ttl_minutes", sa.Integer(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ready_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("stopped_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("stop_requested_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("container_id", sa.String(120), nullable=True),
        sa.Column("endpoint_port", sa.Integer(), nullable=True),
        sa.Column("memory_fraction", sa.Float(), nullable=False, server_default="0"),
        sa.Column("load_seconds", sa.Float(), nullable=True),
        sa.Column("log_tail", sa.Text(), nullable=True),
        sa.Column("error_code", sa.String(40), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "created_by_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        *_timestamps(),
    )
    op.create_index("ix_inference_sessions_project_id", "inference_sessions", ["project_id"])
    op.create_index(
        "ix_inference_sessions_model_version_id", "inference_sessions", ["model_version_id"]
    )
    op.create_index("ix_inference_sessions_status", "inference_sessions", ["status"])

    op.create_table(
        "inference_benchmarks",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "project_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "session_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("inference_sessions.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("session_snapshot_json", _json(), nullable=False),
        sa.Column("config_json", _json(), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("results_json", _json(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_by_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        *_timestamps(),
    )
    op.create_index("ix_inference_benchmarks_project_id", "inference_benchmarks", ["project_id"])
    op.create_index("ix_inference_benchmarks_session_id", "inference_benchmarks", ["session_id"])

    op.add_column(
        "evaluation_runs",
        sa.Column(
            "inference_session_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("inference_sessions.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    op.create_index(
        "ix_evaluation_runs_inference_session_id", "evaluation_runs", ["inference_session_id"]
    )
    op.add_column(
        "evaluation_runs",
        sa.Column("target_json", _json(), nullable=False, server_default=sa.text("'{}'")),
    )
    op.alter_column("evaluation_runs", "target_json", server_default=None)

    op.add_column(
        "rag_evaluations",
        sa.Column(
            "inference_session_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("inference_sessions.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    op.add_column(
        "rag_evaluations",
        sa.Column("generation_json", _json(), nullable=False, server_default=sa.text("'{}'")),
    )
    op.alter_column("rag_evaluations", "generation_json", server_default=None)


def downgrade() -> None:
    op.drop_column("rag_evaluations", "generation_json")
    op.drop_column("rag_evaluations", "inference_session_id")
    op.drop_column("evaluation_runs", "target_json")
    op.drop_index("ix_evaluation_runs_inference_session_id", table_name="evaluation_runs")
    op.drop_column("evaluation_runs", "inference_session_id")
    op.drop_index("ix_inference_benchmarks_session_id", table_name="inference_benchmarks")
    op.drop_index("ix_inference_benchmarks_project_id", table_name="inference_benchmarks")
    op.drop_table("inference_benchmarks")
    op.drop_index("ix_inference_sessions_status", table_name="inference_sessions")
    op.drop_index("ix_inference_sessions_model_version_id", table_name="inference_sessions")
    op.drop_index("ix_inference_sessions_project_id", table_name="inference_sessions")
    op.drop_table("inference_sessions")
