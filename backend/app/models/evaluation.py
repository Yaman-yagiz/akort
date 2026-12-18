"""Evaluation entities (Section 5.5 / 12)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class EvaluationSuite(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "evaluation_suites"
    __table_args__ = (
        UniqueConstraint("project_id", "name", name="uq_evaluation_suites_project_id"),
        # Section 12.4: at most one gold suite per project (0025_index_integrity).
        Index(
            "uq_evaluation_suites_one_gold",
            "project_id",
            unique=True,
            postgresql_where=text("is_gold"),
        ),
    )

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    modality: Mapped[str] = mapped_column(String(16), nullable=False, default="text")
    task_type: Mapped[str] = mapped_column(String(40), nullable=False)
    dataset_version_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("dataset_versions.id", ondelete="RESTRICT")
    )
    metric_config_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # Section 12.4: at most one gold suite per project.
    is_gold: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )


class EvaluationRun(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "evaluation_runs"

    suite_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("evaluation_suites.id", ondelete="CASCADE"), index=True
    )
    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    model_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("model_versions.id", ondelete="CASCADE"), index=True
    )
    checkpoint_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("checkpoints.id", ondelete="CASCADE")
    )
    training_job_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("training_jobs.id", ondelete="SET NULL")
    )
    # The target can be an inference session: predictions come from the session's
    # OpenAI-compatible endpoint (e.g. to compare NVFP4 and BF16 on the same set).
    inference_session_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("inference_sessions.id", ondelete="SET NULL"), index=True
    )
    # Identity of the measured target at creation time (readable even if the session is deleted).
    target_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued")
    results_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    baseline_kind: Mapped[str | None] = mapped_column(String(40))
    baseline_comparison_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    error_analysis_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Cancel request for a running run: the executor watches it and stops the container.
    cancel_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_message: Mapped[str | None] = mapped_column(Text)
    is_mock: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )


class EvaluationMetric(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "evaluation_metrics"

    eval_run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("evaluation_runs.id", ondelete="CASCADE"), index=True
    )
    key: Mapped[str] = mapped_column(String(80), nullable=False)
    value: Mapped[float] = mapped_column(Float, nullable=False)
    subgroup: Mapped[str | None] = mapped_column(String(120))
