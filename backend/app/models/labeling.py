"""Labeling entities (Section 10)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class LabelProject(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "label_projects"

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(String(40), nullable=False)
    source_dataset_version_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("dataset_versions.id", ondelete="RESTRICT")
    )
    # Immutable; a change requires a new LabelProject (Section 10.3).
    label_schema_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # The guideline shown to the labeler. A guideline that is not written down
    # is a different guideline in each labeler's head; that is the most common
    # source of inconsistency between labels.
    guideline_md: Mapped[str | None] = mapped_column(Text)
    # For projects created for judge validity, which evaluation they came from.
    # Needed so that kappa can be computed on the SAME samples.
    source_eval_run_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("evaluation_runs.id", ondelete="SET NULL"), index=True
    )
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
    exported_dataset_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("dataset_versions.id", ondelete="SET NULL")
    )
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )


class LabelTask(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "label_tasks"
    __table_args__ = (Index("ix_label_tasks_project_order", "label_project_id", "order_index"),)

    label_project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("label_projects.id", ondelete="CASCADE"), index=True
    )
    order_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    source_row_index: Mapped[int | None] = mapped_column(Integer)
    payload_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending", index=True)
    # A task whose correct answer is KNOWN. It is mixed into the labeler's queue
    # so it cannot be told apart from the others; the answer given is compared
    # with the correct answer. What is measured is not the labeler's attention but
    # whether the GUIDELINE is understandable.
    is_golden: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    expected_value_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # Outside v1 but room was made in the data model (Section 10.4): labeler assignment.
    assigned_to_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )


class LabelAnnotation(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "label_annotations"

    label_task_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("label_tasks.id", ondelete="CASCADE"), index=True
    )
    label_project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("label_projects.id", ondelete="CASCADE"), index=True
    )
    annotator_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    value_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    is_uncertain: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    schema_version: Mapped[str] = mapped_column(String(20), nullable=False, default="1")
    annotated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
