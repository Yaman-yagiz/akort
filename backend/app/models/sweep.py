"""Hyperparameter sweep (the Section 18 scope decision was opened by the user).

A sweep is a set of training jobs generated from a SEARCH SPACE.
There is no separate runner: every trial is a normal `TrainingJob` and goes
through all the rules unchanged, including preflight, the VRAM gate, the
queue, retention and evaluation. The single-GPU constraint is thus kept
automatically; trials run in turn in the queue.

The record exists for reproducibility: without the search space, strategy and
seed written down, "how did I produce these results" cannot be answered.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class HyperparameterSweep(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "hyperparameter_sweeps"

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    template_key: Mapped[str] = mapped_column(String(80), nullable=False)
    dataset_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("dataset_versions.id", ondelete="RESTRICT")
    )
    base_model_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("base_models.id", ondelete="RESTRICT")
    )

    strategy: Mapped[str] = mapped_column(String(20), nullable=False, default="grid")
    seed: Mapped[int] = mapped_column(Integer, nullable=False, default=42)
    search_space_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    base_config_json: Mapped[dict[str, Any]] = mapped_column(default=dict)

    # The metric to rank by. The direction is decided by `registry.is_better`;
    # for loss lower is better, for f1 higher.
    metric_key: Mapped[str] = mapped_column(String(80), nullable=False, default="eval/loss")

    requested_trials: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    queued_trials: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # Combinations rejected by preflight are NOT dropped SILENTLY; their count and
    # reasons are kept here.
    rejected_json: Mapped[list[Any]] = mapped_column(default=list)

    status: Mapped[str] = mapped_column(String(20), nullable=False, default="running")
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    notes: Mapped[str | None] = mapped_column(Text)
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
