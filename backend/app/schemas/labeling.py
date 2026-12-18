"""Labeling schemas."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from app.models.enums import LabelTaskKind
from app.schemas.common import ORMModel


class LabelProjectCreate(BaseModel):
    project_id: uuid.UUID
    name: str = Field(min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=4000)
    kind: LabelTaskKind
    source_dataset_version_id: uuid.UUID
    label_schema: dict[str, Any]
    # The guideline shown to the labeler. A guideline that is not written down
    # is a different guideline in each labeler's head.
    guideline_md: str | None = Field(default=None, max_length=20000)
    # Tasks whose correct answer is KNOWN: {"source_row_index": int, "expected": {...}}
    golden_examples: list[dict[str, Any]] = Field(default_factory=list, max_length=200)


class JudgeReferenceCreate(BaseModel):
    """Request for a human reference set for judge validity."""

    eval_run_id: uuid.UUID
    sample_size: int = Field(default=50, ge=1, le=500)
    seed: int = Field(default=42, ge=0)
    guideline_md: str | None = Field(default=None, max_length=20000)
    name: str | None = Field(default=None, max_length=160)


class LabelProjectOut(ORMModel):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    description: str | None = None
    kind: str
    source_dataset_version_id: uuid.UUID
    label_schema_json: dict[str, Any] = Field(default_factory=dict)
    guideline_md: str | None = None
    source_eval_run_id: uuid.UUID | None = None
    status: str
    exported_dataset_version_id: uuid.UUID | None = None
    created_at: datetime


class LabelProjectDetail(LabelProjectOut):
    progress: dict[str, Any] = Field(default_factory=dict)


class LabelTaskOut(ORMModel):
    """Task sent to the labeler.

    `is_golden` and `expected_value_json` are DELIBERATELY absent. A task that is
    visibly a golden example is NOT a golden example: the labeler looks at it more
    carefully and what is measured is no longer the attention on ordinary tasks.
    """

    id: uuid.UUID
    label_project_id: uuid.UUID
    order_index: int
    payload_json: dict[str, Any] = Field(default_factory=dict)
    status: str


class AnnotationCreate(BaseModel):
    value: dict[str, Any]
    duration_ms: int | None = Field(default=None, ge=0, le=86_400_000)
    is_uncertain: bool = False


class AnnotationOut(ORMModel):
    id: uuid.UUID
    label_task_id: uuid.UUID
    annotator_id: uuid.UUID | None = None
    value_json: dict[str, Any] = Field(default_factory=dict)
    duration_ms: int | None = None
    is_uncertain: bool
    annotated_at: datetime


class LabelStudioImport(BaseModel):
    tasks: list[dict[str, Any]] = Field(max_length=100_000)
