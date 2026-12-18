"""Evaluation schemas."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field

from app.schemas.common import ORMModel
from app.schemas.failure import FailureOut, failure_out
from app.services.failure_text import EVALUATION


class SuiteCreate(BaseModel):
    project_id: uuid.UUID
    name: str = Field(min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=4000)
    task_type: str = Field(max_length=40)
    modality: str = Field(default="text", max_length=16)
    dataset_version_id: uuid.UUID
    metric_config: dict[str, Any] = Field(default_factory=dict)
    is_gold: bool = False


class SuiteOut(ORMModel):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    description: str | None = None
    task_type: str
    modality: str
    dataset_version_id: uuid.UUID
    metric_config_json: dict[str, Any] = Field(default_factory=dict)
    is_gold: bool
    created_at: datetime
    # Number of evaluations run with this set (stated in the delete confirmation).
    run_count: int = 0


class SuiteDeleteResult(BaseModel):
    message: str
    runs_deleted: int
    objects_deleted: int


class EvaluationRunCreate(BaseModel):
    suite_id: uuid.UUID
    model_version_id: uuid.UUID | None = None
    checkpoint_id: uuid.UUID | None = None
    # The target can be an inference session (predictions from the session's endpoint).
    inference_session_id: uuid.UUID | None = None
    # The judge can run in an inference session (a ready session serving the set's
    # judge model): scoring goes to the session's endpoint in parallel, the judge is not
    # loaded in the container. Only a judge cataloged for inference only (e.g. NVFP4) needs this.
    judge_session_id: uuid.UUID | None = None
    baseline: Literal["majority", "random", "previous_version", "none"] = "majority"
    config: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Not supported: must be empty. Measurement settings live in the set's "
            "metric_config field; a non-empty value returns 422 run_config_not_supported."
        ),
    )


class EvaluationRunOut(ORMModel):
    id: uuid.UUID
    suite_id: uuid.UUID
    project_id: uuid.UUID
    model_version_id: uuid.UUID | None = None
    checkpoint_id: uuid.UUID | None = None
    inference_session_id: uuid.UUID | None = None
    # Identity of the measured target at creation time (set for a session target).
    target_json: dict[str, Any] = Field(default_factory=dict)
    status: str
    baseline_kind: str | None = None
    is_mock: bool
    started_at: datetime | None = None
    finished_at: datetime | None = None
    # Cancel requested for a running run: the executor is stopping the container.
    cancel_requested_at: datetime | None = None
    error_message: str | None = None
    created_at: datetime
    # Readable name of the evaluated version ("model v2"). The list used to not
    # show what was evaluated; a short UUID was not an answer.
    model_name: str | None = None
    # Headline metric {key, value, lower_is_better}: the SAME rule as the promotion
    # gate and the trend (the set's `primary_metric`, else the task type's natural metric).
    headline_metric: dict[str, Any] | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failure(self) -> FailureOut | None:
        """Code of the error summary and the SEPARATE raw output (`error_message` is unchanged)."""
        return failure_out(EVALUATION, self.error_message)


class EvaluationRunDetail(EvaluationRunOut):
    results_json: dict[str, Any] = Field(default_factory=dict)
    baseline_comparison_json: dict[str, Any] = Field(default_factory=dict)
    error_analysis_json: dict[str, Any] = Field(default_factory=dict)
    suite_name: str | None = None
    has_baseline: bool = False


class TrendPoint(BaseModel):
    """A suite's score at a single moment."""

    eval_run_id: str
    finished_at: str | None = None
    model_version_id: str | None = None
    model_name: str | None = None
    version_no: int | None = None
    value: float
    interval: list[float] | None = None
    sample_count: int | None = None
    underpowered: bool = False
    minimum_detectable_difference: float | None = None
    is_mock: bool = False
    # Relative to the previous point. Absent for the first point.
    delta: float | None = None
    improved: bool | None = None
    # If the difference is below the measurement uncertainty, the movement on the
    # line is NOT REAL; whoever looks at the chart must know that.
    noise: bool | None = None


class SuiteTrend(BaseModel):
    suite_id: str
    suite_name: str
    task_type: str
    metric: str
    lower_is_better: bool
    points: list[TrendPoint] = Field(default_factory=list)
    best: float | None = None
    latest: float | None = None
    # Evaluations derived from a mock version are not put on the curve; their count
    # is kept here so that their exclusion is VISIBLE. If this field were missing
    # from the schema, Pydantic would SILENTLY drop the key and the user would know
    # nothing - that is why its test checks the schema itself.
    excluded_mock: int = 0


class DiffExample(BaseModel):
    id: str
    text: str = ""
    y_true: str = ""
    base_pred: str = ""
    candidate_pred: str = ""
    base_score: float
    candidate_score: float
    delta: float


class PredictionDiff(BaseModel):
    base_run_id: str
    candidate_run_id: str
    suite_id: str
    suite_name: str
    task_type: str
    matched_by: Literal["id", "index"]
    lower_is_better: bool
    min_delta: float | None = None
    counts: dict[str, Any] = Field(default_factory=dict)
    churn: int = 0
    regressed: list[DiffExample] = Field(default_factory=list)
    improved: list[DiffExample] = Field(default_factory=list)
