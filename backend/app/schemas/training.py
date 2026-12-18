"""Training job/run schemas."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field

from app.schemas.common import ORMModel
from app.schemas.failure import FailureOut, failure_out
from app.services.failure_text import TRAINING


class TemplateOut(BaseModel):
    key: str
    name: str
    description: str
    modality: str
    task_type: str
    version: str
    accepted_formats: list[str]
    requires_base_model: bool
    requires_tokenization_preview: bool
    supports_resume: bool
    supports_generation_samples: bool
    # Whether it can start from the weights of an earlier model version.
    # The UI ASKS for this and does not keep its own list of which templates can be
    # chained: a hand-kept list falls behind the source.
    supports_init_from: bool
    tags: list[str]
    config_schema: dict[str, Any]
    # Defaults changed for this machine's capability, and the REASON.
    # The `default` values in `config_schema` are already updated with these;
    # this block lets the UI write the "why" line.
    # Empty: the node is unknown or no change is needed.
    hardware_defaults: dict[str, Any] = Field(default_factory=dict)


class PreflightRequest(BaseModel):
    project_id: uuid.UUID
    template_key: str = Field(max_length=80)
    config: dict[str, Any] = Field(default_factory=dict)
    dataset_version_id: uuid.UUID | None = None
    base_model_id: uuid.UUID | None = None
    # Starting from the weights of an earlier version. This field used to be missing:
    # the value the client sent was silently dropped, the preview showed
    # `init_from_weights: null`, but the real run loaded the weights
    # (BUG-training-10).
    init_from_model_version_id: uuid.UUID | None = None
    # On a machine with more than one GPU, the card (NVML index); empty = Automatic.
    device_index: int | None = Field(default=None, ge=0, le=63)


class PreflightIssue(BaseModel):
    code: str
    severity: str  # error | warning | info
    message: str
    field: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)
    # STRUCTURAL config patch that fixes the issue (e.g. {"quantization": "none",
    # "optim": "adamw_torch"}). The UI applies it in one click. Set only for
    # issues that can be solved by changing the config; None for issues that
    # need a different dataset or model choice.
    fix: dict[str, Any] | None = None


class PreflightResult(BaseModel):
    ok: bool
    can_queue: bool
    vram: dict[str, Any] = Field(default_factory=dict)
    disk: dict[str, Any] = Field(default_factory=dict)
    issues: list[PreflightIssue] = Field(default_factory=list)
    resolved_config: dict[str, Any] = Field(default_factory=dict)
    requires_tokenization_preview: bool = False
    estimated_total_steps: int | None = None
    # Measurement-based duration estimate (measured steps/s of past runs on the same
    # template + base model + hardware). Without history `measured=False` and a
    # reason code are returned; no number is made up.
    duration_estimate: dict[str, Any] | None = None
    # The node the check was made on: {backend, gpu_model, supports_bitsandbytes}.
    # Empty if the node is unknown.
    hardware: dict[str, Any] = Field(default_factory=dict)
    # Training backend decision: {requested, backend: hf|unsloth, reasons}.
    # Empty for a template that offers no backend choice (services/training_backend.py).
    training_backend: dict[str, Any] = Field(default_factory=dict)


class TokenizationPreviewRequest(BaseModel):
    template_key: str = Field(max_length=80)
    config: dict[str, Any] = Field(default_factory=dict)
    dataset_version_id: uuid.UUID
    base_model_id: uuid.UUID
    sample_count: int = Field(default=3, ge=1, le=10)


class JobCreate(BaseModel):
    project_id: uuid.UUID
    name: str = Field(min_length=1, max_length=200)
    template_key: str = Field(max_length=80)
    config: dict[str, Any] = Field(default_factory=dict)
    dataset_version_id: uuid.UUID | None = None
    base_model_id: uuid.UUID | None = None
    fine_tuned_model_name: str | None = Field(default=None, max_length=160)
    tags: list[str] = Field(default_factory=list, max_length=12)
    priority: int = Field(default=100, ge=1, le=1000)
    # Required for templates that need a tokenization preview (Section 7.3b).
    tokenization_preview_fingerprint: str | None = Field(default=None, max_length=64)
    # Network egress is not chosen per job: the install's ALLOW_TRAINING_EGRESS setting
    # and the preflight `egress_*` check decide it. The old `allow_model_download`
    # field affected no job; if sent, it is ignored.
    resume_from_checkpoint_id: uuid.UUID | None = None
    # Start from the WEIGHTS of an earlier model version (SFT -> DPO).
    # Cannot be given together with `resume_from_checkpoint_id`: one restores the
    # training state, the other starts from scratch.
    init_from_model_version_id: uuid.UUID | None = None
    # On a machine with more than one GPU, the card (NVML index); empty = Automatic
    # (services/gpu_devices).
    device_index: int | None = Field(default=None, ge=0, le=63)


class JobOut(ORMModel):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    template_key: str
    template_version: str
    status: str
    stage: str
    priority: int
    dataset_version_id: uuid.UUID | None = None
    base_model_id: uuid.UUID | None = None
    fine_tuned_model_id: uuid.UUID | None = None
    estimated_vram_mb: int | None = None
    queued_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error_code: str | None = None
    error_message: str | None = None
    provider_kind: str
    is_mock: bool
    # Training backend the job runs on: `hf` | `unsloth`; None for a template with no choice.
    training_backend: str | None = None
    # The requested card; empty = Automatic.
    requested_device_index: int | None = None
    tags: list[Any] = Field(default_factory=list)
    retry_of_job_id: uuid.UUID | None = None
    # Source of the resume job (BUG-training-8: a resume does not carry `retry_of_job_id`;
    # that field is for a retry with automatic shrinking).
    resume_from_checkpoint_id: uuid.UUID | None = None
    created_at: datetime
    # Primary metric of the last run {key, value, lower_is_better}; decided on the
    # server from a single source (metric_semantics). Filled in lists.
    primary_metric: dict[str, Any] | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failure(self) -> FailureOut | None:
        """Code of the error summary and the SEPARATE raw output (`error_message` is unchanged)."""
        return failure_out(TRAINING, self.error_message, self.error_code)


class RunOut(ORMModel):
    id: uuid.UUID
    job_id: uuid.UUID
    project_id: uuid.UUID
    mlflow_run_id: str | None = None
    seed: int
    total_steps: int | None = None
    current_step: int
    current_epoch: float
    eta_seconds: int | None = None
    throughput_json: dict[str, Any] = Field(default_factory=dict)
    peak_vram_mb: int | None = None
    # Host memory peak of the job container (cgroup anon + shmem); empty = not measured.
    peak_host_ram_mb: int | None = None
    # The card the run ran on (NVML index); empty = unknown.
    device_index: int | None = None
    avg_gpu_utilization: float | None = None
    duration_seconds: int | None = None
    final_metrics_json: dict[str, Any] = Field(default_factory=dict)
    # Resource summary: duration, GPU hours, total tokens, FLOPs, energy. DERIVED
    # from the saved fields, not stored separately.
    resource_usage: dict[str, Any] = Field(default_factory=dict)
    primary_metric: dict[str, Any] | None = None
    is_mock: bool
    auto_downscaled: bool
    downscale_note: str | None = None
    last_heartbeat_at: datetime | None = None
    # Post-processing done (model version, retention, repro ready); empty = did not
    # run or still running.
    post_processed_at: datetime | None = None
    created_at: datetime


class JobDetail(JobOut):
    config_json: dict[str, Any] = Field(default_factory=dict)
    vram_estimate_json: dict[str, Any] = Field(default_factory=dict)
    run: RunOut | None = None
    queue_position: int | None = None
    dataset_name: str | None = None
    base_model_name: str | None = None


class MetricPoint(BaseModel):
    step: int
    epoch: float | None = None
    value: float
    ts: datetime


class MetricSeries(BaseModel):
    key: str
    points: list[MetricPoint]
    # Number of points BEFORE downsampling (in the requested range) and whether
    # downsampling was done. If `downsampled=True`, the points are min/max buckets;
    # the first and last points are always included.
    total_points: int = 0
    downsampled: bool = False


class LogLine(BaseModel):
    ts: datetime
    level: str
    message: str
    seq: int


class CheckpointOut(ORMModel):
    id: uuid.UUID
    run_id: uuid.UUID
    step: int
    epoch: float | None = None
    s3_prefix: str
    size_bytes: int
    metric_key: str | None = None
    metric_value: float | None = None
    is_best: bool
    is_protected: bool
    deleted_at: datetime | None = None
    created_at: datetime


class JobEventOut(ORMModel):
    id: uuid.UUID
    ts: datetime
    type: str
    payload_json: dict[str, Any] = Field(default_factory=dict)


class CancelRequest(BaseModel):
    reason: str | None = Field(default=None, max_length=500)


class ResumeRequest(BaseModel):
    checkpoint_id: uuid.UUID | None = None
    name_suffix: str | None = Field(default=None, max_length=60)


class GenerationSample(BaseModel):
    step: int
    prompt: str
    output: str
    checkpoint_id: uuid.UUID | None = None


class GenerationSamplesOut(BaseModel):
    run_id: uuid.UUID
    steps: list[int]
    samples: list[GenerationSample]


class SweepCreate(BaseModel):
    """Hyperparameter sweep.

    `search_space` maps a field name to values. Two forms are accepted:
    a list (`{"learning_rate": [1e-5, 5e-5]}`) or a range
    (`{"lora_r": {"min": 8, "max": 32, "count": 3}}`).
    """

    project_id: uuid.UUID
    name: str = Field(min_length=1, max_length=200)
    template_key: str = Field(max_length=80)
    base_config: dict[str, Any] = Field(default_factory=dict)
    search_space: dict[str, Any] = Field(min_length=1)
    strategy: Literal["grid", "random"] = "grid"
    max_trials: int = Field(default=8, ge=1, le=50)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    # If empty, the template's natural metric (`services/sweeps.SWEEP_METRICS`). The
    # default used to be `eval/loss`; the table template does not produce that metric.
    metric_key: str | None = Field(default=None, max_length=80)
    dataset_version_id: uuid.UUID | None = None
    base_model_id: uuid.UUID | None = None
    fine_tuned_model_name: str | None = Field(default=None, max_length=160)
    tokenization_preview_fingerprint: str | None = Field(default=None, max_length=64)
    priority: int = Field(default=100, ge=1, le=1000)


class SweepPlanRequest(SweepCreate):
    """Preflight plan without creating the sweep; the name may not be given yet."""

    name: str = Field(default="", max_length=200)


class SweepTrialPlan(BaseModel):
    overrides: dict[str, Any]
    can_queue: bool
    issues: list[dict[str, Any]] = Field(default_factory=list)
    vram_mb: float | None = None
    vram_capacity_mb: int | None = None
    duration_seconds: float | None = None


class SweepPlan(BaseModel):
    requested: int
    viable: int
    trials: list[SweepTrialPlan]
    # Issues common to every trial: they belong to the sweep itself.
    common_issues: list[dict[str, Any]] = Field(default_factory=list)
    metric_key: str
    lower_is_better: bool
    metric_options: list[str]
    requires_tokenization_preview: bool = False
    estimated_seconds: float | None = None
    estimated_trials: int = 0


class SweepUpdate(BaseModel):
    """The ranking metric can be changed later; trials do not run again."""

    model_config = ConfigDict(extra="forbid")

    metric_key: str = Field(min_length=1, max_length=80)


class JobDeleteResult(BaseModel):
    """Result of deleting a training job."""

    message: str
    runs_deleted: int
    objects_deleted: int
    model_deleted: int


class SweepDeleteResult(BaseModel):
    """Result of the deletion: how many trials were deleted, how many stayed as training jobs."""

    deleted_trials: int
    kept_trials: int
    deleted_models: int


class SweepOut(ORMModel):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    template_key: str
    strategy: str
    seed: int
    metric_key: str
    search_space_json: dict[str, Any] = Field(default_factory=dict)
    base_config_json: dict[str, Any] = Field(default_factory=dict)
    requested_trials: int
    queued_trials: int
    # Combinations rejected by preflight are NOT dropped SILENTLY.
    rejected_json: list[Any] = Field(default_factory=list)
    status: str
    created_at: datetime


class SweepDetail(SweepOut):
    summary: dict[str, Any] = Field(default_factory=dict)
