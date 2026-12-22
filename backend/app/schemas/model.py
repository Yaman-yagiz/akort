"""Model schemas (base catalog, fine-tuned model, version, card)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

from app.models.enums import ExportTarget, ModelVersionStatus
from app.schemas.common import ORMModel
from app.schemas.failure import FailureOut, failure_out
from app.services.failure_text import EXPORT


class BaseModelOut(ORMModel):
    id: uuid.UUID
    key: str
    display_name: str
    hf_id: str | None = None
    local_path: str | None = None
    family: str
    modality: str
    task_types: list[Any] = Field(default_factory=list)
    param_count: int
    context_length: int
    license: str | None = None
    requires_hf_token: bool
    supported_quantizations: list[Any] = Field(default_factory=list)
    # Computed AT READ TIME: whether the GPU the verification was done on
    # (verified_gpu_model) is this machine's accelerator. The column with the same
    # name in the record only means "there is a measurement record" (see `is_verified`).
    is_verified_on_this_gpu: bool
    # Whether there is a verification record measured on any hardware. Which
    # hardware is in the `verified_gpu_model` field.
    is_verified: bool = False
    # The GPU the verification belongs to. The UI makes the "this GPU" claim only
    # when it matches the node in use.
    verified_gpu_model: str | None = None
    notes: str | None = None
    # Source (hf | local | ollama | upload) and weight format (hf | gguf). GGUF
    # is served only in an inference session (llama.cpp); it cannot be trained.
    source: str = "hf"
    weights_format: str = "hf"
    weights_bytes: int | None = None
    weights_quantization: str | None = None


class BaseModelDetail(BaseModelOut):
    hidden_size: int | None = None
    num_layers: int | None = None
    num_attention_heads: int | None = None
    vocab_size: int | None = None
    tie_word_embeddings: bool | None = None
    license_url: str | None = None
    tokenizer_info_json: dict[str, Any] = Field(default_factory=dict)
    vram_profile_json: dict[str, Any] = Field(default_factory=dict)
    verified_configs_json: list[Any] = Field(default_factory=list)


class HubImportRequest(BaseModel):
    """Hugging Face repo id. Data, not a command."""

    model_config = ConfigDict(extra="forbid")

    repo_id: str = Field(min_length=2, max_length=200)


class HubImportPreview(BaseModel):
    """PREVIEW of what will be written to the catalog. Nothing is saved."""

    key: str
    display_name: str
    hf_id: str
    family: str
    modality: str
    task_types: list[str] = Field(default_factory=list)
    param_count: int
    context_length: int
    hidden_size: int | None = None
    num_layers: int | None = None
    num_attention_heads: int | None = None
    num_key_value_heads: int | None = None
    vocab_size: int | None = None
    tie_word_embeddings: bool | None = None
    license: str | None = None
    license_url: str | None = None
    requires_hf_token: bool = False
    supported_quantizations: list[str] = Field(default_factory=list)
    # Raw data read from the repo: download count, tags, last modified.
    hub: dict[str, Any] = Field(default_factory=dict)
    # If the same `key` is already in the catalog, the UI offers to overwrite.
    already_exists: bool = False
    # Fields missing for the VRAM calculation; if not empty, the calculator does not run.
    missing_for_vram: list[str] = Field(default_factory=list)


class BaseModelCreate(BaseModel):
    """The confirmed preview is written to the catalog."""

    model_config = ConfigDict(extra="forbid")

    repo_id: str = Field(min_length=2, max_length=200)
    display_name: str | None = Field(default=None, max_length=200)
    notes: str | None = Field(default=None, max_length=2000)
    # If the same key exists, refreshing its fields must be requested explicitly.
    overwrite: bool = False


class FineTunedModelCreate(BaseModel):
    project_id: uuid.UUID
    name: str = Field(min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=4000)
    base_model_id: uuid.UUID | None = None
    task_type: str = Field(max_length=40)
    modality: str = Field(default="text", max_length=16)


class FineTunedModelOut(ORMModel):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    description: str | None = None
    base_model_id: uuid.UUID | None = None
    task_type: str
    modality: str
    created_at: datetime


class ModelVersionOut(ORMModel):
    id: uuid.UUID
    fine_tuned_model_id: uuid.UUID
    version_no: int
    source_run_id: uuid.UUID | None = None
    source_checkpoint_id: uuid.UUID | None = None
    status: str
    metrics_snapshot_json: dict[str, Any] = Field(default_factory=dict)
    # Primary metric {key, value, lower_is_better}: decided on the server.
    # The UI used to show the first key ("epoch 3.00" in the Registry).
    primary_metric: dict[str, Any] | None = None
    is_mock: bool
    promoted_at: datetime | None = None
    notes: str | None = None
    created_at: datetime


class ModelVersionDetail(ModelVersionOut):
    model_name: str | None = None
    project_id: uuid.UUID | None = None
    base_model_name: str | None = None
    base_model_license: str | None = None
    artifact_count: int = 0
    export_count: int = 0


class ModelVersionCreate(BaseModel):
    """Model version from a run.

    The model is chosen in one of two ways: the id of an existing model
    (`fine_tuned_model_id`) or a name (`model_name`). If a name is given and no
    model with that name exists in the same project, it is created; the task type
    and modality are taken from the run's template. A run without a "model name
    to produce" written before training could never get into the registry before.
    """

    fine_tuned_model_id: uuid.UUID | None = None
    model_name: str | None = Field(default=None, min_length=1, max_length=160)
    source_run_id: uuid.UUID
    source_checkpoint_id: uuid.UUID | None = None
    notes: str | None = Field(default=None, max_length=4000)

    @field_validator("model_name")
    @classmethod
    def _strip_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("The model name cannot be empty.")
        return stripped

    @model_validator(mode="after")
    def _exactly_one_model(self) -> ModelVersionCreate:
        if (self.fine_tuned_model_id is None) == (self.model_name is None):
            raise ValueError(
                "EXACTLY one of the 'fine_tuned_model_id' and 'model_name' fields must be given."
            )
        return self


class StatusChangeRequest(BaseModel):
    status: ModelVersionStatus
    # A reason is required to force it while the gold set gate fails (12.4).
    override_reason: str | None = Field(default=None, max_length=1000)


class ModelVersionDeleteResult(BaseModel):
    """Result of deleting a model version."""

    message: str
    model_id: uuid.UUID
    version_no: int


class PromoteGateResult(BaseModel):
    allowed: bool
    reason: str
    # Coded sentences of `reason` ({code, params}), in order. The UI builds the
    # reason in its own language from `promoteGate.<code>`; `reason` is the ASCII
    # Turkish fallback.
    reason_parts: list[dict[str, Any]] = Field(default_factory=list)
    gold_suite_id: uuid.UUID | None = None
    candidate_metrics: dict[str, Any] = Field(default_factory=dict)
    incumbent_metrics: dict[str, Any] = Field(default_factory=dict)
    comparison: dict[str, Any] = Field(default_factory=dict)
    requires_override: bool = False
    # Missing items of the compliance file. If empty, the file is complete.
    dossier: dict[str, Any] = Field(default_factory=dict)


class ModelCardUpdate(BaseModel):
    edited_markdown: str = Field(max_length=200_000)


class FileNode(BaseModel):
    name: str
    path: str
    size_bytes: int
    sha256: str | None = None
    created_at: datetime | None = None
    artifact_id: uuid.UUID | None = None
    artifact_type: str | None = None
    bucket: str


class FileTree(BaseModel):
    model_version_id: uuid.UUID
    files: list[FileNode]
    total_size_bytes: int


class ExportCreate(BaseModel):
    """Source: a trained model version OR a base model from the catalog.

    Only GGUF is produced from a base model (without training); `project_id`
    names the project the job is recorded in (the imatrix and evaluation
    datasets are read from that project).
    """

    model_version_id: uuid.UUID | None = None
    base_model_id: uuid.UUID | None = None
    project_id: uuid.UUID | None = None
    target: ExportTarget
    config: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one_source(self) -> ExportCreate:
        if (self.model_version_id is None) == (self.base_model_id is None):
            raise ValueError("Only one of model_version_id and base_model_id must be given")
        if self.base_model_id is not None and self.project_id is None:
            raise ValueError("an export from a base model requires project_id")
        return self


class ExportJobOut(ORMModel):
    id: uuid.UUID
    project_id: uuid.UUID
    model_version_id: uuid.UUID | None = None
    base_model_id: uuid.UUID | None = None
    target: str
    status: str
    stage: str | None = None
    progress_percent: float
    queued_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    duration_seconds: int | None = None
    output_artifact_ids: list[Any] = Field(default_factory=list)
    tool_versions_json: dict[str, Any] = Field(default_factory=dict)
    quality_json: dict[str, Any] = Field(default_factory=dict)
    base_model_license: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    requires_gpu: bool
    created_at: datetime

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failure(self) -> FailureOut | None:
        """Code of the error summary and the SEPARATE raw output (`error_message` is unchanged)."""
        return failure_out(EXPORT, self.error_message, self.error_code)


class ExportJobDetail(ExportJobOut):
    config_json: dict[str, Any] = Field(default_factory=dict)
    log_tail: str | None = None
    artifacts: list[FileNode] = Field(default_factory=list)


# --- Local models (GitHub #4) ---------------------------------------------------


class LocalModelRootOut(BaseModel):
    """Scanned root: the local model directory or the Ollama store."""

    source: str
    path: str
    writable: bool


class LocalModelCandidateOut(BaseModel):
    """Local model that can be added to the catalog (file info; weights are not read)."""

    path: str
    format: str
    source: str
    name: str
    size_bytes: int
    file_count: int
    # If there is a record with the same path in the catalog, its id.
    imported_base_model_id: uuid.UUID | None = None


class LocalModelListOut(BaseModel):
    # Off if no root is defined: the UI shows the setup step.
    enabled: bool
    roots: list[LocalModelRootOut] = Field(default_factory=list)
    candidates: list[LocalModelCandidateOut] = Field(default_factory=list)
    # Whether uploads are possible (whether a writable local model directory exists).
    uploads_enabled: bool = False
    truncated: bool = False


class LocalModelPathRequest(BaseModel):
    """Absolute path on the server. Data, not a command: paths outside the defined roots
    are rejected."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1, max_length=1000)


class LocalModelImportRequest(LocalModelPathRequest):
    display_name: str | None = Field(default=None, min_length=1, max_length=200)
    notes: str | None = Field(default=None, max_length=2000)
    overwrite: bool = False


class LocalModelPreview(BaseModel):
    """PREVIEW of what will be written to the catalog. Nothing is saved."""

    key: str
    display_name: str
    local_path: str
    source: str
    weights_format: str
    weights_bytes: int | None = None
    weights_quantization: str | None = None
    family: str
    modality: str
    task_types: list[str] = Field(default_factory=list)
    param_count: int
    # If the safetensors header could not be read, estimated from size / dtype bytes.
    param_count_estimated: bool = False
    context_length: int
    hidden_size: int | None = None
    num_layers: int | None = None
    num_attention_heads: int | None = None
    num_key_value_heads: int | None = None
    vocab_size: int | None = None
    license: str | None = None
    license_url: str | None = None
    has_chat_template: bool = False
    missing_for_vram: list[str] = Field(default_factory=list)
    # Codes (UI `localModels.warnings.<code>`): param_count_estimated,
    # no_chat_template.
    warnings: list[str] = Field(default_factory=list)
    gguf: dict[str, Any] | None = None
    already_exists: bool = False


class LocalUploadFileIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Relative path inside the folder (e.g. `tokenizer_config.json`,
    # `model-00001-of-00002.safetensors`).
    path: str = Field(min_length=1, max_length=400)
    size_bytes: int = Field(ge=0, le=2**40)


class LocalUploadStart(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    files: list[LocalUploadFileIn] = Field(min_length=1, max_length=64)


class LocalUploadFileOut(BaseModel):
    path: str
    size_bytes: int
    received_bytes: int


class LocalUploadStatus(BaseModel):
    id: uuid.UUID
    name: str
    format: str
    files: list[LocalUploadFileOut]
    # Chunk size (bytes) the client will send.
    chunk_bytes: int
    complete: bool


class LocalUploadChunkOut(BaseModel):
    index: int
    received_bytes: int


class LocalUploadComplete(BaseModel):
    """The upload was opened for scanning; this path is inspected and added to the catalog."""

    path: str
    format: str


class BaseModelDeleteOut(BaseModel):
    # If in use (training, session, version) the record is not deleted, it is disabled.
    deleted: bool
    disabled: bool
    files_deleted: bool
