"""Development inference: session settings, sessions and capacity measurements.

Engine settings are ALLOWLISTED and typed: no command string or free-form flag
is taken from the user. Each field is converted to a known vLLM flag in
`services/inference.vllm_args`; the container also checks the flag list
(training/inference/serve.py).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

from app.schemas.common import ORMModel
from app.schemas.failure import FailureOut, failure_out
from app.services.failure_text import INFERENCE

Engine = Literal["vllm", "tensorrt-llm", "transformers", "pooling", "llama.cpp"]
# Engine of a text-generating session on NVIDIA (services/inference_engines.py).
# `auto`: the faster one if both engines were measured on the same model, otherwise vLLM.
EngineChoice = Literal["auto", "vllm", "tensorrt-llm", "llama.cpp"]
# Which weights a model version is served with (services/inference.resolve_source).
# `auto`: the completed merged export of the LoRA version if there is one,
# otherwise the adapter. `adapter`: always base + LoRA. `merged`: a merged
# export is required; without it the session does not open.
SessionWeights = Literal["auto", "adapter", "merged"]


ReasoningParser = Literal["qwen3", "deepseek_r1"]
REASONING_PARSERS: tuple[str, ...] = get_args(ReasoningParser)


class SessionConfig(BaseModel):
    """Engine settings. Most fields are meaningful only for vLLM."""

    model_config = ConfigDict(extra="forbid")

    max_model_len: int = Field(
        default=4096,
        ge=256,
        le=1_048_576,
        description="Maximum length of prompt + response (tokens).",
    )
    gpu_memory_utilization: float = Field(
        default=0.4,
        ge=0.05,
        le=0.95,
        description=(
            "Memory fraction vLLM reserves. On unified memory (DGX Spark) the total cannot "
            "exceed 0.5; while the session is open, the ceiling of later jobs drops by "
            "this much."
        ),
    )
    max_num_seqs: int = Field(
        default=8, ge=1, le=256, description="Number of concurrent sequences."
    )
    max_num_batched_tokens: int | None = Field(default=None, ge=256, le=262_144)
    dtype: Literal["auto", "bfloat16", "float16"] = "auto"
    kv_cache_dtype: Literal["auto", "fp8"] = "auto"
    enable_prefix_caching: bool = True
    enable_chunked_prefill: bool = True
    async_scheduling: bool = False
    enforce_eager: bool = False
    language_model_only: bool = Field(
        default=False,
        description="Does not load the image encoder of a multimodal model (frees room for KV).",
    )
    trust_remote_code: bool = Field(
        default=False,
        description="Runs the Python code in the model repository. Only for trusted models.",
    )
    attention_backend: Literal["flashinfer", "flash_attn", "triton_attn"] | None = None
    moe_backend: Literal["marlin", "triton", "cutlass", "flashinfer"] | None = None
    speculative_mtp_tokens: int | None = Field(
        default=None, ge=1, le=8, description="Number of extra tokens predicted with MTP."
    )
    load_format: Literal["auto", "safetensors", "fastsafetensors"] = "auto"
    reasoning_parser: ReasoningParser | None = None
    tool_call_parser: Literal["qwen3_xml", "hermes", "llama3_json", "mistral"] | None = None
    enable_auto_tool_choice: bool = False

    @model_validator(mode="after")
    def _tool_choice_needs_parser(self) -> SessionConfig:
        if self.enable_auto_tool_choice and not self.tool_call_parser:
            raise ValueError("enable_auto_tool_choice requires a tool_call_parser.")
        if self.max_num_batched_tokens is not None and self.max_num_batched_tokens < (
            self.max_num_seqs
        ):
            raise ValueError("max_num_batched_tokens cannot be smaller than max_num_seqs.")
        return self


class PresetOut(BaseModel):
    key: str
    engine: Engine
    base_model_hf_id: str | None = None
    config: SessionConfig
    source: str | None = None


class DeviceOption(BaseModel):
    """Card option in the session form (services/gpu_devices)."""

    index: int
    name: str
    memory_total_mb: int | None
    resident_fraction: float
    jobs_reserved_fraction: float | None = None
    memory_budget_fraction: float | None = None


class InferenceOptions(BaseModel):
    """How a session is opened on this install (the UI form is built from this)."""

    supported: bool
    engine: Engine | None
    reason: str | None = None
    unified_memory: bool
    # With unified memory, the total share of sessions cannot exceed this ratio.
    memory_fraction_cap: float
    resident_fraction: float
    default_ttl_minutes: int
    max_ttl_minutes: int
    presets: list[PresetOut]
    # Engines a text-generating session can open with (TensorRT-LLM too if its image exists).
    engines: list[Engine] = Field(default_factory=list)
    # Task types of base models that can be served in a session (the picker filters by this).
    servable_tasks: list[str] = Field(default_factory=list)
    # Smallest share that must remain for a job to start while a session is open.
    min_job_fraction: float = 0.15
    # With multiple slots (memory ledger): memory reserved by running jobs and the
    # budget available to jobs, as a ratio of the pool. None with a single slot.
    jobs_reserved_fraction: float | None = None
    memory_budget_fraction: float | None = None
    # On a machine with more than one GPU, the cards and how full each one is; empty
    # with a single card (the card picker is hidden). The top fields belong to the
    # card of the Automatic choice.
    devices: list[DeviceOption] = Field(default_factory=list)


class SessionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: uuid.UUID
    name: str = Field(min_length=2, max_length=160)
    base_model_id: uuid.UUID | None = None
    model_version_id: uuid.UUID | None = None
    preset: str | None = Field(default=None, max_length=60)
    config: SessionConfig | None = None
    ttl_minutes: int | None = Field(default=None, ge=5)
    weights: SessionWeights = "auto"
    engine: EngineChoice = "auto"
    # On a machine with more than one GPU, the card (NVML index); empty = Automatic
    # (services/gpu_devices).
    device_index: int | None = Field(default=None, ge=0, le=63)

    @model_validator(mode="after")
    def _exactly_one_source(self) -> SessionCreate:
        if (self.base_model_id is None) == (self.model_version_id is None):
            raise ValueError("Choose exactly one source: base_model_id or model_version_id.")
        if self.base_model_id is not None and self.weights != "auto":
            raise ValueError(
                "Choosing weights applies only to a session opened from a model version."
            )
        return self


class QueueRunning(BaseModel):
    """The job RUNNING at the head of the queue: kind (training, session start...) and name."""

    kind: str
    label: str | None = None


class QueueStanding(BaseModel):
    """Position of the session in the queue: 1 = next; 0 = the start job is running."""

    position: int
    ahead: int
    running: list[QueueRunning] = Field(default_factory=list)


class SessionOut(ORMModel):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    base_model_id: uuid.UUID | None
    model_version_id: uuid.UUID | None
    source_json: dict[str, Any]
    engine: str
    provider_kind: str
    config_json: dict[str, Any]
    served_model_name: str
    status: str
    ttl_minutes: int
    expires_at: datetime | None
    started_at: datetime | None
    ready_at: datetime | None
    stopped_at: datetime | None
    stop_requested_at: datetime | None
    memory_fraction: float
    # The requested card (empty = Automatic) and the card the session was placed on.
    requested_device_index: int | None = None
    device_index: int | None = None
    load_seconds: float | None
    error_code: str | None
    error_message: str | None
    created_at: datetime
    # Only for a `queued` session and if the queue record could be read.
    queue: QueueStanding | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def base_path(self) -> str:
        """`base_url` for OpenAI-compatible clients (through the Akort API)."""
        return f"/api/v1/inference/sessions/{self.id}/v1"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failure(self) -> FailureOut | None:
        return failure_out(INFERENCE, self.error_message, self.error_code)


class SessionLogs(BaseModel):
    session_id: uuid.UUID
    status: str
    log_tail: str


BENCHMARK_LEVELS = (1, 2, 4, 8, 16, 32, 64)


class BenchmarkCreate(BaseModel):
    """Capacity measurement (the same questions as Phase 5 of the DGX Spark guide)."""

    model_config = ConfigDict(extra="forbid")

    concurrency_levels: list[int] = Field(default_factory=lambda: [1, 4, 8], min_length=1)
    requests_per_level: int = Field(default=16, ge=1, le=256)
    input_tokens: int = Field(default=512, ge=16, le=131_072)
    output_tokens: int = Field(default=128, ge=1, le=8192)
    # If the same prefix repeats in every request, the prefix cache improves the
    # measurement. Default: every request is different (worst case).
    shared_prefix: bool = False

    @field_validator("concurrency_levels")
    @classmethod
    def _known_levels(cls, value: list[int]) -> list[int]:
        unknown = sorted(set(value) - set(BENCHMARK_LEVELS))
        if unknown:
            raise ValueError(
                f"Concurrency {unknown} is not supported; options: {list(BENCHMARK_LEVELS)}."
            )
        return sorted(set(value))


class ProbeRunOut(ORMModel):
    """Instruction-following probe: per-probe answer, verdict and reason; summary."""

    id: uuid.UUID
    project_id: uuid.UUID
    session_id: uuid.UUID | None
    session_snapshot_json: dict[str, Any]
    probe_set_version: str
    status: str
    results_json: list[dict[str, Any]]
    summary_json: dict[str, Any]
    error_message: str | None
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failure(self) -> FailureOut | None:
        return failure_out(INFERENCE, self.error_message)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def probe_count(self) -> int:
        """Number of probes in the set: the UI shows progress with this."""
        from app.services.instruction_probes import PROBES

        return len(PROBES)


class BenchmarkOut(ORMModel):
    id: uuid.UUID
    project_id: uuid.UUID
    session_id: uuid.UUID | None
    session_snapshot_json: dict[str, Any]
    config_json: dict[str, Any]
    status: str
    results_json: dict[str, Any]
    error_message: str | None
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failure(self) -> FailureOut | None:
        return failure_out(INFERENCE, self.error_message)


class CapacitySession(BaseModel):
    id: uuid.UUID
    name: str
    status: str
    engine: str
    # transformers: estimated memory (MB). vLLM: the reserved share (`memory_fraction`).
    estimate_mb: int | None = None
    memory_fraction: float = 0.0


class HostMemoryOut(BaseModel):
    hostname: str
    total_mb: int
    available_mb: int
    swap_used_mb: int | None = None
    reserve_mb: int
    measured_at: datetime


class InferenceCapacity(BaseModel):
    """Memory held by sessions: measured (host) and estimated, separately."""

    engine: Engine | None
    unified_memory: bool
    counts: dict[str, int]
    sessions: list[CapacitySession]
    estimated_mb: int
    reserved_fraction: float
    fraction_cap: float
    # Only for the transformers engine and if the measurement is fresh.
    host: HostMemoryOut | None = None
