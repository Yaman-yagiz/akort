"""Field constants.

Constrained strings (VARCHAR, no CHECK, the service layer validates) are used
in the database instead of native enums; so adding a new value does not need a
type change in a migration.
"""

from __future__ import annotations

from enum import StrEnum


class RoleName(StrEnum):
    ADMIN = "admin"
    RESEARCHER = "researcher"
    VIEWER = "viewer"


class ProjectDomain(StrEnum):
    CYBERSECURITY = "cybersecurity"
    HEALTH = "health"
    GENERAL = "general"


class Modality(StrEnum):
    TEXT = "text"
    AUDIO = "audio"
    IMAGE = "image"
    TABULAR = "tabular"


class TaskType(StrEnum):
    TEXT_CLASSIFICATION = "text-classification"
    TOKEN_CLASSIFICATION = "token-classification"  # noqa: S105 - task name, not a secret
    LLM_SFT = "llm-sft"
    LLM_PREFERENCE = "llm-preference"
    LLM_PRETRAIN = "llm-pretrain"
    EMBEDDING = "embedding"
    RERANKING = "reranking"
    ASR = "asr"
    AUDIO_CLASSIFICATION = "audio-classification"
    IMAGE_CLASSIFICATION = "image-classification"
    TABULAR_CLASSIFICATION = "tabular-classification"


class DataClassification(StrEnum):
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


class DatasetVersionStatus(StrEnum):
    UPLOADING = "uploading"
    VALIDATING = "validating"
    READY = "ready"
    INVALID = "invalid"


class DatasetFileRole(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
    RAW = "raw"
    MANIFEST = "manifest"
    # Media asset: image, audio or another binary file. It is NOT PARSED as
    # JSONL; files with rows refer to it only by relative path. Without this
    # role the validator would take a PNG for broken JSONL.
    ASSET = "asset"


class DatasetFormat(StrEnum):
    """File format contracts from Section 6.3."""

    TEXT_CLASSIFICATION = "text-classification"
    TOKEN_CLASSIFICATION = "token-classification"  # noqa: S105 - task name, not a secret
    INSTRUCTION = "instruction"
    MESSAGES = "messages"
    SHAREGPT = "sharegpt"
    PREFERENCE = "preference"
    RAW_TEXT = "raw-text"
    EMBEDDING_TRIPLET = "embedding-triplet"
    RERANK_PAIR = "rerank-pair"
    ASR_MANIFEST = "asr-manifest"
    AUDIO_CLASSIFICATION = "audio-classification"
    IMAGE_CLASSIFICATION = "image-classification"
    TABULAR = "tabular"


class JobStatus(StrEnum):
    QUEUED = "queued"
    PREPARING = "preparing"
    RUNNING = "running"
    # There is no `paused`: no code path moved to it. The equivalent of pausing
    # is cancel (a checkpoint is written on SIGTERM) and resume from that checkpoint.
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    ORPHANED = "orphaned"


TERMINAL_JOB_STATUSES = frozenset({JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED})


class JobErrorCode(StrEnum):
    OOM = "oom"
    # The container exceeded host RAM (OOMKilled); not GPU memory.
    HOST_OOM = "host_oom"
    DATA_ERROR = "data_error"
    # Loss or gradient norm is NaN/inf: the script stopped training (root cause in the text).
    NON_FINITE_LOSS = "non_finite_loss"
    RUNTIME = "runtime"
    VALIDATION = "validation"
    CANCELLED = "cancelled"
    ORPHANED = "orphaned"
    INFRASTRUCTURE = "infrastructure"
    # Disk usage exceeded the stop threshold during the run; training was stopped
    # after writing a checkpoint (DISK_RUNTIME_STOP_PERCENT).
    DISK_FULL = "disk_full"
    # Training finished, a later step (repro package, model version,
    # log archive...) failed. The job's status is still `completed`:
    # what the container did does not change because the platform had
    # trouble recording it.
    POST_PROCESSING = "post_processing"


class ModelVersionStatus(StrEnum):
    DRAFT = "draft"
    VALIDATED = "validated"
    PROMOTED = "promoted"
    ARCHIVED = "archived"


class ExportTarget(StrEnum):
    ADAPTER_ONLY = "adapter-only"
    MERGED_SAFETENSORS = "merged-safetensors"
    GGUF = "gguf"
    VLLM_READY = "vllm-ready"
    OLLAMA_MODELFILE = "ollama-modelfile"
    # The one package that works for every template: weights + model card +
    # metrics + hashes in a single zip. Needs no adapter, causal LM or
    # GPU - its only input is a checkpoint directory.
    BUNDLE_ZIP = "bundle-zip"
    # Publishing: weights + model card are uploaded to the Hugging Face Hub.
    HF_HUB = "huggingface-hub"


class ExportStatus(StrEnum):
    QUEUED = "queued"
    PREPARING = "preparing"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ArtifactType(StrEnum):
    CHECKPOINT = "checkpoint"
    ADAPTER = "adapter"
    MERGED_MODEL = "merged-model"
    GGUF = "gguf"
    MODELFILE = "modelfile"
    SAMPLES = "samples"
    REPRO = "repro"
    LOG_ARCHIVE = "log-archive"
    EVALUATION = "evaluation"
    DATASET_EXPORT = "dataset-export"


class EvaluationStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ComputeProviderKind(StrEnum):
    LOCAL_DOCKER = "local-docker"
    # Runs training as a subprocess on the host (Apple Silicon / MPS).
    LOCAL_PROCESS = "local-process"
    MOCK = "mock"


class AuditResult(StrEnum):
    SUCCESS = "success"
    DENIED = "denied"
    ERROR = "error"


class JobEventType(StrEnum):
    PROGRESS = "progress"
    METRIC = "metric"
    # Metrics of the saved model (best checkpoint): a summary, not a series point.
    FINAL_METRICS = "final_metrics"
    CHECKPOINT = "checkpoint"
    SAMPLE_GENERATION = "sample_generation"
    STAGE = "stage"
    WARNING = "warning"
    ERROR = "error"
    LOG = "log"
    STATUS = "status"
    HEARTBEAT = "heartbeat"
    TELEMETRY = "telemetry"


class TrainingStage(StrEnum):
    QUEUED = "queued"
    # With multiple slots: the job is ready and waits for room in the memory ledger
    # (services/admission).
    WAITING_FOR_MEMORY = "waiting_for_memory"
    LOADING_MODEL = "loading_model"
    TOKENIZING = "tokenizing"
    PREPROCESSING = "preprocessing"
    TRAINING = "training"
    EVALUATING = "evaluating"
    SAVING = "saving"
    DONE = "done"


class LabelProjectStatus(StrEnum):
    ACTIVE = "active"
    COMPLETED = "completed"
    ARCHIVED = "archived"


class LabelTaskStatus(StrEnum):
    PENDING = "pending"
    ANNOTATED = "annotated"
    SKIPPED = "skipped"
    UNCERTAIN = "uncertain"


class LabelTaskKind(StrEnum):
    TEXT_CLASSIFICATION = "text-classification"
    TRANSCRIPT_CORRECTION = "transcript-correction"
    # Task type where a HUMAN also scores the samples the judge scored.
    # Same samples, same scale: only then can kappa be computed.
    JUDGE_SCORE = "judge-score"
