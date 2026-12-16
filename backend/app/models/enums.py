"""Alan sabitleri.

Veritabaninda native enum yerine kisitli string (VARCHAR + CHECK yok, servis
katmani dogrular) kullanilir; boylece yeni deger eklemek migration'da tip
degisikligi gerektirmez.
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
    TOKEN_CLASSIFICATION = "token-classification"  # noqa: S105 - gorev adi, sir degil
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
    # Medya varligi: gorsel, ses veya baska ikili dosya. JSONL olarak
    # AYRISTIRILMAZ; satir iceren dosyalar ona yalnizca goreli yolla atifta
    # bulunur. Bu rol olmadan dogrulayici bir PNG'yi bozuk JSONL sanardi.
    ASSET = "asset"


class DatasetFormat(StrEnum):
    """Bolum 6.3'teki dosya formati sozlesmeleri."""

    TEXT_CLASSIFICATION = "text-classification"
    TOKEN_CLASSIFICATION = "token-classification"  # noqa: S105 - gorev adi, sir degil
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
    # `paused` yoktur: hicbir kod yolu ona gecmiyordu. Duraklatmanin karsiligi
    # iptal (SIGTERM'de checkpoint yazilir) ve o checkpoint'ten devamdir.
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    ORPHANED = "orphaned"


TERMINAL_JOB_STATUSES = frozenset({JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED})


class JobErrorCode(StrEnum):
    OOM = "oom"
    # Konteyner host RAM'ini asti (OOMKilled); GPU bellegi degil.
    HOST_OOM = "host_oom"
    DATA_ERROR = "data_error"
    # Kayip ya da gradyan normu NaN/inf: betik egitimi durdurdu (kok neden metinde).
    NON_FINITE_LOSS = "non_finite_loss"
    RUNTIME = "runtime"
    VALIDATION = "validation"
    CANCELLED = "cancelled"
    ORPHANED = "orphaned"
    INFRASTRUCTURE = "infrastructure"
    # Disk kosu sirasinda durdurma esigini asti; egitim checkpoint yazilarak
    # durduruldu (DISK_RUNTIME_STOP_PERCENT).
    DISK_FULL = "disk_full"
    # Egitim bitti, sonrasindaki adim (repro paketi, model versiyonu,
    # log arsivi...) basarisiz. Job'un durumu yine `completed`'dir:
    # konteynerin ne yaptigi, platformun onu kaydederken zorlanmasina
    # gore degismez.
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
    # Her sablon icin calisan tek paket: agirliklar + model karti +
    # metrikler + hash'ler tek bir zip icinde. Adapter, causal LM veya
    # GPU gerektirmez - girdisi yalnizca bir checkpoint dizinidir.
    BUNDLE_ZIP = "bundle-zip"
    # Yayinlama: agirliklar + model card Hugging Face Hub'a yuklenir.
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
    # Egitimi host uzerinde alt process olarak calistirir (Apple Silicon / MPS).
    LOCAL_PROCESS = "local-process"
    MOCK = "mock"


class AuditResult(StrEnum):
    SUCCESS = "success"
    DENIED = "denied"
    ERROR = "error"


class JobEventType(StrEnum):
    PROGRESS = "progress"
    METRIC = "metric"
    # Kaydedilen modelin (en iyi checkpoint) metrikleri: ozet, seri noktasi degil.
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
    # Coklu yuvada: is hazir, bellek defterinde yer bekliyor (services/admission).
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
    # Yargicin puanladigi ornekleri INSANIN da puanladigi gorev tipi.
    # Ayni ornek, ayni olcek: kappa ancak boyle hesaplanabilir.
    JUDGE_SCORE = "judge-score"
