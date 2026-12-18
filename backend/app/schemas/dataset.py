"""Dataset schemas."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.enums import (
    DataClassification,
    DatasetFileRole,
    DatasetFormat,
    Modality,
    TaskType,
)
from app.schemas.common import ORMModel


class SplitConfigIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train_ratio: float = Field(default=0.8, ge=0.0, le=1.0)
    validation_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    test_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    stratify_by: str | None = Field(default=None, max_length=80)
    group_by: str | None = Field(default=None, max_length=80)

    @model_validator(mode="after")
    def _sum_to_one(self) -> SplitConfigIn:
        total = self.train_ratio + self.validation_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError("The split ratios must add up to 1.0.")
        if self.train_ratio <= 0:
            raise ValueError("train_ratio must be greater than zero.")
        return self


# Every format belongs to ONE modality. The modality used to be taken
# independently of the format, with `text` as default: a client that sent no
# modality (old UI, API) registered a tabular or image dataset as `text`.
# Training preflight always rejected that dataset with `modality_mismatch`;
# the dataset could never be trained.
FORMAT_MODALITY: dict[DatasetFormat, Modality] = {
    DatasetFormat.ASR_MANIFEST: Modality.AUDIO,
    DatasetFormat.AUDIO_CLASSIFICATION: Modality.AUDIO,
    DatasetFormat.IMAGE_CLASSIFICATION: Modality.IMAGE,
    DatasetFormat.TABULAR: Modality.TABULAR,
}


def implied_modality(dataset_format: DatasetFormat) -> Modality:
    return FORMAT_MODALITY.get(dataset_format, Modality.TEXT)


def _resolve_modality(model: BaseModel, dataset_format: DatasetFormat) -> Modality:
    """The modality follows from the format.

    `text` is the default and clients often send it explicitly (the old UI also
    sent `text` for tables); it is corrected to the format's modality. If another
    modality that was explicitly CHOSEN conflicts with the format, that is a
    conflict of intent and is rejected.
    """
    implied = implied_modality(dataset_format)
    modality = model.modality  # type: ignore[attr-defined]
    if "modality" not in model.model_fields_set:
        return implied
    audio_formats = {DatasetFormat.ASR_MANIFEST, DatasetFormat.AUDIO_CLASSIFICATION}
    if modality == Modality.AUDIO and dataset_format not in audio_formats:
        raise ValueError("The audio modality requires one of the audio formats.")
    if modality == Modality.TEXT and dataset_format in audio_formats:
        raise ValueError("An audio format cannot be used with the text modality.")
    if modality not in {Modality.TEXT, implied}:
        raise ValueError(
            f"The '{dataset_format}' format has the '{implied}' modality; '{modality}' "
            "was selected."
        )
    return implied


class DatasetCreate(BaseModel):
    project_id: uuid.UUID
    name: str = Field(min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=8000)
    modality: Modality = Modality.TEXT
    task_type: TaskType
    dataset_format: DatasetFormat
    license: str | None = Field(default=None, max_length=120)
    tags: list[str] = Field(default_factory=list, max_length=20)
    classification: DataClassification = DataClassification.INTERNAL
    retention_note: str | None = Field(default=None, max_length=4000)
    deidentified: bool | None = None

    @model_validator(mode="after")
    def _modality_matches_format(self) -> DatasetCreate:
        self.modality = _resolve_modality(self, self.dataset_format)
        return self


class DatasetUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=8000)
    license: str | None = Field(default=None, max_length=120)
    tags: list[str] | None = Field(default=None, max_length=20)
    classification: DataClassification | None = None
    retention_note: str | None = Field(default=None, max_length=4000)
    deidentified: bool | None = None


class DatasetFileOut(ORMModel):
    id: uuid.UUID
    filename: str
    role: str
    size_bytes: int
    sha256: str | None = None
    row_count: int | None = None
    content_type: str | None = None
    created_at: datetime


class DatasetVersionOut(ORMModel):
    id: uuid.UUID
    dataset_id: uuid.UUID
    version_no: int
    status: str
    content_hash: str | None = None
    split_hash: str | None = None
    row_count: int | None = None
    size_bytes: int
    is_immutable: bool
    notes: str | None = None
    derived_from_version_id: uuid.UUID | None = None
    created_at: datetime


class DatasetVersionDetail(DatasetVersionOut):
    stats_json: dict[str, Any] = Field(default_factory=dict)
    split_config_json: dict[str, Any] = Field(default_factory=dict)
    validation_errors_json: list[Any] = Field(default_factory=list)
    lineage_json: dict[str, Any] = Field(default_factory=dict)
    files: list[DatasetFileOut] = Field(default_factory=list)


class DatasetOut(ORMModel):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    description: str | None = None
    modality: str
    task_type: str
    dataset_format: str
    license: str | None = None
    tags: list[Any] = Field(default_factory=list)
    classification: str
    # Provenance: where the data came from. The dataset card and model card write it.
    source_type: str = "upload"
    source_ref: str | None = None
    # Remote import details: config/split/file, field mapping, imported and
    # skipped row counts (`imported_rows`, `skipped_rows`).
    source_meta_json: dict[str, Any] = Field(default_factory=dict)
    retention_note: str | None = None
    deidentified: bool | None = None
    # An archived dataset is read-only; it does not appear in the list.
    archived_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class DatasetDetail(DatasetOut):
    latest_version: DatasetVersionOut | None = None
    version_count: int = 0


class DatasetListItem(DatasetOut):
    """List row: the latest version summary comes with the response.

    The list page used to fetch a separate version list for each row
    (26 requests for a 25-row page) and used only the first one.
    """

    latest_version: DatasetVersionOut | None = None
    version_count: int = 0


class VersionCreate(BaseModel):
    notes: str | None = Field(default=None, max_length=4000)
    split_config: SplitConfigIn = Field(default_factory=SplitConfigIn)


class UploadInit(BaseModel):
    filename: str = Field(min_length=1, max_length=300)
    role: DatasetFileRole = DatasetFileRole.RAW
    content_type: str = Field(default="application/x-ndjson", max_length=120)
    total_chunks: int = Field(default=1, ge=1, le=10_000)
    total_size_bytes: int | None = Field(default=None, ge=0)


class UploadOut(ORMModel):
    id: uuid.UUID
    filename: str
    role: str
    s3_key: str
    total_chunks: int | None = None
    received_chunks: list[Any] = Field(default_factory=list)
    size_bytes: int
    completed_at: datetime | None = None


class FinalizeRequest(BaseModel):
    # If not given, the setting saved when the version was created is used.
    split_config: SplitConfigIn | None = None
    leakage_threshold: float = Field(default=0.8, ge=0.5, le=1.0)


class DatasetCardOut(ORMModel):
    dataset_id: uuid.UUID
    generated_markdown: str
    edited_markdown: str | None = None
    updated_at: datetime


class DatasetCardUpdate(BaseModel):
    edited_markdown: str = Field(max_length=200_000)


class DatasetPreviewRow(BaseModel):
    line: int
    split: str | None = None
    data: dict[str, Any]
    # The file the row came from (in multi-file versions the row number alone
    # does not identify the row).
    file: str | None = None
    # The preview shortens very long text fields; the full value is in the file.
    truncated: bool = False


class DatasetPreview(BaseModel):
    format: str
    rows: list[DatasetPreviewRow]
    total: int


class RemoteInspectRequest(BaseModel):
    """Request to inspect a remote source. Nothing is saved."""

    model_config = ConfigDict(extra="forbid")

    source_type: Literal["huggingface", "kaggle"]
    source_ref: str = Field(min_length=3, max_length=300)
    # Hugging Face: which config/split. Kaggle: which CSV in the archive.
    config: str | None = Field(default=None, max_length=120)
    split: str | None = Field(default=None, max_length=120)
    file: str | None = Field(default=None, max_length=300)
    # The suggested field mapping is produced for this target.
    dataset_format: DatasetFormat


class RemoteInspectResult(BaseModel):
    source_type: str
    ref: str
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    # HF: [{config, split}], Kaggle: files in the archive.
    available: list[dict[str, str]] = Field(default_factory=list)
    available_files: list[str] = Field(default_factory=list)
    config: str | None = None
    split: str | None = None
    file: str | None = None
    suggested_mapping: dict[str, str] = Field(default_factory=dict)
    required_fields: list[str] = Field(default_factory=list)
    optional_fields: list[str] = Field(default_factory=list)
    # Total rows in the chosen source (HF split, Kaggle CSV); empty if unknown.
    total_rows: int | None = None
    # Maximum rows that can be taken in one import.
    max_rows: int = 200_000


class RemoteImportRequest(BaseModel):
    """Start an import with the confirmed mapping."""

    model_config = ConfigDict(extra="forbid")

    project_id: uuid.UUID
    name: str = Field(min_length=2, max_length=160)
    description: str | None = Field(default=None, max_length=2000)
    source_type: Literal["huggingface", "kaggle"]
    source_ref: str = Field(min_length=3, max_length=300)
    dataset_format: DatasetFormat
    modality: Modality = Modality.TEXT
    task_type: TaskType
    config: str | None = Field(default=None, max_length=120)
    split: str | None = Field(default=None, max_length=120)
    file: str | None = Field(default=None, max_length=300)
    mapping: dict[str, str] = Field(default_factory=dict)
    # Upper bound: an import job must not fill the disk.
    limit: int = Field(default=20_000, ge=1, le=200_000)
    license: str | None = Field(default=None, max_length=120)
    # Unmapped columns stay in the row as extra fields; training scripts do not
    # read them. Uses: `group_by` in the split, the context prefix in a RAG corpus,
    # the source text of a query set (see services/rag_query_sets.py).
    keep_columns: list[str] = Field(default_factory=list, max_length=50)
    # Of rows whose mapped + kept fields are exactly the same, only one is taken.
    drop_duplicates: bool = False

    @model_validator(mode="after")
    def _modality_matches_format(self) -> RemoteImportRequest:
        self.modality = _resolve_modality(self, self.dataset_format)
        return self
