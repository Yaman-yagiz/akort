"""Veri seti semalari."""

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
            raise ValueError("Split oranlarinin toplami 1.0 olmalidir.")
        if self.train_ratio <= 0:
            raise ValueError("train_ratio sifirdan buyuk olmalidir.")
        return self


# Her format TEK bir modaliteye aittir. Modalite eskiden formattan bagimsiz
# alindi ve varsayilani `text` idi: modalite gondermeyen istemci (eski arayuz,
# API) tablo ya da gorsel veri setini `text` olarak kaydediyordu. Egitim on-ucusu
# o veri setini `modality_mismatch` ile hep reddetti; veri seti hic egitilemedi.
FORMAT_MODALITY: dict[DatasetFormat, Modality] = {
    DatasetFormat.ASR_MANIFEST: Modality.AUDIO,
    DatasetFormat.AUDIO_CLASSIFICATION: Modality.AUDIO,
    DatasetFormat.IMAGE_CLASSIFICATION: Modality.IMAGE,
    DatasetFormat.TABULAR: Modality.TABULAR,
}


def implied_modality(dataset_format: DatasetFormat) -> Modality:
    return FORMAT_MODALITY.get(dataset_format, Modality.TEXT)


def _resolve_modality(model: BaseModel, dataset_format: DatasetFormat) -> Modality:
    """Modalite formattan cikar.

    `text` varsayilandir ve istemciler onu cogu zaman acikca gonderir (eski
    arayuz tablo icin de `text` gonderiyordu); formatin modalitesiyle
    duzeltilir. Acikca SECILMIS baska bir modalite formatla celisiyorsa bu
    niyet catismasidir ve reddedilir.
    """
    implied = implied_modality(dataset_format)
    modality = model.modality  # type: ignore[attr-defined]
    if "modality" not in model.model_fields_set:
        return implied
    audio_formats = {DatasetFormat.ASR_MANIFEST, DatasetFormat.AUDIO_CLASSIFICATION}
    if modality == Modality.AUDIO and dataset_format not in audio_formats:
        raise ValueError("Ses modalitesi icin ses formatlarindan biri secilmelidir.")
    if modality == Modality.TEXT and dataset_format in audio_formats:
        raise ValueError("Metin modalitesinde ses formati kullanilamaz.")
    if modality not in {Modality.TEXT, implied}:
        raise ValueError(
            f"'{dataset_format}' formati '{implied}' modalitesindedir; '{modality}' secildi."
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
    # Koken: veri nereden geldi. Dataset card ve model card bunu yazar.
    source_type: str = "upload"
    source_ref: str | None = None
    # Uzak import ayrintisi: config/split/dosya, alan eslemesi, alinan ve
    # atlanan satir sayilari (`imported_rows`, `skipped_rows`).
    source_meta_json: dict[str, Any] = Field(default_factory=dict)
    retention_note: str | None = None
    deidentified: bool | None = None
    # Arsivlenmis veri seti salt-okunurdur; listede gorunmez.
    archived_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class DatasetDetail(DatasetOut):
    latest_version: DatasetVersionOut | None = None
    version_count: int = 0


class DatasetListItem(DatasetOut):
    """Liste satiri: son versiyon ozeti yanitla gelir.

    Eskiden liste sayfasi her satir icin ayri bir versiyon listesi cekiyordu
    (25 satirlik sayfada 26 istek) ve yalnizca ilkini kullaniyordu.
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
    # Verilmezse versiyon olusturulurken kaydedilen ayar kullanilir.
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
    # Satirin geldigi dosya (cok dosyali versiyonlarda satir numarasi tek
    # basina satiri tanimlamaz).
    file: str | None = None
    # Onizleme cok uzun metin alanlarini kisaltir; tam hali dosyadadir.
    truncated: bool = False


class DatasetPreview(BaseModel):
    format: str
    rows: list[DatasetPreviewRow]
    total: int


class RemoteInspectRequest(BaseModel):
    """Uzak kaynagi inceleme istegi. Hicbir sey kaydedilmez."""

    model_config = ConfigDict(extra="forbid")

    source_type: Literal["huggingface", "kaggle"]
    source_ref: str = Field(min_length=3, max_length=300)
    # Hugging Face: hangi config/split. Kaggle: arsivdeki hangi CSV.
    config: str | None = Field(default=None, max_length=120)
    split: str | None = Field(default=None, max_length=120)
    file: str | None = Field(default=None, max_length=300)
    # Onerilen alan eslemesi bu hedefe gore uretilir.
    dataset_format: DatasetFormat


class RemoteInspectResult(BaseModel):
    source_type: str
    ref: str
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    # HF: [{config, split}], Kaggle: arsivdeki dosyalar.
    available: list[dict[str, str]] = Field(default_factory=list)
    available_files: list[str] = Field(default_factory=list)
    config: str | None = None
    split: str | None = None
    file: str | None = None
    suggested_mapping: dict[str, str] = Field(default_factory=dict)
    required_fields: list[str] = Field(default_factory=list)
    optional_fields: list[str] = Field(default_factory=list)
    # Secilen kaynakta (HF split'i, Kaggle CSV'si) toplam satir; bilinmiyorsa bos.
    total_rows: int | None = None
    # Bir ice aktarmada alinabilecek en fazla satir.
    max_rows: int = 200_000


class RemoteImportRequest(BaseModel):
    """Onaylanan esleme ile import baslatir."""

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
    # Ust sinir: bir import isi diski doldurmamali.
    limit: int = Field(default=20_000, ge=1, le=200_000)
    license: str | None = Field(default=None, max_length=120)
    # Eslenmeyen kolonlar satirda ek alan olarak kalir; egitim betikleri onlari
    # okumaz. Kullanim: split'te `group_by`, RAG korpusunda baglam oneki,
    # sorgu kumesinin kaynak metni (bkz. services/rag_query_sets.py).
    keep_columns: list[str] = Field(default_factory=list, max_length=50)
    # Eslenen + korunan alanlari birebir ayni satirlardan yalnizca biri alinir.
    drop_duplicates: bool = False

    @model_validator(mode="after")
    def _modality_matches_format(self) -> RemoteImportRequest:
        self.modality = _resolve_modality(self, self.dataset_format)
        return self
