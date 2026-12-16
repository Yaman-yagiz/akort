"""Model semalari (taban katalog, ince ayarli model, versiyon, kart)."""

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
    # OKUMA ANINDA hesaplanir: dogrulamanin yapildigi GPU (verified_gpu_model)
    # bu makinenin hizlandiricisiyla ayni mi. Kayittaki ayni adli sutun
    # yalnizca "bir olcum kaydi var" demektir (bkz. `is_verified`).
    is_verified_on_this_gpu: bool
    # Herhangi bir donanimda olculmus bir dogrulama kaydi var mi. Hangi
    # donanimda oldugu `verified_gpu_model` alanindadir.
    is_verified: bool = False
    # Dogrulamanin ait oldugu GPU. Arayuz "bu GPU" iddiasini yalnizca
    # calisilan dugumle eslestiginde kurar.
    verified_gpu_model: str | None = None
    notes: str | None = None
    # Kaynak (hf | local | ollama | upload) ve agirlik bicimi (hf | gguf). GGUF
    # yalnizca cikarim oturumunda (llama.cpp) sunulur; egitilemez.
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
    """Hugging Face repo kimligi. Komut degil, veri."""

    model_config = ConfigDict(extra="forbid")

    repo_id: str = Field(min_length=2, max_length=200)


class HubImportPreview(BaseModel):
    """Kataloga ne yazilacaginin ONIZLEMESI. Hicbir sey kaydedilmez."""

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
    # Repodan okunan ham bilgi: indirme sayisi, etiketler, son degisiklik.
    hub: dict[str, Any] = Field(default_factory=dict)
    # Ayni `key` zaten katalogdaysa arayuz uzerine yazmayi teklif eder.
    already_exists: bool = False
    # VRAM hesabi icin eksik olan alanlar; bos degilse hesaplayici calismaz.
    missing_for_vram: list[str] = Field(default_factory=list)


class BaseModelCreate(BaseModel):
    """Onaylanmis onizleme kataloga yazilir."""

    model_config = ConfigDict(extra="forbid")

    repo_id: str = Field(min_length=2, max_length=200)
    display_name: str | None = Field(default=None, max_length=200)
    notes: str | None = Field(default=None, max_length=2000)
    # Ayni anahtar varsa alanlari tazelemek icin acikca istenmeli.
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
    # Birincil metrik {key, value, lower_is_better}: sunucuda belirlenir.
    # Eskiden arayuz ilk anahtari gosteriyordu (Registry'de "epoch 3,00").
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
    """Kosudan model versiyonu.

    Model iki yoldan biriyle secilir: mevcut modelin kimligi
    (`fine_tuned_model_id`) ya da bir ad (`model_name`). Ad verilirse ayni
    projede o adda model yoksa olusturulur; gorev tipi ve modalite kosunun
    sablonundan alinir. Egitimden once "uretilecek model adi" yazilmamis bir
    kosu eskiden registry'ye hic giremiyordu.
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
            raise ValueError("Model adi bos olamaz.")
        return stripped

    @model_validator(mode="after")
    def _exactly_one_model(self) -> ModelVersionCreate:
        if (self.fine_tuned_model_id is None) == (self.model_name is None):
            raise ValueError(
                "'fine_tuned_model_id' ya da 'model_name' alanlarindan TAM OLARAK biri verilmeli."
            )
        return self


class StatusChangeRequest(BaseModel):
    status: ModelVersionStatus
    # Gold set kapisi basarisizken zorlamak icin gerekce zorunludur (12.4).
    override_reason: str | None = Field(default=None, max_length=1000)


class PromoteGateResult(BaseModel):
    allowed: bool
    reason: str
    # `reason`in kodlu cumleleri ({code, params}), sirasiyla. Arayuz gerekceyi
    # `promoteGate.<kod>`dan kendi dilinde kurar; `reason` ASCII Turkce yedektir.
    reason_parts: list[dict[str, Any]] = Field(default_factory=list)
    gold_suite_id: uuid.UUID | None = None
    candidate_metrics: dict[str, Any] = Field(default_factory=dict)
    incumbent_metrics: dict[str, Any] = Field(default_factory=dict)
    comparison: dict[str, Any] = Field(default_factory=dict)
    requires_override: bool = False
    # Uyum dosyasinin eksik maddeleri. Bos ise dosya tam.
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
    """Kaynak: egitilmis bir model versiyonu YA DA katalogdaki bir taban model.

    Taban modelden (egitimsiz) yalnizca GGUF uretilir; is hangi projede
    kaydedilecekse `project_id` verilir (imatrix ve degerlendirme veri setleri
    o projeden okunur).
    """

    model_version_id: uuid.UUID | None = None
    base_model_id: uuid.UUID | None = None
    project_id: uuid.UUID | None = None
    target: ExportTarget
    config: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one_source(self) -> ExportCreate:
        if (self.model_version_id is None) == (self.base_model_id is None):
            raise ValueError("model_version_id ya da base_model_id'den yalnizca biri verilmeli")
        if self.base_model_id is not None and self.project_id is None:
            raise ValueError("taban modelden export icin project_id gerekir")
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
        """Hata ozetinin kodu ve AYRI ham ciktisi (`error_message` degismez)."""
        return failure_out(EXPORT, self.error_message, self.error_code)


class ExportJobDetail(ExportJobOut):
    config_json: dict[str, Any] = Field(default_factory=dict)
    log_tail: str | None = None
    artifacts: list[FileNode] = Field(default_factory=list)


# --- Yerel modeller (GitHub #4) -------------------------------------------------


class LocalModelRootOut(BaseModel):
    """Taranan kok: yerel model dizini ya da Ollama deposu."""

    source: str
    path: str
    writable: bool


class LocalModelCandidateOut(BaseModel):
    """Kataloga eklenebilecek yerel model (dosya bilgisi; agirlik okunmaz)."""

    path: str
    format: str
    source: str
    name: str
    size_bytes: int
    file_count: int
    # Ayni yolla katalogda kayit varsa onun kimligi.
    imported_base_model_id: uuid.UUID | None = None


class LocalModelListOut(BaseModel):
    # Hicbir kok tanimli degilse kapali: arayuz kurulum adimini soyler.
    enabled: bool
    roots: list[LocalModelRootOut] = Field(default_factory=list)
    candidates: list[LocalModelCandidateOut] = Field(default_factory=list)
    # Yukleme yapilabilir mi (yazilabilir yerel model dizini var mi).
    uploads_enabled: bool = False
    truncated: bool = False


class LocalModelPathRequest(BaseModel):
    """Sunucudaki mutlak yol. Komut degil, veri: tanimli koklerin disi reddedilir."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1, max_length=1000)


class LocalModelImportRequest(LocalModelPathRequest):
    display_name: str | None = Field(default=None, min_length=1, max_length=200)
    notes: str | None = Field(default=None, max_length=2000)
    overwrite: bool = False


class LocalModelPreview(BaseModel):
    """Kataloga ne yazilacaginin ONIZLEMESI. Hicbir sey kaydedilmez."""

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
    # Safetensors basligi okunamadiysa boyut / dtype baytindan tahmin.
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
    # Kodlar (arayuz `localModels.warnings.<kod>`): param_count_estimated,
    # no_chat_template.
    warnings: list[str] = Field(default_factory=list)
    gguf: dict[str, Any] | None = None
    already_exists: bool = False


class LocalUploadFileIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Klasor ici goreli yol (or. `tokenizer_config.json`, `model-00001-of-00002.safetensors`).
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
    # Istemcinin gonderecegi parca boyutu (bayt).
    chunk_bytes: int
    complete: bool


class LocalUploadChunkOut(BaseModel):
    index: int
    received_bytes: int


class LocalUploadComplete(BaseModel):
    """Yukleme taramaya acildi; bu yol incelenip kataloga eklenir."""

    path: str
    format: str


class BaseModelDeleteOut(BaseModel):
    # Kullanimdaysa (egitim, oturum, versiyon) kayit silinmez, devre disi kalir.
    deleted: bool
    disabled: bool
    files_deleted: bool
