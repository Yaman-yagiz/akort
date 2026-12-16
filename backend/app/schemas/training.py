"""Egitim job/run semalari."""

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
    # Onceki bir model versiyonunun agirliklarindan baslatilabilir mi.
    # Arayuz bunu SORAR, hangi sablonlarin zincirlenebildigini kendi
    # icinde listelemez: elle tutulan bir liste kaynaktan geri kalir.
    supports_init_from: bool
    tags: list[str]
    config_schema: dict[str, Any]
    # Bu makinenin yetenegine gore degistirilen varsayilanlar ve NEDENI.
    # `config_schema` icindeki `default` degerleri bunlarla zaten
    # guncellenmistir; bu blok arayuzun "neden" satirini yazabilmesi icin.
    # Bos: dugum bilinmiyor ya da degisiklik gerekmiyor.
    hardware_defaults: dict[str, Any] = Field(default_factory=dict)


class PreflightRequest(BaseModel):
    project_id: uuid.UUID
    template_key: str = Field(max_length=80)
    config: dict[str, Any] = Field(default_factory=dict)
    dataset_version_id: uuid.UUID | None = None
    base_model_id: uuid.UUID | None = None
    # Onceki bir versiyonun agirliklarindan baslama. Eskiden bu alan yoktu:
    # istemcinin gonderdigi deger sessizce atiliyor, onizleme
    # `init_from_weights: null` gosteriyordu ama gercek kosu agirliklari
    # yukluyordu (BUG-training-10).
    init_from_model_version_id: uuid.UUID | None = None
    # Birden fazla GPU'lu makinede kart (NVML dizini); bos = Otomatik.
    device_index: int | None = Field(default=None, ge=0, le=63)


class PreflightIssue(BaseModel):
    code: str
    severity: str  # error | warning | info
    message: str
    field: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)
    # Sorunu gideren YAPISAL config yamasi (or. {"quantization": "none",
    # "optim": "adamw_torch"}). Arayuz bunu tek tikla uygular. Yalnizca
    # config degistirerek cozulebilen sorunlarda doludur; veri seti veya
    # model secimi gerektiren sorunlarda None kalir.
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
    # Olcume dayali sure tahmini (ayni sablon + taban model + donanimdaki
    # gecmis kosularin olculen adim/sn'i). Gecmis yoksa `measured=False`
    # ve bir neden kodu doner; sayi uydurulmaz.
    duration_estimate: dict[str, Any] | None = None
    # Kontrolun yapildigi dugum: {backend, gpu_model, supports_bitsandbytes}.
    # Dugum bilinmiyorsa bos.
    hardware: dict[str, Any] = Field(default_factory=dict)
    # Egitim arka ucu karari: {requested, backend: hf|unsloth, reasons}.
    # Arka uc secimi sunmayan sablonda bos (services/training_backend.py).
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
    # Tokenizasyon onizlemesi gerektiren sablonlarda zorunlu (Bolum 7.3b).
    tokenization_preview_fingerprint: str | None = Field(default=None, max_length=64)
    # Aga cikis is basina secilmez: kurulumun ALLOW_TRAINING_EGRESS ayari ve
    # on-ucusun `egress_*` denetimi belirler. Eski `allow_model_download` alani
    # hicbir isi etkilemiyordu; gonderilirse yok sayilir.
    resume_from_checkpoint_id: uuid.UUID | None = None
    # Onceki bir model versiyonunun AGIRLIKLARINDAN baslat (SFT -> DPO).
    # `resume_from_checkpoint_id` ile ayni anda verilemez: biri egitim
    # durumunu geri yukler, digeri sifirdan baslar.
    init_from_model_version_id: uuid.UUID | None = None
    # Birden fazla GPU'lu makinede kart (NVML dizini); bos = Otomatik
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
    # Isin kostugu egitim arka ucu: `hf` | `unsloth`; secim sunmayan sablonda None.
    training_backend: str | None = None
    # Istenen kart; bos = Otomatik.
    requested_device_index: int | None = None
    tags: list[Any] = Field(default_factory=list)
    retry_of_job_id: uuid.UUID | None = None
    # Devam isinin kaynagi (BUG-training-8: devam `retry_of_job_id` tasimaz;
    # o alan otomatik kucultmeli yeniden denemedir).
    resume_from_checkpoint_id: uuid.UUID | None = None
    created_at: datetime
    # Son kosunun birincil metrigi {key, value, lower_is_better}; sunucuda
    # tek kaynaktan belirlenir (metric_semantics). Listelerde doldurulur.
    primary_metric: dict[str, Any] | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failure(self) -> FailureOut | None:
        """Hata ozetinin kodu ve AYRI ham ciktisi (`error_message` degismez)."""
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
    # Is konteynerinin host bellek tepesi (cgroup anon + shmem); bos = olculmedi.
    peak_host_ram_mb: int | None = None
    # Kosunun kostugu kart (NVML dizini); bos = bilinmiyor.
    device_index: int | None = None
    avg_gpu_utilization: float | None = None
    duration_seconds: int | None = None
    final_metrics_json: dict[str, Any] = Field(default_factory=dict)
    # Kaynak ozeti: sure, GPU-saat, toplam token, FLOP, enerji. Kaydedilen
    # alanlardan TURETILIR, ayrica saklanmaz.
    resource_usage: dict[str, Any] = Field(default_factory=dict)
    primary_metric: dict[str, Any] | None = None
    is_mock: bool
    auto_downscaled: bool
    downscale_note: str | None = None
    last_heartbeat_at: datetime | None = None
    # Son-islem bitti (model versiyonu, retention, repro hazir); bos = kosmadi ya da suruyor.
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
    # Seyreltmeden ONCEKI nokta sayisi (istenen aralikta) ve seyreltme yapildi mi.
    # `downsampled=True` ise noktalar min/max kovalaridir; ilk ve son nokta
    # her zaman dahildir.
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
    """Hiperparametre taramasi.

    `search_space` alan adindan degerlere esler. Iki bicim kabul edilir:
    liste (`{"learning_rate": [1e-5, 5e-5]}`) ya da aralik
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
    # Bos ise sablonun dogal metrigi (`services/sweeps.SWEEP_METRICS`). Eskiden
    # varsayilan `eval/loss` idi; tablo sablonu bu metrigi uretmez.
    metric_key: str | None = Field(default=None, max_length=80)
    dataset_version_id: uuid.UUID | None = None
    base_model_id: uuid.UUID | None = None
    fine_tuned_model_name: str | None = Field(default=None, max_length=160)
    tokenization_preview_fingerprint: str | None = Field(default=None, max_length=64)
    priority: int = Field(default=100, ge=1, le=1000)


class SweepPlanRequest(SweepCreate):
    """Taramayi olusturmadan on-ucus plani; ad henuz verilmemis olabilir."""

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
    # Her denemede ortak olan sorunlar: taramanin kendisine aittir.
    common_issues: list[dict[str, Any]] = Field(default_factory=list)
    metric_key: str
    lower_is_better: bool
    metric_options: list[str]
    requires_tokenization_preview: bool = False
    estimated_seconds: float | None = None
    estimated_trials: int = 0


class SweepUpdate(BaseModel):
    """Siralama metrigi sonradan degistirilebilir; denemeler yeniden kosmaz."""

    model_config = ConfigDict(extra="forbid")

    metric_key: str = Field(min_length=1, max_length=80)


class JobDeleteResult(BaseModel):
    """Egitim silmenin sonucu."""

    message: str
    runs_deleted: int
    objects_deleted: int
    model_deleted: int


class SweepDeleteResult(BaseModel):
    """Silmenin sonucu: kac deneme silindi, kaci egitim olarak kaldi."""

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
    # On-ucusun reddettigi kombinasyonlar SESSIZCE atilmaz.
    rejected_json: list[Any] = Field(default_factory=list)
    status: str
    created_at: datetime


class SweepDetail(SweepOut):
    summary: dict[str, Any] = Field(default_factory=dict)
