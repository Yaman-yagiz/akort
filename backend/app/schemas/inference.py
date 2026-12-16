"""Gelistirme amacli cikarim: oturum ayarlari, oturumlar ve kapasite olcumleri.

Motor ayarlari BEYAZ LISTELIDIR ve tiplidir: kullanicidan hicbir komut dizesi
ya da serbest bayrak alinmaz. Her alan `services/inference.vllm_args` icinde
bilinen bir vLLM bayragina cevrilir; konteyner ayrica bayrak listesini
denetler (training/inference/serve.py).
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
# NVIDIA'da metin ureten oturumun motoru (services/inference_engines.py).
# `auto`: iki motor da ayni modelde olculduyse daha hizlisi, yoksa vLLM.
EngineChoice = Literal["auto", "vllm", "tensorrt-llm", "llama.cpp"]
# Model versiyonunun hangi agirlikla sunulacagi (services/inference.resolve_source).
# `auto`: LoRA versiyonunun tamamlanmis birlestirilmis disa aktarimi varsa o,
# yoksa adapter. `adapter`: her zaman taban + LoRA. `merged`: birlestirilmis
# disa aktarim sart; yoksa oturum acilmaz.
SessionWeights = Literal["auto", "adapter", "merged"]


ReasoningParser = Literal["qwen3", "deepseek_r1"]
REASONING_PARSERS: tuple[str, ...] = get_args(ReasoningParser)


class SessionConfig(BaseModel):
    """Motor ayarlari. Alanlarin cogu yalnizca vLLM'de anlamlidir."""

    model_config = ConfigDict(extra="forbid")

    max_model_len: int = Field(
        default=4096, ge=256, le=1_048_576, description="Istem + yanitin en uzun boyu (token)."
    )
    gpu_memory_utilization: float = Field(
        default=0.4,
        ge=0.05,
        le=0.95,
        description=(
            "vLLM'in ayirdigi bellek payi. Birlesik bellekte (DGX Spark) toplam 0,5'i "
            "gecemez; oturum acik oldukca sonraki islerin tavani bu kadar duser."
        ),
    )
    max_num_seqs: int = Field(default=8, ge=1, le=256, description="Es zamanli dizi sayisi.")
    max_num_batched_tokens: int | None = Field(default=None, ge=256, le=262_144)
    dtype: Literal["auto", "bfloat16", "float16"] = "auto"
    kv_cache_dtype: Literal["auto", "fp8"] = "auto"
    enable_prefix_caching: bool = True
    enable_chunked_prefill: bool = True
    async_scheduling: bool = False
    enforce_eager: bool = False
    language_model_only: bool = Field(
        default=False,
        description="Cok kipli modelde goruntu kodlayicisini yuklemez (KV icin yer acar).",
    )
    trust_remote_code: bool = Field(
        default=False,
        description="Model deposundaki Python kodunu calistirir. Yalnizca guvenilen modellerde.",
    )
    attention_backend: Literal["flashinfer", "flash_attn", "triton_attn"] | None = None
    moe_backend: Literal["marlin", "triton", "cutlass", "flashinfer"] | None = None
    speculative_mtp_tokens: int | None = Field(
        default=None, ge=1, le=8, description="MTP ile tahmin edilen ek token sayisi."
    )
    load_format: Literal["auto", "safetensors", "fastsafetensors"] = "auto"
    reasoning_parser: ReasoningParser | None = None
    tool_call_parser: Literal["qwen3_xml", "hermes", "llama3_json", "mistral"] | None = None
    enable_auto_tool_choice: bool = False

    @model_validator(mode="after")
    def _tool_choice_needs_parser(self) -> SessionConfig:
        if self.enable_auto_tool_choice and not self.tool_call_parser:
            raise ValueError("enable_auto_tool_choice bir tool_call_parser ister.")
        if self.max_num_batched_tokens is not None and self.max_num_batched_tokens < (
            self.max_num_seqs
        ):
            raise ValueError("max_num_batched_tokens, max_num_seqs'ten kucuk olamaz.")
        return self


class PresetOut(BaseModel):
    key: str
    engine: Engine
    base_model_hf_id: str | None = None
    config: SessionConfig
    source: str | None = None


class DeviceOption(BaseModel):
    """Oturum formundaki kart secenegi (services/gpu_devices)."""

    index: int
    name: str
    memory_total_mb: int | None
    resident_fraction: float
    jobs_reserved_fraction: float | None = None
    memory_budget_fraction: float | None = None


class InferenceOptions(BaseModel):
    """Bu kurulumda oturumun nasil acilacagi (arayuz formu buna gore kurulur)."""

    supported: bool
    engine: Engine | None
    reason: str | None = None
    unified_memory: bool
    # Birlesik bellekte oturumlarin toplam payi bu orani asamaz.
    memory_fraction_cap: float
    resident_fraction: float
    default_ttl_minutes: int
    max_ttl_minutes: int
    presets: list[PresetOut]
    # Metin ureten oturumun acilabilecegi motorlar (TensorRT-LLM imaji varsa o da).
    engines: list[Engine] = Field(default_factory=list)
    # Oturumda sunulabilen taban modellerin gorev tipleri (secici buna gore suzer).
    servable_tasks: list[str] = Field(default_factory=list)
    # Oturum acikken bir isin baslayabilmesi icin kalmasi gereken en kucuk pay.
    min_job_fraction: float = 0.15
    # Coklu yuvada (bellek defteri): kosan islerin ayirdigi bellek ve islere
    # ayrilabilir butce, havuzun orani olarak. Tek yuvada None.
    jobs_reserved_fraction: float | None = None
    memory_budget_fraction: float | None = None
    # Birden fazla GPU'lu makinede kartlar ve her birinin dolulugu; tek kartta
    # bos (kart secici gorunmez). Ust alanlar Otomatik secimin kartina aittir.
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
    # Birden fazla GPU'lu makinede kart (NVML dizini); bos = Otomatik
    # (services/gpu_devices).
    device_index: int | None = Field(default=None, ge=0, le=63)

    @model_validator(mode="after")
    def _exactly_one_source(self) -> SessionCreate:
        if (self.base_model_id is None) == (self.model_version_id is None):
            raise ValueError("Tam olarak bir kaynak secin: base_model_id ya da model_version_id.")
        if self.base_model_id is not None and self.weights != "auto":
            raise ValueError(
                "Agirlik secimi yalnizca model versiyonundan acilan oturumda gecerlidir."
            )
        return self


class QueueRunning(BaseModel):
    """Kuyrugun basinda CALISAN is: tur (egitim, oturum baslatma...) ve adi."""

    kind: str
    label: str | None = None


class QueueStanding(BaseModel):
    """Kuyruktaki oturumun yeri: 1 = siradaki; 0 = baslatma isi calisiyor."""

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
    # Istenen kart (bos = Otomatik) ve oturumun yerlestigi kart.
    requested_device_index: int | None = None
    device_index: int | None = None
    load_seconds: float | None
    error_code: str | None
    error_message: str | None
    created_at: datetime
    # Yalnizca `queued` oturumda ve kuyruk kaydi okunabildiyse.
    queue: QueueStanding | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def base_path(self) -> str:
        """OpenAI uyumlu istemcilerin `base_url`'i (Akort API'si uzerinden)."""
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
    """Kapasite olcumu (DGX Spark kilavuzu Faz 5 ile ayni sorular)."""

    model_config = ConfigDict(extra="forbid")

    concurrency_levels: list[int] = Field(default_factory=lambda: [1, 4, 8], min_length=1)
    requests_per_level: int = Field(default=16, ge=1, le=256)
    input_tokens: int = Field(default=512, ge=16, le=131_072)
    output_tokens: int = Field(default=128, ge=1, le=8192)
    # Ayni on-ek her istekte tekrarlanirsa on-ek onbellegi olcumu iyilestirir.
    # Varsayilan: her istek farkli (en kotu durum).
    shared_prefix: bool = False

    @field_validator("concurrency_levels")
    @classmethod
    def _known_levels(cls, value: list[int]) -> list[int]:
        unknown = sorted(set(value) - set(BENCHMARK_LEVELS))
        if unknown:
            raise ValueError(
                f"Es zamanlilik {unknown} desteklenmiyor; secenekler: {list(BENCHMARK_LEVELS)}."
            )
        return sorted(set(value))


class ProbeRunOut(ORMModel):
    """Talimat izleme sinamasi: sinama basina cevap, karar ve neden; ozet."""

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
        """Setteki sinama sayisi: arayuz ilerlemeyi bununla gosterir."""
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
    # transformers: tahmini bellek (MB). vLLM: ayrilan pay (`memory_fraction`).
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
    """Oturumlarin tuttugu bellek: olculen (host) ve tahmin edilen ayri."""

    engine: Engine | None
    unified_memory: bool
    counts: dict[str, int]
    sessions: list[CapacitySession]
    estimated_mb: int
    reserved_fraction: float
    fraction_cap: float
    # Yalnizca transformers motorunda ve olcum taze ise.
    host: HostMemoryOut | None = None
