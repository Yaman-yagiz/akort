"""Donanim, quantization ve kapasite semalari."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ProfileNoteOut(BaseModel):
    """Profil notu: arayuz metni `code` + `detail`'den kendi dilinde kurar."""

    code: str
    message: str
    detail: dict[str, Any] = Field(default_factory=dict)


class HardwareProfileOut(BaseModel):
    key: str
    name: str
    backend: str
    hardware_class: str
    accelerator_memory_mb: int
    usable_memory_mb: int
    # Katalogdaki ayrik kart profilinde None: kart makineyi tanimlamaz.
    system_ram_mb: int | None
    cpu_cores: int | None
    unified_memory: bool
    usable_memory_fraction: float
    compute_capability: str | None = None
    memory_bandwidth_gbps: float | None = None
    tdp_watts: int | None = None
    vendor: str
    is_fallback: bool
    # ASCII Turkce metin (API istemcileri icin yedek); `note_items` ayni
    # notlari ayni sirayla makine okunur kodla tasir.
    notes: list[str] = Field(default_factory=list)
    note_items: list[ProfileNoteOut] = Field(default_factory=list)
    capabilities: dict[str, bool] = Field(default_factory=dict)


class CustomHardwareIn(BaseModel):
    """Kullanicinin elle tanimladigi veya olculen donanim."""

    name: str = Field(default="Ozel donanim", max_length=120)
    backend: Literal["cuda", "mps", "rocm", "cpu"] = "cuda"
    accelerator_memory_mb: int = Field(ge=512, le=2_000_000)
    system_ram_mb: int = Field(default=16384, ge=512, le=4_000_000)
    cpu_cores: int = Field(default=8, ge=1, le=512)
    unified_memory: bool = False
    memory_bandwidth_gbps: float | None = Field(default=None, gt=0, le=10_000)
    compute_capability: str | None = Field(default=None, max_length=8)


class QuantizationOut(BaseModel):
    key: str
    name: str
    family: str
    bits: float
    bytes_per_param: float
    backends: list[str] = Field(default_factory=list)
    requires_prequantized: bool = False
    quality_loss: str = ""
    speed_note: str = ""
    description: str = ""
    recommended_for_8gb: bool = False


class ExportQuantizationOut(BaseModel):
    key: str
    name: str
    family: str
    bits_per_weight: float
    bytes_per_param: float
    quality: str
    recommended: bool
    description: str
    targets: list[str] = Field(default_factory=list)


class CapacityRequest(BaseModel):
    """Kapasite hesabi girdisi.

    Donanim ya katalog anahtariyla (`hardware_profile`) ya da elle
    (`custom_hardware`) verilir; ikisi de yoksa varsayilan profil kullanilir.
    """

    hardware_profile: str | None = None
    custom_hardware: CustomHardwareIn | None = None
    base_model_id: uuid.UUID | None = None
    # Katalogda olmayan bir model icin dogrudan sekil verilebilir.
    param_count: int | None = Field(default=None, ge=1_000_000, le=2_000_000_000_000)
    hidden_size: int | None = Field(default=None, ge=64, le=32_768)
    num_layers: int | None = Field(default=None, ge=1, le=512)
    num_attention_heads: int | None = Field(default=None, ge=1, le=256)
    num_key_value_heads: int | None = Field(default=None, ge=1, le=256)
    vocab_size: int | None = Field(default=None, ge=100, le=1_000_000)
    context_length: int | None = Field(default=None, ge=128, le=10_000_000)

    quantization: str = "4bit-nf4"
    lora_r: int = Field(default=16, ge=1, le=512)
    target_modules_preset: Literal["attention", "attention+mlp", "all-linear"] = "attention+mlp"
    max_seq_length: int = Field(default=1024, ge=64, le=1_000_000)
    per_device_batch_size: int = Field(default=1, ge=1, le=256)
    gradient_checkpointing: bool = True
    optim: str = "paged_adamw_8bit"
    full_finetune: bool = False

    # Inference tarafi
    inference_quantization: str = "Q4_K_M"
    inference_context_tokens: int = Field(default=4096, ge=128, le=10_000_000)
    concurrent_sequences: int = Field(default=1, ge=1, le=256)


class BlockerOut(BaseModel):
    code: str
    message: str
    severity: str
    detail: dict[str, Any] = Field(default_factory=dict)


class TrainingFeasibilityOut(BaseModel):
    feasible: bool
    zone: str
    estimate_mb: int
    usable_memory_mb: int
    utilization: float
    method: str
    breakdown: dict[str, float] = Field(default_factory=dict)
    blockers: list[BlockerOut] = Field(default_factory=list)
    suggestions: list[dict[str, Any]] = Field(default_factory=list)
    recommended_config: dict[str, Any] | None = None


class InferenceFeasibilityOut(BaseModel):
    feasible: bool
    zone: str
    weights_mb: int
    kv_cache_mb: int
    overhead_mb: int
    total_mb: int
    usable_memory_mb: int
    utilization: float
    context_length: int
    max_context_tokens: int
    estimated_tokens_per_sec: float | None = None
    blockers: list[BlockerOut] = Field(default_factory=list)


class CapacityResponse(BaseModel):
    hardware: HardwareProfileOut
    model_name: str | None = None
    training: TrainingFeasibilityOut
    inference: InferenceFeasibilityOut
    quantization_matrix: list[dict[str, Any]] = Field(default_factory=list)
    recommended_config: dict[str, Any] | None = None


class ModelCompatibilityRow(BaseModel):
    base_model_id: uuid.UUID
    key: str
    display_name: str
    param_count: int
    family: str
    modality: str
    license: str | None = None
    requires_hf_token: bool = False
    is_verified_on_this_gpu: bool = False
    trainable: bool
    training_zone: str
    training_estimate_mb: int
    best_training_quantization: str | None = None
    recommended_config: dict[str, Any] | None = None
    inferable: bool
    inference_zone: str
    inference_estimate_mb: int
    max_context_tokens: int
    estimated_tokens_per_sec: float | None = None
    blockers: list[BlockerOut] = Field(default_factory=list)


class CompatibilityMatrix(BaseModel):
    hardware: HardwareProfileOut
    rows: list[ModelCompatibilityRow]
    trainable_count: int
    inferable_count: int


class HostMetricsOut(BaseModel):
    source: str
    source_description: str
    trustworthy: bool
    hostname: str | None = None
    platform: str | None = None
    machine: str | None = None
    cpu: dict[str, Any] = Field(default_factory=dict)
    memory: dict[str, Any] = Field(default_factory=dict)
    disks: list[dict[str, Any]] = Field(default_factory=list)
    gpus: list[dict[str, Any]] = Field(default_factory=list)
    suggested_profile: dict[str, Any] | None = None
    agent_version: str | None = None
    warnings: list[str] = Field(default_factory=list)
    # Olcumun yapildigi an; yanit onbellekten gelebilir (birkac sn - 1 dk).
    measured_at: datetime | None = None


class MakeOrBuyRequest(BaseModel):
    """Yap/satin al hesabinin girdileri.

    Throughput ISTENMEZ: platformun kendi kosularindan olculur. Fiyatlar
    ise makineye, ulkeye ve tarihe gore degisir; bu yuzden kullanicidan
    alinir ve varsayilan uydurulmaz.
    """

    project_id: uuid.UUID | None = None
    # Olculen hiz modele baglidir (0,5B ile 32B'nin hizi 20 kat farklidir):
    # verilirse yalnizca bu taban modelin kosulari sayilir.
    base_model_id: uuid.UUID | None = None
    tokens_per_month: float = Field(gt=0, description="Aylik planlanan egitim hacmi")
    hardware_price: float = Field(ge=0, description="Donanimin pesin bedeli")
    amortization_months: int = Field(default=36, ge=1, le=120)
    electricity_price_per_kwh: float = Field(ge=0)
    power_watts: float | None = Field(
        default=None, description="Bos birakilirsa donanim profilinden alinir"
    )
    hardware_profile: str | None = None
    currency: str = Field(default="USD", max_length=8)
    # Kullanici kendi teklifini gecebilsin diye: bos birakilirsa referans
    # katalog kullanilir.
    tokens_per_second_override: float | None = Field(default=None, gt=0)
    # Kiralanan GPU bu makineden kac kat hizli? Olculmedigi icin
    # varsayilan 1.0'dir ve hesap bu haliyle kendi donanimin lehine
    # onyargilidir; kullanici kendi olcumunu gecebilir.
    cloud_relative_speed: float = Field(default=1.0, gt=0, le=50)


class MakeOrBuyResponse(BaseModel):
    currency: str
    assumptions: dict[str, Any] = Field(default_factory=dict)
    measured: dict[str, Any] = Field(default_factory=dict)
    demand: dict[str, Any] = Field(default_factory=dict)
    own: dict[str, Any] = Field(default_factory=dict)
    cloud: list[dict[str, Any]] = Field(default_factory=list)
    throughput_source: dict[str, Any] = Field(default_factory=dict)
