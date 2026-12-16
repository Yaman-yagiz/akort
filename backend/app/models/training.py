"""Egitim varliklari (Bolum 5.4)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class TrainingTemplate(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Kodda tanimli sablonun veritabani yansimasi.

    Dogruluk kaynagi `app/templates/` altindaki registry'dir; bu tablo
    senkronize edilir (allowlist). Kullanici yeni sablon yazamaz.
    """

    __tablename__ = "training_templates"
    __table_args__ = (UniqueConstraint("key", "version", name="uq_training_templates_key"),)

    key: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    version: Mapped[str] = mapped_column(String(20), nullable=False, default="1")
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    modality: Mapped[str] = mapped_column(String(16), nullable=False, default="text")
    task_type: Mapped[str] = mapped_column(String(40), nullable=False)
    config_schema_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    image_ref: Mapped[str] = mapped_column(String(300), nullable=False)
    entrypoint: Mapped[str] = mapped_column(String(300), nullable=False)
    accepted_formats: Mapped[list[Any]] = mapped_column(default=list)
    is_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class TrainingJob(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "training_jobs"
    __table_args__ = (Index("ix_training_jobs_status_queued_at", "status", "queued_at"),)

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    template_key: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    template_version: Mapped[str] = mapped_column(String(20), nullable=False, default="1")
    config_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    dataset_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("dataset_versions.id", ondelete="RESTRICT"), index=True
    )
    base_model_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("base_models.id", ondelete="RESTRICT")
    )
    fine_tuned_model_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("fine_tuned_models.id", ondelete="SET NULL")
    )
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued", index=True)
    stage: Mapped[str] = mapped_column(String(24), nullable=False, default="queued")
    priority: Mapped[int] = mapped_column(Integer, default=100, nullable=False)
    queued_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    estimated_vram_mb: Mapped[int | None] = mapped_column(Integer)
    vram_estimate_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # Kapasite hesabinin yapildigi donanim profili (bkz. services/hardware.py)
    hardware_profile_key: Mapped[str | None] = mapped_column(String(80))
    # Birden fazla GPU'lu makinede istenen kart; bos = Otomatik (services/gpu_devices).
    requested_device_index: Mapped[int | None] = mapped_column(Integer)
    # Isin GERCEKTEN kosacagi egitim arka ucu: `hf` | `unsloth`
    # (services/training_backend.py). Is olusturulurken cozulur; kosucu imaji,
    # kanit ve VRAM kalibrasyonu bunu okur. Arka ucu olmayan sablonda NULL.
    training_backend: Mapped[str | None] = mapped_column(String(16))
    retry_of_job_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("training_jobs.id", ondelete="SET NULL")
    )
    # checkpoints -> training_runs -> training_jobs -> checkpoints dongusunu
    # kirmak icin FK, tablolar olustuktan sonra ALTER ile eklenir.
    resume_from_checkpoint_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("checkpoints.id", ondelete="SET NULL", use_alter=True),
    )
    # Egitim, onceki bir model versiyonunun AGIRLIKLARINDAN baslatildiysa
    # hangisinden. `resume_from_checkpoint_id` ile karistirilmamali:
    # devam etmek egitim DURUMUNU geri yukler ve ayni sablonu ister;
    # buradan baslamak yalnizca agirliklari alir, optimizer sifirdan
    # kurulur ve sablon farkli olabilir (SFT -> DPO).
    init_from_model_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("model_versions.id", ondelete="SET NULL"),
        index=True,
    )
    cancel_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_code: Mapped[str | None] = mapped_column(String(40))
    error_message: Mapped[str | None] = mapped_column(Text)
    provider_kind: Mapped[str] = mapped_column(String(20), nullable=False, default="mock")
    container_id: Mapped[str | None] = mapped_column(String(80))
    node_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("compute_nodes.id", ondelete="SET NULL")
    )
    # Hiperparametre taramasinin bir denemesiyse hangi taramaya ait.
    # Tarama silinse bile is kalir: tarama bir GRUPLAMADIR, sahiplik degil.
    sweep_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("hyperparameter_sweeps.id", ondelete="SET NULL"),
        index=True,
    )
    is_mock: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    tags: Mapped[list[Any]] = mapped_column(default=list)
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )

    runs: Mapped[list[TrainingRun]] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )


class TrainingRun(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "training_runs"

    job_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("training_jobs.id", ondelete="CASCADE"), index=True
    )
    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    mlflow_run_id: Mapped[str | None] = mapped_column(String(64), index=True)
    seed: Mapped[int] = mapped_column(Integer, nullable=False, default=42)
    repro_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    best_checkpoint_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True))
    final_metrics_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    total_steps: Mapped[int | None] = mapped_column(Integer)
    current_step: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    current_epoch: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    eta_seconds: Mapped[int | None] = mapped_column(Integer)
    throughput_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    peak_vram_mb: Mapped[int | None] = mapped_column(Integer)
    # Tepe nasil olculdu (services/resources.peak_memory_label): device_delta
    # (NVML/sistem bellegi artisi), device_total (oncesi olculemedi), process
    # (surecin kendi bildirimi), process_rss (Mac). Bos = eski kosu.
    peak_vram_method: Mapped[str | None] = mapped_column(String(24))
    # Is konteynerinin host bellek tepesi (cgroup anon + shmem, MB). Bos =
    # olculmedi (mock, yerel surec saglayicisi ya da eski kosu).
    peak_host_ram_mb: Mapped[int | None] = mapped_column(Integer)
    # Kosunun gercekte kostugu kart (NVML dizini); bos = bilinmiyor / eski kayit.
    device_index: Mapped[int | None] = mapped_column(Integer)
    avg_gpu_utilization: Mapped[float | None] = mapped_column(Float)
    duration_seconds: Mapped[int | None] = mapped_column(Integer)
    log_archive_key: Mapped[str | None] = mapped_column(String(600))
    is_mock: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    auto_downscaled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    downscale_note: Mapped[str | None] = mapped_column(Text)
    last_heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Hukumden sonraki son-islem (repro, retention, VRAM profili, model versiyonu,
    # log arsivi, MLflow kapanisi) bitti. Hukum bunlardan ONCE yazilir; istemci
    # turetilmis ciktilarin hazir oldugunu buradan bilir. Bos = son-islem kosmadi
    # (hazirlikta dusen, sahipsiz kalan is) ya da hala suruyor.
    post_processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    job: Mapped[TrainingJob] = relationship(back_populates="runs")


class TrainingMetric(UUIDPrimaryKeyMixin, Base):
    """UI'in hizli sorgusu icin son N adim. Tam kayit MLflow'dadir."""

    __tablename__ = "training_metrics"
    __table_args__ = (Index("ix_training_metrics_run_key_step", "run_id", "key", "step"),)

    run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("training_runs.id", ondelete="CASCADE"), index=True
    )
    step: Mapped[int] = mapped_column(Integer, nullable=False)
    epoch: Mapped[float | None] = mapped_column(Float)
    key: Mapped[str] = mapped_column(String(80), nullable=False)
    value: Mapped[float] = mapped_column(Float, nullable=False)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class TrainingLog(UUIDPrimaryKeyMixin, Base):
    """Son N satir. Tam log MinIO'da arsivlenir."""

    __tablename__ = "training_logs"
    __table_args__ = (
        Index("ix_training_logs_run_ts", "run_id", "ts"),
        # Yoklama, max(seq) ve kirpma hep `seq` ile calisir (0018).
        Index("ix_training_logs_run_seq", "run_id", "seq"),
    )

    run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("training_runs.id", ondelete="CASCADE"), index=True
    )
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    level: Mapped[str] = mapped_column(String(10), nullable=False, default="INFO")
    message: Mapped[str] = mapped_column(Text, nullable=False)
    seq: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)


class JobEvent(UUIDPrimaryKeyMixin, Base):
    """Audit ve zaman cizelgesi (Bolum 5.4)."""

    __tablename__ = "job_events"
    __table_args__ = (Index("ix_job_events_job_ts", "job_id", "ts"),)

    job_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("training_jobs.id", ondelete="CASCADE"), index=True
    )
    run_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    type: Mapped[str] = mapped_column(String(32), nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(default=dict)


class GpuTelemetry(UUIDPrimaryKeyMixin, Base):
    """Worker'dan pynvml ile okunan GPU telemetrisi (Bolum 15.2)."""

    __tablename__ = "gpu_telemetry"
    __table_args__ = (
        Index("ix_gpu_telemetry_node_ts", "node_id", "ts"),
        # Dugum/kosu filtresiz zaman penceresi (0018). BRIN: siralama
        # saglamadigi icin "dugumun en son ornegi" planini bozmaz.
        Index("ix_gpu_telemetry_ts_brin", "ts", postgresql_using="brin"),
        # Kosu telemetrisi hep zamana gore sirali okunur (0018).
        Index("ix_gpu_telemetry_run_ts", "run_id", "ts"),
    )

    node_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("compute_nodes.id", ondelete="CASCADE")
    )
    run_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True))
    # Ornegin okundugu kart; bos = 0. kart (bu surumden onceki kayit).
    device_index: Mapped[int | None] = mapped_column(Integer)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    vram_used_mb: Mapped[int] = mapped_column(Integer, nullable=False)
    vram_total_mb: Mapped[int] = mapped_column(Integer, nullable=False)
    # Nullable: birlesik bellekli macOS host'lari GPU mesguliyetini
    # ayricalik olmadan raporlamaz; olculmeyen deger bos kalir.
    utilization_percent: Mapped[float | None] = mapped_column(Float)
    temperature_c: Mapped[float | None] = mapped_column(Float)
    power_watts: Mapped[float | None] = mapped_column(Float)
    throttling: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    host_ram_used_mb: Mapped[int | None] = mapped_column(Integer)
    host_ram_total_mb: Mapped[int | None] = mapped_column(Integer)
