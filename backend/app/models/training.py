"""Training entities (Section 5.4)."""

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
    """Database mirror of a template defined in code.

    The source of truth is the registry under `app/templates/`; this table is
    synchronized (allowlist). Users cannot write new templates.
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
    # Hardware profile the capacity calculation was made for (see services/hardware.py)
    hardware_profile_key: Mapped[str | None] = mapped_column(String(80))
    # On a machine with more than one GPU, the requested card; empty = Automatic
    # (services/gpu_devices).
    requested_device_index: Mapped[int | None] = mapped_column(Integer)
    # The training backend the job will REALLY run on: `hf` | `unsloth`
    # (services/training_backend.py). Resolved when the job is created; the runner
    # image, evidence and VRAM calibration read it. NULL for a template with no backend.
    training_backend: Mapped[str | None] = mapped_column(String(16))
    retry_of_job_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("training_jobs.id", ondelete="SET NULL")
    )
    # To break the checkpoints -> training_runs -> training_jobs -> checkpoints cycle,
    # the FK is added with ALTER after the tables are created.
    resume_from_checkpoint_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("checkpoints.id", ondelete="SET NULL", use_alter=True),
    )
    # If training was started from the WEIGHTS of an earlier model version,
    # which one. Not to be confused with `resume_from_checkpoint_id`:
    # resuming restores the training STATE and needs the same template;
    # starting from here takes only the weights, the optimizer is set up
    # from scratch and the template can differ (SFT -> DPO).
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
    # If this is a trial of a hyperparameter sweep, which sweep it belongs to.
    # The job stays even if the sweep is deleted: a sweep is a GROUPING, not ownership.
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
    # How the peak was measured (services/resources.peak_memory_label): device_delta
    # (NVML/system memory increase), device_total (before could not be measured),
    # process (the process's own report), process_rss (Mac). Empty = old run.
    peak_vram_method: Mapped[str | None] = mapped_column(String(24))
    # Host memory peak of the job container (cgroup anon + shmem, MB). Empty =
    # not measured (mock, local process provider or old run).
    peak_host_ram_mb: Mapped[int | None] = mapped_column(Integer)
    # The card the run actually ran on (NVML index); empty = unknown / old record.
    device_index: Mapped[int | None] = mapped_column(Integer)
    avg_gpu_utilization: Mapped[float | None] = mapped_column(Float)
    duration_seconds: Mapped[int | None] = mapped_column(Integer)
    log_archive_key: Mapped[str | None] = mapped_column(String(600))
    is_mock: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    auto_downscaled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    downscale_note: Mapped[str | None] = mapped_column(Text)
    last_heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Post-processing after the verdict (repro, retention, VRAM profile, model version,
    # log archive, MLflow close) is done. The verdict is written BEFORE these; the client
    # learns from this that derived outputs are ready. Empty = post-processing did not
    # run (a job that failed in preparation or was orphaned) or is still running.
    post_processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    job: Mapped[TrainingJob] = relationship(back_populates="runs")


class TrainingMetric(UUIDPrimaryKeyMixin, Base):
    """Last N steps for fast UI queries. The full record is in MLflow."""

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
    """Last N lines. The full log is archived in MinIO."""

    __tablename__ = "training_logs"
    __table_args__ = (
        Index("ix_training_logs_run_ts", "run_id", "ts"),
        # Polling, max(seq) and trimming always work with `seq` (0018).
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
    """Audit and timeline (Section 5.4)."""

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
    """GPU telemetry read by the worker with pynvml (Section 15.2)."""

    __tablename__ = "gpu_telemetry"
    __table_args__ = (
        Index("ix_gpu_telemetry_node_ts", "node_id", "ts"),
        # Time window without node/run filter (0018). BRIN: since it does not
        # provide ordering, it does not break the "latest sample of the node" plan.
        Index("ix_gpu_telemetry_ts_brin", "ts", postgresql_using="brin"),
        # Run telemetry is always read ordered by time (0018).
        Index("ix_gpu_telemetry_run_ts", "run_id", "ts"),
    )

    node_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("compute_nodes.id", ondelete="CASCADE")
    )
    run_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True))
    # The card the sample was read from; empty = card 0 (record from before this version).
    device_index: Mapped[int | None] = mapped_column(Integer)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    vram_used_mb: Mapped[int] = mapped_column(Integer, nullable=False)
    vram_total_mb: Mapped[int] = mapped_column(Integer, nullable=False)
    # Nullable: macOS hosts with unified memory do not report GPU busy time
    # without privileges; an unmeasured value stays empty.
    utilization_percent: Mapped[float | None] = mapped_column(Float)
    temperature_c: Mapped[float | None] = mapped_column(Float)
    power_watts: Mapped[float | None] = mapped_column(Float)
    throttling: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    host_ram_used_mb: Mapped[int | None] = mapped_column(Integer)
    host_ram_total_mb: Mapped[int | None] = mapped_column(Integer)
