"""Ciktilar: checkpoint, artifact, export (Bolum 5.5)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class Checkpoint(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "checkpoints"

    run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("training_runs.id", ondelete="CASCADE"), index=True
    )
    step: Mapped[int] = mapped_column(Integer, nullable=False)
    epoch: Mapped[float | None] = mapped_column(Float)
    s3_prefix: Mapped[str] = mapped_column(String(600), nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    metric_key: Mapped[str | None] = mapped_column(String(80))
    metric_value: Mapped[float | None] = mapped_column(Float)
    is_best: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_protected: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    deleted_reason: Mapped[str | None] = mapped_column(String(80))
    manifest_json: Mapped[dict[str, Any]] = mapped_column(default=dict)


class Artifact(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "artifacts"

    run_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("training_runs.id", ondelete="CASCADE"), index=True
    )
    export_job_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("export_jobs.id", ondelete="CASCADE"), index=True
    )
    evaluation_run_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True), index=True)
    model_version_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True), index=True)
    type: Mapped[str] = mapped_column(String(40), nullable=False)
    name: Mapped[str] = mapped_column(String(300), nullable=False)
    s3_key: Mapped[str] = mapped_column(String(600), nullable=False)
    bucket: Mapped[str] = mapped_column(String(80), nullable=False, default="artifacts")
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    sha256: Mapped[str | None] = mapped_column(String(64))
    content_type: Mapped[str | None] = mapped_column(String(120))
    metadata_json: Mapped[dict[str, Any]] = mapped_column(default=dict)


class ExportJob(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "export_jobs"
    # Kaynak ya egitilmis bir model versiyonu ya da (egitimsiz) katalogdaki bir
    # taban modeldir; ikisi birden ya da hicbiri olamaz (0041).
    __table_args__ = (
        CheckConstraint("(model_version_id IS NULL) <> (base_model_id IS NULL)", name="one_source"),
    )

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    model_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("model_versions.id", ondelete="CASCADE"), index=True
    )
    # Taban modelin dogrudan GGUF'a cevrilmesi (egitim yok). Katalog kaydi bir
    # export'ta kullanildiysa silinmez, devre disi kalir (api/v1/base_models).
    base_model_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("base_models.id", ondelete="RESTRICT"), index=True
    )
    target: Mapped[str] = mapped_column(String(40), nullable=False)
    config_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued", index=True)
    stage: Mapped[str | None] = mapped_column(String(40))
    progress_percent: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    queued_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    duration_seconds: Mapped[int | None] = mapped_column(Integer)
    output_artifact_ids: Mapped[list[Any]] = mapped_column(default=list)
    tool_versions_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # GGUF kalite olcumu: her quantization icin BF16 referansa gore KLD,
    # perplexity ve ayni token'i secme orani (llama-perplexity); imatrix ozeti.
    quality_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # Bolum 9.3: base model lisansi cikti metadata'sina tasinir.
    base_model_license: Mapped[str | None] = mapped_column(String(200))
    error_code: Mapped[str | None] = mapped_column(String(40))
    error_message: Mapped[str | None] = mapped_column(Text)
    log_tail: Mapped[str | None] = mapped_column(Text)
    requires_gpu: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    cancel_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
