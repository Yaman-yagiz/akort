"""Altyapi varliklari (Bolum 5.6)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class ComputeProviderRecord(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "compute_providers"

    kind: Mapped[str] = mapped_column(String(20), nullable=False, unique=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    config_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class ComputeNode(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "compute_nodes"

    provider_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("compute_providers.id", ondelete="CASCADE"), index=True
    )
    hostname: Mapped[str] = mapped_column(String(160), nullable=False, unique=True)
    gpu_model: Mapped[str | None] = mapped_column(String(160))
    gpu_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    vram_total_mb: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    cpu_cores: Mapped[int | None] = mapped_column(Integer)
    ram_total_mb: Mapped[int | None] = mapped_column(Integer)
    driver_version: Mapped[str | None] = mapped_column(String(60))
    cuda_version: Mapped[str | None] = mapped_column(String(60))
    # Hesaplama arka ucu: cuda | mps | rocm | cpu
    backend: Mapped[str] = mapped_column(String(16), nullable=False, default="cuda")
    # Apple Silicon gibi birlesik bellekli donanimlarda True
    unified_memory: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    accelerator_memory_mb: Mapped[int | None] = mapped_column(Integer)
    platform: Mapped[str | None] = mapped_column(String(160))
    hardware_profile_key: Mapped[str | None] = mapped_column(String(80))
    # Olcumun nereden geldigi: host-agent | host-mount | container | unknown
    metrics_source: Mapped[str] = mapped_column(String(20), nullable=False, default="container")
    last_heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="offline")
    disk_total_bytes: Mapped[int | None] = mapped_column(Integer)
    meta_json: Mapped[dict[str, Any]] = mapped_column(default=dict)


class ResourceReservation(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "resource_reservations"

    node_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("compute_nodes.id", ondelete="CASCADE"), index=True
    )
    job_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("training_jobs.id", ondelete="CASCADE"), index=True
    )
    vram_mb: Mapped[int] = mapped_column(Integer, nullable=False)
    acquired_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    released_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class MemoryReservation(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Bellek defteri: ayni anda kosan islerin ayirdigi bellek (services/admission).

    Bir is (egitim, degerlendirme, disa aktarim, RAG) konteyneri baslatmadan once
    tahmini kadar bellek ister; koşanlarin ayirdiklari ve acik oturumlarin paylari
    butceye sigiyorsa `held`, sigmiyorsa `waiting` kalir. Is bitince `released`.
    `ref_id` isin kendi kaydidir (tur `kind`'a gore); yabanci anahtar yoktur.
    """

    __tablename__ = "memory_reservations"
    __table_args__ = (Index("ix_memory_reservations_status", "status"),)

    kind: Mapped[str] = mapped_column(String(24), nullable=False)
    ref_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), nullable=False, index=True)
    label: Mapped[str] = mapped_column(String(200), nullable=False, default="")
    memory_mb: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="waiting")
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=100)
    # Istenen kart (bos = Otomatik) ve defterin yerlestirdigi kart. Bekleyen
    # otomatik ayirmada `device_index` bostur; kabulde yazilir.
    requested_device_index: Mapped[int | None] = mapped_column(Integer)
    device_index: Mapped[int | None] = mapped_column(Integer)
    requested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    admitted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    released_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    detail_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
