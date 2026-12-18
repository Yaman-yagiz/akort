"""Development inference: sessions and capacity measurements.

A session opens a model version from the registry or a base model from the
catalog on a temporary OpenAI-compatible server (vLLM on NVIDIA, transformers
on Mac). The team tries the model, evaluates it and measures its capacity.
It is NOT a service for organizations (ADR-0014).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class InferenceSession(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "inference_sessions"

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    # Source: a base model from the catalog OR a version from the registry.
    base_model_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("base_models.id", ondelete="SET NULL")
    )
    model_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("model_versions.id", ondelete="SET NULL"), index=True
    )
    # Resolved source at creation time (stays readable even if deleted):
    # base model repo, checkpoint prefix, adapter or full model.
    source_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # `vllm` (NVIDIA) or `transformers` (Mac, MPS).
    engine: Mapped[str] = mapped_column(String(20), nullable=False)
    provider_kind: Mapped[str] = mapped_column(String(40), nullable=False)
    # Validated engine settings (schemas/inference.SessionConfig).
    config_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # The `model` field of clients: the server publishes under this name.
    served_model_name: Mapped[str] = mapped_column(String(200), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued", index=True)
    ttl_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ready_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    stopped_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    stop_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # The provider's job id (container or `process-<pid>`) and the engine's
    # address. The address is not exposed; the API and jobs build it on their side.
    container_id: Mapped[str | None] = mapped_column(String(120))
    endpoint_port: Mapped[int | None] = mapped_column(Integer)
    # Memory the session holds PERMANENTLY: later jobs' cap drops by this much.
    memory_fraction: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    # On a machine with more than one GPU, the requested card (empty = Automatic)
    # and placement. `memory_fraction` is a share of this card's memory.
    requested_device_index: Mapped[int | None] = mapped_column(Integer)
    device_index: Mapped[int | None] = mapped_column(Integer)
    load_seconds: Mapped[float | None] = mapped_column(Float)
    log_tail: Mapped[str | None] = mapped_column(Text)
    error_code: Mapped[str | None] = mapped_column(String(40))
    error_message: Mapped[str | None] = mapped_column(Text)
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )


class InferenceBenchmark(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Capacity measurement of a session: latency and throughput per concurrency."""

    __tablename__ = "inference_benchmarks"

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("inference_sessions.id", ondelete="SET NULL"), index=True
    )
    # The session at measurement time (model, engine, settings): even if the session
    # is deleted, it is clear which setup the result came from.
    session_snapshot_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    config_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued")
    results_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    error_message: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )


class InstructionProbeRun(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Instruction-following probe against a session (services/instruction_probes.py)."""

    __tablename__ = "instruction_probe_runs"

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("inference_sessions.id", ondelete="SET NULL"), index=True
    )
    # The session at probe time: even if it is deleted, it is clear which model
    # the result came from.
    session_snapshot_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    probe_set_version: Mapped[str] = mapped_column(String(40), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued")
    # Per probe: instruction, question, answer, pass/fail and reason.
    results_json: Mapped[list[Any]] = mapped_column(default=list)
    summary_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    error_message: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
