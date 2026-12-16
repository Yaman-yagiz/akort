"""Gelistirme amacli cikarim: oturumlar ve kapasite olcumleri.

Bir oturum, kayit defterindeki bir model versiyonunu ya da katalogdaki bir
taban modeli gecici bir OpenAI uyumlu sunucuda (NVIDIA'da vLLM, Mac'te
transformers) acar. Ekip modeli dener, degerlendirir ve kapasitesini olcer.
Kurumlara servis DEGILDIR (ADR-0014).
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
    # Kaynak: katalogdaki taban model YA DA kayit defterindeki versiyon.
    base_model_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("base_models.id", ondelete="SET NULL")
    )
    model_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("model_versions.id", ondelete="SET NULL"), index=True
    )
    # Olusturma anindaki cozulmus kaynak (silinse de okunur kalir):
    # taban model deposu, checkpoint oneki, adapter mi tam model mi.
    source_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # `vllm` (NVIDIA) ya da `transformers` (Mac, MPS).
    engine: Mapped[str] = mapped_column(String(20), nullable=False)
    provider_kind: Mapped[str] = mapped_column(String(40), nullable=False)
    # Dogrulanmis motor ayarlari (schemas/inference.SessionConfig).
    config_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # Istemcilerin `model` alani: sunucu bu adla yayinlar.
    served_model_name: Mapped[str] = mapped_column(String(200), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued", index=True)
    ttl_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ready_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    stopped_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    stop_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Saglayicinin is kimligi (konteyner ya da `process-<pid>`) ve motorun
    # adresi. Adres disariya verilmez; API ve isler kendi taraflarindan kurar.
    container_id: Mapped[str | None] = mapped_column(String(120))
    endpoint_port: Mapped[int | None] = mapped_column(Integer)
    # Oturumun KALICI tuttugu bellek: sonraki islerin tavani bu kadar duser.
    memory_fraction: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    # Birden fazla GPU'lu makinede istenen kart (bos = Otomatik) ve yerlesim.
    # `memory_fraction` bu kartin bellegine gore bir paydir.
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
    """Bir oturumun kapasite olcumu: es zamanlilik basina gecikme ve verim."""

    __tablename__ = "inference_benchmarks"

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("inference_sessions.id", ondelete="SET NULL"), index=True
    )
    # Olcum anindaki oturum (model, motor, ayarlar): oturum silinse de
    # sonucun hangi kurulumdan geldigi bellidir.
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
    """Bir oturuma karsi talimat izleme sinamasi (services/instruction_probes.py)."""

    __tablename__ = "instruction_probe_runs"

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("inference_sessions.id", ondelete="SET NULL"), index=True
    )
    # Sinama anindaki oturum: oturum silinse de sonucun hangi modelden geldigi bellidir.
    session_snapshot_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    probe_set_version: Mapped[str] = mapped_column(String(40), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued")
    # Sinama basina: talimat, soru, cevap, gecti/kaldi ve nedeni.
    results_json: Mapped[list[Any]] = mapped_column(default=list)
    summary_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    error_message: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
