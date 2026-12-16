"""Hiperparametre taramasi (Bolum 18 kapsam karari kullanici tarafindan acildi).

Bir tarama, bir ARAMA UZAYINDAN uretilmis egitim islerinin kumesidir.
Ayri bir kosturucu yoktur: her deneme normal bir `TrainingJob`'dir ve
on-ucus, VRAM kapisi, kuyruk, retention ve degerlendirme dahil butun
kurallardan aynen gecer. Tek-GPU kisiti da boylece kendiliginden
korunur; denemeler kuyrukta sirayla kosar.

Kaydin var olma sebebi tekrarlanabilirliktir: arama uzayi, strateji ve
seed yazili olmadan "bu sonuclari nasil urettim" sorusu yanitlanamaz.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class HyperparameterSweep(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "hyperparameter_sweeps"

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    template_key: Mapped[str] = mapped_column(String(80), nullable=False)
    dataset_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("dataset_versions.id", ondelete="RESTRICT")
    )
    base_model_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("base_models.id", ondelete="RESTRICT")
    )

    strategy: Mapped[str] = mapped_column(String(20), nullable=False, default="grid")
    seed: Mapped[int] = mapped_column(Integer, nullable=False, default=42)
    search_space_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    base_config_json: Mapped[dict[str, Any]] = mapped_column(default=dict)

    # Siralamanin yapilacagi metrik. Yon `registry.is_better` ile
    # belirlenir; loss'ta dusuk, f1'de yuksek iyidir.
    metric_key: Mapped[str] = mapped_column(String(80), nullable=False, default="eval/loss")

    requested_trials: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    queued_trials: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # On-ucusun reddettigi kombinasyonlar SESSIZCE atilmaz; sayisi ve
    # gerekceleri burada durur.
    rejected_json: Mapped[list[Any]] = mapped_column(default=list)

    status: Mapped[str] = mapped_column(String(20), nullable=False, default="running")
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    notes: Mapped[str | None] = mapped_column(Text)
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
