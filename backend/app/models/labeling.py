"""Etiketleme varliklari (Bolum 10)."""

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
    Text,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class LabelProject(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "label_projects"

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(String(40), nullable=False)
    source_dataset_version_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("dataset_versions.id", ondelete="RESTRICT")
    )
    # Degistirilemez; degisiklik yeni LabelProject gerektirir (Bolum 10.3).
    label_schema_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # Etiketleyiciye gosterilen yonerge. Yazili olmayan bir yonerge,
    # her etiketleyicinin kafasindaki farkli bir yonergedir; etiketler
    # arasindaki tutarsizligin en yaygin kaynagi budur.
    guideline_md: Mapped[str | None] = mapped_column(Text)
    # Yargic gecerliligi icin uretilen projelerde hangi degerlendirmeden
    # geldigi. Kappa'nin AYNI ornekler uzerinde hesaplanabilmesi icin
    # gereklidir.
    source_eval_run_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("evaluation_runs.id", ondelete="SET NULL"), index=True
    )
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
    exported_dataset_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("dataset_versions.id", ondelete="SET NULL")
    )
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )


class LabelTask(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "label_tasks"
    __table_args__ = (Index("ix_label_tasks_project_order", "label_project_id", "order_index"),)

    label_project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("label_projects.id", ondelete="CASCADE"), index=True
    )
    order_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    source_row_index: Mapped[int | None] = mapped_column(Integer)
    payload_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending", index=True)
    # Dogru cevabi BILINEN gorev. Etiketleyicinin kuyruguna sirandan
    # ayirt edilemeyecek sekilde karisir; verdigi cevap dogru cevapla
    # karsilastirilir. Olculen sey etiketleyicinin dikkati degil,
    # YONERGENIN anlasilir olup olmadigidir.
    is_golden: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    expected_value_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # v1 disi ama veri modelinde yer acildi (Bolum 10.4): etiketleyici atamasi.
    assigned_to_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )


class LabelAnnotation(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "label_annotations"

    label_task_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("label_tasks.id", ondelete="CASCADE"), index=True
    )
    label_project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("label_projects.id", ondelete="CASCADE"), index=True
    )
    annotator_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    value_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    is_uncertain: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    schema_version: Mapped[str] = mapped_column(String(20), nullable=False, default="1")
    annotated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
