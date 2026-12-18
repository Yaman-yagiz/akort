"""Dataset entities (Section 5.2)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class Dataset(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "datasets"
    __table_args__ = (UniqueConstraint("project_id", "name", name="uq_datasets_project_id"),)

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    modality: Mapped[str] = mapped_column(String(16), nullable=False, default="text")
    task_type: Mapped[str] = mapped_column(String(40), nullable=False)
    dataset_format: Mapped[str] = mapped_column(String(40), nullable=False)
    license: Mapped[str | None] = mapped_column(String(120))
    tags: Mapped[list[Any]] = mapped_column(default=list)
    # Provenance: where the data came from. A value other than `upload` is written
    # to the dataset card together with `source_ref` and `source_meta_json`.
    source_type: Mapped[str] = mapped_column(String(20), nullable=False, default="upload")
    source_ref: Mapped[str | None] = mapped_column(String(300))
    source_meta_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    classification: Mapped[str] = mapped_column(String(20), nullable=False, default="internal")
    retention_note: Mapped[str | None] = mapped_column(Text)
    # For health data: flag for whether de-identification was done (13.4).
    deidentified: Mapped[bool | None] = mapped_column(Boolean)
    # The DECLARED half of the datasheet (see services/datasheet). The measured
    # half comes from the version's statistics; the two are not mixed.
    datasheet_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    archived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    versions: Mapped[list[DatasetVersion]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )


class DatasetVersion(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "dataset_versions"
    __table_args__ = (
        UniqueConstraint("dataset_id", "version_no", name="uq_dataset_versions_dataset_id"),
    )

    dataset_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("datasets.id", ondelete="CASCADE"), index=True
    )
    version_no: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="uploading")
    content_hash: Mapped[str | None] = mapped_column(String(64), index=True)
    split_hash: Mapped[str | None] = mapped_column(String(64))
    row_count: Mapped[int | None] = mapped_column(Integer)
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    stats_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    split_config_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    validation_errors_json: Mapped[list[Any]] = mapped_column(default=list)
    is_immutable: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    notes: Mapped[str | None] = mapped_column(Text)
    # Source (lineage) for a version produced by labeling or derivation.
    derived_from_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("dataset_versions.id", ondelete="SET NULL")
    )
    lineage_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )

    dataset: Mapped[Dataset] = relationship(back_populates="versions")
    files: Mapped[list[DatasetFile]] = relationship(
        back_populates="version", cascade="all, delete-orphan"
    )


class DatasetFile(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "dataset_files"

    dataset_version_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("dataset_versions.id", ondelete="CASCADE"), index=True
    )
    s3_key: Mapped[str] = mapped_column(String(600), nullable=False)
    filename: Mapped[str] = mapped_column(String(300), nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    sha256: Mapped[str | None] = mapped_column(String(64))
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="raw")
    row_count: Mapped[int | None] = mapped_column(Integer)
    content_type: Mapped[str | None] = mapped_column(String(120))

    version: Mapped[DatasetVersion] = relationship(back_populates="files")


class DatasetUpload(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Chunked upload session. Unfinished ones are cleaned up by GC."""

    __tablename__ = "dataset_uploads"

    dataset_version_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("dataset_versions.id", ondelete="CASCADE"), index=True
    )
    filename: Mapped[str] = mapped_column(String(300), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="raw")
    s3_key: Mapped[str] = mapped_column(String(600), nullable=False)
    upload_id: Mapped[str | None] = mapped_column(String(300))
    total_chunks: Mapped[int | None] = mapped_column(Integer)
    received_chunks: Mapped[list[Any]] = mapped_column(default=list)
    parts_json: Mapped[list[Any]] = mapped_column(default=list)
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    aborted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class DatasetCard(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "dataset_cards"

    dataset_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("datasets.id", ondelete="CASCADE"), unique=True
    )
    generated_markdown: Mapped[str] = mapped_column(Text, default="")
    edited_markdown: Mapped[str | None] = mapped_column(Text)
    edited_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
