"""Model entities (Section 5.3)."""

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


class BaseModelCatalog(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Base model catalog (`BaseModel`).

    The class name is `BaseModelCatalog`; the name `BaseModel` would clash with Pydantic.
    """

    __tablename__ = "base_models"

    key: Mapped[str] = mapped_column(String(160), unique=True, nullable=False, index=True)
    display_name: Mapped[str] = mapped_column(String(200), nullable=False)
    hf_id: Mapped[str | None] = mapped_column(String(300))
    local_path: Mapped[str | None] = mapped_column(String(600))
    # Source of the record and weight format (services/local_models): hf | local |
    # ollama | upload; weights hf (safetensors) | gguf (served only with llama.cpp).
    source: Mapped[str] = mapped_column(String(16), nullable=False, default="hf")
    weights_format: Mapped[str] = mapped_column(String(16), nullable=False, default="hf")
    weights_bytes: Mapped[int | None] = mapped_column(BigInteger)
    weights_quantization: Mapped[str | None] = mapped_column(String(40))
    family: Mapped[str] = mapped_column(String(80), nullable=False)
    modality: Mapped[str] = mapped_column(String(16), nullable=False, default="text")
    task_types: Mapped[list[Any]] = mapped_column(default=list)
    param_count: Mapped[int] = mapped_column(BigInteger, nullable=False)
    context_length: Mapped[int] = mapped_column(Integer, nullable=False, default=2048)
    hidden_size: Mapped[int | None] = mapped_column(Integer)
    num_layers: Mapped[int | None] = mapped_column(Integer)
    num_attention_heads: Mapped[int | None] = mapped_column(Integer)
    # Number of KV heads in grouped-query attention; needed for the KV cache estimate.
    num_key_value_heads: Mapped[int | None] = mapped_column(Integer)
    vocab_size: Mapped[int | None] = mapped_column(Integer)
    # Whether the embedding and output layers share the same matrix (`tie_word_embeddings`).
    # None = unknown. Needed for Unsloth's memory estimate: in a model with a large
    # vocabulary a separate output matrix exceeds 1 GB (Qwen3-8B: 2 x 1.2 GB).
    tie_word_embeddings: Mapped[bool | None] = mapped_column(Boolean)
    license: Mapped[str | None] = mapped_column(String(120))
    license_url: Mapped[str | None] = mapped_column(String(400))
    requires_hf_token: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    tokenizer_info_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    supported_quantizations: Mapped[list[Any]] = mapped_column(default=list)
    # Section 8.2: analytic estimate coefficients + measured real values.
    vram_profile_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    is_verified_on_this_gpu: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    # The GPU the verification was done on. The claim "verified on this GPU" is
    # made only when this name matches the GPU of the node in use; otherwise
    # unmeasured confidence would be sold.
    verified_gpu_model: Mapped[str | None] = mapped_column(String(120))
    verified_configs_json: Mapped[list[Any]] = mapped_column(default=list)
    notes: Mapped[str | None] = mapped_column(Text)
    is_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class FineTunedModel(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "fine_tuned_models"
    __table_args__ = (
        UniqueConstraint("project_id", "name", name="uq_fine_tuned_models_project_id"),
    )

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    base_model_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("base_models.id", ondelete="SET NULL")
    )
    task_type: Mapped[str] = mapped_column(String(40), nullable=False)
    modality: Mapped[str] = mapped_column(String(16), nullable=False, default="text")
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    archived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # The highest version number ever given out. Deleting a version does not free
    # its number (services/registry.next_version_no).
    last_version_no: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    versions: Mapped[list[ModelVersion]] = relationship(
        back_populates="model", cascade="all, delete-orphan"
    )


class ModelVersion(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint(
            "fine_tuned_model_id", "version_no", name="uq_model_versions_fine_tuned_model_id"
        ),
    )

    fine_tuned_model_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("fine_tuned_models.id", ondelete="CASCADE"), index=True
    )
    version_no: Mapped[int] = mapped_column(Integer, nullable=False)
    source_run_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("training_runs.id", ondelete="SET NULL")
    )
    source_checkpoint_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("checkpoints.id", ondelete="SET NULL")
    )
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="draft")
    metrics_snapshot_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # Versions derived from a mock run cannot be promoted (Section 6.6).
    is_mock: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    promoted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    promoted_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    archived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    notes: Mapped[str | None] = mapped_column(Text)
    # The model's DECLARATIONS: intended use, acceptable use policy.
    # Annex XI 1(a) and 1(b) require them and they cannot be measured;
    # the compliance file shows them as "declared" (see services/dossier).
    declarations_json: Mapped[dict[str, Any]] = mapped_column(default=dict)

    model: Mapped[FineTunedModel] = relationship(back_populates="versions")


class ModelCard(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "model_cards"

    model_version_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("model_versions.id", ondelete="CASCADE"), unique=True
    )
    generated_markdown: Mapped[str] = mapped_column(Text, default="")
    edited_markdown: Mapped[str | None] = mapped_column(Text)
    edited_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
