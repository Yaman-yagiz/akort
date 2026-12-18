"""`embedding-finetune` - sentence-transformers, contrastive learning."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import ConfigDict, Field

from app.models.enums import DatasetFormat, Modality, TaskType
from app.templates.base import TemplateSpec, register
from app.templates.common_config import ENCODER_MAX_SEQ_LENGTH, BaseTrainingConfig


class EmbeddingConfig(BaseTrainingConfig):
    model_config = ConfigDict(extra="forbid")

    # Early stopping: stop spending GPU hours once improvement stops.
    # 0 = off. Needs periodic evaluation and a validation split;
    # otherwise the job is rejected with a clear error at container start,
    # not AT CLICK TIME (see common/early_stop.py).
    early_stopping_patience: int = Field(default=0, ge=0, le=50)
    early_stopping_threshold: float = Field(default=0.0, ge=0.0, le=1.0)

    # Preflight rejects a length beyond the model's position table.
    max_seq_length: int = Field(default=256, ge=32, le=ENCODER_MAX_SEQ_LENGTH)
    loss: Literal["multiple_negatives_ranking", "triplet", "cosine"] = "multiple_negatives_ranking"
    triplet_margin: float = Field(default=0.5, ge=0.0, le=5.0)
    pooling: Literal["mean", "cls", "max"] = "mean"
    normalize_embeddings: bool = True
    # Every k >= 1 and at least one k: an empty list or k<=0 caused an IndexError or a
    # meaningless ndcg@0 in the script, while preflight accepted it (BUG-training-26).
    eval_k_values: list[Annotated[int, Field(ge=1, le=100)]] = Field(
        default_factory=lambda: [1, 5, 10], min_length=1, max_length=6
    )

    per_device_batch_size: int = Field(default=16, ge=1, le=64)
    gradient_accumulation_steps: int = Field(default=1, ge=1, le=64)
    learning_rate: float = Field(default=2e-5, ge=1e-6, le=1e-3)
    gradient_checkpointing: bool = False


SPEC = register(
    TemplateSpec(
        key="embedding-finetune",
        name="Embedding Fine-tuning",
        description="Sentence embedding model fine-tuning with contrastive learning.",
        modality=Modality.TEXT,
        task_type=TaskType.EMBEDDING,
        config_model=EmbeddingConfig,
        image_ref="akort/training-embedding:1",
        entrypoint="python -u /app/train.py",
        accepted_formats=(DatasetFormat.EMBEDDING_TRIPLET,),
        tags=("embedding", "retrieval"),
    )
)
