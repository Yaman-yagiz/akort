"""`embedding-finetune` - sentence-transformers, contrastive ogrenme."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import ConfigDict, Field

from app.models.enums import DatasetFormat, Modality, TaskType
from app.templates.base import TemplateSpec, register
from app.templates.common_config import ENCODER_MAX_SEQ_LENGTH, BaseTrainingConfig


class EmbeddingConfig(BaseTrainingConfig):
    model_config = ConfigDict(extra="forbid")

    # Erken durdurma: iyilesme durunca GPU saati harcamayi birak.
    # 0 = kapali. Periyodik degerlendirme ve bir validation bolumu
    # gerektirir; yoksa is TIKLAMA ANINDA degil, konteyner basinda
    # acik bir hatayla reddedilir (bkz. common/early_stop.py).
    early_stopping_patience: int = Field(default=0, ge=0, le=50)
    early_stopping_threshold: float = Field(default=0.0, ge=0.0, le=1.0)

    # Modelin konum tablosunu asan uzunlugu on kontrol reddeder.
    max_seq_length: int = Field(default=256, ge=32, le=ENCODER_MAX_SEQ_LENGTH)
    loss: Literal["multiple_negatives_ranking", "triplet", "cosine"] = "multiple_negatives_ranking"
    triplet_margin: float = Field(default=0.5, ge=0.0, le=5.0)
    pooling: Literal["mean", "cls", "max"] = "mean"
    normalize_embeddings: bool = True
    # Her k >= 1 ve en az bir k: bos liste ya da k<=0 betikte IndexError ya da
    # anlamsiz ndcg@0 uretiyordu, on-ucus ise kabul ediyordu (BUG-training-26).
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
        name="Embedding Ince Ayari",
        description="Contrastive ogrenme ile cumle embedding modeli ince ayari.",
        modality=Modality.TEXT,
        task_type=TaskType.EMBEDDING,
        config_model=EmbeddingConfig,
        image_ref="akort/training-embedding:1",
        entrypoint="python -u /app/train.py",
        accepted_formats=(DatasetFormat.EMBEDDING_TRIPLET,),
        tags=("embedding", "retrieval"),
    )
)
