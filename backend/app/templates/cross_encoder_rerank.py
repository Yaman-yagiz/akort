"""`cross-encoder-rerank` — yeniden siralama (reranker) modeli.

Embedding modeli adaylari getirir, cross-encoder onlari yeniden siralar.
Sorgu ve belge AYNI ileri gecise verildigi icin bi-encoder'dan belirgin
daha dogrudur; karsiliginda her cift icin ayri hesaplama gerekir.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import ConfigDict, Field

from app.models.enums import DatasetFormat, Modality, TaskType
from app.templates.base import TemplateSpec, register
from app.templates.common_config import ENCODER_MAX_SEQ_LENGTH, BaseTrainingConfig


class CrossEncoderRerankConfig(BaseTrainingConfig):
    model_config = ConfigDict(extra="forbid")

    # Erken durdurma: iyilesme durunca GPU saati harcamayi birak.
    # 0 = kapali. Periyodik degerlendirme ve bir validation bolumu
    # gerektirir; yoksa is TIKLAMA ANINDA degil, konteyner basinda
    # acik bir hatayla reddedilir (bkz. common/early_stop.py).
    early_stopping_patience: int = Field(default=0, ge=0, le=50)
    early_stopping_threshold: float = Field(default=0.0, ge=0.0, le=1.0)

    max_seq_length: int = Field(
        default=384,
        ge=64,
        le=ENCODER_MAX_SEQ_LENGTH,
        description="Sorgu + belge birlikte bu uzunluga sigmalidir.",
    )
    loss: Literal["binary_cross_entropy", "mse", "margin_ranking"] = "binary_cross_entropy"
    margin: float = Field(default=0.1, ge=0.0, le=2.0)
    # Degerlendirme: sorgu basina siralama kalitesi.
    # Her k >= 1 ve en az bir k: bos liste ya da k<=0 betikte IndexError ya da
    # anlamsiz ndcg@0 uretiyordu, on-ucus ise kabul ediyordu (BUG-training-26).
    eval_k_values: list[Annotated[int, Field(ge=1, le=100)]] = Field(
        default_factory=lambda: [1, 5, 10], min_length=1, max_length=6
    )
    negatives_per_query: int = Field(
        default=4,
        ge=1,
        le=64,
        description="Egitim sirasinda sorgu basina kullanilacak negatif sayisi.",
    )
    activation: Literal["sigmoid", "identity"] = "sigmoid"

    per_device_batch_size: int = Field(default=16, ge=1, le=128)
    gradient_accumulation_steps: int = Field(default=1, ge=1, le=64)
    learning_rate: float = Field(default=2e-5, ge=1e-6, le=1e-3)
    gradient_checkpointing: bool = False


SPEC = register(
    TemplateSpec(
        key="cross-encoder-rerank",
        name="Yeniden Siralama (Cross-Encoder)",
        description=(
            "Sorgu-belge ciftlerini birlikte degerlendiren yeniden siralama "
            "modeli. Arama sonuclarinin kalitesini belirgin artirir."
        ),
        modality=Modality.TEXT,
        task_type=TaskType.RERANKING,
        config_model=CrossEncoderRerankConfig,
        image_ref="akort/training-cross-encoder-rerank:1",
        entrypoint="python -u /app/train.py",
        accepted_formats=(DatasetFormat.RERANK_PAIR,),
        tags=("encoder", "retrieval", "reranker"),
    )
)
