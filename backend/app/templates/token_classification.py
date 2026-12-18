"""`token-classification` — named entity recognition (NER) and token labeling."""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field

from app.models.enums import DatasetFormat, Modality, TaskType
from app.templates.base import TemplateSpec, register
from app.templates.common_config import ENCODER_MAX_SEQ_LENGTH, BaseTrainingConfig


class TokenClassificationConfig(BaseTrainingConfig):
    model_config = ConfigDict(extra="forbid")

    # Early stopping: stop spending GPU hours once improvement stops.
    # 0 = off. Needs periodic evaluation and a validation split;
    # otherwise the job is rejected with a clear error at container start,
    # not AT CLICK TIME (see common/early_stop.py).
    early_stopping_patience: int = Field(default=0, ge=0, le=50)
    early_stopping_threshold: float = Field(default=0.0, ge=0.0, le=1.0)

    # Preflight rejects a length beyond the model's position table.
    max_seq_length: int = Field(default=256, ge=32, le=ENCODER_MAX_SEQ_LENGTH)
    label_scheme: Literal["BIO", "BIOES", "flat"] = "BIO"
    # For sub-tokens, only the first piece gets a label (the standard approach).
    label_all_subtokens: bool = Field(
        default=False,
        description=(
            "False ise bir kelimenin yalnizca ilk alt-token'i etiketlenir; "
            "digerleri -100 ile maskelenir."
        ),
    )
    metric_for_best_model: Literal["f1_macro", "f1_micro", "eval_loss"] = "f1_micro"
    class_weighting: Literal["none", "balanced"] = "none"
    ignore_outside_in_metrics: bool = Field(
        default=True,
        description="'O' etiketi F1 hesabina dahil edilmez (seqeval davranisi).",
    )

    per_device_batch_size: int = Field(default=16, ge=1, le=64)
    gradient_accumulation_steps: int = Field(default=1, ge=1, le=64)
    learning_rate: float = Field(default=3e-5, ge=1e-6, le=1e-3)
    gradient_checkpointing: bool = False


SPEC = register(
    TemplateSpec(
        key="token-classification",
        name="Varlik Tanima (NER)",
        description=(
            "Token duzeyinde etiketleme. BERT/DeBERTa ailesi encoder "
            "modelleriyle; 8 GB'de rahat calisir."
        ),
        modality=Modality.TEXT,
        task_type=TaskType.TOKEN_CLASSIFICATION,
        config_model=TokenClassificationConfig,
        image_ref="akort/training-token-classification:1",
        entrypoint="python -u /app/train.py",
        accepted_formats=(DatasetFormat.TOKEN_CLASSIFICATION,),
        tags=("encoder", "ner"),
    )
)
