"""`text-classification` - encoder fine-tuning (BERT/DeBERTa family)."""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field

from app.models.enums import DatasetFormat, Modality, TaskType
from app.templates.base import TemplateSpec, register
from app.templates.common_config import ENCODER_MAX_SEQ_LENGTH, BaseTrainingConfig


class TextClassificationConfig(BaseTrainingConfig):
    model_config = ConfigDict(extra="forbid")

    # Early stopping: stop spending GPU hours once improvement stops.
    # 0 = off. Needs periodic evaluation and a validation split;
    # otherwise the job is rejected with a clear error at container start,
    # not AT CLICK TIME (see common/early_stop.py).
    early_stopping_patience: int = Field(default=0, ge=0, le=50)
    early_stopping_threshold: float = Field(default=0.0, ge=0.0, le=1.0)

    # Preflight rejects a length beyond the model's position table.
    max_seq_length: int = Field(default=256, ge=32, le=ENCODER_MAX_SEQ_LENGTH)
    problem_type: Literal["single_label", "multi_label"] = "single_label"
    # Class imbalance is typical in cybersecurity (Section 12.2).
    class_weighting: Literal["none", "balanced"] = "none"
    metric_for_best_model: Literal["f1_macro", "f1_micro", "pr_auc", "eval_loss"] = "f1_macro"
    freeze_encoder_layers: int = Field(default=0, ge=0, le=24)
    label_smoothing: float = Field(default=0.0, ge=0.0, le=0.3)

    # For encoder models the defaults are not QLoRA: these models fit easily in 8 GB.
    per_device_batch_size: int = Field(default=16, ge=1, le=64)
    gradient_accumulation_steps: int = Field(default=1, ge=1, le=64)
    learning_rate: float = Field(default=2e-5, ge=1e-6, le=1e-3)
    gradient_checkpointing: bool = False


SPEC = register(
    TemplateSpec(
        key="text-classification",
        name="Text Classification",
        description="Text classification with BERT/DeBERTa family encoder models.",
        modality=Modality.TEXT,
        task_type=TaskType.TEXT_CLASSIFICATION,
        config_model=TextClassificationConfig,
        image_ref="akort/training-text-classification:1",
        entrypoint="python -u /app/train.py",
        accepted_formats=(DatasetFormat.TEXT_CLASSIFICATION,),
        tags=("encoder", "classification"),
    )
)
