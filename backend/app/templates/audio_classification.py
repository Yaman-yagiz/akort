"""`audio-classification` - audio classification (Phase 7)."""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field

from app.models.enums import DatasetFormat, Modality, TaskType
from app.templates.base import TemplateSpec, register
from app.templates.common_config import BaseTrainingConfig


class AudioClassificationConfig(BaseTrainingConfig):
    model_config = ConfigDict(extra="forbid")

    # Early stopping: stop spending GPU hours once improvement stops.
    # 0 = off. Needs periodic evaluation and a validation split;
    # otherwise the job is rejected with a clear error at container start,
    # not AT CLICK TIME (see common/early_stop.py).
    early_stopping_patience: int = Field(default=0, ge=0, le=50)
    early_stopping_threshold: float = Field(default=0.0, ge=0.0, le=1.0)

    target_sample_rate: Literal[16000] = 16000
    max_duration_seconds: float = Field(default=10.0, gt=0.0, le=60.0)
    min_duration_seconds: float = Field(default=0.2, ge=0.0, le=10.0)
    apply_vad_trim: bool = False
    use_feature_cache: bool = True
    class_weighting: Literal["none", "balanced"] = "none"
    metric_for_best_model: Literal["f1_macro", "accuracy", "eval_loss"] = "f1_macro"
    spec_augment: bool = True

    per_device_batch_size: int = Field(default=4, ge=1, le=32)
    gradient_accumulation_steps: int = Field(default=2, ge=1, le=64)
    learning_rate: float = Field(default=3e-5, ge=1e-6, le=1e-3)


SPEC = register(
    TemplateSpec(
        key="audio-classification",
        name="Audio Classification",
        description="Classifying audio recordings into label sets.",
        modality=Modality.AUDIO,
        task_type=TaskType.AUDIO_CLASSIFICATION,
        config_model=AudioClassificationConfig,
        image_ref="akort/training-audio-classification:1",
        entrypoint="python -u /app/train.py",
        accepted_formats=(DatasetFormat.AUDIO_CLASSIFICATION,),
        tags=("audio", "classification"),
    )
)
