"""`vision-classification` — image classification (ViT / SigLIP / ConvNeXt).

Runs comfortably on 8 GB VRAM: with 224x224 input and ViT-Base, batch size can
go up to 32. No quantization needed; models of this size fit in bf16.
"""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field

from app.models.enums import DatasetFormat, Modality, TaskType
from app.templates.base import TemplateSpec, register
from app.templates.common_config import BaseTrainingConfig


class VisionClassificationConfig(BaseTrainingConfig):
    model_config = ConfigDict(extra="forbid")

    # Early stopping: stop spending GPU hours once improvement stops.
    # 0 = off. Needs periodic evaluation and a validation split;
    # otherwise the job is rejected with a clear error at container start,
    # not AT CLICK TIME (see common/early_stop.py).
    early_stopping_patience: int = Field(default=0, ge=0, le=50)
    early_stopping_threshold: float = Field(default=0.0, ge=0.0, le=1.0)

    image_size: Literal[224, 256, 336, 384, 448, 512] = 224
    problem_type: Literal["single_label", "multi_label"] = "single_label"
    # Data augmentation: clearly reduces overfitting on small datasets.
    augmentation: Literal["none", "light", "medium", "strong"] = "light"
    random_horizontal_flip: bool = True
    random_resized_crop: bool = True
    color_jitter: float = Field(default=0.0, ge=0.0, le=1.0)
    mixup_alpha: float = Field(default=0.0, ge=0.0, le=1.0)
    cutmix_alpha: float = Field(default=0.0, ge=0.0, le=1.0)

    class_weighting: Literal["none", "balanced"] = "none"
    metric_for_best_model: Literal["f1_macro", "accuracy", "eval_loss"] = "f1_macro"
    freeze_backbone_layers: int = Field(default=0, ge=0, le=48)
    label_smoothing: float = Field(default=0.0, ge=0.0, le=0.3)

    per_device_batch_size: int = Field(default=16, ge=1, le=256)
    gradient_accumulation_steps: int = Field(default=1, ge=1, le=64)
    learning_rate: float = Field(default=5e-5, ge=1e-7, le=1e-2)
    gradient_checkpointing: bool = False
    # In image models preprocessing runs on CPU; the number of workers sets throughput.
    dataloader_workers: int = Field(default=4, ge=0, le=32)


SPEC = register(
    TemplateSpec(
        key="vision-classification",
        name="Image Classification",
        description=(
            "Image classification with ViT / SigLIP / ConvNeXt family models. "
            "Comfortable on 8 GB with 224px and ViT-Base."
        ),
        modality=Modality.IMAGE,
        task_type=TaskType.IMAGE_CLASSIFICATION,
        config_model=VisionClassificationConfig,
        image_ref="akort/training-vision-classification:1",
        entrypoint="python -u /app/train.py",
        accepted_formats=(DatasetFormat.IMAGE_CLASSIFICATION,),
        tags=("vision", "classification", "vit"),
    )
)
