"""`evaluation-only` - evaluation on an existing checkpoint/model."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models.enums import Modality, TaskType
from app.templates.base import TemplateSpec, register
from app.templates.common_config import CAUSAL_LM_MAX_SEQ_LENGTH


class EvaluationOnlyConfig(BaseModel):
    """Run settings of the evaluation script (training/evaluation/evaluate.py).

    The schema used to be unused by the script: its defaults (batch 1, 1024
    tokens) differed from the script's own defaults (8, 256). Now these fields in
    the set's `metric_config` are validated with this schema when the set is
    created, and the effective values are written explicitly in the run
    (`services/evaluation.run_settings`). The defaults are the same as the
    script's: comparison with older evaluations does not break.
    """

    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    # For an encoder, the script limits it to the model's position table (training/evaluation).
    max_seq_length: int = Field(default=256, ge=32, le=CAUSAL_LM_MAX_SEQ_LENGTH)
    per_device_batch_size: int = Field(default=8, ge=1, le=64)
    # `auto`: the precision the model is served in (bf16); 4-bit if memory is not
    # enough (`services/evaluation.resolve_precision`). An explicit choice is kept.
    quantization: Literal["auto", "4bit-nf4", "8bit", "none"] = "auto"
    max_samples: int | None = Field(default=None, ge=1, le=1_000_000)
    # Section 12.3: a baseline is mandatory.
    baseline: Literal["majority", "random", "previous_version", "none"] = "majority"
    baseline_model_version_id: str | None = None
    # Section 12.5: number of samples to keep for error analysis.
    error_analysis_top_n: int = Field(default=50, ge=0, le=500)
    # Cybersecurity: FPR at fixed TPRs (Section 12.2).
    tpr_operating_points: list[float] = Field(
        default_factory=lambda: [0.90, 0.95, 0.99], max_length=6
    )
    # Health: calibration and subgroup analysis.
    compute_calibration: bool = False
    subgroup_field: str | None = Field(default=None, max_length=80)
    generation_max_new_tokens: int = Field(default=128, ge=16, le=1024)


SPEC = register(
    TemplateSpec(
        key="evaluation-only",
        name="Yalnizca Degerlendirme",
        description=(
            "Egitim yapmadan, mevcut bir checkpoint veya model versiyonu "
            "uzerinde degerlendirme calistirir."
        ),
        modality=Modality.TEXT,
        task_type=TaskType.LLM_SFT,
        config_model=EvaluationOnlyConfig,
        image_ref="akort/training-evaluation:1",
        entrypoint="python -u /app/evaluate.py",
        requires_base_model=False,
        supports_resume=False,
        tags=("eval",),
    )
)
