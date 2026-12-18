"""`llm-orpo-lora` — preference optimization (ORPO / DPO / KTO).

The most common step after SFT. The key difference in terms of the 8 GB VRAM reality:

- **ORPO** does NOT NEED a reference model: a single model is kept in memory. It
  works with 1-3B models on 8 GB and is the default method.
- **DPO** works with a reference model: with QLoRA the adapters are disabled so
  the same base model becomes the reference; no second model is loaded
  (the reference probabilities are computed up front with `precompute_ref_log_probs`).
  TRL 1.x removed reference-free DPO; reference-free preference training is ORPO.
- **KTO** works with binary (desired/undesired) labels and needs no pairs.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import ConfigDict, Field, model_validator

from app.models.enums import DatasetFormat, Modality, TaskType
from app.templates.base import TemplateSpec, register
from app.templates.common_config import (
    CAUSAL_LM_MAX_SEQ_LENGTH,
    BaseTrainingConfig,
    InstructionGuardConfig,
    LlmQuantizationConfig,
    LoraConfig,
    TrainingBackendConfig,
)

# KTO's mathematical lower bound: the KL term is computed against the OTHER
# samples in the batch; in a single-sample batch the KL becomes the same as the
# implicit reward. TRL rejects this at runtime:
#   "Actual (not effective) batch size must be > 1."
# Since the `per_device_batch_size` default is 1, KTO's DEFAULT configuration
# would fail too. Gradient accumulation does NOT MEET this requirement.
KTO_MIN_BATCH_SIZE = 2

# KTO used to be unable to run: `KTOTrainer._get_train_sampler` in trl==0.13.0
# was incompatible with transformers==4.57.6. We moved to trl 0.24.0, then 1.13.0
# (the same dependency set as Unsloth); all three methods were verified with real
# training (scripts/smoke_train.py: llm-orpo-lora, -dpo, -kto).

# Fields removed with TRL 1.x (2026-10-08). They are dropped when reading so that
# configs and copies of old jobs pass validation; if present in a request, preflight
# says what changed with `preference_fields_removed`
# (services/training_jobs.removed_field_issue).
REMOVED_FIELDS = {
    "reference_free": (
        "Reference-free DPO does not exist in TRL 1.x: DPO uses the base model with "
        "the adapters off as the reference. Choose ORPO for reference-free "
        "preference training."
    ),
    "max_prompt_length": (
        "TRL 1.x takes no prompt budget: prompt + response together are truncated "
        "from the end at max_seq_length."
    ),
}

KTO_BATCH_REASON = (
    "KTO's KL term is computed against the other examples in the batch; "
    f"per_device_batch_size must be at least {KTO_MIN_BATCH_SIZE} "
    "(gradient accumulation does not meet this requirement)."
)


class LlmOrpoLoraConfig(
    BaseTrainingConfig,
    LoraConfig,
    LlmQuantizationConfig,
    TrainingBackendConfig,
    InstructionGuardConfig,
):
    model_config = ConfigDict(extra="forbid")

    # Early stopping: stop spending GPU hours once improvement stops.
    # 0 = off. Needs periodic evaluation and a validation split;
    # otherwise the job is rejected with a clear error at container start,
    # not AT CLICK TIME (see common/early_stop.py).
    early_stopping_patience: int = Field(default=0, ge=0, le=50)
    early_stopping_threshold: float = Field(default=0.0, ge=0.0, le=1.0)

    method: Literal["orpo", "dpo", "kto"] = "orpo"
    # The limit protects the schema; preflight says whether it fits (see common_config).
    max_seq_length: int = Field(default=1024, ge=128, le=CAUSAL_LM_MAX_SEQ_LENGTH)

    # ORPO: weight of the preference loss relative to the SFT loss.
    beta: float = Field(
        default=0.1,
        ge=0.001,
        le=1.0,
        description="Odds-ratio weight in ORPO; temperature parameter in DPO/KTO.",
    )
    precompute_ref_log_probs: bool = Field(
        default=True,
        description=(
            "In DPO the reference log-probabilities are precomputed; the second "
            "model is not kept in memory during training."
        ),
    )
    label_smoothing: float = Field(default=0.0, ge=0.0, le=0.5)
    chat_template_source: Literal["base_model", "custom"] = "base_model"
    custom_chat_template: str | None = Field(default=None, max_length=8000)
    system_prompt: str | None = Field(default=None, max_length=4000)

    # Periodic generation sampling. The template DECLARED
    # `supports_generation_samples=True` but these fields were missing and the
    # script had no sampling code either: the "Generation samples" tab was
    # permanently empty.
    #
    # In alignment training sampling is more valuable than in SFT: while the
    # preference loss drops, where the model's style is going is understood from
    # the output, not from a number.
    sample_every_n_steps: int = Field(default=0, ge=0, le=10_000)
    sample_prompts: list[str] = Field(default_factory=list, max_length=20)
    sample_max_new_tokens: int = Field(default=128, ge=16, le=1024)
    sample_temperature: float = Field(default=0.7, ge=0.0, le=2.0)

    learning_rate: float = Field(default=5e-6, ge=1e-7, le=1e-3)
    num_epochs: float = Field(default=1.0, ge=0.1, le=10.0)
    per_device_batch_size: int = Field(default=1, ge=1, le=8)
    gradient_accumulation_steps: int = Field(default=8, ge=1, le=64)

    @model_validator(mode="before")
    @classmethod
    def _drop_removed_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return {key: value for key, value in data.items() if key not in REMOVED_FIELDS}
        return data

    @model_validator(mode="after")
    def _check(self) -> LlmOrpoLoraConfig:
        if self.chat_template_source == "custom" and not self.custom_chat_template:
            raise ValueError("custom_chat_template is required when 'custom' is selected.")
        if self.sample_every_n_steps and not self.sample_prompts:
            raise ValueError("sample_prompts cannot be empty while generation sampling is on.")
        # KTO's KL term is computed against the OTHER samples in the batch;
        # in a single-sample batch the KL becomes the same as the implicit reward
        # and the method loses its meaning. TRL rejected this at runtime:
        # "Actual (not effective) batch size must be > 1."
        # Since the `per_device_batch_size` default is 1, KTO's
        # DEFAULT configuration always failed.
        if self.method == "kto" and self.per_device_batch_size < KTO_MIN_BATCH_SIZE:
            raise ValueError(KTO_BATCH_REASON)
        return self


SPEC = register(
    TemplateSpec(
        key="llm-orpo-lora",
        name="LLM Preference Optimization (ORPO / DPO / KTO)",
        description=(
            "Alignment after SFT. ORPO needs no reference model, so it is the "
            "default method on 8 GB of VRAM."
        ),
        modality=Modality.TEXT,
        task_type=TaskType.LLM_PREFERENCE,
        config_model=LlmOrpoLoraConfig,
        produces_adapter=True,
        produces_causal_lm=True,
        image_ref="akort/training-llm-orpo-lora:1",
        entrypoint="python -u /app/train.py",
        accepted_formats=(DatasetFormat.PREFERENCE,),
        requires_tokenization_preview=True,
        supports_generation_samples=True,
        tags=("llm", "alignment", "orpo", "dpo"),
    )
)
