"""`llm-sft-lora` - the product's primary template (Section 7.3).

Defaults follow the 8 GB VRAM reality: quantization `auto` (bf16 LoRA if it
fits, otherwise 4-bit NF4 QLoRA), gradient checkpointing, paged_adamw_8bit,
batch 1 + gradient accumulation.
"""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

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

DEFAULT_SAMPLE_PROMPTS = [
    "Asagidaki guvenlik uyarisini tek cumlede ozetle: 'SSH brute force denemesi tespit edildi.'",
    "Bir SOC analistine phishing e-postasini nasil dogrulayacagini kisaca anlat.",
    "Verilen log satirinda hangi saldiri turu var? 'GET /admin?id=1 OR 1=1'",
]


class LlmSftLoraConfig(
    BaseTrainingConfig,
    LoraConfig,
    LlmQuantizationConfig,
    TrainingBackendConfig,
    InstructionGuardConfig,
):
    """All fields and validation ranges from Section 7.3d."""

    model_config = ConfigDict(extra="forbid")

    # Early stopping: stop spending GPU hours once improvement stops.
    # 0 = off. Needs periodic evaluation and a validation split;
    # otherwise the job is rejected with a clear error at container start,
    # not AT CLICK TIME (see common/early_stop.py).
    early_stopping_patience: int = Field(default=0, ge=0, le=50)
    early_stopping_threshold: float = Field(default=0.0, ge=0.0, le=1.0)

    dataset_format: Literal["instruction", "messages", "sharegpt"] = "instruction"
    # The limit protects the schema, not the hardware: preflight says whether it
    # fits (VRAM, and host RAM on Unsloth). Unsloth trains 1.7B at 16K tokens on
    # an 8 GB card; the old 4,096 limit prevented that.
    max_seq_length: int = Field(default=1024, ge=128, le=CAUSAL_LM_MAX_SEQ_LENGTH)

    # (a) Chat template and token handling
    # There was a `dataset` option, but a dataset cannot carry its own template:
    # training gave the same result as `base_model`. It was removed; the `dataset`
    # value of old jobs (and their clones) is read as `base_model`.
    chat_template_source: Literal["base_model", "custom"] = "base_model"
    custom_chat_template: str | None = Field(default=None, max_length=8000)
    pad_token: str | None = Field(default=None, max_length=64)
    eos_token: str | None = Field(default=None, max_length=64)
    padding_side: Literal["right", "left"] = "right"
    # Whether only completion (output) tokens go into the loss
    train_on_completions_only: bool = True
    system_prompt: str | None = Field(default=None, max_length=4000)

    # (c) Periodic generation sampling
    sample_every_n_steps: int = Field(default=100, ge=0, le=10_000)
    sample_prompts: list[str] = Field(default_factory=lambda: list(DEFAULT_SAMPLE_PROMPTS))
    sample_max_new_tokens: int = Field(default=128, ge=16, le=1024)
    sample_temperature: float = Field(default=0.7, ge=0.0, le=2.0)

    packing: bool = Field(default=False, description="Pack examples to the sequence length.")
    neftune_noise_alpha: float | None = Field(default=None, ge=0.0, le=20.0)

    # (d) Instruction guard: general instruction samples are mixed into the domain data.
    # Live (2026-10-04): a model trained for 3 epochs on 11 thousand Turkish legal
    # samples stopped following language/format instructions at all (in the system
    # prompt and in the message); the base model followed them. Mix rows keep THEIR
    # OWN format and system prompt; this variety preserves instruction following.
    instruction_mix_dataset_version_id: str | None = Field(
        default=None,
        pattern=r"^[0-9a-fA-F-]{36}$",
        description="Version of the general instruction dataset (instruction/messages/sharegpt).",
    )
    instruction_mix_ratio: float = Field(
        default=0.15,
        ge=0.01,
        le=0.5,
        description="Share of general examples in the training set (if a mix version is selected).",
    )

    @field_validator("chat_template_source", mode="before")
    @classmethod
    def _legacy_dataset_template(cls, value: object) -> object:
        return "base_model" if value == "dataset" else value

    @model_validator(mode="after")
    def _check(self) -> LlmSftLoraConfig:
        if self.chat_template_source == "custom" and not self.custom_chat_template:
            raise ValueError("custom_chat_template is required when 'custom' is selected.")
        if self.sample_every_n_steps and not self.sample_prompts:
            raise ValueError("sample_prompts cannot be empty while generation sampling is on.")
        if self.packing and self.train_on_completions_only:
            raise ValueError(
                "packing and train_on_completions_only cannot be used together: "
                "the label mask is not reliable in a packed sequence."
            )
        return self


SPEC = register(
    TemplateSpec(
        key="llm-sft-lora",
        name="LLM SFT (QLoRA/LoRA)",
        # Defaults are adjusted on the server for the node (see
        # `services/training_defaults.py`); the description says so, a fixed
        # "4-bit default" claim was wrong on a machine without bitsandbytes.
        description=(
            "LLM fine-tuning with instruction data. Default: bf16 LoRA if the model "
            "fits in bf16 (same precision as the served model), otherwise 4-bit NF4 "
            "QLoRA; bf16 LoRA on a machine without bitsandbytes (Apple Silicon, CPU)."
        ),
        modality=Modality.TEXT,
        task_type=TaskType.LLM_SFT,
        config_model=LlmSftLoraConfig,
        produces_adapter=True,
        produces_causal_lm=True,
        image_ref="akort/training-llm-sft-lora:1",
        entrypoint="python -u /app/train.py",
        accepted_formats=(
            DatasetFormat.INSTRUCTION,
            DatasetFormat.MESSAGES,
            DatasetFormat.SHAREGPT,
        ),
        requires_tokenization_preview=True,
        supports_generation_samples=True,
        tags=("llm", "lora", "qlora", "primary"),
    )
)
