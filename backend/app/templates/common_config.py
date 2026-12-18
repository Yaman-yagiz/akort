"""Configuration parts shared by templates.

Section 2.2: in LLM templates the quantization default is `auto`: bf16 LoRA if
the model fits in bf16, otherwise QLoRA (4-bit NF4). The rationale is in
`LlmQuantizationConfig`.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.config import settings

# Schema limit of the sequence length (GitHub #3). The limit protects the schema,
# not the model or the hardware. The real limit is the model's context: preflight
# warns for a causal LM and errors for an encoder with an absolute position table
# (`training_jobs`). The memory estimate (VRAM, host RAM) is also in preflight.
# It used to be fixed at 4,096 for preference training and evaluation and 512
# for encoders: the length of a long-context model (Qwen2.5 32K-1M, ModernBERT
# and BGE-M3 8K) could not be chosen.
CAUSAL_LM_MAX_SEQ_LENGTH = 1_048_576
# Common encoders with the longest position table (ModernBERT, BGE-M3, jina-v3).
ENCODER_MAX_SEQ_LENGTH = 8192


class RetentionConfig(BaseModel):
    """Checkpoint retention policy (Section 2.4)."""

    model_config = ConfigDict(extra="forbid")

    keep_best_n: int = Field(default=settings.default_keep_best_n, ge=0, le=10)
    keep_last_n: int = Field(default=settings.default_keep_last_n, ge=0, le=10)


class BaseTrainingConfig(BaseModel):
    """Fields shared by all templates."""

    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    num_epochs: float = Field(default=3.0, ge=0.1, le=20.0)
    learning_rate: float = Field(default=2e-4, ge=1e-6, le=1e-3)
    lr_scheduler: Literal["linear", "cosine", "constant", "constant_with_warmup"] = "cosine"
    warmup_ratio: float = Field(default=0.03, ge=0.0, le=0.5)
    per_device_batch_size: int = Field(default=1, ge=1, le=8)
    gradient_accumulation_steps: int = Field(default=8, ge=1, le=64)
    weight_decay: float = Field(default=0.0, ge=0.0, le=1.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0, le=10.0)
    gradient_checkpointing: bool = True
    bf16: bool = True
    eval_every_n_steps: int = Field(default=50, ge=0, le=10_000)
    save_every_n_steps: int = Field(default=100, ge=1, le=10_000)
    logging_every_n_steps: int = Field(default=5, ge=1, le=1000)
    max_steps: int | None = Field(default=None, ge=1, le=1_000_000)
    retention: RetentionConfig = Field(default_factory=RetentionConfig)
    # Soft limit: above this value, a `high_vram_pressure` warning.
    # The upper bound comes from configuration (TRAINING_MAX_VRAM_MB_LIMIT, default
    # 1 TiB). A fixed 80 000 pushed the schema default above its own limit on a
    # machine with 128 GB unified memory (DGX Spark) and broke every submission
    # with 422 (BUG-DEPLOY-7).
    max_vram_mb: int = Field(
        default=settings.gpu_vram_total_mb, ge=1024, le=settings.training_max_vram_mb_limit
    )
    deterministic: bool = Field(
        default=False,
        description="torch.use_deterministic_algorithms(True). Slows training down.",
    )

    @model_validator(mode="after")
    def _check_early_stopping(self) -> BaseTrainingConfig:
        """Early stopping needs periodic evaluation.

        This check also exists at container start (`common/early_stop.py`), but
        leaving it there would make the user wait for a job that queues and then
        fails. The platform's own principle is the opposite: learn about the error
        AT CLICK TIME.

        The check in the container is not removed: it is the last line of defence
        and still catches a config that arrives by another path.
        """
        patience = getattr(self, "early_stopping_patience", 0)
        if patience and not self.eval_every_n_steps:
            raise ValueError(
                "Early stopping needs periodic evaluation: "
                "`eval_every_n_steps` cannot stay 0. Give it a value or set "
                "`early_stopping_patience` to 0."
            )
        return self

    @model_validator(mode="after")
    def _check_scheduler_warmup(self) -> BaseTrainingConfig:
        """The `constant` scheduler IGNORES warmup (S13).

        HF's `constant` scheduler does not read `warmup_ratio`; the user would
        think warmup was set but start at a constant rate. If warmup is wanted,
        the right option is `constant_with_warmup`; if the two fields conflict,
        one is not silently chosen, the reason is given.
        """
        if self.lr_scheduler == "constant" and self.warmup_ratio > 0:
            raise ValueError(
                "lr_scheduler='constant' does not apply warmup; warmup_ratio "
                f"({self.warmup_ratio}) would have no effect. Choose "
                "'constant_with_warmup' or set warmup_ratio=0."
            )
        return self


class LoraConfig(BaseModel):
    """LoRA/QLoRA parameters (Section 7.3d)."""

    model_config = ConfigDict(extra="forbid")

    lora_r: int = Field(default=16, ge=4, le=128)
    lora_alpha: int = Field(default=32, ge=4, le=512)
    # Empty (None): chosen by backend; 0 on Unsloth, 0.05 on Hugging Face
    # (services/training_backend.py::fill_backend_defaults). A given value
    # is used as is.
    lora_dropout: float | None = Field(default=None, ge=0.0, le=0.5)
    target_modules_preset: Literal["attention", "attention+mlp", "all-linear", "custom"] = (
        "attention+mlp"
    )
    target_modules: list[str] = Field(default_factory=list, max_length=32)
    modules_to_save: list[str] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def _check_custom_modules(self) -> LoraConfig:
        if self.target_modules_preset == "custom" and not self.target_modules:
            raise ValueError("target_modules cannot be empty for the 'custom' preset.")
        if self.lora_alpha < self.lora_r:
            raise ValueError("lora_alpha must not be smaller than lora_r.")
        return self


PRESET_TARGET_MODULES: dict[str, list[str]] = {
    "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "attention+mlp": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    "all-linear": ["all-linear"],
}


def resolve_target_modules(cfg: LoraConfig) -> list[str]:
    if cfg.target_modules_preset == "custom":
        return list(cfg.target_modules)
    return list(PRESET_TARGET_MODULES[cfg.target_modules_preset])


class TrainingBackendConfig(BaseModel):
    """Training backend choice (services/training_backend.py).

    `auto`: Unsloth if the Unsloth image is ready on an NVIDIA node and the
    configuration fits, otherwise Hugging Face. `hf`: always Transformers + PEFT.
    `unsloth`: if Unsloth cannot run, the job is not queued.
    """

    model_config = ConfigDict(extra="forbid")

    training_backend: Literal["auto", "hf", "unsloth"] = "auto"

    @model_validator(mode="after")
    def _check_training_backend(self) -> TrainingBackendConfig:
        quantization = getattr(self, "quantization", None)
        if self.training_backend == "unsloth" and quantization == "8bit":
            raise ValueError(
                "The Unsloth path does not support 8-bit quantization; choose 4bit-nf4 "
                "(QLoRA) or none (16-bit LoRA), or set training_backend='hf'."
            )
        return self


class QuantizationConfig(BaseModel):
    """Mandatory defaults from Section 2.2."""

    model_config = ConfigDict(extra="forbid")

    quantization: Literal["4bit-nf4", "8bit", "none"] = "4bit-nf4"
    bnb_4bit_compute_dtype: Literal["bfloat16", "float16"] = "bfloat16"
    bnb_4bit_use_double_quant: bool = True
    optim: Literal["paged_adamw_8bit", "adamw_torch", "adamw_8bit", "adafactor"] = (
        "paged_adamw_8bit"
    )


class LlmQuantizationConfig(QuantizationConfig):
    """LLM LoRA templates: default `auto` (bf16 LoRA if it fits, otherwise QLoRA).

    Serving (vLLM session, merged safetensors, GGUF) attaches the adapter to a bf16
    base. A QLoRA adapter, however, also learns the rounding error of the 4-bit
    base; on a bf16 base those corrections do not fit. Live (2026-10-09, Qwen2.5
    1.5B, same recipe, ROUGE-L): QLoRA 1.000 on the 4-bit base, 0.470 on the bf16
    base, 0.408 in a vLLM session; bf16 LoRA 1.000 on all three paths. `auto` is
    resolved to a concrete value in preflight
    (`training_defaults.resolve_auto_quantization`); the chosen value, not `auto`,
    is written to the job record.
    """

    # Extends the parent class's Literal (adds `auto`); pydantic redefines the field.
    quantization: Literal["auto", "4bit-nf4", "8bit", "none"] = "auto"  # type: ignore[assignment]


class InstructionGuardConfig(BaseModel):
    """Instruction-following guard (training/common/instruction_guard.py).

    At every measurement step the SAME instruction probe as in the session runs
    with the current model. Early stopping that looks at loss cannot see this: in
    the legal SFT the validation loss kept improving to the end while the probe
    dropped from 5 of 12 to 0. Present in the three text-generating LLM templates
    (SFT, preference optimization, continued pretraining).
    """

    model_config = ConfigDict(extra="forbid")

    instruction_guard: Literal["off", "measure", "stop"] = Field(
        default="off",
        description=(
            "off: disabled; measure: record at every measurement; stop: measure and "
            "stop if instruction following drops below the baseline."
        ),
    )
    instruction_guard_max_drop: int = Field(
        default=2,
        ge=0,
        le=11,
        description="Allowed drop from the baseline (number of passed probes, out of 12).",
    )
    # Separate measurement interval: when tied to evaluation, a 50-step interval
    # also brought a ~3 min validation loss measurement every time.
    instruction_guard_every_n_steps: int = Field(
        default=0,
        ge=0,
        le=10_000,
        description="Measurement interval (steps). 0: the evaluation interval is used.",
    )

    @model_validator(mode="after")
    def _check_instruction_guard(self) -> InstructionGuardConfig:
        if (
            self.instruction_guard != "off"
            and not self.instruction_guard_every_n_steps
            and not getattr(self, "eval_every_n_steps", 0)
        ):
            raise ValueError(
                "The instruction-following guard needs a measurement interval: "
                "`instruction_guard_every_n_steps` or `eval_every_n_steps` cannot stay "
                "0. Give one a value or set `instruction_guard` to 'off'."
            )
        return self
