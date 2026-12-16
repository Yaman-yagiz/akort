"""`llm-sft-lora` - urunun birincil sablonu (Bolum 7.3).

Varsayilanlar 8 GB VRAM gercekligine gore: quantization `auto` (sigarsa bf16
LoRA, sigmazsa 4-bit NF4 QLoRA), gradient checkpointing, paged_adamw_8bit,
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
    """Bolum 7.3d'deki tum alanlar ve dogrulama araliklari."""

    model_config = ConfigDict(extra="forbid")

    # Erken durdurma: iyilesme durunca GPU saati harcamayi birak.
    # 0 = kapali. Periyodik degerlendirme ve bir validation bolumu
    # gerektirir; yoksa is TIKLAMA ANINDA degil, konteyner basinda
    # acik bir hatayla reddedilir (bkz. common/early_stop.py).
    early_stopping_patience: int = Field(default=0, ge=0, le=50)
    early_stopping_threshold: float = Field(default=0.0, ge=0.0, le=1.0)

    dataset_format: Literal["instruction", "messages", "sharegpt"] = "instruction"
    # Sinir donanimi degil semayi korur: sigip sigmadigini on kontrol soyler
    # (VRAM ve Unsloth'ta host RAM). Unsloth 8 GB kartta 1.7B'yi 16K tokende
    # egitiyor; eski 4.096 siniri bunu engelliyordu.
    max_seq_length: int = Field(default=1024, ge=128, le=CAUSAL_LM_MAX_SEQ_LENGTH)

    # (a) Chat template ve token yonetimi
    # `dataset` secenegi vardi ama veri seti kendi sablonunu tasiyamaz: egitim
    # `base_model` ile ayni sonucu veriyordu. Kaldirildi; eski islerin (ve
    # klonlarinin) `dataset` degeri `base_model` olarak okunur.
    chat_template_source: Literal["base_model", "custom"] = "base_model"
    custom_chat_template: str | None = Field(default=None, max_length=8000)
    pad_token: str | None = Field(default=None, max_length=64)
    eos_token: str | None = Field(default=None, max_length=64)
    padding_side: Literal["right", "left"] = "right"
    # Sadece completion (output) token'lari loss'a girsin mi
    train_on_completions_only: bool = True
    system_prompt: str | None = Field(default=None, max_length=4000)

    # (c) Periyodik uretim ornekleme
    sample_every_n_steps: int = Field(default=100, ge=0, le=10_000)
    sample_prompts: list[str] = Field(default_factory=lambda: list(DEFAULT_SAMPLE_PROMPTS))
    sample_max_new_tokens: int = Field(default=128, ge=16, le=1024)
    sample_temperature: float = Field(default=0.7, ge=0.0, le=2.0)

    packing: bool = Field(default=False, description="Ornekleri seq uzunluguna paketle.")
    neftune_noise_alpha: float | None = Field(default=None, ge=0.0, le=20.0)

    # (d) Talimat koruma: alan verisine genel talimat ornekleri karistirilir.
    # Canli (2026-10-04): 11 bin Turkce hukuk ornegiyle 3 epoch egitilen model
    # dil/bicim talimatlarina hic uymaz oldu (sistem isteminde de mesajda da);
    # taban model uyuyordu. Karisim satirlari KENDI formatini ve sistem
    # istemini korur; bu cesitlilik talimat izlemeyi korur.
    instruction_mix_dataset_version_id: str | None = Field(
        default=None,
        pattern=r"^[0-9a-fA-F-]{36}$",
        description="Genel talimat veri setinin versiyonu (instruction/messages/sharegpt).",
    )
    instruction_mix_ratio: float = Field(
        default=0.15,
        ge=0.01,
        le=0.5,
        description="Egitim kumesinde genel orneklerin payi (karisim versiyonu seciliyse).",
    )

    @field_validator("chat_template_source", mode="before")
    @classmethod
    def _legacy_dataset_template(cls, value: object) -> object:
        return "base_model" if value == "dataset" else value

    @model_validator(mode="after")
    def _check(self) -> LlmSftLoraConfig:
        if self.chat_template_source == "custom" and not self.custom_chat_template:
            raise ValueError("'custom' secildiyse custom_chat_template zorunludur.")
        if self.sample_every_n_steps and not self.sample_prompts:
            raise ValueError("Uretim ornekleme acikken sample_prompts bos olamaz.")
        if self.packing and self.train_on_completions_only:
            raise ValueError(
                "packing ile train_on_completions_only birlikte kullanilamaz: "
                "paketlenmis dizide label maskesi guvenilir degildir."
            )
        return self


SPEC = register(
    TemplateSpec(
        key="llm-sft-lora",
        name="LLM SFT (QLoRA/LoRA)",
        # Varsayilanlar dugume gore sunucuda duzeltilir (bkz.
        # `services/training_defaults.py`); aciklama bunu soyler, sabit bir
        # "4-bit varsayilan" iddiasi bitsandbytes olmayan makinede yanlisti.
        description=(
            "Talimat verisiyle LLM ince ayari. Varsayilan: model bf16'ya sigiyorsa bf16 "
            "LoRA (sunulan modelle ayni hassasiyet), sigmiyorsa 4-bit NF4 QLoRA; "
            "bitsandbytes olmayan makinede (Apple Silicon, CPU) bf16 LoRA."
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
        tags=("llm", "lora", "qlora", "birincil"),
    )
)
