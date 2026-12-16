"""`llm-orpo-lora` — tercih optimizasyonu (ORPO / DPO / KTO).

SFT sonrasindaki en yaygin adim. 8 GB VRAM gercekligi acisindan kritik fark:

- **ORPO** referans model GEREKTIRMEZ: tek model bellekte tutulur. 8 GB'de
  1-3B modellerle calisir ve varsayilan yontemdir.
- **DPO** referans modelle calisir: QLoRA'da adaptorler devre disi birakilarak
  ayni taban model referans olur; ikinci model yuklenmez
  (`precompute_ref_log_probs` ile referans olasiliklari bastan hesaplanir).
  TRL 1.x referanssiz DPO'yu kaldirdi; referanssiz tercih egitimi ORPO'dur.
- **KTO** ikili (istenen/istenmeyen) etiketle calisir, cift gerektirmez.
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

# KTO'nun matematiksel alt siniri: KL terimi batch icindeki DIGER
# orneklere gore hesaplanir, tek ornekli batch'te KL ortulu odulle ayni
# sey olur. TRL bunu calisma aninda reddediyor:
#   "Actual (not effective) batch size must be > 1."
# `per_device_batch_size` varsayilani 1 oldugu icin KTO'nun VARSAYILAN
# konfigurasyonu da duserdi. Gradient accumulation bu sarti KARSILAMAZ.
KTO_MIN_BATCH_SIZE = 2

# KTO eskiden kosamiyordu: trl==0.13.0'daki `KTOTrainer._get_train_sampler`
# transformers==4.57.6 ile uyumsuzdu. trl 0.24.0'a, sonra 1.13.0'a gecildi
# (Unsloth ile ayni bagimlilik seti); uc yontem de gercek egitimle dogrulandi
# (scripts/smoke_train.py: llm-orpo-lora, -dpo, -kto).

# TRL 1.x (2026-10-08) ile kalkan alanlar. Eski islerin config'leri ve
# kopyalari dogrulamadan gecsin diye okunurken atilir; istekte varsa on
# kontrol `preference_fields_removed` ile ne degistigini soyler
# (services/training_jobs.removed_field_issue).
REMOVED_FIELDS = {
    "reference_free": (
        "Referanssiz DPO TRL 1.x'te yok: DPO referans olarak adaptorleri kapali "
        "taban modeli kullanir. Referanssiz tercih egitimi icin ORPO'yu secin."
    ),
    "max_prompt_length": (
        "TRL 1.x istem butcesi almaz: istem + yanit toplami max_seq_length'te " "sondan kesilir."
    ),
}

KTO_BATCH_REASON = (
    "KTO'nun KL terimi batch icindeki diger orneklere gore hesaplanir; "
    f"per_device_batch_size en az {KTO_MIN_BATCH_SIZE} olmalidir "
    "(gradient accumulation bu sarti karsilamaz)."
)


class LlmOrpoLoraConfig(
    BaseTrainingConfig,
    LoraConfig,
    LlmQuantizationConfig,
    TrainingBackendConfig,
    InstructionGuardConfig,
):
    model_config = ConfigDict(extra="forbid")

    # Erken durdurma: iyilesme durunca GPU saati harcamayi birak.
    # 0 = kapali. Periyodik degerlendirme ve bir validation bolumu
    # gerektirir; yoksa is TIKLAMA ANINDA degil, konteyner basinda
    # acik bir hatayla reddedilir (bkz. common/early_stop.py).
    early_stopping_patience: int = Field(default=0, ge=0, le=50)
    early_stopping_threshold: float = Field(default=0.0, ge=0.0, le=1.0)

    method: Literal["orpo", "dpo", "kto"] = "orpo"
    # Sinir semayi korur; sigip sigmadigini on kontrol soyler (bkz. common_config).
    max_seq_length: int = Field(default=1024, ge=128, le=CAUSAL_LM_MAX_SEQ_LENGTH)

    # ORPO: tercih kaybinin SFT kaybina gore agirligi.
    beta: float = Field(
        default=0.1,
        ge=0.001,
        le=1.0,
        description="ORPO'da odds-ratio agirligi; DPO/KTO'da sicaklik parametresi.",
    )
    precompute_ref_log_probs: bool = Field(
        default=True,
        description=(
            "DPO'da referans log-olasiliklari onceden hesaplanir; egitim "
            "sirasinda ikinci model bellekte tutulmaz."
        ),
    )
    label_smoothing: float = Field(default=0.0, ge=0.0, le=0.5)
    chat_template_source: Literal["base_model", "custom"] = "base_model"
    custom_chat_template: str | None = Field(default=None, max_length=8000)
    system_prompt: str | None = Field(default=None, max_length=4000)

    # Periyodik uretim ornekleme. Sablon `supports_generation_samples=True`
    # ILAN EDIYORDU ama bu alanlar yoktu ve betikte ornekleme kodu da
    # yoktu: "Uretim ornekleri" sekmesi kalici olarak bostu.
    #
    # Hizalama egitiminde ornekleme SFT'den daha degerlidir: tercih
    # kaybi duserken modelin uslubunun nereye gittigi sayidan degil,
    # ciktidan anlasilir.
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
            raise ValueError("'custom' secildiyse custom_chat_template zorunludur.")
        if self.sample_every_n_steps and not self.sample_prompts:
            raise ValueError("Uretim ornekleme acikken sample_prompts bos olamaz.")
        # KTO'nun KL terimi batch icindeki DIGER orneklere gore hesaplanir;
        # tek ornekli batch'te KL, ortulu odulle ayni sey olur ve yontem
        # anlamini yitirir. TRL bunu calisma aninda reddediyordu:
        # "Actual (not effective) batch size must be > 1."
        # `per_device_batch_size` varsayilani 1 oldugu icin KTO'nun
        # VARSAYILAN konfigurasyonu her zaman dusuyordu.
        if self.method == "kto" and self.per_device_batch_size < KTO_MIN_BATCH_SIZE:
            raise ValueError(KTO_BATCH_REASON)
        return self


SPEC = register(
    TemplateSpec(
        key="llm-orpo-lora",
        name="LLM Tercih Optimizasyonu (ORPO / DPO / KTO)",
        description=(
            "SFT sonrasi hizalama. ORPO referans model gerektirmedigi icin "
            "8 GB VRAM'de varsayilan yontemdir."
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
        tags=("llm", "hizalama", "orpo", "dpo"),
    )
)
