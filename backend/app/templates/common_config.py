"""Sablonlarin paylastigi konfigurasyon parcalari.

Bolum 2.2: LLM sablonlarinda quantization varsayilani `auto`dur: model bf16'ya
sigiyorsa bf16 LoRA, sigmiyorsa QLoRA (4-bit NF4). Gerekce
`LlmQuantizationConfig`te.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.config import settings

# Dizi uzunlugunun sema siniri (GitHub #3). Sinir modeli ya da donanimi degil,
# semayi korur. Gercek sinir modelin baglamidir: on kontrol causal LM'de uyari,
# mutlak konum tablolu kodlayicida hata verir (`training_jobs`). Bellek tahmini
# de (VRAM, host RAM) on kontroldedir. Eskiden tercih egitiminde ve
# degerlendirmede 4.096, kodlayicilarda 512 sabitti: uzun baglamli bir modelin
# (Qwen2.5 32K-1M, ModernBERT ve BGE-M3 8K) uzunlugu secilemiyordu.
CAUSAL_LM_MAX_SEQ_LENGTH = 1_048_576
# En uzun konum tablosu olan yaygin kodlayicilar (ModernBERT, BGE-M3, jina-v3).
ENCODER_MAX_SEQ_LENGTH = 8192


class RetentionConfig(BaseModel):
    """Checkpoint saklama politikasi (Bolum 2.4)."""

    model_config = ConfigDict(extra="forbid")

    keep_best_n: int = Field(default=settings.default_keep_best_n, ge=0, le=10)
    keep_last_n: int = Field(default=settings.default_keep_last_n, ge=0, le=10)


class BaseTrainingConfig(BaseModel):
    """Tum sablonlarin ortak alanlari."""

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
    # Soft limit: bu degerin uzerine cikilirsa `high_vram_pressure` uyarisi.
    # Ust sinir yapilandirmadan gelir (TRAINING_MAX_VRAM_MB_LIMIT, varsayilan
    # 1 TiB). Sabit 80 000, 128 GB birlesik bellekli makinede (DGX Spark)
    # sema varsayilanini kendi sinirinin ustune cikarip her gonderimi 422 ile
    # kiriyordu (BUG-DEPLOY-7).
    max_vram_mb: int = Field(
        default=settings.gpu_vram_total_mb, ge=1024, le=settings.training_max_vram_mb_limit
    )
    deterministic: bool = Field(
        default=False,
        description="torch.use_deterministic_algorithms(True). Yavaslatir.",
    )

    @model_validator(mode="after")
    def _check_early_stopping(self) -> BaseTrainingConfig:
        """Erken durdurma periyodik degerlendirme ister.

        Bu kontrol konteyner basinda da var (`common/early_stop.py`) ama
        oraya birakmak, kullaniciyi kuyruga girip dusen bir isle
        bekletirdi. Platformun kendi ilkesi bunun tersi: hatayi TIKLAMA
        ANINDA ogrenmek.

        Konteynerdeki kontrol kaldirilmaz: orasi son savunma hattidir ve
        config baska bir yoldan gelirse yine yakalar.
        """
        patience = getattr(self, "early_stopping_patience", 0)
        if patience and not self.eval_every_n_steps:
            raise ValueError(
                "Erken durdurma periyodik degerlendirme gerektirir: "
                "`eval_every_n_steps` 0 birakilamaz. Bir deger verin ya da "
                "`early_stopping_patience` degerini 0 yapin."
            )
        return self

    @model_validator(mode="after")
    def _check_scheduler_warmup(self) -> BaseTrainingConfig:
        """`constant` zamanlayici isinmayi (warmup) YOK SAYAR (S13).

        HF'nin `constant` zamanlayicisi `warmup_ratio`yu okumaz; kullanici
        isinma verdigini sanip sabit oranla baslardi. Isinma isteniyorsa
        dogru secenek `constant_with_warmup`dur; iki alan birbiriyle
        celisiyorsa sessizce biri secilmez, nedeni soylenir.
        """
        if self.lr_scheduler == "constant" and self.warmup_ratio > 0:
            raise ValueError(
                "lr_scheduler='constant' isinmayi uygulamaz; warmup_ratio "
                f"({self.warmup_ratio}) etkisiz kalirdi. 'constant_with_warmup' "
                "secin ya da warmup_ratio=0 yapin."
            )
        return self


class LoraConfig(BaseModel):
    """LoRA/QLoRA parametreleri (Bolum 7.3d)."""

    model_config = ConfigDict(extra="forbid")

    lora_r: int = Field(default=16, ge=4, le=128)
    lora_alpha: int = Field(default=32, ge=4, le=512)
    # Bos (None): arka uca gore secilir; Unsloth'ta 0, Hugging Face'te 0.05
    # (services/training_backend.py::fill_backend_defaults). Verilen deger
    # oldugu gibi kullanilir.
    lora_dropout: float | None = Field(default=None, ge=0.0, le=0.5)
    target_modules_preset: Literal["attention", "attention+mlp", "all-linear", "custom"] = (
        "attention+mlp"
    )
    target_modules: list[str] = Field(default_factory=list, max_length=32)
    modules_to_save: list[str] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def _check_custom_modules(self) -> LoraConfig:
        if self.target_modules_preset == "custom" and not self.target_modules:
            raise ValueError("'custom' preset icin target_modules bos olamaz.")
        if self.lora_alpha < self.lora_r:
            raise ValueError("lora_alpha, lora_r'den kucuk olmamalidir.")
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
    """Egitim arka ucu secimi (services/training_backend.py).

    `auto`: NVIDIA dugumunde Unsloth imaji hazir ve konfigurasyon uygunsa
    Unsloth, degilse Hugging Face. `hf`: her zaman Transformers + PEFT.
    `unsloth`: Unsloth kosamayacaksa is kuyruga alinmaz.
    """

    model_config = ConfigDict(extra="forbid")

    training_backend: Literal["auto", "hf", "unsloth"] = "auto"

    @model_validator(mode="after")
    def _check_training_backend(self) -> TrainingBackendConfig:
        quantization = getattr(self, "quantization", None)
        if self.training_backend == "unsloth" and quantization == "8bit":
            raise ValueError(
                "Unsloth yolu 8-bit quantization'i desteklemez; 4bit-nf4 (QLoRA) ya da "
                "none (16-bit LoRA) secin veya training_backend='hf' yapin."
            )
        return self


class QuantizationConfig(BaseModel):
    """Bolum 2.2 zorunlu varsayilanlari."""

    model_config = ConfigDict(extra="forbid")

    quantization: Literal["4bit-nf4", "8bit", "none"] = "4bit-nf4"
    bnb_4bit_compute_dtype: Literal["bfloat16", "float16"] = "bfloat16"
    bnb_4bit_use_double_quant: bool = True
    optim: Literal["paged_adamw_8bit", "adamw_torch", "adamw_8bit", "adafactor"] = (
        "paged_adamw_8bit"
    )


class LlmQuantizationConfig(QuantizationConfig):
    """LLM LoRA sablonlari: varsayilan `auto` (sigarsa bf16 LoRA, sigmazsa QLoRA).

    Sunum (vLLM oturumu, birlestirilmis safetensors, GGUF) adaptoru bf16 tabana
    takar. QLoRA adaptoru ise 4-bit tabanin yuvarlama hatasini da ogrenir; bf16
    tabanda bu duzeltmeler oturmaz. Canli (2026-10-09, Qwen2.5 1.5B, ayni
    tarif, ROUGE-L): QLoRA 4-bit tabanda 1,000, bf16 tabanda 0,470, vLLM
    oturumunda 0,408; bf16 LoRA uc yolda da 1,000. `auto` on kontrolde somut
    degere cozulur (`training_defaults.resolve_auto_quantization`); is kaydina
    `auto` degil secilen deger yazilir.
    """

    # Ust sinifin Literal'ini genisletir (`auto` eklenir); pydantic alani yeniden tanimlar.
    quantization: Literal["auto", "4bit-nf4", "8bit", "none"] = "auto"  # type: ignore[assignment]


class InstructionGuardConfig(BaseModel):
    """Talimat izleme korumasi (training/common/instruction_guard.py).

    Her olcum adiminda oturumdaki talimat sinamasinin AYNISI o anki modelle
    kosar. Kayba bakan erken durdurma bunu goremez: hukuk SFT'sinde dogrulama
    kaybi sonuna kadar iyilesirken sinama 12'de 5'ten 0'a indi. Metin ureten
    uc LLM sablonunda (SFT, tercih optimizasyonu, surekli on-egitim) vardir.
    """

    model_config = ConfigDict(extra="forbid")

    instruction_guard: Literal["off", "measure", "stop"] = Field(
        default="off",
        description=(
            "off: kapali; measure: her olcumde yaz; stop: olc ve talimat "
            "izleme tabanin altina duserse durdur."
        ),
    )
    instruction_guard_max_drop: int = Field(
        default=2,
        ge=0,
        le=11,
        description="Tabana gore izin verilen dusus (gecen sinama sayisi, 12 sinamadan).",
    )
    # Ayri olcum araligi: degerlendirmeye bagliyken 50 adimlik aralik her
    # seferinde ~3 dk'lik dogrulama kaybi olcumu de getiriyordu.
    instruction_guard_every_n_steps: int = Field(
        default=0,
        ge=0,
        le=10_000,
        description="Olcum araligi (adim). 0: degerlendirme araligi kullanilir.",
    )

    @model_validator(mode="after")
    def _check_instruction_guard(self) -> InstructionGuardConfig:
        if (
            self.instruction_guard != "off"
            and not self.instruction_guard_every_n_steps
            and not getattr(self, "eval_every_n_steps", 0)
        ):
            raise ValueError(
                "Talimat izleme korumasinin bir olcum araligi olmali: "
                "`instruction_guard_every_n_steps` ya da `eval_every_n_steps` 0 "
                "birakilamaz. Bir deger verin ya da `instruction_guard` alanini 'off' yapin."
            )
        return self
