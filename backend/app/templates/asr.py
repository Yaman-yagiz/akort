"""`asr-whisper-lora` - Whisper LoRA ince ayari (Faz 7, Bolum 11)."""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field

from app.models.enums import DatasetFormat, Modality, TaskType
from app.templates.base import TemplateSpec, register
from app.templates.common_config import BaseTrainingConfig, LoraConfig, QuantizationConfig


class AsrWhisperLoraConfig(BaseTrainingConfig, LoraConfig, QuantizationConfig):
    model_config = ConfigDict(extra="forbid")

    # Erken durdurma: iyilesme durunca GPU saati harcamayi birak.
    # 0 = kapali. Periyodik degerlendirme ve bir validation bolumu
    # gerektirir; yoksa is TIKLAMA ANINDA degil, konteyner basinda
    # acik bir hatayla reddedilir (bkz. common/early_stop.py).
    early_stopping_patience: int = Field(default=0, ge=0, le=50)
    early_stopping_threshold: float = Field(default=0.0, ge=0.0, le=1.0)

    language: str = Field(default="tr", min_length=2, max_length=8)
    task: Literal["transcribe", "translate"] = "transcribe"
    # Bolum 11.3: 16 kHz mono'ya resample + opsiyonel VAD/trim.
    target_sample_rate: Literal[16000] = 16000
    apply_vad_trim: bool = False
    max_duration_seconds: float = Field(default=30.0, gt=0.0, le=30.0)
    min_duration_seconds: float = Field(default=0.3, ge=0.0, le=10.0)
    max_label_length: int = Field(default=448, ge=16, le=448)
    freeze_encoder: bool = False
    use_feature_cache: bool = True
    # Bolum 11.4: normalize edilmis ve edilmemis WER ayri raporlanir.
    report_normalized_wer: bool = True
    turkish_normalization: bool = True

    per_device_batch_size: int = Field(default=1, ge=1, le=16)
    gradient_accumulation_steps: int = Field(default=8, ge=1, le=64)
    learning_rate: float = Field(default=1e-4, ge=1e-6, le=1e-3)
    target_modules_preset: Literal["attention", "attention+mlp", "all-linear", "custom"] = (
        "attention"
    )


SPEC = register(
    TemplateSpec(
        key="asr-whisper-lora",
        name="Whisper LoRA (ASR)",
        description="Whisper ailesi modellerle konusma tanima ince ayari.",
        modality=Modality.AUDIO,
        task_type=TaskType.ASR,
        config_model=AsrWhisperLoraConfig,
        produces_adapter=True,
        image_ref="akort/training-asr:1",
        entrypoint="python -u /app/train.py",
        accepted_formats=(DatasetFormat.ASR_MANIFEST,),
        tags=("ses", "asr", "whisper"),
    )
)
