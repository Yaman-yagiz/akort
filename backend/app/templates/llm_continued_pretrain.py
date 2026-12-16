"""`llm-continued-pretrain` — ham metin uzerinde devam egitimi (CPT).

Alan adaptasyonu icin: siber guvenlik raporlari, klinik notlar gibi alana
ozgu korpuslarla taban modelin dil dagilimini kaydirmak. Talimat verisi
gerekmez; yalnizca duz metin.

8 GB'de buyuk modellerde QLoRA ile calisir (quantization `auto`). SFT'den
farki: label maskesi YOKTUR, tum token'lar loss'a girer.
"""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field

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


class LlmContinuedPretrainConfig(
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

    # Sinir semayi korur; sigip sigmadigini on kontrol soyler (bkz. llm_sft_lora).
    max_seq_length: int = Field(default=1024, ge=128, le=CAUSAL_LM_MAX_SEQ_LENGTH)
    # Kisa belgeleri birlestirerek GPU'yu bos beklemekten kurtarir.
    packing: bool = Field(
        default=True,
        description=(
            "Ornekleri max_seq_length'e paketler. CPT'de label maskesi "
            "olmadigi icin guvenlidir ve verimi belirgin artirir."
        ),
    )
    append_eos: bool = Field(default=True, description="Her belgenin sonuna eos_token eklenir.")
    # Katastrofik unutmayi azaltmak icin gomme katmanlarini da egit.
    train_embeddings: bool = Field(
        default=False,
        description=(
            "Gomme ve lm_head katmanlarini da egitir. Yeni alan sozcukleri "
            "varsa faydalidir; bellek maliyeti artar."
        ),
    )
    lr_scheduler: Literal["linear", "cosine", "constant", "constant_with_warmup"] = "cosine"
    learning_rate: float = Field(default=1e-4, ge=1e-7, le=1e-3)
    num_epochs: float = Field(default=1.0, ge=0.1, le=10.0)
    warmup_ratio: float = Field(default=0.02, ge=0.0, le=0.5)


SPEC = register(
    TemplateSpec(
        key="llm-continued-pretrain",
        name="LLM Devam Egitimi (CPT)",
        description=(
            "Ham metin korpusu uzerinde alan adaptasyonu. Talimat verisi "
            "gerektirmez; tum token'lar loss'a girer."
        ),
        modality=Modality.TEXT,
        task_type=TaskType.LLM_PRETRAIN,
        config_model=LlmContinuedPretrainConfig,
        produces_adapter=True,
        produces_causal_lm=True,
        image_ref="akort/training-llm-continued-pretrain:1",
        entrypoint="python -u /app/train.py",
        accepted_formats=(DatasetFormat.RAW_TEXT,),
        requires_tokenization_preview=True,
        tags=("llm", "cpt", "alan-adaptasyonu"),
    )
)
