"""`evaluation-only` - mevcut checkpoint/model uzerinde degerlendirme."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models.enums import Modality, TaskType
from app.templates.base import TemplateSpec, register
from app.templates.common_config import CAUSAL_LM_MAX_SEQ_LENGTH


class EvaluationOnlyConfig(BaseModel):
    """Degerlendirme betiginin (training/evaluation/evaluate.py) calisma ayarlari.

    Sema eskiden betikte hic kullanilmiyordu: varsayilanlari (batch 1, 1024
    token) betigin kendi varsayilanlarindan (8, 256) farkliydi. Artik setin
    `metric_config`'indeki bu alanlar set olusturulurken bu semayla
    dogrulanir ve kosuda etkin degerler acikca yazilir
    (`services/evaluation.run_settings`). Varsayilanlar betiginkilerle
    aynidir: eski degerlendirmelerle karsilastirma bozulmaz.
    """

    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    # Kodlayicida betik modelin konum tablosuyla sinirlar (training/evaluation).
    max_seq_length: int = Field(default=256, ge=32, le=CAUSAL_LM_MAX_SEQ_LENGTH)
    per_device_batch_size: int = Field(default=8, ge=1, le=64)
    # `auto`: modelin sunuldugu hassasiyet (bf16); bellek yetmezse 4-bit
    # (`services/evaluation.resolve_precision`). Acik secim korunur.
    quantization: Literal["auto", "4bit-nf4", "8bit", "none"] = "auto"
    max_samples: int | None = Field(default=None, ge=1, le=1_000_000)
    # Bolum 12.3: baseline zorunlulugu.
    baseline: Literal["majority", "random", "previous_version", "none"] = "majority"
    baseline_model_version_id: str | None = None
    # Bolum 12.5: hata analizi icin saklanacak ornek sayisi.
    error_analysis_top_n: int = Field(default=50, ge=0, le=500)
    # Siber guvenlik: sabit TPR'lerde FPR (Bolum 12.2).
    tpr_operating_points: list[float] = Field(
        default_factory=lambda: [0.90, 0.95, 0.99], max_length=6
    )
    # Saglik: kalibrasyon ve alt grup analizi.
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
