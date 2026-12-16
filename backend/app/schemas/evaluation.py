"""Degerlendirme semalari."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field

from app.schemas.common import ORMModel
from app.schemas.failure import FailureOut, failure_out
from app.services.failure_text import EVALUATION


class SuiteCreate(BaseModel):
    project_id: uuid.UUID
    name: str = Field(min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=4000)
    task_type: str = Field(max_length=40)
    modality: str = Field(default="text", max_length=16)
    dataset_version_id: uuid.UUID
    metric_config: dict[str, Any] = Field(default_factory=dict)
    is_gold: bool = False


class SuiteOut(ORMModel):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    description: str | None = None
    task_type: str
    modality: str
    dataset_version_id: uuid.UUID
    metric_config_json: dict[str, Any] = Field(default_factory=dict)
    is_gold: bool
    created_at: datetime
    # Bu setle kosulmus degerlendirme sayisi (silme onayinda soylenir).
    run_count: int = 0


class SuiteDeleteResult(BaseModel):
    message: str
    runs_deleted: int
    objects_deleted: int


class EvaluationRunCreate(BaseModel):
    suite_id: uuid.UUID
    model_version_id: uuid.UUID | None = None
    checkpoint_id: uuid.UUID | None = None
    # Hedef bir cikarim oturumu olabilir (tahminler oturumun ucundan).
    inference_session_id: uuid.UUID | None = None
    # Yargic bir cikarim oturumunda calisabilir (setin yargic modelini sunan,
    # hazir bir oturum): puanlama oturumun ucuna paralel gider, yargic konteynerde
    # yuklenmez. Yalnizca cikarim icin kataloglanmis yargic (or. NVFP4) bunu ister.
    judge_session_id: uuid.UUID | None = None
    baseline: Literal["majority", "random", "previous_version", "none"] = "majority"
    config: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Desteklenmiyor: bos olmali. Olcum ayarlari setin metric_config alanindadir; "
            "dolu gonderilirse 422 run_config_not_supported doner."
        ),
    )


class EvaluationRunOut(ORMModel):
    id: uuid.UUID
    suite_id: uuid.UUID
    project_id: uuid.UUID
    model_version_id: uuid.UUID | None = None
    checkpoint_id: uuid.UUID | None = None
    inference_session_id: uuid.UUID | None = None
    # Olculen hedefin olusturma anindaki kimligi (oturum hedefinde dolu).
    target_json: dict[str, Any] = Field(default_factory=dict)
    status: str
    baseline_kind: str | None = None
    is_mock: bool
    started_at: datetime | None = None
    finished_at: datetime | None = None
    # Calisan kosuda iptal istendi: yurutucu konteyneri durduruyor.
    cancel_requested_at: datetime | None = None
    error_message: str | None = None
    created_at: datetime
    # Degerlendirilen versiyonun okunur adi ("model v2"). Liste eskiden
    # neyin degerlendirildigini gostermiyordu; kisa UUID bir cevap degildi.
    model_name: str | None = None
    # Baslik metrigi {key, value, lower_is_better}: terfi kapisi ve trend ile
    # AYNI kural (setin `primary_metric`'i, yoksa gorev tipinin dogal metrigi).
    headline_metric: dict[str, Any] | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failure(self) -> FailureOut | None:
        """Hata ozetinin kodu ve AYRI ham ciktisi (`error_message` degismez)."""
        return failure_out(EVALUATION, self.error_message)


class EvaluationRunDetail(EvaluationRunOut):
    results_json: dict[str, Any] = Field(default_factory=dict)
    baseline_comparison_json: dict[str, Any] = Field(default_factory=dict)
    error_analysis_json: dict[str, Any] = Field(default_factory=dict)
    suite_name: str | None = None
    has_baseline: bool = False


class TrendPoint(BaseModel):
    """Bir suite'in tek bir andaki puani."""

    eval_run_id: str
    finished_at: str | None = None
    model_version_id: str | None = None
    model_name: str | None = None
    version_no: int | None = None
    value: float
    interval: list[float] | None = None
    sample_count: int | None = None
    underpowered: bool = False
    minimum_detectable_difference: float | None = None
    is_mock: bool = False
    # Bir onceki noktaya gore. Ilk noktada yoktur.
    delta: float | None = None
    improved: bool | None = None
    # Fark olcum belirsizliginin altindaysa cizgideki hareket GERCEK
    # DEGILDIR; grafige bakan kisi bunu bilmelidir.
    noise: bool | None = None


class SuiteTrend(BaseModel):
    suite_id: str
    suite_name: str
    task_type: str
    metric: str
    lower_is_better: bool
    points: list[TrendPoint] = Field(default_factory=list)
    best: float | None = None
    latest: float | None = None
    # Mock versiyondan tureyen degerlendirmeler egriye alinmaz; sayilari
    # burada durur ki disarida birakildiklari GORULSUN. Bu alan semada
    # yoksa Pydantic anahtari SESSIZCE duserir ve kullanici hicbir sey
    # bilmez - testi bu yuzden semanin kendisini kontrol eder.
    excluded_mock: int = 0


class DiffExample(BaseModel):
    id: str
    text: str = ""
    y_true: str = ""
    base_pred: str = ""
    candidate_pred: str = ""
    base_score: float
    candidate_score: float
    delta: float


class PredictionDiff(BaseModel):
    base_run_id: str
    candidate_run_id: str
    suite_id: str
    suite_name: str
    task_type: str
    matched_by: Literal["id", "index"]
    lower_is_better: bool
    min_delta: float | None = None
    counts: dict[str, Any] = Field(default_factory=dict)
    churn: int = 0
    regressed: list[DiffExample] = Field(default_factory=list)
    improved: list[DiffExample] = Field(default_factory=list)
