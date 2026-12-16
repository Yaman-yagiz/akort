"""Yargic ile INSAN referansi arasindaki uyum.

Neden bu modul var
------------------
Yargicin gecerliligi bugune kadar yalnizca KENDI ic tutarliligina
dayaniyordu: determinizm, puan dagilimi, okunabilirlik, pozisyon
yanliligi. Hepsi gerekli, hicbiri yeterli degil. Bir yargic tutarli,
tarafsiz ve okunabilir olup yine de YANLIS olabilir - tutarli bicimde
yanlis.

Bunu ancak disaridan bir olcut soyleyebilir. Burada o olcut, ayni
orneklere insanin verdigi puandir.

Iki tarafin BAGIMSIZ olmasi sart
--------------------------------
Etiketleyici yargicin puanini GORMEZ. Gorseydi verdigi puan ona
demirlenir ve kappa uyumu degil, ETKIYI olcerdi. Bu yuzden gorev yuku
(`_task_payload`) yargic puanini tasimaz; puanlar kappa hesaplanirken
tahmin dosyasindan ayrica okunur.

Neden Cohen kappa, neden agirlikli
----------------------------------
Ham eslesme, iki tarafin rastgele de ayni puani verebilecegini yok
sayar. 1-5 olceginde korb korune tahmin bile kayda deger bir eslesme
verir. Kappa sansa dusen kismi cikarir.

Agirlikli olmasinin nedeni olcegin SIRALI olmasidir: 4 yerine 5 demek
ile 1 yerine 5 demek ayni anlasmazlik degildir. Agirliksiz kappa ikisini
de "uyusmadi" sayar ve rubrik puanlarinda gercek uyumu oldugundan kotu
gosterir.
"""

from __future__ import annotations

import random
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ConflictError, ValidationError
from app.core.logging import get_logger
from app.models.enums import LabelTaskKind
from app.models.evaluation import EvaluationRun, EvaluationSuite
from app.models.labeling import LabelAnnotation, LabelProject, LabelTask
from app.services import agreement, labeling
from app.services import evaluation as evaluation_service

log = get_logger(__name__)

# Referans kumesinin varsayilan buyuklugu. Kappa'nin kendisi az ornekte
# gurultudur (bkz. agreement.MIN_ITEMS); ama her ornek bir insan
# dakikasidir. 50, ikisi arasinda savunulabilir bir orta noktadir.
DEFAULT_SAMPLE_SIZE = 50

# Ornekleme seed'i. Sabit olmasi kasitli: ayni degerlendirmeden iki kez
# referans kumesi uretilirse AYNI ornekler secilir ve iki kappa
# karsilastirilabilir olur.
DEFAULT_SEED = 42

DEFAULT_GUIDELINE = """# Yargic referans kumesi - etiketleme yonergesi

Bu kumedeki her gorevde bir **soru**, bir **beklenen cevap** ve modelin
verdigi bir **cevap** var. Gorev, modelin cevabini verilen olcute gore
puanlamak.

## Nasil puanlanir

- Puan, **yalnizca gosterilen olcut** icin verilir. Cevap baska bir
  acidan iyi ya da kotu olabilir; o buraya girmez.
- Beklenen cevap bir **ornektir**, tek dogru bicim degildir. Farkli
  sozcuklerle ayni seyi soyleyen bir cevap tam puan alabilir.
- Emin olamadiginiz gorevi **"emin degilim"** olarak isaretleyin.
  Tahmin etmek, uyum olcumunu bozar.

## Neden onemli

Verdiginiz puanlar bir modelin egitiminde kullanilmaz. Bunlar,
platformun kullandigi **otomatik yargicin olculmesi** icindir: yargicin
puanlari sizinkilerle karsilastirilir ve aradaki uyum raporlanir.

Bu yuzden **yargicin ne dedigini gormuyorsunuz**. Gorseydiniz
verdiginiz puan ona kayar ve olcum anlamini yitirirdi.
"""


async def build_reference_project(
    session: AsyncSession,
    *,
    eval_run: EvaluationRun,
    user_id: uuid.UUID,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    guideline_md: str | None = None,
    name: str | None = None,
) -> LabelProject:
    """Tamamlanmis bir degerlendirmeden insan referans kumesi uretir.

    Yalnizca YARGICIN PUANLADIGI ornekler secilir: puanlanmamis bir
    ornekte karsilastirilacak bir sey yoktur.
    """
    results = eval_run.results_json or {}
    judge_block = results.get("judge")
    if not isinstance(judge_block, dict):
        raise ConflictError(
            "Bu degerlendirmede yargic kullanilmamis; referans kumesi uretilemez.",
            code="judge_not_used",
        )

    suite = (
        await session.execute(
            select(EvaluationSuite).where(EvaluationSuite.id == eval_run.suite_id)
        )
    ).scalar_one()

    predictions = await evaluation_service.load_predictions(eval_run.id)
    scored = [p for p in predictions if isinstance(p.get("judge_score"), int | float)]
    if not scored:
        raise ConflictError(
            "Yargic hicbir ornegi puanlamamis; karsilastirilacak bir sey yok.",
            code="no_judge_scores",
        )

    if sample_size < 1:
        raise ValidationError("Ornek sayisi en az 1 olmalidir.", code="invalid_sample_size")
    rng = random.Random(seed)
    # Seed'li ve SIRALI ornekleme: ayni degerlendirmeden iki kez uretilen
    # kume ayni olur, yoksa iki kappa karsilastirilamazdi.
    indices = sorted(rng.sample(range(len(scored)), k=min(sample_size, len(scored))))
    rows = [scored[i] for i in indices]

    scale = judge_block.get("scale") or [1, 5]
    criteria = judge_block.get("criteria") or []
    criterion = str(criteria[0]) if criteria else "genel"

    return await labeling.create_label_project(
        session,
        project_id=eval_run.project_id,
        name=name or f"Yargic referansi - {suite.name}",
        description=(
            f"{len(rows)} ornek, {eval_run.id} degerlendirmesinden secildi "
            f"(seed {seed}). Insan puanlari yargicin gecerliligini olcmek icin kullanilir."
        ),
        kind=LabelTaskKind.JUDGE_SCORE,
        source_dataset_version_id=suite.dataset_version_id,
        label_schema={
            # Olcek yargicinkiyle AYNI; kappa ancak ayni kategori kumesi
            # uzerinde hesaplanabilir.
            "scale": list(scale),
            "criterion": criterion,
            "version": "1",
        },
        user_id=user_id,
        guideline_md=guideline_md or DEFAULT_GUIDELINE,
        rows=rows,
        source_eval_run_id=eval_run.id,
    )


async def compute(
    session: AsyncSession,
    label_project: LabelProject,
    *,
    weights: str = "linear",
) -> dict[str, Any]:
    """Insan puanlari ile yargic puanlarini esleyip uyumu olcer.

    Eslesme `prediction_id` uzerinden yapilir. Yargicin puani gorevin
    yukunde DEGILDIR (bkz. modul aciklamasi); tahmin dosyasindan burada
    okunur.
    """
    if label_project.kind != str(LabelTaskKind.JUDGE_SCORE):
        raise ValidationError(
            "Bu proje bir yargic referans kumesi degil.", code="not_a_judge_reference"
        )
    if label_project.source_eval_run_id is None:
        raise ConflictError(
            "Referans kumesinin kaynak degerlendirmesi silinmis; uyum hesaplanamaz.",
            code="source_evaluation_missing",
        )

    predictions = await evaluation_service.load_predictions(label_project.source_eval_run_id)
    judge_by_id = {
        str(p.get("id")): float(p["judge_score"])
        for p in predictions
        if isinstance(p.get("judge_score"), int | float) and p.get("id") is not None
    }

    pairs = (
        await session.execute(
            select(LabelTask, LabelAnnotation)
            .join(LabelAnnotation, LabelAnnotation.label_task_id == LabelTask.id)
            .where(LabelTask.label_project_id == label_project.id)
            .order_by(LabelTask.order_index)
        )
    ).all()

    judge_scores: list[int] = []
    human_scores: list[int] = []
    uncertain = 0
    unmatched = 0
    for task, annotation in pairs:
        if annotation.is_uncertain:
            # "Emin degilim", bir puan DEGILDIR. Ortalamaya ya da uyuma
            # katmak, olculmemis bir yargiyi olculmus saymak olurdu.
            uncertain += 1
            continue
        prediction_id = str((task.payload_json or {}).get("prediction_id"))
        judge_value = judge_by_id.get(prediction_id)
        human_value = (annotation.value_json or {}).get("score")
        if judge_value is None or not isinstance(human_value, int):
            unmatched += 1
            continue
        # Yargic puani olcut ortalamasidir ve ondalikli olabilir; insan
        # tam sayi verir. Ayni kategori kumesine getirmek icin
        # yuvarlanir - aksi halde hicbir deger eslesmez ve kappa
        # yapay olarak sifira iner.
        judge_scores.append(int(round(judge_value)))
        human_scores.append(int(human_value))

    scale = label_project.label_schema_json.get("scale") or [1, 5]
    categories = list(range(int(scale[0]), int(scale[1]) + 1))

    report = agreement.compare(judge_scores, human_scores, weights=weights, categories=categories)
    report.update(
        {
            "label_project_id": str(label_project.id),
            "eval_run_id": str(label_project.source_eval_run_id),
            "criterion": label_project.label_schema_json.get("criterion"),
            "scale": list(scale),
            "uncertain_count": uncertain,
            "unmatched_count": unmatched,
            "annotated_count": len(pairs),
        }
    )
    log.info(
        "judge_agreement.computed",
        label_project_id=str(label_project.id),
        kappa=report["kappa"],
        items=report["item_count"],
    )
    return report


async def attach_to_evaluation(
    session: AsyncSession, label_project: LabelProject
) -> dict[str, Any]:
    """Uyum raporunu degerlendirmeye yazar ve gecerlilik hukmunu YENILER.

    Hukum yenilenmezse yargic "olculmedi" damgasini tasimaya devam
    ederdi - olcum yapilmis olmasina ragmen. Iki yerde tutulan bir
    durum, bu depoda tekrar eden hata sinifidir.
    """
    report = await compute(session, label_project)
    eval_run = (
        await session.execute(
            select(EvaluationRun).where(EvaluationRun.id == label_project.source_eval_run_id)
        )
    ).scalar_one_or_none()
    if eval_run is None:
        raise ConflictError("Kaynak degerlendirme bulunamadi.", code="source_evaluation_missing")

    results = dict(eval_run.results_json or {})
    judge_block = results.get("judge")
    if not isinstance(judge_block, dict):
        raise ConflictError("Bu degerlendirmede yargic blogu yok.", code="judge_not_used")
    merged = {**judge_block, "human_agreement": report}
    results["judge"] = evaluation_service.apply_judge_validity(merged)
    eval_run.results_json = results
    await session.flush()
    return report
