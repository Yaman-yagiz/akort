"""Degerlendirme: puanlama, baseline karsilastirmasi, hata analizi (Bolum 12)."""

from __future__ import annotations

import json
import random
import uuid
from collections import Counter
from collections.abc import Sequence
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.core.logging import get_logger
from app.db.base import utcnow
from app.models.enums import EvaluationStatus, ProjectDomain, TaskType
from app.models.evaluation import EvaluationMetric, EvaluationRun, EvaluationSuite
from app.models.identity import Project
from app.models.model import BaseModelCatalog, FineTunedModel, ModelVersion
from app.models.outputs import Checkpoint
from app.services import dataset_facts, judge, nodes, storage
from app.services import evidence as ev
from app.services import metrics_compute as mc
from app.services import uncertainty as unc
from app.services.dataset_validation import split_jsonl_lines

log = get_logger(__name__)


async def get_suite(session: AsyncSession, suite_id: uuid.UUID) -> EvaluationSuite:
    suite = (
        await session.execute(select(EvaluationSuite).where(EvaluationSuite.id == suite_id))
    ).scalar_one_or_none()
    if suite is None:
        raise NotFoundError("Degerlendirme seti bulunamadi.")
    return suite


async def get_run(session: AsyncSession, run_id: uuid.UUID) -> EvaluationRun:
    run = (
        await session.execute(select(EvaluationRun).where(EvaluationRun.id == run_id))
    ).scalar_one_or_none()
    if run is None:
        raise NotFoundError("Degerlendirme calistirmasi bulunamadi.")
    return run


# Bitmis kosu: iptal edilemez, yeniden puanlanmaz.
TERMINAL_STATUSES = frozenset(
    {
        str(EvaluationStatus.COMPLETED),
        str(EvaluationStatus.FAILED),
        str(EvaluationStatus.CANCELLED),
    }
)


def request_cancel(run: EvaluationRun) -> bool:
    """Iptal istegini kaydeder; kuyruktaki kosuyu hemen kapatir.

    Calisan kosuyu yurutucu kapatir: istegi gorur, konteyneri durdurur, yarim
    tahminleri siler (`workers/evaluation_runner.py`). Kosu calisiyor muydu
    doner. Eskiden iptal yolu yoktu: donguye giren bir ASR modelinin test
    olcumu GPU seridini 4 sa 9 dk tuttu (canli, 2026-10-09).
    """
    if run.status in TERMINAL_STATUSES:
        raise ConflictError("Degerlendirme zaten sonlanmis.", code="evaluation_terminal")
    run.cancel_requested_at = utcnow()
    if run.status != str(EvaluationStatus.QUEUED):
        return True
    mark_cancelled(run)
    return False


def mark_cancelled(run: EvaluationRun) -> None:
    run.status = str(EvaluationStatus.CANCELLED)
    run.error_message = "Degerlendirme kullanici tarafindan iptal edildi."
    run.finished_at = utcnow()


def predictions_key(eval_run_id: uuid.UUID) -> str:
    return f"evaluations/{eval_run_id}/predictions.jsonl"


def judge_metadata_key(eval_run_id: uuid.UUID) -> str:
    return f"evaluations/{eval_run_id}/judge.json"


# Yargicin KIMLIGINE ait alanlar. Konteyner yazar, backend geri okur.
# Puanlarin kendisi burada DEGILDIR: onlari backend `score_judge` ile
# tahminlerden yeniden hesaplar ve konteynerin sayisi onu ezmez.
JUDGE_IDENTITY_FIELDS = (
    "model_ref",
    "fingerprint",
    "scale",
    "criteria",
    "reference_probe_count",
    "reference_mean",
)

# Konteynerin yazdigi HAM GOZLEMLER. Kimlikten ayri tutulurlar cunku
# bunlar bir sey soylemez, bir sey KAYDEDER: oranlari backend hesaplar
# (`judge.summarize_position_probe`). Ayrimin nedeni kimlik alanlariyla
# ayni - konteyner bir oran yazsaydi, o oranin nasil uretildigi kontrol
# edilemez ve konteyner surumleri arasinda sessizce degisebilirdi.
JUDGE_OBSERVATION_FIELDS = ("position_probe",)


async def load_judge_metadata(eval_run_id: uuid.UUID) -> dict[str, Any] | None:
    """Yargicin kimligi: hangi model, hangi rubrik, hangi parmak izi.

    Bu blok `judge.json` olarak nesne deposuna yaziliyordu ve HICBIR YER
    geri okumuyordu. Sonuc: arayuzde bir puan gorunuyor ama onu neyin
    urettigi bilinmiyordu.

    Parmak izi tam da bunun icin var: model, rubrik, olcek veya istem
    degistiyse puanlar oncekilerle KARSILASTIRILAMAZ. Gosterilmeyen bir
    parmak izi, hic hesaplanmamis parmak izine yakindir.
    """
    try:
        content = await storage.get_bytes(
            settings.s3_bucket_artifacts, judge_metadata_key(eval_run_id)
        )
    except Exception:
        # Yargic kapaliyken dosya hic olusmaz; bu bir hata degildir.
        return None
    try:
        payload = json.loads(content.decode("utf-8"))
    except Exception:
        log.warning("evaluation.judge_metadata_unreadable", eval_run_id=str(eval_run_id))
        return None
    if not isinstance(payload, dict):
        return None
    return {
        key: payload[key]
        for key in (*JUDGE_IDENTITY_FIELDS, *JUDGE_OBSERVATION_FIELDS)
        if key in payload
    }


async def load_predictions(eval_run_id: uuid.UUID) -> list[dict[str, Any]]:
    content = await storage.get_bytes(settings.s3_bucket_artifacts, predictions_key(eval_run_id))
    return [json.loads(line) for line in split_jsonl_lines(content.decode("utf-8")) if line.strip()]


def _merge_intervals(
    results: dict[str, Any],
    intervals: dict[str, tuple[float, float] | None],
    methods: dict[str, str],
    *,
    sample_count: int | None = None,
) -> None:
    """Sonradan hesaplanan araliklari mevcut `confidence` bloguna ekler.

    Bazi metrikler kosula baglidir: ROC/PR alani yalnizca ikili
    siniflandirmada, kalibrasyon yalnizca istendiginde hesaplanir.
    Bunlar hesaplandiklari yerde bloga eklenir; aksi halde blok bir kez
    kurulup bir daha dokunulmaz ve bu metrikler ARALIKSIZ kalirdi -
    kanit satiri onlari "eksik kanit" olarak isaretlerdi.

    Tek noktaya cokmus araliklar burada da `unc.repair_degenerate` ile
    onarilir ya da isaretlenir; `summarize`'dan gecmeyen araliklar icin
    ayni kural ikinci bir yerde unutulmasin.
    """
    block = results.get("confidence")
    if not isinstance(block, dict):
        return
    count = sample_count if sample_count is not None else int(block.get("sample_count") or 0)
    repaired, overrides, degenerate = unc.repair_degenerate(
        intervals, sample_count=count, level=float(block.get("level") or unc.DEFAULT_LEVEL)
    )
    for key, interval in repaired.items():
        if interval is None:
            continue
        block.setdefault("intervals", {})[key] = list(interval)
        block.setdefault("methods", {})[key] = overrides.get(key) or methods.get(
            key, block.get("method", "bootstrap")
        )
        if key in degenerate:
            block.setdefault("degenerate_intervals", {})[key] = degenerate[key]


# Ikili (olasilik tabanli) metrikler icin POZITIF sinif secimi.
#
# Eskiden pozitif sinif `sorted(etiketler)[-1]` idi: alfabetik son etiket.
# `attack/benign` setinde pozitif "benign", `anomaly/normal` setinde
# "normal" oluyordu; FPR@TPR ve alarm hacmi saldiri degil NORMAL trafik
# icin hesaplaniyordu. Skor ise modelin son sinifinin olasiligiydi; cok
# sinifli bir modelin setinde yalnizca iki sinif gorulunce ROC baska bir
# sinifin skoruyla hesaplaniyordu. Artik secim acik bir siradir ve raporda
# HANGI sinifin pozitif oldugu ve NEDEN secildigi yazar:
#   1. yapilandirma: `metric_config.positive_label` / `negative_labels`,
#   2. etiket anlami: "benign", "normal", "healthy"... negatiftir;
#      "attack", "anomaly", "fraud"... pozitiftir,
#   3. modelin pozitif sinifi (ikili modelde son sinif, LABEL_1 kurali),
#   4. azinlik sinifi.
# Skor her zaman pozitif sinif(lar)in OLASILIKLARININ TOPLAMIDIR ve hangi
# olasiligin hangi sinifa ait oldugu tahmin dosyasindan okunur.
NEGATIVE_LABEL_HINTS = frozenset(
    {
        "benign",
        "normal",
        "negative",
        "neg",
        "clean",
        "legit",
        "legitimate",
        "ham",
        "safe",
        "healthy",
        "none",
        "no",
        "false",
        "0",
        "iyi_huylu",
        "temiz",
        "saglikli",
        "olumsuz",
        "negatif",
        "yok",
        "hayir",
        "guvenli",
        "zararsiz",
        "normal_trafik",
    }
)
# Negatiflerin alt kumesi: yalnizca OLAYIN YOKLUGUNU anlatan adlar. Cok
# sinifli sette "olay var / yok" gruplamasi yalnizca bunlarla yapilir.
ABSENCE_LABEL_HINTS = frozenset(
    {
        "benign",
        "normal",
        "clean",
        "legit",
        "legitimate",
        "ham",
        "safe",
        "healthy",
        "none",
        "iyi_huylu",
        "temiz",
        "saglikli",
        "guvenli",
        "zararsiz",
        "normal_trafik",
    }
)
POSITIVE_LABEL_HINTS = frozenset(
    {
        "attack",
        "malicious",
        "malware",
        "anomaly",
        "anomalous",
        "fraud",
        "spam",
        "phishing",
        "intrusion",
        "positive",
        "pos",
        "true",
        "yes",
        "1",
        "malignant",
        "disease",
        "abnormal",
        "saldiri",
        "zararli",
        "anomali",
        "dolandiricilik",
        "pozitif",
        "olumlu",
        "evet",
        "var",
        "hastalikli",
        "kotu_huylu",
    }
)

_LABEL_FOLD = str.maketrans("İIıĞğÜüŞşÖöÇç", "iiigguussoocc")

# Egriler en fazla bu kadar noktayla saklanir. Eskiden ilk 500 nokta
# KESILIYORDU: 500'den fazla esikli setlerde egri eksenin ortasinda
# bitiyordu ve kullanici bunu modelin davranisi sanabilirdi.
CURVE_MAX_POINTS = 500


def _label_key(label: str) -> str:
    folded = label.translate(_LABEL_FOLD).lower().strip()
    return "_".join(folded.replace("-", " ").split())


def _downsample_indices(count: int, limit: int = CURVE_MAX_POINTS) -> list[int]:
    """Esit aralikli nokta secimi; ilk ve son nokta HER ZAMAN korunur."""
    if count <= limit:
        return list(range(count))
    step = (count - 1) / (limit - 1)
    return sorted({round(i * step) for i in range(limit)})


def _probability_rows(
    predictions: list[dict[str, Any]],
) -> tuple[list[dict[str, float]] | None, str | None, list[str]]:
    """Satir basina {etiket: olasilik} ve bunun nereden geldigi.

    1. `probabilities` + `probability_labels` (kosturucu yazar): kesin.
    2. Eski satirlar yalnizca `probabilities` listesi tasir. Tahmin
       `argmax`'in etiketidir; her indeksin etiketi tahminlerden
       TUTARLI ve EKSIKSIZ cikarilabiliyorsa kullanilir.
    3. `y_score` + `y_score_label`: yalnizca o sinifin olasiligi bilinir.
    Hicbiri yoksa None: skorun hangi sinifa ait oldugu BILINMIYORDUR ve
    ikili metrikler hesaplanmaz - tahmin etmek yanlis sinifin ROC'unu
    uretirdi.
    """
    rows: list[dict[str, float]] = []
    model_labels: list[str] = []
    for prediction in predictions:
        probs = prediction.get("probabilities")
        names = prediction.get("probability_labels")
        if not (isinstance(probs, list) and isinstance(names, list) and len(probs) == len(names)):
            break
        rows.append({str(n): float(v) for n, v in zip(names, probs, strict=True)})
        model_labels = [str(n) for n in names]
    else:
        if rows:
            return rows, "probability_labels", model_labels

    mapping: dict[int, str] = {}
    width: int | None = None
    consistent = bool(predictions)
    for prediction in predictions:
        probs = prediction.get("probabilities")
        if not isinstance(probs, list) or not probs:
            consistent = False
            break
        if width is None:
            width = len(probs)
        if len(probs) != width:
            consistent = False
            break
        index = max(range(len(probs)), key=lambda i: float(probs[i]))
        label = str(prediction.get("y_pred"))
        if mapping.setdefault(index, label) != label:
            consistent = False
            break
    if (
        consistent
        and width is not None
        and set(mapping) == set(range(width))
        and len(set(mapping.values())) == width
    ):
        names = [mapping[i] for i in range(width)]
        return (
            [{names[i]: float(v) for i, v in enumerate(p["probabilities"])} for p in predictions],
            "argmax_inferred",
            names,
        )

    if predictions and all(
        isinstance(p.get("y_score"), int | float) and p.get("y_score_label") is not None
        for p in predictions
    ):
        labels_seen = {str(p["y_score_label"]) for p in predictions}
        if len(labels_seen) == 1:
            label = labels_seen.pop()
            return [{label: float(p["y_score"])} for p in predictions], "y_score_label", []
    return None, None, []


def resolve_binary_task(
    predictions: list[dict[str, Any]],
    *,
    labels: list[str],
    positive_label: str | None,
    negative_labels: list[str] | None,
) -> dict[str, Any]:
    """Ikili metriklerin hangi siniflar icin ve hangi skorla hesaplanacagi.

    Doner: `applicable` True ise `positive_labels`, `negative_labels`,
    `source`, `reduction`, `score_source`, `y_true` (0/1) ve `y_score`
    (pozitif olasilik); False ise `reason`.
    """
    prob_rows, score_source, model_labels = _probability_rows(predictions)
    space = sorted({*labels, *model_labels})

    def not_applicable(reason: str) -> dict[str, Any]:
        return {"applicable": False, "reason": reason}

    if len({str(p["y_true"]) for p in predictions}) < 2:
        return not_applicable(
            "Degerlendirme setinde yalnizca tek sinif var; ROC/PR egrisi tanimsiz."
        )

    positive: list[str]
    source: str
    if positive_label is not None:
        if str(positive_label) not in space:
            return not_applicable(
                f"Yapilandirilan pozitif sinif '{positive_label}' ne setteki ne de modelin "
                f"etiketlerinde var ({', '.join(space)})."
            )
        positive = [str(positive_label)]
        source = "config"
    elif negative_labels:
        wanted = {str(v) for v in negative_labels}
        positive = [label for label in space if label not in wanted]
        source = "config_negative_labels"
        if not positive or len(positive) == len(space):
            return not_applicable(
                "negative_labels yapilandirmasi setteki etiketleri iki gruba ayirmiyor "
                f"(etiketler: {', '.join(space)})."
            )
    elif len(labels) == 2:
        negatives = [label for label in labels if _label_key(label) in NEGATIVE_LABEL_HINTS]
        positives = [label for label in labels if _label_key(label) in POSITIVE_LABEL_HINTS]
        last = model_labels[-1] if model_labels else None
        if len(negatives) == 1:
            positive = [label for label in labels if label != negatives[0]]
            source = "label_semantics"
        elif len(positives) == 1:
            positive = positives
            source = "label_semantics"
        elif last in labels and len(model_labels) == 2:
            positive = [str(last)]
            source = "model_positive_class"
        else:
            counts = Counter(str(p["y_true"]) for p in predictions)
            positive = [min(labels, key=lambda label: (counts.get(label, 0), label))]
            source = "minority_class"
    else:
        # Cok sinifli sette yalnizca "olayin YOKLUGUNU" anlatan bir sinif
        # (benign, normal, healthy...) varsa gruplanir: "saldiri var mi".
        # "negative" gibi genel adlar burada kullanilmaz - duygu analizinde
        # "negative" bir olay yoklugu degil, siniflardan biridir.
        absence = [label for label in space if _label_key(label) in ABSENCE_LABEL_HINTS]
        if absence and len(absence) < len(space):
            positive = [label for label in space if label not in absence]
            source = "label_semantics"
        else:
            return not_applicable(
                f"Cok sinifli sette ({len(labels)} sinif) pozitif/negatif ayrimi tanimli "
                "degil. ROC-AUC, PR-AUC ve sabit TPR'de FPR icin metric_config.positive_label "
                "(bire-karsi-hepsi) ya da metric_config.negative_labels (ornegin 'benign') "
                "verin."
            )

    negative = [label for label in space if label not in positive]
    y_true = [1 if str(p["y_true"]) in positive else 0 for p in predictions]
    if len(set(y_true)) < 2:
        return not_applicable(
            "Degerlendirme setinde pozitif ve negatif siniflarin ikisi birden yok; "
            "ROC/PR egrisi tanimsiz."
        )
    if prob_rows is None:
        return not_applicable(
            "Tahmin dosyasi hangi olasiligin hangi sinifa ait oldugunu soylemiyor "
            "(probability_labels yok); pozitif sinifin skoru bilinmeden ROC/PR "
            "hesaplanmaz."
        )
    if score_source == "y_score_label" and set(prob_rows[0]) != set(positive):
        return not_applicable(
            "Tahmin dosyasinda yalnizca tek bir sinifin olasiligi var ve bu sinif "
            "pozitif sinif degil."
        )
    y_score = [sum(row.get(label, 0.0) for label in positive) for row in prob_rows]
    if len(labels) == 2 and len(positive) == 1:
        reduction = "binary"
    elif len(positive) == 1:
        reduction = "one_vs_rest"
    else:
        reduction = "grouped"
    return {
        "applicable": True,
        "positive_labels": positive,
        "negative_labels": negative,
        "source": source,
        "reduction": reduction,
        "score_source": score_source,
        "y_true": y_true,
        "y_score": y_score,
    }


BINARY_SOURCE_NOTES = {
    "config": "Pozitif sinif set yapilandirmasindan (positive_label).",
    "config_negative_labels": "Negatif siniflar set yapilandirmasindan (negative_labels).",
    "label_semantics": (
        "Pozitif sinif etiket anlamindan secildi (or. benign/normal negatif, "
        "attack/anomaly pozitif). Farkliysa metric_config.positive_label verin."
    ),
    "model_positive_class": (
        "Etiketlerden anlam cikmadi; modelin pozitif sinifi (ikili modelde son sinif) "
        "kullanildi. Farkliysa metric_config.positive_label verin."
    ),
    "minority_class": (
        "Etiketlerden anlam cikmadi; setteki azinlik sinif pozitif sayildi. "
        "Farkliysa metric_config.positive_label verin."
    ),
}


def score_classification(
    predictions: list[dict[str, Any]],
    *,
    domain: str,
    tpr_targets: list[float],
    subgroup_field: str | None,
    compute_calibration: bool,
    positive_label: str | None = None,
    negative_labels: list[str] | None = None,
) -> dict[str, Any]:
    y_true = [str(p["y_true"]) for p in predictions]
    y_pred = [str(p["y_pred"]) for p in predictions]
    labels = sorted({*y_true, *y_pred})

    results: dict[str, Any] = {
        **mc.f1_scores(y_true, y_pred, labels),
        "labels": labels,
        "confusion_matrix": mc.confusion_matrix(y_true, y_pred, labels),
        "per_class": mc.per_class_scores(y_true, y_pred, labels),
        "support": len(predictions),
    }

    # Belirsizlik: nokta tahmini tek basina yaniltir. `accuracy 0.882353`
    # 51 ornekte +-0.089 tasir; alti ondalik basamak olculmemis bir
    # hassasiyet iddiasidir.
    correct = sum(1 for a, p in zip(y_true, y_pred, strict=True) if a == p)
    wilson = unc.wilson_interval(correct, len(y_true))

    # F1'in makro ve agirlikli bicimleri oran DEGILDIR; yeniden
    # orneklemeyle hesaplanir. Ikisi AYNI orneklemler uzerinde
    # hesaplanir: ayri cagrilarda farkli orneklemler gorurlerdi ve ayni
    # raporda birlikte yorumlanamazlardi.
    def _f1(sample: Sequence[Any]) -> dict[str, Any]:
        return mc.f1_scores(
            [str(p["y_true"]) for p in sample],
            [str(p["y_pred"]) for p in sample],
            labels,
        )

    # Mikro F1, her tahmin etiket kumesindeyken accuracy ile AYNI sayidir
    # ve ayni Wilson araligi ona da aittir. Degilse (etiket disi tahmin)
    # ayri bir sayidir ve bootstrap ile hesaplanir.
    micro_is_accuracy = results["f1_micro"] == results["accuracy"]
    bootstrap_keys = ["f1_macro", "f1_weighted"] + ([] if micro_is_accuracy else ["f1_micro"])
    resampled = unc.bootstrap_vector(predictions, _f1, bootstrap_keys)
    intervals: dict[str, tuple[float, float] | None] = {
        # Accuracy bir ORANDIR: kapali formul kullanilir, bootstrap gereksiz.
        "accuracy": wilson,
        **({"f1_micro": wilson} if micro_is_accuracy else {}),
        **resampled,
    }
    methods = {
        "accuracy": "wilson",
        "f1_micro": "wilson" if micro_is_accuracy else "bootstrap",
        "f1_macro": "bootstrap",
        "f1_weighted": "bootstrap",
    }
    results["confidence"] = unc.summarize(
        sample_count=len(predictions),
        intervals=intervals,
        method="wilson+bootstrap",
        methods=methods,
    )

    counts = Counter(y_true)
    minority_ratio = min(counts.values()) / max(1, len(y_true)) if counts else 0.0
    results["class_balance"] = {
        "distribution": dict(counts),
        "minority_ratio": round(minority_ratio, 6),
        "imbalanced": minority_ratio < 0.05,
    }

    # Olasilik tabanli (ikili) metrikler: pozitif sinif ACIKCA secilir ve
    # rapora yazilir (bkz. `resolve_binary_task`).
    task = resolve_binary_task(
        predictions,
        labels=labels,
        positive_label=positive_label,
        negative_labels=negative_labels,
    )
    public_task = {k: v for k, v in task.items() if k not in ("y_true", "y_score")}
    if task["applicable"]:
        public_task["note"] = BINARY_SOURCE_NOTES.get(task["source"], "")
        public_task["score"] = (
            "Pozitif sinif(lar)in model olasiliklarinin toplami; esik kurali skor >= esik."
        )
    results["binary_task"] = public_task
    if task["applicable"]:
        binary_true = list(task["y_true"])
        binary_score = list(task["y_score"])
        # Ornek -> ikili (gercek, skor) eslemesi; yeniden orneklemede
        # tahmin kaydinin kendisi tasinir, skor bu tablodan okunur.
        pair_by_row = {
            id(p): (truth, score)
            for p, truth, score in zip(predictions, binary_true, binary_score, strict=True)
        }
        curve = mc.roc_curve(binary_true, binary_score)
        results["positive_label"] = " + ".join(task["positive_labels"])
        results["pr_auc"] = round(mc.average_precision(binary_true, binary_score), 6)
        results["roc_auc"] = round(mc.auc(curve["fpr"], curve["tpr"]), 6)
        roc_index = _downsample_indices(len(curve["fpr"]))
        results["roc_curve"] = {
            "fpr": [round(curve["fpr"][i], 5) for i in roc_index],
            "tpr": [round(curve["tpr"][i], 5) for i in roc_index],
            "point_count": len(curve["fpr"]),
        }
        pr = mc.precision_recall_curve(binary_true, binary_score)
        pr_index = _downsample_indices(len(pr["precision"]))
        results["pr_curve"] = {
            "precision": [round(pr["precision"][i], 5) for i in pr_index],
            "recall": [round(pr["recall"][i], 5) for i in pr_index],
            "point_count": len(pr["precision"]),
        }
        operating_points = mc.fpr_at_tpr(binary_true, binary_score, tpr_targets)
        results["fpr_at_tpr"] = operating_points
        results["alarm_volume_per_1000"] = [
            {
                "target_tpr": point["target_tpr"],
                "threshold": point["threshold"],
                "positives_per_1000": mc.alarm_volume(binary_score, point["threshold"]),
            }
            for point in operating_points
        ]

        # Egri altinda kalan alanlar da orneklemden gelir; noktasal
        # gosterilirlerse 28 ornekte olculmus bir AUC ile 2800 ornekte
        # olculmus bir AUC ayni guvenle sunulmus olur.
        def _binary(sample: Any) -> tuple[list[int], list[float]]:
            pairs = [pair_by_row[id(p)] for p in sample]
            return [t for t, _ in pairs], [s for _, s in pairs]

        def _roc_auc(sample: Any) -> float | None:
            truth, score = _binary(sample)
            if len(set(truth)) < 2:
                # Tek sinifli orneklemde ROC tanimsizdir; sayi uretilmez.
                return None
            curve = mc.roc_curve(truth, score)
            return mc.auc(curve["fpr"], curve["tpr"])

        def _pr_auc(sample: Any) -> float | None:
            truth, score = _binary(sample)
            if len(set(truth)) < 2:
                return None
            return mc.average_precision(truth, score)

        binary_intervals = unc.bootstrap_many(predictions, {"roc_auc": _roc_auc, "pr_auc": _pr_auc})
        _merge_intervals(results, binary_intervals, {"roc_auc": "bootstrap", "pr_auc": "bootstrap"})

        if compute_calibration or domain == str(ProjectDomain.HEALTH):
            results["brier_score"] = round(mc.brier_score(binary_true, binary_score), 6)
            # Brier ornek basina (olasilik - sonuc)^2 degerlerinin
            # ORTALAMASIDIR; yeniden ornekleme puanlarin uzerinde yapilir.
            per_item_brier = [
                (score - truth) ** 2 for truth, score in zip(binary_true, binary_score, strict=True)
            ]
            ece_interval = unc.bootstrap_many(
                predictions,
                {
                    "expected_calibration_error": lambda sample: mc.expected_calibration_error(
                        *_binary(sample)
                    )
                },
            )
            _merge_intervals(
                results,
                {
                    "brier_score": unc.bootstrap_mean_ci(per_item_brier),
                    **ece_interval,
                },
                {"brier_score": "bootstrap", "expected_calibration_error": "bootstrap"},
            )
            results["reliability_diagram"] = mc.reliability_diagram(binary_true, binary_score)
            results["expected_calibration_error"] = mc.expected_calibration_error(
                binary_true, binary_score
            )
            results["recall_oriented_thresholds"] = [
                mc.recall_oriented_threshold(binary_true, binary_score, target)
                for target in (0.90, 0.95, 0.99)
            ]

    # Alt grup performansi (Bolum 12.2, saglik).
    if subgroup_field:
        subgroups: dict[str, list[int]] = {}
        for index, prediction in enumerate(predictions):
            key = str(prediction.get(subgroup_field, "bilinmiyor"))
            subgroups.setdefault(key, []).append(index)
        results["subgroups"] = {
            name: {
                **mc.f1_scores([y_true[i] for i in indices], [y_pred[i] for i in indices], labels),
                "support": len(indices),
            }
            for name, indices in sorted(subgroups.items())
        }

    if domain == str(ProjectDomain.CYBERSECURITY):
        results["display_policy"] = {
            # `code`: notun kararli kodu; arayuz notu kendi dilinde kurar.
            "code": "cybersecurity",
            "hide_accuracy": True,
            "primary_metric": "pr_auc",
            "note": (
                "Sinif dengesizligi nedeniyle accuracy vurgulanmaz; PR-AUC ve "
                "sabit TPR'de FPR birincil gostergelerdir."
            ),
        }
    elif domain == str(ProjectDomain.HEALTH):
        results["display_policy"] = {
            "code": "health",
            "primary_metric": "recall",
            "note": "Kalibrasyon ve duyarlilik oncelikli esik secimi gosterilir.",
        }
    return results


# Bu oranin ustunde, ortalama artik veri setini degil yargicin
# ayristirabildigi azinligi temsil eder.
HIGH_PARSE_FAILURE_RATE = 0.2


def score_judge(
    predictions: list[dict[str, Any]], criteria: list[str] | None = None
) -> dict[str, Any] | None:
    """Yargic puanlarinin ozeti VE yargicin kendi gecerliligi.

    Bir sayi uretmis olmasi, o sayinin bir sey olctugu anlamina gelmez.
    Uc sinyal birlikte raporlanir:

      - **Belirsizlik.** Ortalamanin bootstrap guven araligi. Puan bir
        oran degildir (1-5 arasi tam sayi), bu yuzden Wilson uygun
        degildir.
      - **Ayirt etme.** Tum orneklere ayni puani veren yargic hicbir sey
        soylemez. Farkli puan sayisi ve standart sapma yazilir.
      - **Okunabilirlik.** Kac cevabin ayristirilamadigi. Yuksek oran,
        yargic modelinin bu ise uygun olmadigini gosterir.

    Okunamayan cevaplar ortalamaya SIFIR olarak girmez: sifir "cok kotu"
    demektir, oysa bilinen sey "yargic bir sey soylemedi"dir.

    Yargic KULLANILDIYSA (satirlarda `judge_scores` var ya da kimlikten
    olcut listesi geldi) blok HER ZAMAN doner - hic puan okunamasa bile.
    Eskiden okunabilir puan yoksa None donuyordu ve rapordan yargic blogu
    tamamen dusuyordu: "yargic kullanildi, cevaplarinin %100'u
    okunamadi" bilgisi hicbir yerde gorunmuyordu.

    `criteria`: yargicin puanladigi olcutler (kimlikten). Okunamama orani
    CAGRI (ornek x olcut) bazinda hesaplanir; biri okunamayan bir ornegin
    puani kalan olcutlerden hesaplandigi icin ornek bazli oran sifir
    gorunuyordu (konteyner 0.0625 derken rapor 0.0).
    """
    used = criteria is not None or any(
        "judge_scores" in p or "judge_score" in p for p in predictions
    )
    if not used:
        return None
    scored = [p for p in predictions if isinstance(p.get("judge_score"), int | float)]

    # Olcut listesi: kimlik > satirlarda gorulen (okunan + okunamayan) olcutler.
    criterion_keys: list[str] = list(criteria or [])
    if not criterion_keys:
        seen: set[str] = set()
        for row in predictions:
            seen.update(str(k) for k in (row.get("judge_scores") or {}))
            seen.update(str(k) for k in (row.get("judge_unparsed") or []))
        criterion_keys = sorted(seen)

    attempted = 0
    failed = 0
    failed_by_criterion: dict[str, int] = dict.fromkeys(criterion_keys, 0)
    for row in predictions:
        parsed = row.get("judge_scores") or {}
        for key in criterion_keys:
            attempted += 1
            if not isinstance(parsed.get(key), int | float):
                failed += 1
                failed_by_criterion[key] += 1

    per_criterion: dict[str, float] = {}
    counts: dict[str, int] = {}
    for row in scored:
        for key, value in (row.get("judge_scores") or {}).items():
            per_criterion[key] = per_criterion.get(key, 0.0) + float(value)
            counts[key] = counts.get(key, 0) + 1

    total = len(predictions)
    summary: dict[str, Any] = {
        "mean": None,
        "scored_count": len(scored),
        "unscored_count": total - len(scored),
        "criteria": criterion_keys,
        "per_criterion": {k: round(v / counts[k], 4) for k, v in per_criterion.items()},
        # Okunamayan cevap orani: yargic CAGRISI bazinda. Yuksek oran
        # yargic modelinin bu ise uygun olmadigini gosterir; ortalama
        # yalnizca ayristirilabilen azinligi temsil eder.
        "parse_failure_rate": (
            round(failed / attempted, 4)
            if attempted
            else (round((total - len(scored)) / total, 4) if total else None)
        ),
        "parse_failure_basis": "call" if attempted else "sample",
        "per_criterion_parse_failure_rate": {
            key: round(value / total, 4) if total else None
            for key, value in failed_by_criterion.items()
        },
        # Hic puani olmayan ornek orani (eski tanim) ayrica tutulur.
        "unscored_sample_rate": round((total - len(scored)) / total, 4) if total else None,
    }
    if not scored:
        summary.update(
            {
                "std_dev": None,
                "distinct_scores": 0,
                "degenerate_criteria": [],
                "degenerate": False,
                "no_readable_scores": True,
            }
        )
        return apply_judge_validity(summary)

    values = [float(p["judge_score"]) for p in scored]
    mean = sum(values) / len(values)
    distinct = sorted({round(v, 4) for v in values})
    variance = sum((v - mean) ** 2 for v in values) / max(1, len(values) - 1)
    summary.update(
        {
            "mean": round(mean, 4),
            "std_dev": round(variance**0.5, 4),
            "distinct_scores": len(distinct),
            "confidence": unc.summarize(
                sample_count=len(scored),
                intervals={
                    "judge_score": unc.bootstrap_ci(
                        scored,
                        lambda sample: (
                            sum(float(p["judge_score"]) for p in sample) / max(1, len(sample))
                        ),
                    )
                },
            ),
        }
    )

    # Olcut BAZINDA ayirt etme. Genel ortalama degisken gorunurken tek
    # bir olcut sabit kalabilir; o olcut hicbir sey olcmuyor demektir.
    per_criterion_values: dict[str, set[float]] = {}
    for row in scored:
        for key, value in (row.get("judge_scores") or {}).items():
            per_criterion_values.setdefault(key, set()).add(float(value))
    summary["degenerate_criteria"] = sorted(
        key for key, values in per_criterion_values.items() if len(values) <= 1
    )

    # Ayirt etmeyen bir yargic, yuksek bir ortalama uretse bile ise
    # yaramaz. Bunu SOYLEMEK gerekir; kullanici sayiya bakip karar verir.
    summary["degenerate"] = len(distinct) <= 1

    # Hukum BURADA verilmez. Puanlardan cikan sinyaller kaydedilir;
    # yargicin kimligi ve pozisyon takasi gozlemleri geri okunduktan
    # SONRA `apply_judge_validity` hepsini birlikte degerlendirir.
    # Iki yerde hukum verilseydi biri digerinden sapardi.
    return apply_judge_validity(summary)


# Yargic gecerlilik hukumleri. Uc degerli olmasi kasitli: "olculmedi"
# ile "gecti" ayni sey degildir ve tek bir bayrak ikisini ayiramaz.
JUDGE_TRUSTED = "trusted"
JUDGE_UNVERIFIED = "unverified"
JUDGE_UNTRUSTED = "untrusted"

CHECK_PASSED = "passed"
CHECK_FAILED = "failed"
CHECK_NOT_MEASURED = "not_measured"

# Altin cevabin modelin cevabindan ne kadar yuksek puanlanmasi
# beklendigi - olcek genisliginin orani olarak. 1-5 olceginde 0.05,
# 0.2 puan eder.
REFERENCE_GAP_RATIO = 0.05


def apply_judge_validity(summary: dict[str, Any]) -> dict[str, Any]:
    """Yargicin kendi gecerliligi: tek yerde, uc degerli hukum.

    Neden uc degerli
    ----------------
    Once `trustworthy` tek bir boolean'di ve yalnizca IKI seye bakiyordu:
    puanlar ayirt ediyor mu, cevaplar okunabiliyor mu. Ikisi de gecince
    "guvenilir" diyordu.

    Ama olcmedigimiz seyler vardi. 21 yargic uzerinde yapilan calisma
    (arXiv 2606.19544), tekrar-testi guvenilirligi >0.95 olan iki
    URETIM yargicinda ciddi pozisyon yanliligi buldu. Yani gecen
    testlerin hepsini gecip yine de yanli olmak mumkundur.

    Bir boolean bunu anlatamaz. `untrusted` "bir kontrol DUSTU",
    `unverified` "hicbir kontrol dusmedi ama hepsi OLCULMEDI",
    `trusted` "hepsi olculdu ve gecti" demektir. Ortadaki degeri
    yukariya yuvarlamak, olculmemis bir seyi olculmus gibi sunmak
    olurdu.

    Bu fonksiyon IDEMPOTENTTIR: gozlemler geri okunmadan once bir kez,
    okunduktan sonra bir kez daha cagirilir ve ikincisi daha fazla
    kontrolle ayni sonucu uretir.
    """
    checks: list[dict[str, Any]] = []

    # Her kontrol iki bicimde anlatilir: `detail` (ASCII Turkce cumle; API
    # istemcileri ve eski arayuz icin yedek) ve `code` + `params` (arayuz
    # cumleyi kendi dilinde, sayilari kendi bicimiyle kurar). Birden fazla
    # gerekceli kontrolde `parts` her gerekcenin kodunu sirasiyla tasir.
    def add(
        name: str,
        status: str,
        detail: str,
        code: str,
        params: dict[str, Any] | None = None,
        parts: list[dict[str, Any]] | None = None,
    ) -> None:
        check: dict[str, Any] = {
            "name": name,
            "status": status,
            "detail": detail,
            "code": code,
            "params": params or {},
        }
        if parts:
            check["parts"] = parts
        checks.append(check)

    # 1. Ayirt etme: her seye ayni puani veren yargic hicbir sey olcmez.
    if summary.get("mean") is None:
        add(
            "discrimination",
            CHECK_NOT_MEASURED,
            "Yargic hicbir ornekte okunabilir bir puan uretmedi; ayirt etme olculemedi.",
            "no_readable_score",
        )
    elif summary.get("degenerate"):
        add(
            "discrimination",
            CHECK_FAILED,
            "Yargic tum orneklere ayni puani verdi; bu puan ayirt etmiyor "
            "ve karsilastirmada kullanilamaz.",
            "all_same_score",
        )
    elif summary.get("degenerate_criteria"):
        add(
            "discrimination",
            CHECK_FAILED,
            "Su olcut(ler) tum orneklere ayni puani verdi ve hicbir sey "
            f"olcmuyor: {', '.join(summary['degenerate_criteria'])}.",
            "degenerate_criteria",
            {"criteria": list(summary["degenerate_criteria"])},
        )
    else:
        add(
            "discrimination",
            CHECK_PASSED,
            f"Puanlar {summary.get('distinct_scores')} farkli deger aldi.",
            "distinct_scores",
            {"distinct_scores": summary.get("distinct_scores")},
        )

    # 2. Okunabilirlik.
    rate = summary.get("parse_failure_rate")
    if rate is None:
        add(
            "readability",
            CHECK_NOT_MEASURED,
            "Okunamayan cevap orani hesaplanmadi.",
            "parse_rate_unknown",
        )
    elif rate >= HIGH_PARSE_FAILURE_RATE:
        add(
            "readability",
            CHECK_FAILED,
            f"Orneklerin %{rate * 100:.0f}'i puanlanamadi: yargic okunabilir bir "
            "sayi uretmedi. Ortalama yalnizca ayristirilabilen azinligi temsil "
            "eder; daha yetkin bir yargic modeli secin.",
            "parse_failures_high",
            {"unreadable_fraction": rate},
        )
    else:
        add(
            "readability",
            CHECK_PASSED,
            f"Okunamayan cevap orani %{rate * 100:.1f}.",
            "parse_failures_low",
            {"unreadable_fraction": rate},
        )

    # 3. Referans ayirt etmesi. Bu kontrol modul aciklamasinda VAAT
    #    EDILIYOR ama hicbir yerde YAPILMIYORDU: `reference_mean`
    #    hesaplaniyor, ekranda gosteriliyor ve modelin ortalamasiyla
    #    hic karsilastirilmiyordu.
    reference_mean = summary.get("reference_mean")
    model_mean = summary.get("mean")
    scale = summary.get("scale")
    if not isinstance(reference_mean, int | float) or not isinstance(model_mean, int | float):
        add(
            "reference_discrimination",
            CHECK_NOT_MEASURED,
            "Referans kontrolu kosulmadi (reference_probe kapali olabilir).",
            "reference_not_run",
        )
    else:
        span = (
            float(scale[1]) - float(scale[0])
            if isinstance(scale, list | tuple) and len(scale) == 2
            else 4.0
        )
        gap = float(reference_mean) - float(model_mean)
        if gap >= span * REFERENCE_GAP_RATIO:
            add(
                "reference_discrimination",
                CHECK_PASSED,
                f"Altin cevap modelin cevabindan {gap:.2f} puan yuksek puanlandi.",
                "reference_higher",
                {"gap": round(gap, 2)},
            )
        else:
            add(
                "reference_discrimination",
                CHECK_FAILED,
                f"Altin cevap modelin cevabindan yuksek puanlanmadi (fark {gap:+.2f}). "
                "Iki okumasi var: yargic ayirt etmiyor olabilir ya da model "
                "gercekten referans duzeyinde olabilir. Her iki durumda da bu "
                "puanlar modeli referanstan AYIRAMAZ; birkac ornege elle bakin.",
                "reference_not_higher",
                {"gap_delta": round(gap, 2)},
            )

    # 4. Pozisyon yanliligi. Olculmediyse "gecti" SAYILMAZ.
    #
    #    Az ciftle (underpowered) ya da ciftlerin cogu okunamadan yapilan
    #    olcum de "gecti" SAYILMAZ: 8 ciftin 7'si okunamazken kalan TEK
    #    ciftle "gecti" deniyordu. Yanlilik goruldugunde ise az ornek
    #    olsa bile DUSER - temkinli yon budur; "gecti" demek icin yeterli
    #    kanit gerekir, "dustu" demek icin gerekmez.
    position = summary.get("position")
    if not isinstance(position, dict) or not position.get("measured"):
        add(
            "position_bias",
            CHECK_NOT_MEASURED,
            "Pozisyon takasi kosulmadi ya da hicbir ciftte okunabilir bir tercih "
            "olmadi; yargicin konum yanliligi bilinmiyor.",
            "position_not_run",
        )
    else:
        pair_count = int(position.get("pair_count") or 0)
        unreadable = int(position.get("unreadable_count") or 0)
        unreadable_rate = unreadable / (pair_count + unreadable) if pair_count + unreadable else 0.0
        reliable = not position.get("underpowered") and unreadable_rate < HIGH_PARSE_FAILURE_RATE
        caveat = (
            f"Yalnizca {pair_count} okunabilir cift var "
            f"({unreadable} cift okunamadi, en az {judge.MIN_POSITION_PROBE} gerekir)."
        )
        caveat_params = {
            "pair_count": pair_count,
            "unreadable_count": unreadable,
            "minimum_pairs": judge.MIN_POSITION_PROBE,
        }
        if position.get("position_biased") or position.get("inconsistent"):
            detail = " ".join(position.get("warnings") or [])
            # Gerekceler pozisyon olcumunun kendi uyari kodlarindan gelir;
            # az kanitla yapilan olcumde sona cekince eklenir. Kodsuz (eski)
            # bir olcumde gerekceler kurulamaz: `parts` bos kalir ve arayuz
            # genel `position_failed` cumlesini kullanir.
            parts = [
                item
                for item in position.get("warning_items") or []
                if isinstance(item, dict) and item.get("code")
            ]
            if parts and not reliable:
                parts.append({"code": "position_caveat", "params": caveat_params})
            add(
                "position_bias",
                CHECK_FAILED,
                detail if reliable else f"{detail} {caveat}",
                "position_failed",
                {
                    "first_position_rate": position.get("first_position_rate"),
                    "conflict_rate": position.get("conflict_rate"),
                },
                parts,
            )
        elif not reliable:
            add(
                "position_bias",
                CHECK_NOT_MEASURED,
                f"{caveat} Bu kadar az kanitla yanlilik yok denemez; olculmemis sayilir.",
                "position_unreliable",
                caveat_params,
            )
        else:
            add(
                "position_bias",
                CHECK_PASSED,
                f"Ilk konum orani {position.get('first_position_rate')} "
                f"(tarafsiz deger 0.50), celiski orani {position.get('conflict_rate')}.",
                "position_passed",
                {
                    "first_position_rate": position.get("first_position_rate"),
                    "conflict_rate": position.get("conflict_rate"),
                },
            )

    # 5. Insan uyumu. Bu kontrol ayri bir islemle doldurulur
    #    (bkz. services/judge_agreement); burada yalnizca VARLIGI
    #    sorgulanir - yoksa olculmemis sayilir. Az maddeyle (underpowered,
    #    `agreement.MIN_ITEMS` altinda) hesaplanan kappa gurultudur:
    #    tabani gecse bile "gecti" SAYILMAZ; tabanin altindaysa duser.
    human = summary.get("human_agreement")
    if not isinstance(human, dict) or human.get("kappa") is None:
        add(
            "human_agreement",
            CHECK_NOT_MEASURED,
            "Insan referans kumesiyle karsilastirilmadi; yargicin gecerliligi "
            "yalnizca kendi ic tutarliligina dayaniyor.",
            "human_not_compared",
        )
    elif not human.get("meets_floor"):
        add(
            "human_agreement",
            CHECK_FAILED,
            f"Insan uyumu kappa={human['kappa']} ({human.get('interpretation')}), "
            f"aranan taban {human.get('floor')}. Ham eslesme %"
            f"{(human.get('raw_agreement') or 0) * 100:.0f} gorunuyor ama "
            f"{(human.get('inflation') or 0) * 100:.0f} puani sansa dusuyor.",
            "human_below_floor",
            {
                "kappa": human["kappa"],
                # Sozel karsilik (`agreement.interpret`) ASCII Turkce'dir;
                # arayuz onu kendi dilindeki etikete cevirir.
                "interpretation": human.get("interpretation"),
                "floor": human.get("floor"),
                "raw_agreement_fraction": human.get("raw_agreement") or 0,
                "inflation_points": round((human.get("inflation") or 0) * 100),
            },
        )
    elif human.get("underpowered"):
        add(
            "human_agreement",
            CHECK_NOT_MEASURED,
            f"Insan uyumu kappa={human['kappa']} ama yalnizca {human.get('item_count')} "
            f"madde uzerinde (en az {human.get('minimum_items')} gerekir); bu sayida "
            "kappa gurultudur ve olculmus sayilmaz.",
            "human_underpowered",
            {
                "kappa": human["kappa"],
                "item_count": human.get("item_count"),
                "minimum_items": human.get("minimum_items"),
            },
        )
    else:
        add(
            "human_agreement",
            CHECK_PASSED,
            f"Insan uyumu kappa={human['kappa']} ({human.get('interpretation')}).",
            "human_passed",
            {"kappa": human["kappa"], "interpretation": human.get("interpretation")},
        )

    failed = [c for c in checks if c["status"] == CHECK_FAILED]
    unmeasured = [c for c in checks if c["status"] == CHECK_NOT_MEASURED]
    if failed:
        verdict = JUDGE_UNTRUSTED
    elif unmeasured:
        verdict = JUDGE_UNVERIFIED
    else:
        verdict = JUDGE_TRUSTED

    summary["validity"] = {
        "verdict": verdict,
        "checks": checks,
        "failed": [c["name"] for c in failed],
        "not_measured": [c["name"] for c in unmeasured],
    }
    warnings = [c["detail"] for c in failed] + [c["detail"] for c in unmeasured]
    if warnings:
        summary["warnings"] = warnings
        summary["warning"] = warnings[0]
    else:
        summary.pop("warnings", None)
        summary.pop("warning", None)
    # TEK kaynaktan turetilir. Ayri bir kosulla hesaplansaydi hukumle
    # bayrak zamanla ayrisirdi - bu depoda tekrar eden hata sinifi.
    summary["trustworthy"] = verdict == JUDGE_TRUSTED
    return summary


# Kayip tanimlari. Egitimdeki `eval/loss` (SFT, varsayilan
# train_on_completions_only) YALNIZCA yanit tokenlari uzerindedir. Eski
# degerlendirme kosturucusu kaybi istem DAHIL tum dizi uzerinde
# hesapliyordu ve ikisi ayni adla (`eval_loss`) gorunuyordu: canli
# kosuda degerlendirme 3.92, egitim 2.94 - karsilastirilamaz iki sayi.
# Kosturucu artik her satira `loss_scope` yazar. `completion` kapsamli
# kayip `eval_loss` adini tasir; kapsami bilinmeyen (eski) kayip AYRI bir
# adla raporlanir ki ayni ad iki farkli sayiyi gostermesin.
LOSS_SCOPE_COMPLETION = "completion"
LOSS_DEFINITIONS = {
    "eval_loss": (
        "Ornek basina, yalnizca referans yanit tokenlari uzerinde ortalama negatif "
        "log-olabilirlik (istem tokenlari maskeli); orneklere gore ortalama. Egitimdeki "
        "eval/loss ile ayni kapsam (bolumler farkli olabilir)."
    ),
    "eval_loss_full_sequence": (
        "Istem DAHIL tum sohbet dizisi uzerinde ortalama kayip (eski kosturucu). "
        "Egitimdeki eval/loss ile KARSILASTIRILAMAZ."
    ),
}


def score_llm(
    predictions: list[dict[str, Any]], *, judge_criteria: list[str] | None = None
) -> dict[str, Any]:
    loss_rows = [p for p in predictions if isinstance(p.get("loss"), int | float)]
    losses = [float(p["loss"]) for p in loss_rows]
    results: dict[str, Any] = {"support": len(predictions)}
    loss_key, perplexity_key = "eval_loss", "perplexity"
    if loss_rows and not all(p.get("loss_scope") == LOSS_SCOPE_COMPLETION for p in loss_rows):
        loss_key, perplexity_key = "eval_loss_full_sequence", "perplexity_full_sequence"
    if losses:
        mean_loss = sum(losses) / len(losses)
        results[loss_key] = round(mean_loss, 6)
        results[perplexity_key] = mc.perplexity(mean_loss)
        results["loss_definition"] = {"key": loss_key, "text": LOSS_DEFINITIONS[loss_key]}
    references = [str(p["y_true"]) for p in predictions if p.get("y_true") is not None]
    hypotheses = [str(p["y_pred"]) for p in predictions if p.get("y_pred") is not None]
    intervals: dict[str, tuple[float, float] | None] = {}
    methods: dict[str, str] = {}
    if references and len(references) == len(hypotheses):
        results["exact_match"] = mc.exact_match(references, hypotheses)
        results["rouge_l"] = mc.rouge_l(references, hypotheses)
        # Ikisi de ORNEK BASINA puanlarin ortalamasidir; yeniden ornekleme
        # puanlarin uzerinde yapilir. ROUGE-L'in LCS'i boylece 1000 kez
        # degil BIR kez hesaplanir.
        per_item_match = [
            1.0 if reference.strip() == hypothesis.strip() else 0.0
            for reference, hypothesis in zip(references, hypotheses, strict=True)
        ]
        intervals["exact_match"] = unc.bootstrap_mean_ci(per_item_match)
        intervals["rouge_l"] = unc.bootstrap_mean_ci(mc.rouge_l_scores(references, hypotheses))
        methods["exact_match"] = "bootstrap"
        methods["rouge_l"] = "bootstrap"
        # Normalize puan (ASR'deki WER gibi AYRI): buyuk/kucuk harf ve noktalama
        # farki yok sayilir. Ham ROUGE-L "Ankara." ile "ankara"yi eslestirmez;
        # Turkce Dolly kiyaslamasinda ham 0,270, normalize ~0,32 (2026-10-13).
        folded_refs = [mc.normalize_text(text) for text in references]
        folded_hyps = [mc.normalize_text(text) for text in hypotheses]
        folded_match = [
            1.0 if reference == hypothesis else 0.0
            for reference, hypothesis in zip(folded_refs, folded_hyps, strict=True)
        ]
        folded_rouge = mc.rouge_l_scores(folded_refs, folded_hyps)
        results["exact_match_normalized"] = round(sum(folded_match) / len(folded_match), 6)
        results["rouge_l_normalized"] = round(sum(folded_rouge) / len(folded_rouge), 6)
        intervals["exact_match_normalized"] = unc.bootstrap_mean_ci(folded_match)
        intervals["rouge_l_normalized"] = unc.bootstrap_mean_ci(folded_rouge)
        methods["exact_match_normalized"] = "bootstrap"
        methods["rouge_l_normalized"] = "bootstrap"

    intervals[loss_key] = unc.bootstrap_mean_ci(losses)
    methods[loss_key] = "bootstrap"
    # Perplexity kaybin exp'idir. exp MONOTONDUR: yuzdelikli araligin
    # uclari da exp'lenince perplexity'nin araligi cikar. Ayrica bootstrap
    # kosturmak gereksiz ve YANILTICI olurdu - iki ayri aralik birbirini
    # tutmayabilirdi.
    loss_interval = intervals[loss_key]
    if loss_interval is not None:
        low, high = loss_interval
        intervals[perplexity_key] = (mc.perplexity(low), mc.perplexity(high))
        # Dilden bagimsiz gosterim; arayuz metni koddan kurar (eskiden
        # "eval_loss araliginin exp'i" Ingilizce arayuzde Turkce gorunuyordu).
        methods[perplexity_key] = f"exp({loss_key})"

    results["confidence"] = unc.summarize(
        sample_count=len(predictions), intervals=intervals, methods=methods
    )
    # LLM-as-judge acikken tahminler `judge_score` tasir. `exact_match`
    # ve ROUGE-L talimat takibi icin zayif vekillerdir; rubrikli puan
    # onlarin yanina KONUR, yerlerine gecmez.
    judge_summary = score_judge(predictions, judge_criteria)
    if judge_summary is not None:
        results["judge"] = judge_summary
        if judge_summary.get("mean") is not None:
            results["judge_score"] = judge_summary["mean"]
        # Yargic puaninin araligi `judge` blogunun icinde hesaplaniyor ve
        # UST bloga hic tasinmiyordu: `judge_score` rapordaki tek
        # ARALIKSIZ metrikti. n'i de farklidir - toplam ornek degil,
        # PUANLANABILEN ornek sayisi (okunamayan cevaplar ortalamaya
        # girmez). Kanit satiri bunu `judge.scored_count` uzerinden okur.
        judge_interval = ((judge_summary.get("confidence") or {}).get("intervals") or {}).get(
            "judge_score"
        )
        if judge_interval:
            _merge_intervals(
                results,
                {"judge_score": (float(judge_interval[0]), float(judge_interval[1]))},
                {"judge_score": "bootstrap"},
                sample_count=int(judge_summary.get("scored_count") or 0),
            )
    return results


def score_asr(predictions: list[dict[str, Any]], *, turkish: bool = True) -> dict[str, Any]:
    """ASR metrikleri.

    `turkish`: normalize edilmis WER/CER hesaplanirken Turkce'ye ozgu
    kurallar (I/i duzeltmesi, sayi okunusu) uygulansin mi.

    Bu secenek EGITIM betigine baglanip degerlendirme hattina
    baglanmamisti: ayni veri icin egitim bir WER, ayri degerlendirme
    baska bir WER uretirdi ve kullanicinin farki aciklamasinin yolu
    olmazdi. Iki hat ayni ayari okur.
    """
    references = [str(p["y_true"]) for p in predictions]
    hypotheses = [str(p["y_pred"]) for p in predictions]
    audio_seconds = sum(float(p.get("duration", 0) or 0) for p in predictions)
    processing_seconds = sum(float(p.get("processing_seconds", 0) or 0) for p in predictions)
    results = mc.asr_metrics(
        references,
        hypotheses,
        audio_seconds=audio_seconds or None,
        processing_seconds=processing_seconds or None,
        turkish=turkish,
    )

    # WER bir oran DEGILDIR (duzenleme mesafesi / kelime sayisi, 1'i
    # asabilir); Wilson uygun degil, bootstrap uygundur.
    # WER/CER bir oran DEGILDIR (toplam duzenleme mesafesi / toplam
    # kelime, 1'i asabilir); Wilson uygun degil, bootstrap uygundur. Ve
    # ortalama olmadiklari icin kestirme de yapilamaz: her yinelemede
    # bastan hesaplanirlar. Dort metrik AYNI orneklemleri gorur.
    def _asr(sample: Sequence[Any]) -> dict[str, Any]:
        return mc.asr_metrics(
            [str(p["y_true"]) for p in sample],
            [str(p["y_pred"]) for p in sample],
            turkish=turkish,
        )

    # `asr_metrics` dort metrigi TEK cagrida uretir; her biri icin ayri
    # fonksiyon verilseydi ayni hesap orneklem basina dort kez kosardi.
    asr_keys = [
        key for key in ("wer_raw", "cer_raw", "wer_normalized", "cer_normalized") if key in results
    ]
    intervals = unc.bootstrap_vector(predictions, _asr, asr_keys)
    if "rtf" in results:
        # RTF toplamlarin oranidir; orneklemde her iki toplam da yeniden
        # hesaplanir.
        def _rtf(sample: Sequence[Any]) -> float | None:
            audio = sum(float(p.get("duration", 0) or 0) for p in sample)
            processing = sum(float(p.get("processing_seconds", 0) or 0) for p in sample)
            return processing / audio if audio else None

        intervals.update(unc.bootstrap_many(predictions, {"rtf": _rtf}))

    results["confidence"] = unc.summarize(
        sample_count=len(predictions),
        intervals=intervals,
        methods=dict.fromkeys(intervals, "bootstrap"),
    )
    return results


def score_embedding(predictions: list[dict[str, Any]], k_values: list[int]) -> dict[str, Any]:
    """Getirme metrikleri.

    Bu yolda HIC guven araligi hesaplanmiyordu: `recall@5` tek bir
    ondalik sayi olarak gorunuyor, 30 sorguda mi 3000 sorguda mi
    olculdugu okunamiyordu. Diger uc gorev tipinde aralik vardi; burada
    yoktu ve farki fark eden olmamisti.
    """

    def _counts(rows: Sequence[Any]) -> list[int | None] | None:
        # Toplam ilgili sayisi (getirilmeyenler dahil). Yoksa recall ve
        # nDCG hesaplanamaz; `retrieval_metrics` yalnizca MRR ve hit_rate
        # uretir. Getirilenlerden TAHMIN edilmez - eski sisik tanim buydu.
        values = [p.get("relevant_count") for p in rows]
        if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
            return values
        return None

    ranked = [list(p.get("relevance", [])) for p in predictions]
    relevant_counts = _counts(predictions)
    results: dict[str, Any] = {
        **mc.retrieval_metrics(ranked, k_values, relevant_counts),
        "support": len(predictions),
    }
    if relevant_counts is None:
        results["undefined_metrics"] = {
            f"{name}@{k}": (
                "Tahmin dosyasinda sorgu basina toplam ilgili belge sayisi (relevant_count) "
                "yok; recall ve nDCG getirilenlerden hesaplanirsa sisik cikar, raporlanmaz."
            )
            for name in ("recall", "ndcg")
            for k in k_values
        }

    # `retrieval_metrics` her k icin recall ve nDCG'yi birlikte uretir;
    # metrik basina ayri cagri ayni hesabi yedi kez kosardi.
    def _retrieval(sample: Sequence[Any]) -> dict[str, Any]:
        return mc.retrieval_metrics(
            [list(p.get("relevance", [])) for p in sample], k_values, _counts(sample)
        )

    keys = [
        key
        for key, value in results.items()
        if key != "support" and isinstance(value, int | float) and not isinstance(value, bool)
    ]
    intervals = unc.bootstrap_vector(predictions, _retrieval, keys)
    results["confidence"] = unc.summarize(
        sample_count=len(predictions),
        intervals=intervals,
        methods=dict.fromkeys(intervals, "bootstrap"),
    )
    return results


def latency_metrics(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Cikarim gecikmesi. Kalite tek basina bir karar vermeye yetmez.

    "Bu degisiklik dogrulugu %3 artirdi ama gecikmeyi %10 yukseltti"
    cumlesi ancak bu olcumle kurulabilir. Once yalnizca toplam sure
    (`processing_seconds`) toplaniyordu ve hicbir yerde gosterilmiyordu;
    siniflandirma yolunda ise hic olculmuyordu.

    Yuzdelikler onemlidir: ortalama, birkac yavas ornegi gizler. p95 o
    ornekleri gorunur kilar.
    """
    samples = sorted(
        float(p["processing_seconds"])
        for p in predictions
        if p.get("processing_seconds") is not None
    )
    if not samples:
        # Olculmediyse uydurulmaz.
        return {"measured": False, "sample_count": 0}

    def percentile(fraction: float) -> float:
        if len(samples) == 1:
            return samples[0]
        position = fraction * (len(samples) - 1)
        low = int(position)
        high = min(low + 1, len(samples) - 1)
        weight = position - low
        return samples[low] * (1 - weight) + samples[high] * weight

    total = sum(samples)
    return {
        "measured": True,
        "sample_count": len(samples),
        "total_seconds": round(total, 4),
        "mean_ms": round(total / len(samples) * 1000, 3),
        "p50_ms": round(percentile(0.50) * 1000, 3),
        "p95_ms": round(percentile(0.95) * 1000, 3),
        "p99_ms": round(percentile(0.99) * 1000, 3),
        "max_ms": round(samples[-1] * 1000, 3),
        "examples_per_second": round(len(samples) / total, 3) if total > 0 else None,
    }


async def previous_version_baseline(
    session: AsyncSession, eval_run: EvaluationRun
) -> dict[str, Any]:
    """AYNI gold set uzerinde olculmus bir onceki versiyonun sonuclari.

    Arayuz bu baseline'i sunuyordu ama HICBIR gorev tipinde hesaplanmiyordu:
    kullanici "Onceki versiyon" secip sessizce baseline'siz bir rapor
    aliyordu. Karsilastirmanin anlamli olmasinin sarti ayni sorgu/veri
    kumesidir, bu yuzden ayni `suite_id` uzerinden aranir.
    """
    previous = (
        await session.execute(
            select(EvaluationRun)
            .where(EvaluationRun.suite_id == eval_run.suite_id)
            .where(EvaluationRun.id != eval_run.id)
            .where(EvaluationRun.status == str(EvaluationStatus.COMPLETED))
            .where(EvaluationRun.model_version_id.is_not(None))
            .where(EvaluationRun.model_version_id != eval_run.model_version_id)
            .order_by(EvaluationRun.finished_at.desc().nullslast())
            .limit(1)
        )
    ).scalar_one_or_none()

    if previous is None:
        return {
            "kind": "previous_version",
            "available": False,
            "note": "Bu gold set uzerinde olculmus baska bir versiyon yok.",
        }
    suite = await session.get(EvaluationSuite, eval_run.suite_id)
    mismatch = precision_mismatch(suite, eval_run, previous) if suite is not None else None
    if mismatch is not None:
        return {
            "kind": "previous_version",
            "available": False,
            "note": (
                "Onceki versiyon farkli bir hassasiyetle olculdu "
                f"({mismatch['other'] or 'kayitsiz'} / bu kosu {mismatch['candidate']}); "
                "karsilastirilamaz. Onceki versiyonu ayni setle yeniden degerlendirin."
            ),
            "precision_mismatch": mismatch,
            "evaluation_run_id": str(previous.id),
        }

    metrics = {
        key: float(value)
        for key, value in (previous.results_json or {}).items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    }
    if not metrics:
        return {
            "kind": "previous_version",
            "available": False,
            "note": "Onceki kosuda sayisal metrik yok.",
        }
    return {
        "kind": "previous_version",
        "available": True,
        "metrics": metrics,
        "model_version_id": str(previous.model_version_id),
        "evaluation_run_id": str(previous.id),
    }


def compute_baseline(
    predictions: list[dict[str, Any]], *, kind: str, task_type: str, seed: int = 42
) -> dict[str, Any]:
    """Baseline zorunlulugu (Bolum 12.3)."""
    if kind == "none" or not predictions:
        return {"kind": kind, "available": False}

    if task_type == str(TaskType.TEXT_CLASSIFICATION):
        y_true = [str(p["y_true"]) for p in predictions]
        labels = sorted(set(y_true))
        if kind == "majority":
            majority = Counter(y_true).most_common(1)[0][0]
            y_pred = [majority] * len(y_true)
        elif kind == "random":
            rng = random.Random(seed)
            y_pred = [rng.choice(labels) for _ in y_true]
        else:
            return {
                "kind": kind,
                "available": False,
                "note": f"'{kind}' bu yolda hesaplanmaz.",
            }
        return {
            "kind": kind,
            "available": True,
            "metrics": mc.f1_scores(y_true, y_pred, labels),
        }

    return {
        "kind": kind,
        "available": False,
        "note": "Bu gorev tipi icin otomatik baseline hesaplanmaz.",
    }


def _prediction_confidence(prediction: dict[str, Any]) -> float:
    confidence = prediction.get("confidence")
    if isinstance(confidence, int | float):
        return float(confidence)
    probabilities = prediction.get("probabilities")
    if isinstance(probabilities, list) and probabilities:
        return max(float(v) for v in probabilities)
    return float(prediction.get("y_score", 0) or 0)


def error_analysis(
    predictions: list[dict[str, Any]], *, task_type: str, top_n: int
) -> dict[str, Any]:
    """En yanlis / en yuksek loss'lu N ornek (Bolum 12.5)."""
    if top_n <= 0 or not predictions:
        return {"top_errors": [], "by_cell": {}}

    if task_type == str(TaskType.TEXT_CLASSIFICATION):
        wrong = [p for p in predictions if str(p["y_true"]) != str(p["y_pred"])]
        # "En emin yanlislar": TAHMIN EDILEN sinifin olasiligina gore.
        # `y_score` modelin SON sinifinin olasiligidir; tahmin baska bir
        # sinifsa siralama anlamsizdi.
        wrong.sort(key=lambda p: -_prediction_confidence(p))
        by_cell: dict[str, list[dict[str, Any]]] = {}
        for prediction in wrong:
            cell = f"{prediction['y_true']}->{prediction['y_pred']}"
            by_cell.setdefault(cell, []).append(
                {
                    "id": prediction.get("id"),
                    "text": str(prediction.get("text", ""))[:500],
                    "y_true": prediction.get("y_true"),
                    "y_pred": prediction.get("y_pred"),
                    "y_score": prediction.get("y_score"),
                }
            )
        return {
            "top_errors": [
                {
                    "id": p.get("id"),
                    "text": str(p.get("text", ""))[:500],
                    "y_true": p.get("y_true"),
                    "y_pred": p.get("y_pred"),
                    "y_score": p.get("y_score"),
                }
                for p in wrong[:top_n]
            ],
            "by_cell": {k: v[:20] for k, v in by_cell.items()},
            "error_count": len(wrong),
        }

    scored = [p for p in predictions if isinstance(p.get("loss"), int | float)]
    scored.sort(key=lambda p: -float(p["loss"]))
    return {
        "top_errors": [
            {
                "id": p.get("id"),
                "input": str(p.get("text", ""))[:500],
                "y_true": str(p.get("y_true", ""))[:500],
                "y_pred": str(p.get("y_pred", ""))[:500],
                "loss": round(float(p["loss"]), 6),
            }
            for p in scored[:top_n]
        ],
        "by_cell": {},
        "error_count": len(scored),
    }


async def score_evaluation_run(session: AsyncSession, eval_run: EvaluationRun) -> dict[str, Any]:
    """Tahmin dosyasini okuyup tam raporu uretir ve kaydeder."""
    from app.models.dataset import DatasetVersion

    suite = await get_suite(session, eval_run.suite_id)
    project = (
        await session.execute(select(Project).where(Project.id == eval_run.project_id))
    ).scalar_one()
    config = suite.metric_config_json or {}
    predictions = await load_predictions(eval_run.id)
    if not predictions:
        raise ValidationError("Tahmin dosyasi bos.", code="empty_predictions")

    judge_identity = await load_judge_metadata(eval_run.id)
    raw_criteria = (judge_identity or {}).get("criteria")
    judge_criteria = (
        [str(c) for c in raw_criteria] if isinstance(raw_criteria, list) and raw_criteria else None
    )

    positive_label = config.get("positive_label")
    raw_negatives = config.get("negative_labels")
    negative_labels = (
        [str(v) for v in raw_negatives]
        if isinstance(raw_negatives, list) and raw_negatives
        else None
    )

    task_type = suite.task_type
    if task_type == str(TaskType.TEXT_CLASSIFICATION):
        results = score_classification(
            predictions,
            domain=project.domain,
            tpr_targets=[float(v) for v in config.get("tpr_operating_points", [0.9, 0.95, 0.99])],
            subgroup_field=config.get("subgroup_field"),
            compute_calibration=bool(config.get("compute_calibration", False)),
            positive_label=str(positive_label) if positive_label is not None else None,
            negative_labels=negative_labels,
        )
    elif task_type == str(TaskType.ASR):
        results = score_asr(predictions, turkish=bool(config.get("turkish_normalization", True)))
    elif task_type == str(TaskType.EMBEDDING):
        results = score_embedding(predictions, [int(k) for k in config.get("k_values", [1, 5, 10])])
    elif task_type == str(TaskType.AUDIO_CLASSIFICATION):
        results = score_classification(
            predictions,
            domain=project.domain,
            tpr_targets=[0.9, 0.95, 0.99],
            subgroup_field=config.get("subgroup_field"),
            compute_calibration=False,
            positive_label=str(positive_label) if positive_label is not None else None,
            negative_labels=negative_labels,
        )
    else:
        results = score_llm(predictions, judge_criteria=judge_criteria)

    # Yargicin kimligi puanlarin YANINA konur, onlarin YERINE degil:
    # sayilari backend tahminlerden yeniden hesaplar, konteynerinki onu
    # ezmez. Buraya yalnizca "bunu ne uretti" bilgisi gelir.
    if judge_identity and isinstance(results.get("judge"), dict):
        merged = {**results["judge"], **judge_identity}
        # Ham gozlemler orana CEVRILIR; konteynerin yazdigi liste
        # rapora oldugu gibi girmez. Hesap burada yapilir ki nasil
        # uretildigi kontrol edilebilsin.
        probe = merged.pop("position_probe", None)
        if isinstance(probe, dict):
            position = judge.summarize_position_probe(probe.get("pairs"))
            if position is not None:
                position["criterion"] = probe.get("criterion")
                position["skipped_identical"] = probe.get("skipped_identical")
                merged["position"] = position
        # Kimlik ve gozlemler geldikten sonra hukum YENIDEN verilir:
        # ilk cagri pozisyon takasini ve referans farkini goremiyordu.
        results["judge"] = apply_judge_validity(merged)
        # Hic okunabilir puan yoksa `judge_score` metrigi URETILMEZ; yargic
        # blogu yine de raporda kalir ve nedenini soyler.
        if merged.get("mean") is not None:
            results["judge_score"] = merged["mean"]
        else:
            results.pop("judge_score", None)

    baseline_kind = str(eval_run.baseline_kind or config.get("baseline", "majority"))
    if baseline_kind == "previous_version":
        baseline = await previous_version_baseline(session, eval_run)
    else:
        baseline = compute_baseline(predictions, kind=baseline_kind, task_type=task_type)
    if baseline.get("available") and baseline.get("metrics"):
        deltas = {}
        for key, value in baseline["metrics"].items():
            candidate = results.get(key)
            if isinstance(candidate, int | float):
                deltas[key] = round(float(candidate) - float(value), 6)
        baseline["deltas"] = deltas

    analysis = error_analysis(
        predictions,
        task_type=task_type,
        top_n=int(config.get("error_analysis_top_n", 50)),
    )

    # Gecikme her gorev tipi icin ayni yerden gelir; kalite metrikleriyle
    # birlikte saklanir ki karsilastirma ikisini birden gosterebilsin.
    results["latency"] = latency_metrics(predictions)
    # Olcumun hassasiyeti (yurutucu kosuya yazar): rapor gosterir, terfi kapisi
    # ve onceki versiyon karsilastirmasi ayni hassasiyeti arar.
    precision = (eval_run.target_json or {}).get("precision")
    if isinstance(precision, dict):
        results["precision"] = precision

    # Kanit blogu: her metrigin yaninda nereden geldigi. Bu blok olmadan
    # iki sonuc yan yana konulabiliyor ama AYNI veriyle olculduklari
    # kanitlanamiyordu - `split_hash` ve suite kimligi sonuca hic
    # tasinmiyordu.
    suite_version_value = ev.suite_version(
        task_type=suite.task_type,
        modality=suite.modality,
        dataset_version_id=str(suite.dataset_version_id),
        metric_config=config,
    )
    suite_version_row = (
        await session.execute(
            select(DatasetVersion).where(DatasetVersion.id == suite.dataset_version_id)
        )
    ).scalar_one_or_none()
    # OLCULEN bolum kanit baglamina yazilir. Eskiden kosturucu olmayan bir
    # bolumde sessizce validation'a (yoksa train'e) dusuyordu ve kanit
    # "tam" gorunuyordu; artik kosturucu durur (bkz. evaluate.py) ve
    # baglam hangi bolumun kac satirindan kacinin olculdugunu soyler.
    split_name = eval_split(config)
    results["evidence"] = ev.build(
        results,
        split_hash=suite_version_row.split_hash if suite_version_row else None,
        content_hash=suite_version_row.content_hash if suite_version_row else None,
        dataset_version_id=str(suite.dataset_version_id),
        suite_version_value=suite_version_value,
        row_count=suite_version_row.row_count if suite_version_row else None,
        split=split_name,
        split_row_count=dataset_facts.split_counts(suite_version_row).get(split_name),
        evaluated_count=len(predictions),
    )

    eval_run.results_json = results
    eval_run.baseline_comparison_json = baseline
    eval_run.error_analysis_json = analysis
    eval_run.status = str(EvaluationStatus.COMPLETED)
    eval_run.finished_at = utcnow()

    # Metrik satirlari ile kanit satirlari AYNI anahtar kumesinden
    # uretilir. Iki ayri kosul olsaydi biri digerinden sapar ve kaniti
    # olmayan bir metrik veritabaninda gorunurdu.
    for key in ev.metric_keys(results):
        session.add(EvaluationMetric(eval_run_id=eval_run.id, key=key, value=float(results[key])))
    for name, subgroup in (results.get("subgroups") or {}).items():
        for key, value in subgroup.items():
            if isinstance(value, int | float):
                session.add(
                    EvaluationMetric(
                        eval_run_id=eval_run.id,
                        key=key,
                        value=float(value),
                        subgroup=name,
                    )
                )
    await session.flush()
    log.info("evaluation.scored", eval_run_id=str(eval_run.id), task_type=task_type)
    return results


# Degerlendirme hatti UCTAN UCA su gorev tiplerini kosabilir. Sart cift
# tarafli: kosturucu (`training/evaluation/evaluate.py`) o tip icin bir
# tahmin uretebilmeli VE backend o tahmini puanlayabilmeli.
EVALUABLE_TASK_TYPES = frozenset(
    {
        str(TaskType.TEXT_CLASSIFICATION),
        str(TaskType.ASR),
        str(TaskType.LLM_SFT),
    }
)

# Kosulamayan her tip ve NEDENI. Eskiden `evaluate.py` tanimadigi her tipi
# sessizce `evaluate_llm`'e yolluyordu; sohbet alani olmayan bir veri
# setinde bu `apply_chat_template([])` -> IndexError ile duruyordu.
# Kullanici genel bir "basarisiz oldu" goruyordu. Set olusturma artik
# NEDENIYLE reddeder.
UNSUPPORTED_EVAL_REASONS: dict[str, str] = {
    str(TaskType.LLM_PREFERENCE): (
        "Tercih verisi (prompt/chosen/rejected) tek bir referans yanit vermez; "
        "uretim tabanli puanlama bu veriye uymuyor."
    ),
    str(TaskType.LLM_PRETRAIN): (
        "Ham metinde istem/yanit ayrimi yoktur. Devam egitiminin kalitesi "
        "perplexity ile olculur; bunu egitim kosusunun kendi metrikleri verir."
    ),
    str(TaskType.TOKEN_CLASSIFICATION): (
        "Token basina etiket hizalamasi gerekir; kosturucuda bu yol yok."
    ),
    str(TaskType.IMAGE_CLASSIFICATION): "Goruntu kosturucusu degerlendirme hattinda yok.",
    str(TaskType.TABULAR_CLASSIFICATION): "Tablo kosturucusu degerlendirme hattinda yok.",
    str(TaskType.RERANKING): (
        "Yeniden siralama kalitesi Retrieval sayfasindan olculur (sorgu kumesi + nDCG/MRR)."
    ),
    str(TaskType.EMBEDDING): (
        "Gomme kalitesi Retrieval sayfasindan olculur. Buradaki puanlayicinin "
        "bekledigi tahmin bicimini kosturucu uretmiyor."
    ),
    str(TaskType.AUDIO_CLASSIFICATION): (
        "Puanlayici hazir ama kosturucuda ses siniflandirma yolu yok; "
        "metin alani arayan siniflandirici ses manifestini okuyamaz."
    ),
}


def assert_evaluable(task_type: str) -> None:
    """Bu gorev tipi icin degerlendirme kosulabilir mi? Degilse NEDENINI soyler."""
    if task_type in EVALUABLE_TASK_TYPES:
        return
    reason = UNSUPPORTED_EVAL_REASONS.get(task_type)
    if reason is not None:
        raise ValidationError(
            f"'{task_type}' gorev tipi icin degerlendirme kosulamaz. {reason}",
            code="task_type_not_evaluable",
            detail={
                "task_type": task_type,
                "evaluable": sorted(EVALUABLE_TASK_TYPES),
            },
        )
    # Ne desteklenen ne de bilinen bir tip: `task_type` serbest metindi ve
    # "muz-siniflandirma" gibi bir deger kabul ediliyordu.
    raise ValidationError(
        f"'{task_type}' bilinen bir gorev tipi degil.",
        code="unknown_task_type",
        detail={
            "task_type": task_type,
            "known": sorted(str(t) for t in TaskType),
            "evaluable": sorted(EVALUABLE_TASK_TYPES),
        },
    )


def assert_judge_config(task_type: str, metric_config: dict[str, Any]) -> None:
    """Yargic acikken yapilandirmasi TUTARLI olmali.

    Yargic yalnizca uretken gorevlerde anlamlidir: siniflandirmada zaten
    dogru/yanlis vardir ve rubrikli bir puan ekleme degil GURULTU olur.
    """
    raw = metric_config.get("judge")
    if not isinstance(raw, dict) or not raw.get("enabled"):
        return
    if task_type != str(TaskType.LLM_SFT):
        raise ValidationError(
            f"LLM-as-judge yalnizca '{TaskType.LLM_SFT}' gorevinde kullanilir; "
            f"'{task_type}' icin dogru/yanlis zaten olculuyor.",
            code="judge_task_unsupported",
        )
    if not raw.get("model_ref") and not raw.get("base_model_id"):
        raise ValidationError(
            "LLM-as-judge acik ama yargic modeli secilmedi "
            "(judge.base_model_id veya judge.model_ref).",
            code="judge_model_required",
        )
    # Rubrik ve olcek dogrulamasi tek yerde: `judge.resolve`.
    judge.resolve({**metric_config, "judge": {**raw}}, model_ref="dogrulama")


DEFAULT_EVAL_SPLIT = "test"


def eval_split(metric_config: dict[str, Any] | None) -> str:
    """Setin olctugu bolum; kosturucuya giden deger ile AYNI kaynak."""
    return str((metric_config or {}).get("split") or DEFAULT_EVAL_SPLIT)


async def assert_split_available(
    session: AsyncSession, dataset_version_id: uuid.UUID, metric_config: dict[str, Any]
) -> None:
    """Istenen bolum veri setinde VAR ve BOS DEGIL mi.

    Eskiden kosturucu olmayan bir bolumu (`holdout`) ya da bos bir `test`
    bolumunu SESSIZCE validation'la, o da yoksa TRAIN ile degistiriyordu:
    egitim verisi olculup "test sonucu" diye raporlanabiliyordu. Bolum
    sayilari dogrulama hattindan biliniyorsa hata TIKLAMA ANINDA verilir;
    bilinmiyorsa kosturucu ayni kurali uygular ve kosuyu durdurur.
    """
    from app.models.dataset import DatasetVersion

    version = (
        await session.execute(select(DatasetVersion).where(DatasetVersion.id == dataset_version_id))
    ).scalar_one_or_none()
    counts = dataset_facts.split_counts(version)
    if not counts:
        return
    split = eval_split(metric_config)
    if counts.get(split, 0) > 0:
        return
    available = {name: count for name, count in counts.items() if count > 0}
    listing = ", ".join(f"{name} ({count})" for name, count in sorted(available.items()))
    raise ValidationError(
        f"Veri setinde '{split}' bolumu yok ya da bos. Mevcut bolumler: {listing or 'yok'}. "
        "Degerlendirme baska bir bolume SESSIZCE dusmez; metric_config.split ile mevcut "
        "bir bolumu secin.",
        code="split_not_found",
        detail={"split": split, "available": available},
    )


# Degerlendirme betiginin okudugu calisma ayarlari (training/evaluation/evaluate.py).
RUN_SETTING_FIELDS: tuple[str, ...] = (
    "seed",
    "max_seq_length",
    "per_device_batch_size",
    "max_samples",
    "generation_max_new_tokens",
    "subgroup_field",
)


def run_settings(metric_config: dict[str, Any]) -> dict[str, Any]:
    """Setin calisma ayarlari, varsayilanlarla dolu ve dogrulanmis.

    Gecersiz deger (or. batch 0) set olusturulurken 422 ile reddedilir;
    kosuda betik kendi varsayilanina sessizce dusmez, etkin deger yazilir.
    """
    from pydantic import ValidationError as PydanticValidationError

    from app.templates.evaluation_only import EvaluationOnlyConfig

    given = {key: metric_config[key] for key in RUN_SETTING_FIELDS if key in metric_config}
    try:
        parsed = EvaluationOnlyConfig.model_validate(given)
    except PydanticValidationError as exc:
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first.get("loc", ())) or "metric_config"
        raise ValidationError(
            f"metric_config.{field}: {first.get('msg', 'gecersiz deger')}",
            code="metric_config_invalid",
            detail={"field": field},
        ) from exc
    return parsed.model_dump(include=set(RUN_SETTING_FIELDS))


async def create_suite(
    session: AsyncSession,
    *,
    project_id: uuid.UUID,
    name: str,
    description: str | None,
    task_type: str,
    modality: str,
    dataset_version_id: uuid.UUID,
    metric_config: dict[str, Any],
    is_gold: bool,
    user_id: uuid.UUID,
) -> EvaluationSuite:
    assert_evaluable(task_type)
    # Yargic yapilandirmasi SET OLUSTURULURKEN dogrulanir. Kosu anina
    # birakilirsa kullanici hatayi ancak model yuklendikten sonra gorur.
    assert_judge_config(task_type, metric_config)
    run_settings(metric_config)
    await assert_split_available(session, dataset_version_id, metric_config)
    existing = (
        await session.execute(
            select(EvaluationSuite).where(
                EvaluationSuite.project_id == project_id, EvaluationSuite.name == name
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        raise ConflictError("Bu projede ayni isimde bir set var.", code="suite_name_taken")

    suite = EvaluationSuite(
        project_id=project_id,
        name=name,
        description=description,
        task_type=task_type,
        modality=modality,
        dataset_version_id=dataset_version_id,
        metric_config_json=metric_config,
        is_gold=False,
        created_by_id=user_id,
    )
    session.add(suite)
    await session.flush()
    if is_gold:
        from app.services.registry import set_gold_suite

        await set_gold_suite(session, suite, is_gold=True)
    return suite


# Degerlendirme varsayilani: modelin SUNULDUGU hassasiyet. Oturum (vLLM,
# transformers), birlestirilmis safetensors ve GGUF adaptoru bf16 tabana
# takar; olcum de oyle yapilir. Eskiden CUDA'da taban 4-bit yukleniyordu
# ("egitimle ayni"): QLoRA adaptoru 4-bit tabanda 1,000, sunulan bf16 tabanda
# 0,470 ROUGE-L aldi ve terfi kapisi 1,000'i goruyordu (canli, 2026-10-09).
# Kullanicinin ACIK secimi degistirilmez; bellek yetmezse 4-bit'e dusulur ve
# bu nedeniyle kayda yazilir.
SERVED_QUANTIZATION = "none"
QUANTIZED_FALLBACK = "4bit-nf4"
AUTO_QUANTIZATION = "auto"
# Sunulan hassasiyetle degerlendirilen gorev tipleri (tabani quantize
# yuklenebilen yalnizca LLM yolu; siniflandirma ve ASR zaten tam hassasiyet).
PRECISION_TASKS = frozenset({str(TaskType.LLM_SFT)})
# bf16 agirliklarin ustune uretim payi (KV, aktivasyon) ve CUDA baglami.
EVAL_WEIGHT_OVERHEAD = 1.2
EVAL_RUNTIME_MB = 1024
BF16_BYTES_PER_PARAM = 2


def resolve_precision(
    config: dict[str, Any],
    node: Any | None,
    *,
    task_type: str,
    param_count: int | None = None,
    capacity_mb: int | None = None,
    trained_quantization: str | None = None,
) -> dict[str, Any]:
    """Olcumun hassasiyeti ve nedeni; kosuya (`target_json.precision`) yazilir.

    `reason`: explicit (setin acik secimi), served (sunulan bf16), too_large
    (bf16 bu kartta sigmiyor, 4-bit), no_bitsandbytes, not_applicable.
    """
    base = {"trained_quantization": trained_quantization}
    explicit = config.get("quantization")
    if explicit and explicit != AUTO_QUANTIZATION:
        return {**base, "quantization": str(explicit), "reason": "explicit"}
    if task_type not in PRECISION_TASKS:
        return {**base, "quantization": SERVED_QUANTIZATION, "reason": "not_applicable"}
    if not nodes.supports_bitsandbytes(node):
        return {**base, "quantization": SERVED_QUANTIZATION, "reason": "no_bitsandbytes"}
    required_mb = (
        round(param_count * BF16_BYTES_PER_PARAM / 2**20 * EVAL_WEIGHT_OVERHEAD + EVAL_RUNTIME_MB)
        if param_count
        else None
    )
    if required_mb is not None and capacity_mb and required_mb > capacity_mb:
        return {
            **base,
            "quantization": QUANTIZED_FALLBACK,
            "reason": "too_large",
            "required_mb": required_mb,
            "capacity_mb": capacity_mb,
        }
    return {
        **base,
        "quantization": SERVED_QUANTIZATION,
        "reason": "served",
        "required_mb": required_mb,
        "capacity_mb": capacity_mb,
    }


def measured_precision(run: EvaluationRun, suite: EvaluationSuite | None = None) -> str | None:
    """Kosunun olcum hassasiyeti (`none`, `4bit-nf4`...); bilinmiyorsa None.

    Kayit 2026-10-09'dan once yoktu. O kosular setin acik secimiyle ya da
    (secim yoksa) dugume gore varsayilanla olculurdu; acik secim varsa o
    kullanilmistir, yoksa dugum bilinmeden hassasiyet varsayilamaz.
    """
    precision = (run.results_json or {}).get("precision") or (run.target_json or {}).get(
        "precision"
    )
    if isinstance(precision, dict) and precision.get("quantization"):
        return str(precision["quantization"])
    explicit = (suite.metric_config_json or {}).get("quantization") if suite else None
    if explicit and explicit != AUTO_QUANTIZATION:
        return str(explicit)
    return None


def precision_mismatch(
    suite: EvaluationSuite, candidate: EvaluationRun, other: EvaluationRun
) -> dict[str, str | None] | None:
    """Iki kosu farkli hassasiyetle mi olculdu (LLM yolunda); evet ise ikisi.

    4-bit tabanla olculen QLoRA adaptoru bf16 tabandakinden cok yuksek cikabilir
    (canli: 1,000 / 0,470); ikisini karsilastirmak sunulan modeller hakkinda
    hicbir sey soylemez.
    """
    if suite.task_type not in PRECISION_TASKS:
        return None
    left, right = measured_precision(candidate, suite), measured_precision(other, suite)
    if left == right:
        return None
    return {"candidate": left, "other": right}


async def assert_quantization_runnable(session: AsyncSession, config: dict[str, Any]) -> None:
    """Kullanici bitsandbytes isteyen bir ayari ACIKCA sectiyse ve bu
    makinede kosamayacaksa, kuyruga almak yerine BURADA soylenir.

    Egitim on-ucusu bu kontrolu yapiyordu; degerlendirme yolunda hic yoktu.
    Sonucu: is kuyruga giriyor, model yuklenirken `PackageNotFoundError`
    ile dusuyor ve kullanici genel bir "basarisiz oldu" mesaji goruyordu.
    """
    if not config.get("quantization") or config.get("quantization") == AUTO_QUANTIZATION:
        # Varsayilan zaten dugume gore cozulur; engellenecek bir sey yok.
        return
    fields = nodes.needs_bitsandbytes(config)
    if not fields:
        return
    node = await nodes.current_node(session)
    if nodes.supports_bitsandbytes(node):
        return
    backend = getattr(node, "backend", None) or "bilinmiyor"
    raise ConflictError(
        f"bitsandbytes CUDA cekirdeklerine baglidir; bu makinede '{backend}' "
        f"arka ucu var. Degerlendirme setinin quantization ayarini 'none' yapin.",
        code="bitsandbytes_unavailable",
    )


async def assert_weights_present(session: AsyncSession, version: ModelVersion) -> None:
    """Checkpoint hem BAGLI hem de HALA VAR mi.

    `assert_has_weights` yalnizca baglantinin varligina bakar. Ama
    checkpoint SILINMIS olabilir (disk temizligi, retention politikasi):
    baglanti kalir, nesne gider. O zaman kosu kuyruga alinir, konteyner
    baslar, model indirilemez ve ancak orada durur.

    Canli yasandi: disk temizliginden sonra bir degerlendirme baslatildi,
    checkpoint yoktu ve hata ancak kosturucuda cikti. Kullaniciyi
    bekletmeye gerek yok - silinmis checkpoint TIKLAMA ANINDA gorulebilir.
    """
    assert_has_weights(version)
    checkpoint = (
        await session.execute(
            select(Checkpoint).where(Checkpoint.id == version.source_checkpoint_id)
        )
    ).scalar_one_or_none()
    if checkpoint is None or checkpoint.deleted_at is not None:
        raise ConflictError(
            "Bu versiyonun checkpoint'i silinmis; degerlendirilecek agirlik yok. "
            "Kaynak kosuyu yeniden calistirin.",
            code="checkpoint_deleted",
        )


def assert_has_weights(version: ModelVersion) -> None:
    """Versiyonun olculebilecek AGIRLIKLARI var mi.

    Checkpoint'siz bir versiyon degerlendirilirse kosturucunun indirecegi
    bir sey olmaz. Eski davranis felaketti: `evaluate.py` sessizce TABAN
    MODELE dusuyor ve sonucu ince ayarli modelin sonucuymus gibi
    raporluyordu. Gercekten yasandi - egitim `eval/accuracy 0.5366`
    derken degerlendirme `accuracy 0.0` dedi ve tahminlerin hepsi
    `LABEL_1` cikti; hic egitilmemis bir baslik olculmustu.

    Kosuyu kuyruga almadan, TIKLAMA ANINDA reddetmek dogrudur: yanlis
    bir sayiyi uretip kullaniciya sunmaktansa hicbir sey uretmemek.
    """
    if version.source_checkpoint_id is None:
        raise ConflictError(
            "Bu model versiyonuna bagli bir checkpoint yok; degerlendirilecek "
            "agirlik bulunmuyor. Kaynak kosuda checkpoint uretilmemis olabilir "
            "(egitim bir checkpoint yazmadan bitmis) ya da checkpoint silinmis "
            "olabilir. Kosuyu yeniden calistirin veya checkpoint'i geri alin.",
            code="version_without_checkpoint",
        )


# Degerlendirme kaydinda (`target_json`) yargic oturumunun kimligi.
JUDGE_SESSION_KEY = "judge_session"


async def resolve_judge_session(
    session: AsyncSession,
    suite: EvaluationSuite,
    judge_session_id: uuid.UUID | None,
    *,
    target_session_id: uuid.UUID | None = None,
) -> dict[str, Any] | None:
    """Yargicin calisacagi cikarim oturumu; verilmediyse yargic konteynerde yuklenir.

    Oturum setin yargic modelini sunmali, hazir olmali ve metin uretmeli. Yalnizca
    cikarim icin kataloglanmis yargic (NVFP4 gibi transformers'in bf16 yukleyemedigi
    model) oturumsuz calistirilamaz: konteyner onu yukleyemez ve kosu model
    indirildikten sonra duserdi.
    """
    from app.models.inference import InferenceSession
    from app.services import inference

    found = (suite.metric_config_json or {}).get("judge")
    raw: dict[str, Any] = found if isinstance(found, dict) else {}
    enabled = bool(raw.get("enabled"))
    judge_base: BaseModelCatalog | None = None
    if enabled and raw.get("base_model_id"):
        judge_base = await session.get(BaseModelCatalog, uuid.UUID(str(raw["base_model_id"])))
    if judge_session_id is None:
        tasks = set((judge_base.task_types if judge_base else None) or [])
        if (
            judge_base is not None
            and inference.INFERENCE_ONLY_TASK in tasks
            and not (tasks & inference.CAUSAL_TASKS)
        ):
            raise ValidationError(
                f"Yargic '{judge_base.display_name}' yalnizca bir cikarim oturumunda calisir; "
                "bu modelle hazir bir oturum acip degerlendirmede yargic oturumu olarak secin.",
                code="judge_session_required",
                detail={"judge_model": judge_base.hf_id},
            )
        return None
    if not enabled:
        raise ValidationError(
            "Bu setin yargici kapali; yargic oturumu verilemez.",
            code="judge_session_without_judge",
        )
    if target_session_id is not None and judge_session_id == target_session_id:
        raise ValidationError(
            "Olculen oturum kendi yargici olamaz; yargic icin ayri bir oturum secin.",
            code="judge_session_is_target",
        )
    record = await session.get(InferenceSession, judge_session_id)
    if record is None:
        raise NotFoundError("Yargic oturumu bulunamadi.", code="judge_session_not_found")
    if record.project_id != suite.project_id:
        raise ValidationError(
            "Yargic oturumu ile degerlendirme seti ayni projede olmali.",
            code="judge_session_project_mismatch",
        )
    inference.require_ready(record)
    inference.require_engine(record, pooling=False)
    model_ref = raw.get("model_ref")
    serves_judge = (
        record.base_model_id is not None
        and judge_base is not None
        and record.base_model_id == judge_base.id
    ) or (
        bool(model_ref)
        and record.model_version_id is None
        and (record.source_json or {}).get("base_model_ref") == model_ref
    )
    if not serves_judge:
        raise ValidationError(
            "Yargic oturumu setin yargic modelini sunmuyor; ayni taban modelle acilmis bir "
            "oturum secin.",
            code="judge_session_model_mismatch",
            detail={
                "judge_model": judge_base.hf_id if judge_base else model_ref,
                "session_model": (record.source_json or {}).get("label"),
            },
        )
    return {
        "session_id": str(record.id),
        "name": record.name,
        "engine": record.engine,
        "served_model_name": record.served_model_name,
        "quantization": (record.config_json or {}).get("quantization"),
    }


async def create_evaluation_run(
    session: AsyncSession,
    *,
    suite: EvaluationSuite,
    model_version_id: uuid.UUID | None,
    checkpoint_id: uuid.UUID | None,
    baseline_kind: str,
    user_id: uuid.UUID,
    inference_session_id: uuid.UUID | None = None,
    judge_session_id: uuid.UUID | None = None,
) -> EvaluationRun:
    judge_session = await resolve_judge_session(
        session, suite, judge_session_id, target_session_id=inference_session_id
    )
    run = await _create_target_run(
        session,
        suite=suite,
        model_version_id=model_version_id,
        checkpoint_id=checkpoint_id,
        baseline_kind=baseline_kind,
        user_id=user_id,
        inference_session_id=inference_session_id,
    )
    if judge_session is not None:
        run.target_json = {**(run.target_json or {}), JUDGE_SESSION_KEY: judge_session}
        await session.flush()
    return run


async def _create_target_run(
    session: AsyncSession,
    *,
    suite: EvaluationSuite,
    model_version_id: uuid.UUID | None,
    checkpoint_id: uuid.UUID | None,
    baseline_kind: str,
    user_id: uuid.UUID,
    inference_session_id: uuid.UUID | None,
) -> EvaluationRun:
    if inference_session_id is not None:
        return await _create_session_run(
            session,
            suite=suite,
            inference_session_id=inference_session_id,
            baseline_kind=baseline_kind,
            user_id=user_id,
            other_target=model_version_id is not None or checkpoint_id is not None,
        )
    if model_version_id is None and checkpoint_id is None:
        raise ValidationError(
            "Bir model versiyonu veya checkpoint secmelisiniz.", code="target_required"
        )
    # Mock saglayici gercek bir model yukleyip tahmin uretemez; degerlendirme
    # sonucu uydurulmaz (Bolum 0.2 / 6.6).
    if settings.compute_provider == "mock":
        raise ConflictError(
            "Degerlendirme gercek bir compute saglayici gerektirir. "
            "COMPUTE_PROVIDER=local-docker ile calistirin.",
            code="evaluation_requires_real_runner",
        )

    await assert_quantization_runnable(session, suite.metric_config_json or {})
    # Set bu kontrolden once olusturulmus olabilir; kosu da ayni kurala uyar.
    await assert_split_available(session, suite.dataset_version_id, suite.metric_config_json or {})

    is_mock = False
    if model_version_id is not None:
        version = (
            await session.execute(select(ModelVersion).where(ModelVersion.id == model_version_id))
        ).scalar_one_or_none()
        if version is None:
            raise NotFoundError("Model versiyonu bulunamadi.")
        await assert_weights_present(session, version)
        is_mock = version.is_mock

    run = EvaluationRun(
        suite_id=suite.id,
        project_id=suite.project_id,
        model_version_id=model_version_id,
        checkpoint_id=checkpoint_id,
        status=str(EvaluationStatus.QUEUED),
        baseline_kind=baseline_kind,
        is_mock=is_mock,
        created_by_id=user_id,
    )
    session.add(run)
    await session.flush()
    return run


# Oturum hedefinde yalnizca uretim tabanli gorevler: tahmin, oturumun
# OpenAI uyumlu ucundan gelir.
SESSION_EVALUABLE_TASKS = frozenset({"llm-sft"})


async def _create_session_run(
    session: AsyncSession,
    *,
    suite: EvaluationSuite,
    inference_session_id: uuid.UUID,
    baseline_kind: str,
    user_id: uuid.UUID,
    other_target: bool,
) -> EvaluationRun:
    """Hedefi bir cikarim oturumu olan degerlendirme.

    Tahminler oturumun ucundan uretilir (or. NVFP4 ile BF16'yi ayni sette
    karsilastirmak). Yanit tokenlarinin kaybi (loss) bu yolda OLCULMEZ:
    uc logit vermez. Yargic acikken yerel yargic modeliyle aynen calisir.
    """
    from app.models.inference import InferenceSession
    from app.services import inference

    if other_target:
        raise ValidationError(
            "Oturum hedefiyle birlikte model versiyonu ya da checkpoint verilemez.",
            code="target_ambiguous",
        )
    if suite.task_type not in SESSION_EVALUABLE_TASKS:
        raise ValidationError(
            f"Oturum hedefi yalnizca uretim gorevlerinde olculur "
            f"({', '.join(sorted(SESSION_EVALUABLE_TASKS))}); bu set '{suite.task_type}'.",
            code="session_target_task",
            detail={"task_type": suite.task_type},
        )
    record = await session.get(InferenceSession, inference_session_id)
    if record is None:
        raise NotFoundError("Cikarim oturumu bulunamadi.", code="inference_session_not_found")
    if record.project_id != suite.project_id:
        raise ValidationError(
            "Oturum ile degerlendirme seti ayni projede olmali.", code="target_project_mismatch"
        )
    inference.require_ready(record)
    inference.require_engine(record, pooling=False)
    await assert_split_available(session, suite.dataset_version_id, suite.metric_config_json or {})
    run = EvaluationRun(
        suite_id=suite.id,
        project_id=suite.project_id,
        inference_session_id=record.id,
        target_json={"kind": "inference_session", **inference.snapshot(record)},
        status=str(EvaluationStatus.QUEUED),
        baseline_kind=baseline_kind,
        is_mock=False,
        created_by_id=user_id,
    )
    session.add(run)
    await session.flush()
    return run


def session_target_label(run: EvaluationRun) -> str | None:
    """Oturum hedefli kosunun okunur adi: "oturum adi · model"."""
    target = run.target_json or {}
    if target.get("kind") != "inference_session":
        return None
    label = (target.get("source") or {}).get("label")
    return f"{target.get('name')} · {label}" if label else str(target.get("name"))


async def list_runs(
    session: AsyncSession,
    *,
    project_id: uuid.UUID | None,
    suite_id: uuid.UUID | None,
    model_version_id: uuid.UUID | None,
    limit: int,
    offset: int,
    project_ids: list[uuid.UUID] | None = None,
) -> tuple[list[EvaluationRun], int]:
    stmt = select(EvaluationRun)
    count_stmt = select(func.count(EvaluationRun.id))
    # Erisim kapsami (None = daraltma yok, yalnizca yonetici).
    if project_ids is not None:
        stmt = stmt.where(EvaluationRun.project_id.in_(project_ids))
        count_stmt = count_stmt.where(EvaluationRun.project_id.in_(project_ids))
    for column, value in (
        (EvaluationRun.project_id, project_id),
        (EvaluationRun.suite_id, suite_id),
        (EvaluationRun.model_version_id, model_version_id),
    ):
        if value is not None:
            stmt = stmt.where(column == value)
            count_stmt = count_stmt.where(column == value)
    total = int((await session.execute(count_stmt)).scalar_one())
    rows = (
        await session.execute(
            stmt.order_by(EvaluationRun.created_at.desc()).limit(limit).offset(offset)
        )
    ).scalars()
    return list(rows), total


async def model_name_for_version(session: AsyncSession, version_id: uuid.UUID) -> str | None:
    version = (
        await session.execute(select(ModelVersion).where(ModelVersion.id == version_id))
    ).scalar_one_or_none()
    if version is None:
        return None
    model = (
        await session.execute(
            select(FineTunedModel).where(FineTunedModel.id == version.fine_tuned_model_id)
        )
    ).scalar_one()
    return f"{model.name} v{version.version_no}"


# --- Set silme ---------------------------------------------------------------

ACTIVE_RUN_STATUSES = (str(EvaluationStatus.QUEUED), str(EvaluationStatus.RUNNING))


async def suite_run_counts(
    session: AsyncSession, suite_ids: Sequence[uuid.UUID]
) -> dict[uuid.UUID, int]:
    if not suite_ids:
        return {}
    rows = await session.execute(
        select(EvaluationRun.suite_id, func.count(EvaluationRun.id))
        .where(EvaluationRun.suite_id.in_(list(suite_ids)))
        .group_by(EvaluationRun.suite_id)
    )
    return {suite_id: int(count) for suite_id, count in rows.all()}


async def delete_suite(session: AsyncSession, suite: EvaluationSuite) -> dict[str, int]:
    """Seti, kosularini, metriklerini ve kosu dosyalarini KALICI siler.

    - Gold set silinmez: terfi kapisi ona bakar; once gold isareti kaldirilir
      (ya da baska bir set gold yapilir). Sessizce silmek kapiyi kapatirdi.
    - Kuyrukta/kosan degerlendirmesi olan set silinmez (konteyner yazarken
      kaydi silmek yarim dosya ve yetim is birakir).
    - Kosularin tahmin ve yargic dosyalari (`evaluations/<kosu>/`) silinir.
      Etiketleme projeleri kaynak kosuya isaretci tutar; o isaretci bosalir.
    - Setin veri seti versiyonu SILINMEZ (veri seti ayri silinir; artik
      bu sete bagli olmadigi icin silinebilir).
    """
    if suite.is_gold:
        raise ConflictError(
            "Gold set silinemez: terfi kapisi bu sete bakiyor. Once gold isaretini "
            "kaldirin ya da baska bir seti gold yapin.",
            code="suite_is_gold",
        )
    runs = list(
        (
            await session.execute(select(EvaluationRun).where(EvaluationRun.suite_id == suite.id))
        ).scalars()
    )
    active = [run for run in runs if run.status in ACTIVE_RUN_STATUSES]
    if active:
        raise ConflictError(
            f"Bu setle kuyrukta ya da calisan {len(active)} degerlendirme var; bitmesini "
            "bekleyin ya da iptal edin.",
            code="suite_runs_active",
            detail={"active_runs": len(active)},
        )
    removed_objects = 0
    for run in runs:
        removed_objects += await storage.delete_prefix(
            settings.s3_bucket_artifacts, f"evaluations/{run.id}/"
        )
    # Kosular ve metrikler veritabaninda kaskadla gider (ON DELETE CASCADE).
    await session.delete(suite)
    await session.flush()
    return {"runs_deleted": len(runs), "objects_deleted": removed_objects}
