"""Kanit satiri: bir sayinin yaninda durmasi gereken her sey.

Neden bu modul var
------------------
Platform dogru sayilar uretiyordu ama sayinin BAGLAMI dagilmisti. Canli
bir degerlendirmede olculdu: `rouge_l`, `eval_loss`, `perplexity`,
`exact_match`, `judge_score` vardi; guven araligi blogu da vardi. Ama
sonucun icinde `split_hash` ve suite kimligi YOKTU.

Sonuc su: iki degerlendirmeyi yan yana koydugunuzda ayni veriyle
olculdukleri KANITLANAMIYORDU. "Bu model oncekinden iyi" cumlesi
kurulabiliyor, arkasi doldurulamiyordu.

Kanit satiri bunu tek bir sozlesmeye baglar. Her metrik su alanlari
tasir:

    deger | n | birim | payda | CI yontemi | CI araligi |
    split hash | suite surumu | kaynak (olculdu / turetildi)

Biri eksikse satir EKSIK isaretlenir ve arayuz "eksik kanit" gosterir.
Eksigi gizlemek, olculmemis bir sayiyi olculmus gibi sunmakla ayni
seydir.

Iki alan neden ayri: `n` ile `payda`
------------------------------------
`n` yeniden orneklenen/sayilan birim sayisidir; `payda` metrigin KENDI
oranidir. WER'de ikisi farklidir: n sozce sayisi, payda referans kelime
sayisidir. `judge_score`'da n toplam ornek DEGIL, puanlanabilen ornek
sayisidir - yargic okunamayan cevaplar uretmisse ortalama yalnizca
ayristirilabilen azinligi temsil eder ve bunun gorunmesi gerekir.

Yeni bir metrik eklendiginde
----------------------------
Tablo eksik kalirsa metrik SESSIZCE kaybolmaz: paydasi bilinmeyen her
sayi eksik kanitli bir satir uretir ve arayuzde isaretlenir. Bu bilincli
bir secimdir - bu depoda tekrar eden hata sinifi, elle tutulan bir
eslemenin semadan sapmasidir. Burada sapma GORUNUR olur.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

# Kanit satirinin sozlesmesi. Tamlik bu demetten hesaplanir: buraya bir
# alan eklenince tum eksik satirlar kendiliginden eksik isaretlenir.
EVIDENCE_FIELDS = (
    "value",
    "sample_count",
    "unit",
    "denominator",
    "ci_method",
    "ci",
    "split_hash",
    "suite_version",
    "source",
)

SOURCE_MEASURED = "measured"
SOURCE_DERIVED = "derived"
SOURCE_ESTIMATED = "estimated"

# Olcum degil, olcumun KENDISINI tarif eden alanlar. Bunlar metrik
# sayilmaz: model hakkinda bir sey soylemezler, kac ornege bakildigini
# soylerler.
BOOKKEEPING_KEYS = frozenset(
    {
        "support",
        "sample_count",
        "error_count",
        "scored_count",
        "unscored_count",
    }
)


@dataclass(frozen=True, slots=True)
class MetricSpec:
    """Bir metrigin ne oldugu: neyi sayar, neye boler, nereden gelir."""

    unit: str
    denominator: str
    source: str = SOURCE_MEASURED
    # `n` hangi alandan okunur. Noktali yol; varsayilan toplam ornek.
    n_from: str = "support"


_ORNEK = "ornek"
_SOZCE = "sozce"
_SORGU = "sorgu"

METRIC_SPECS: dict[str, MetricSpec] = {
    # --- Siniflandirma ---
    "accuracy": MetricSpec(_ORNEK, "dogru tahmin / toplam ornek"),
    "f1_micro": MetricSpec(
        _ORNEK, "2TP / (2TP + FP + FN), siniflar uzerinden (etiket disi tahmin yoksa = accuracy)"
    ),
    "f1_macro": MetricSpec(_ORNEK, "sinif basina F1'in duz ortalamasi"),
    "f1_weighted": MetricSpec(_ORNEK, "sinif basina F1'in destek agirlikli ortalamasi"),
    "pr_auc": MetricSpec(_ORNEK, "precision-recall egrisi altinda kalan alan"),
    "roc_auc": MetricSpec(_ORNEK, "ROC egrisi altinda kalan alan"),
    "brier_score": MetricSpec(_ORNEK, "(olasilik - sonuc)^2 toplami / toplam ornek"),
    "expected_calibration_error": MetricSpec(
        _ORNEK, "bin basina |guven - dogruluk| farkinin agirlikli ortalamasi"
    ),
    # --- Uretim / LLM ---
    "eval_loss": MetricSpec(
        _ORNEK, "ornek basina yanit-token kaybinin ortalamasi (istem tokenlari maskeli)"
    ),
    "perplexity": MetricSpec(_ORNEK, "exp(eval_loss)", source=SOURCE_DERIVED),
    # Eski kosturucunun kaybi: istem DAHIL tum dizi. Egitimdeki eval/loss
    # ile karsilastirilamaz; bu yuzden ayni adi TASIMAZ.
    "eval_loss_full_sequence": MetricSpec(
        _ORNEK, "ornek basina tum dizi (istem dahil) kaybinin ortalamasi"
    ),
    "perplexity_full_sequence": MetricSpec(
        _ORNEK, "exp(eval_loss_full_sequence)", source=SOURCE_DERIVED
    ),
    "exact_match": MetricSpec(_ORNEK, "birebir eslesen yanit / toplam ornek"),
    "rouge_l": MetricSpec(_ORNEK, "ornek basina ROUGE-L F1'in ortalamasi"),
    "exact_match_normalized": MetricSpec(
        _ORNEK, "normalize metinde birebir eslesen yanit / toplam ornek"
    ),
    "rouge_l_normalized": MetricSpec(
        _ORNEK, "normalize metinde ornek basina ROUGE-L F1'in ortalamasi"
    ),
    # Yargic puani TOPLAM ornege degil, PUANLANABILEN ornege boluner.
    # Okunamayan cevaplar ortalamaya girmez; n bunu gostermelidir.
    "judge_score": MetricSpec(
        "puanlanan ornek",
        "rubrik puanlarinin ortalamasi",
        n_from="judge.scored_count",
    ),
    # --- ASR ---
    "wer_raw": MetricSpec(_SOZCE, "duzenleme mesafesi / referans kelime sayisi"),
    "wer_normalized": MetricSpec(
        _SOZCE, "duzenleme mesafesi / referans kelime sayisi (normalize metin)"
    ),
    "cer_raw": MetricSpec(_SOZCE, "duzenleme mesafesi / referans karakter sayisi"),
    "cer_normalized": MetricSpec(
        _SOZCE, "duzenleme mesafesi / referans karakter sayisi (normalize metin)"
    ),
    "rtf": MetricSpec(_SOZCE, "toplam isleme suresi / toplam ses suresi"),
    # --- Getirme / gomme ---
    "mrr": MetricSpec(
        _SORGU, "ilk ilgili sonucun sira sayisinin tersi, sorgular uzerinde ortalama"
    ),
}

# `recall@5`, `ndcg@10` gibi k'ya bagli anahtarlar. Tam eslesme
# tablosuna yazilamaz cunku k kullanici tarafindan secilir.
PREFIX_SPECS: tuple[tuple[str, MetricSpec], ...] = (
    (
        "recall@",
        MetricSpec(
            _SORGU, "ilk k icinde getirilen ilgili / toplam ilgili, sorgular uzerinde ortalama"
        ),
    ),
    (
        "hit_rate@",
        MetricSpec(_SORGU, "ilk k icinde en az bir ilgili sonuc bulunan sorgu / toplam sorgu"),
    ),
    (
        "ndcg@",
        MetricSpec(
            _SORGU, "DCG@k / ideal DCG@k (ideal: toplam ilgili sayisindan), sorgular uzerinde"
        ),
    ),
)


def spec_for(key: str) -> MetricSpec | None:
    spec = METRIC_SPECS.get(key)
    if spec is not None:
        return spec
    for prefix, prefix_spec in PREFIX_SPECS:
        if key.startswith(prefix):
            return prefix_spec
    return None


def spec_code(key: str) -> str | None:
    """Metrik tanimini (payda aciklamasini) adlandiran kararli kod.

    `denominator` ASCII Turkce bir cumledir; arayuz aciklamayi bu koddan
    kendi dilinde kurar. Tam eslesmede kod metrik anahtaridir; k'ya bagli
    anahtarlarda (`recall@5`) onek + `_at_k` (`recall_at_k`).
    """
    if key in METRIC_SPECS:
        return key
    for prefix, _spec in PREFIX_SPECS:
        if key.startswith(prefix):
            return f"{prefix.rstrip('@')}_at_k"
    return None


def metric_keys(results: dict[str, Any]) -> list[str]:
    """Rapordaki METRIK anahtarlari.

    Kanit satirlarinin ve veritabanina yazilan `EvaluationMetric`
    satirlarinin kaynagi ayni olmali; aksi halde biri digerinden sapar ve
    arayuzde kaniti olmayan bir metrik gorunur.
    """
    return [
        key
        for key, value in results.items()
        if isinstance(value, int | float)
        and not isinstance(value, bool)
        and key not in BOOKKEEPING_KEYS
    ]


def _read_path(results: dict[str, Any], path: str) -> Any:
    node: Any = results
    for part in path.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


SUITE_FINGERPRINT_PREFIX = "sv1"


def suite_version(
    *,
    task_type: str,
    modality: str,
    dataset_version_id: str | None,
    metric_config: dict[str, Any] | None,
) -> str:
    """Suite'in KIMLIGI: ayni surum, karsilastirilabilir sonuc demektir.

    Elle artirilan bir surum numarasi degil, icerikten hesaplanan bir
    parmak izidir. Nedeni bu depoda tekrarlanan hata sinifi: elle tutulan
    bir alan, temsil ettigi seyden sapar. Biri gold set'in metrik
    yapilandirmasini degistirip surumu artirmayi unutursa, iki farkli
    olcum ayni surumu tasir ve karsilastirilabilir SANILIR.

    Parmak izi degisirse sonuclar karsilastirilamaz; bu, bir kusur degil
    dogru cevaptir.
    """
    payload = json.dumps(
        {
            "task_type": task_type,
            "modality": modality,
            "dataset_version_id": dataset_version_id,
            "metric_config": metric_config or {},
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"{SUITE_FINGERPRINT_PREFIX}-{digest}"


def build_line(
    key: str,
    value: float,
    *,
    results: dict[str, Any],
    split_hash: str | None,
    suite_version_value: str | None,
) -> dict[str, Any]:
    """Tek bir metrigin kanit satiri."""
    spec = spec_for(key)
    confidence = results.get("confidence")
    confidence = confidence if isinstance(confidence, dict) else {}
    intervals = confidence.get("intervals") or {}
    methods = confidence.get("methods") or {}
    interval = intervals.get(key)

    sample_count: int | None = None
    if spec is not None:
        raw_n = _read_path(results, spec.n_from)
        if isinstance(raw_n, int) and not isinstance(raw_n, bool):
            sample_count = raw_n
    if sample_count is None:
        fallback = results.get("support") or results.get("sample_count")
        if isinstance(fallback, int) and not isinstance(fallback, bool):
            sample_count = fallback

    line: dict[str, Any] = {
        "key": key,
        "value": float(value),
        "sample_count": sample_count,
        "unit": spec.unit if spec else None,
        "denominator": spec.denominator if spec else None,
        # `denominator`in makine okunur karsiligi; kanit sozlesmesinin
        # (EVIDENCE_FIELDS) parcasi degildir, tamligi etkilemez.
        "denominator_code": spec_code(key) if spec else None,
        "ci_method": methods.get(key) if interval else None,
        "ci": list(interval) if interval else None,
        "split_hash": split_hash,
        "suite_version": suite_version_value,
        "source": spec.source if spec else None,
        "level": confidence.get("level") if interval else None,
    }
    line["missing"] = [field for field in EVIDENCE_FIELDS if line.get(field) in (None, [])]
    line["complete"] = not line["missing"]
    return line


def build(
    results: dict[str, Any],
    *,
    split_hash: str | None,
    content_hash: str | None,
    dataset_version_id: str | None,
    suite_version_value: str | None,
    row_count: int | None = None,
    split: str | None = None,
    split_row_count: int | None = None,
    evaluated_count: int | None = None,
) -> dict[str, Any]:
    """Raporun tamamina ait kanit blogu.

    `results["evidence"]` olarak saklanir; arayuz ve disa aktarim ayni
    blogu okur. `split`: OLCULEN bolumun adi; `split_row_count` o bolumun
    satir sayisi, `evaluated_count` olculen ornek sayisi (max_samples ile
    kisaltilmis olabilir).
    """
    lines = {
        key: build_line(
            key,
            float(results[key]),
            results=results,
            split_hash=split_hash,
            suite_version_value=suite_version_value,
        )
        for key in metric_keys(results)
    }
    incomplete = sorted(key for key, line in lines.items() if not line["complete"])
    return {
        "schema": "evidence/1",
        "context": {
            "suite_version": suite_version_value,
            "split_hash": split_hash,
            "content_hash": content_hash,
            "dataset_version_id": dataset_version_id,
            "row_count": row_count,
            "split": split,
            "split_row_count": split_row_count,
            "evaluated_count": evaluated_count,
        },
        "lines": lines,
        "complete": not incomplete,
        "incomplete_keys": incomplete,
    }
