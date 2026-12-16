"""Kanit satiri sozlesmesi.

Bu testlerin isi, bir sayinin yaninda durmasi gereken bilginin
GERCEKTEN durdugunu gostermek. Kanit satiri sessizce eksik kalirsa
hicbir sey bozulmaz - sadece platform, savunamayacagi bir sayi sunmus
olur. Sessiz bozulmalar ancak testle gorunur.
"""

from __future__ import annotations

import random
from typing import Any

import pytest
from app.services import evaluation as e
from app.services import evidence as ev
from app.services import uncertainty as unc

LABELS = ["spam", "ham"]


def _classification(n: int = 120) -> list[dict[str, Any]]:
    rng = random.Random(7)
    rows = []
    for _ in range(n):
        truth = rng.choice(LABELS)
        spam = rng.random()
        rows.append(
            {
                "y_true": truth,
                "y_pred": truth if rng.random() < 0.85 else rng.choice(LABELS),
                "y_score": spam,
                "y_score_label": "spam",
                # Hangi olasiligin hangi sinifa ait oldugu kosturucunun
                # yazdigi bicimde (bkz. evaluate.py).
                "probabilities": [round(1 - spam, 6), round(spam, 6)],
                "probability_labels": ["ham", "spam"],
                "processing_seconds": rng.uniform(0.01, 0.2),
            }
        )
    return rows


def _llm(n: int = 60) -> list[dict[str, Any]]:
    rng = random.Random(11)
    return [
        {
            "loss": rng.uniform(0.5, 2.0),
            "loss_scope": "completion",
            "y_true": "cevap bir iki",
            "y_pred": "cevap bir" if i % 3 else "cevap bir iki",
            # Her yedinci ornek puanlanamaz: yargic okunabilir bir sayi
            # uretmemis sayilir.
            "judge_score": rng.choice([3, 4, 5]) if i % 7 else None,
        }
        for i in range(n)
    ]


def _asr(n: int = 50) -> list[dict[str, Any]]:
    return [
        {
            "y_true": "bir iki uc",
            "y_pred": "bir iki" if i % 4 else "bir iki uc",
            "duration": 2.0,
            "processing_seconds": 0.3,
        }
        for i in range(n)
    ]


def _embedding(n: int = 80) -> list[dict[str, Any]]:
    rng = random.Random(3)
    return [{"relevance": [1 if rng.random() < 0.4 else 0 for _ in range(10)]} for _ in range(n)]


def _build(results: dict[str, Any]) -> dict[str, Any]:
    return ev.build(
        results,
        split_hash="split-hash",
        content_hash="content-hash",
        dataset_version_id="dataset-version",
        suite_version_value="sv1-abcdef012345",
        row_count=100,
    )


ALL_SCORERS = {
    "text_classification": lambda: e.score_classification(
        _classification(),
        domain="general",
        tpr_targets=[0.9],
        subgroup_field=None,
        compute_calibration=True,
    ),
    "llm": lambda: e.score_llm(_llm()),
    "asr": lambda: e.score_asr(_asr()),
    "embedding": lambda: e.score_embedding(_embedding(), [1, 5, 10]),
}


@pytest.mark.parametrize("task_type", sorted(ALL_SCORERS))
def test_every_metric_the_platform_produces_has_a_complete_evidence_line(task_type: str) -> None:
    """Uretilen her metrik sekiz alanin hepsini tasimali.

    Bu, yeni metrik eklendiginde kendiliginden dusen testtir: paydasi
    tanimlanmamis bir sayi eklenirse satir eksik kalir ve burasi soyler.
    """
    results = ALL_SCORERS[task_type]()
    block = _build(results)
    assert block["lines"], f"{task_type}: hic metrik uretilmedi"
    assert block["complete"], f"{task_type}: kaniti eksik metrikler var -> " + ", ".join(
        f"{key} ({block['lines'][key]['missing']})" for key in block["incomplete_keys"]
    )


@pytest.mark.parametrize("task_type", sorted(ALL_SCORERS))
def test_every_metric_carries_a_confidence_interval(task_type: str) -> None:
    """Aralik olmadan sunulan sayi, olculdugundan kesin gorunur.

    Dort gorev tipinin ucunde aralik vardi; gomme yolunda HIC yoktu ve
    fark edilmemisti. `recall@5` tek bir ondalik sayi olarak duruyordu.
    """
    block = _build(ALL_SCORERS[task_type]())
    without = [key for key, line in block["lines"].items() if not line["ci"]]
    assert not without, f"{task_type}: araliksiz metrikler {without}"


def test_the_judge_score_counts_only_the_answers_it_could_read() -> None:
    """Yargic ortalamasinin n'i TOPLAM ornek degildir.

    Okunamayan cevaplar ortalamaya girmez. Toplam ornek sayisi
    yazilsaydi, 60 ornekten 51'ini kapsayan bir ortalama 60 orneklik
    gibi sunulmus olurdu.
    """
    results = e.score_llm(_llm())
    line = _build(results)["lines"]["judge_score"]
    assert line["sample_count"] == results["judge"]["scored_count"]
    assert line["sample_count"] < results["support"]


def test_a_metric_without_a_denominator_is_reported_as_missing_not_hidden() -> None:
    """Tanimlanmamis metrik SESSIZCE kaybolmaz.

    Bu depoda tekrar eden hata sinifi, elle tutulan bir eslemenin
    temsil ettigi seyden sapmasidir. Burada sapma bir gorunmezlik degil,
    arayuzde "eksik kanit" olur.
    """
    results = {"gelecekte_eklenen_metrik": 0.5, "support": 10}
    block = _build(results)
    line = block["lines"]["gelecekte_eklenen_metrik"]
    assert not block["complete"]
    assert block["incomplete_keys"] == ["gelecekte_eklenen_metrik"]
    assert {"unit", "denominator", "ci", "ci_method", "source"} <= set(line["missing"])


def test_the_denominator_carries_a_stable_code_for_the_interface() -> None:
    """Payda ASCII Turkce bir cumledir; arayuz aciklamayi koddan kurar.

    Kod kanit sozlesmesinin (EVIDENCE_FIELDS) parcasi degildir: eksikligi
    satiri "eksik kanit" yapmaz.
    """
    block = _build({"accuracy": 0.9, "recall@5": 0.4, "yeni_metrik": 0.1, "support": 10})
    assert block["lines"]["accuracy"]["denominator_code"] == "accuracy"
    assert block["lines"]["recall@5"]["denominator_code"] == "recall_at_k"
    assert block["lines"]["yeni_metrik"]["denominator_code"] is None
    assert "denominator_code" not in ev.EVIDENCE_FIELDS


def test_bookkeeping_numbers_are_not_presented_as_metrics() -> None:
    """`support` bir olcum degil, kac ornege bakildigidir."""
    results = {"accuracy": 0.9, "support": 100, "error_count": 10}
    assert ev.metric_keys(results) == ["accuracy"]


def test_the_suite_version_changes_when_the_measurement_changes() -> None:
    """Ayni surum = karsilastirilabilir sonuc.

    Parmak izi icerikten hesaplanir; elle artirilan bir sayi olsaydi
    biri onu artirmayi unuttugunda iki FARKLI olcum ayni surumu tasir ve
    karsilastirilabilir sanilirdi.
    """
    base = {
        "task_type": "text_classification",
        "modality": "text",
        "dataset_version_id": "dv-1",
        "metric_config": {"tpr_operating_points": [0.9]},
    }
    same = ev.suite_version(**base)  # type: ignore[arg-type]
    assert same == ev.suite_version(**base)  # type: ignore[arg-type]
    for changed in (
        {**base, "dataset_version_id": "dv-2"},
        {**base, "metric_config": {"tpr_operating_points": [0.95]}},
        {**base, "task_type": "asr"},
    ):
        assert ev.suite_version(**changed) != same, changed  # type: ignore[arg-type]


def test_completeness_is_derived_from_the_field_list_not_hand_written() -> None:
    """Sozlesmeye alan eklenince tamlik kendiliginden siklasmali.

    Tamlik elle yazilmis bir kosul olsaydi, yeni alan eklendiginde eski
    satirlar TAM gorunmeye devam ederdi.
    """
    results = e.score_llm(_llm())
    block = _build(results)
    line = block["lines"]["eval_loss"]
    assert line["complete"]
    for field in ev.EVIDENCE_FIELDS:
        assert field in line, f"{field} kanit satirinda yok"
        assert line[field] is not None, f"{field} tam sayilan satirda bos"


def test_the_same_key_set_feeds_the_metric_rows_and_the_evidence_lines() -> None:
    """Iki liste tek kaynaktan gelmeli.

    Ayri kosullar olsaydi veritabaninda kaniti olmayan bir metrik
    satiri olusabilirdi.
    """
    results = e.score_classification(
        _classification(),
        domain="general",
        tpr_targets=[0.9],
        subgroup_field=None,
        compute_calibration=True,
    )
    block = _build(results)
    assert set(block["lines"]) == set(ev.metric_keys(results))


def test_a_single_computation_is_not_repeated_once_per_metric() -> None:
    """`asr_metrics` dort metrigi TEK cagrida uretir.

    Her metrik icin ayri bir fonksiyon verilseydi ayni hesap yeniden
    orneklem BASINA dort kez kosardi. Olculdu: 200 sozcelik bir
    degerlendirmede ayri cagrilar 80 saniye, tek gecis 20 saniye.

    Bu test o kazanci korur - yavaslama sessizdir ve kimse fark etmez.
    """
    from unittest.mock import patch

    from app.services import metrics_compute as mc

    calls = 0
    original = mc.asr_metrics

    def counting(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    with patch.object(mc, "asr_metrics", counting):
        e.score_asr(_asr(20))

    # 1 (gercek olcum) + yeniden orneklem sayisi. Metrik basina ayri
    # cagri olsaydi dort kati olurdu.
    ceiling = 1 + unc.DEFAULT_RESAMPLES
    assert calls <= ceiling, (
        f"asr_metrics {calls} kez cagrildi, en fazla {ceiling} olmali; "
        "tek gecis bozulmus (metrik basina yeniden hesaplaniyor)"
    )


def test_the_perplexity_interval_method_is_language_neutral() -> None:
    """Aralik yontemi arayuzde gosterilir; eskiden "eval_loss araliginin exp'i"
    Ingilizce arayuzde Turkce gorunuyordu. Arayuz `exp(<anahtar>)`i cevirir."""
    results = e.score_llm(_llm())
    methods = results["confidence"]["methods"]
    perplexity_key = next(key for key in methods if key.startswith("perplexity"))
    loss_key = perplexity_key.replace("perplexity", "eval_loss")
    assert methods[perplexity_key] == f"exp({loss_key})"
    line = results.get("evidence", {}).get("lines", {}).get(perplexity_key)
    if line is not None:
        assert line["ci_method"] == methods[perplexity_key]
