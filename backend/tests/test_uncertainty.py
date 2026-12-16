"""Olcum belirsizliginin raporlanmasi.

Gercek sikayet: platform `accuracy: 0.882353, support: 51` yaziyordu.
51 ornekte bu degerin %95 araligi [0.766, 0.945] - alti ondalik basamakla
yazilan bir sayinin belirsizligi +-8.9 puandi.

Daha agiri promote kapisiydi: iki modeli bu sayilarla karsilastirip
"iyi" diyordu. 51 ornekte 0.85 ile 0.90 ayirt EDILEMEZ.
"""

from __future__ import annotations

import pytest
from app.services import uncertainty as unc

# --- Wilson araligi ----------------------------------------------------


def test_reported_accuracy_carries_nine_points_of_uncertainty() -> None:
    """Sikayetin kendisi: 51 ornekte 0.882 ne kadar kesin?"""
    low, high = unc.wilson_interval(45, 51)  # 45/51 = 0.882
    assert low == pytest.approx(0.766, abs=0.01)
    assert high == pytest.approx(0.945, abs=0.01)
    half_width = (high - low) / 2
    assert half_width > 0.08, "51 ornekte aralik dar cikamaz"


def test_interval_narrows_as_samples_grow() -> None:
    """Daha cok ornek -> daha dar aralik. Beklenen temel davranis."""
    widths = []
    for n in (50, 200, 1000, 5000):
        low, high = unc.wilson_interval(int(0.88 * n), n)
        widths.append(high - low)
    assert widths == sorted(widths, reverse=True)


def test_interval_stays_inside_zero_one() -> None:
    """Wald araligi p=1'de [1,1] verir ve p=0.99'da 1'i asar; Wilson asmaz."""
    for successes, total in ((10, 10), (0, 10), (99, 100)):
        low, high = unc.wilson_interval(successes, total)
        assert 0.0 <= low <= high <= 1.0


def test_perfect_score_still_has_uncertainty() -> None:
    """10/10 dogru, gercek dogruluk 1.0 DEMEK DEGILDIR."""
    low, high = unc.wilson_interval(10, 10)
    assert low < 0.8, "kusursuz skorda bile alt sinir 1.0 olamaz"
    assert high == 1.0


def test_empty_sample_returns_zero_width() -> None:
    assert unc.wilson_interval(0, 0) == (0.0, 0.0)


# --- Bootstrap ---------------------------------------------------------


def test_bootstrap_brackets_the_point_estimate() -> None:
    items = [{"v": 1.0}] * 80 + [{"v": 0.0}] * 20  # ortalama 0.8
    interval = unc.bootstrap_ci(items, lambda sample: sum(i["v"] for i in sample) / len(sample))
    assert interval is not None
    assert interval[0] < 0.8 < interval[1]


def test_bootstrap_is_deterministic() -> None:
    """Ayni tahminler ayni araligi vermeli.

    Aksi halde iki kez bakilan bir rapor iki farkli sayi gosterir ve
    guven vermez.
    """
    items = [{"v": float(i % 3)} for i in range(120)]
    metric = lambda sample: sum(i["v"] for i in sample) / len(sample)  # noqa: E731
    assert unc.bootstrap_ci(items, metric) == unc.bootstrap_ci(items, metric)


def test_bootstrap_refuses_tiny_samples() -> None:
    """Tek ornekten aralik uretmek anlamsizdir; None doner."""
    assert unc.bootstrap_ci([{"v": 1.0}], lambda s: s[0]["v"]) is None


def test_bootstrap_returns_none_when_metric_is_undefined() -> None:
    """Metrik orneklerin cogunda tanimsizsa aralik UYDURULMAZ."""
    items = [{"v": 1.0}] * 10
    assert unc.bootstrap_ci(items, lambda _s: None) is None


# --- Ayirt edilebilirlik -----------------------------------------------


def test_fifty_samples_cannot_separate_five_points() -> None:
    """Sikayetin ikinci yarisi: kapi gurultuyu karsilastiriyordu.

    51 ornekte %80 gucle ayirt edilebilen en kucuk fark ~0.20'dir - yani
    yaklasik YIRMI PUAN. Bu gold set'te 0.85 ile 0.90 arasindaki fark
    olculemez.
    """
    detectable = unc.minimum_detectable_difference(51)
    assert detectable is not None
    assert detectable > 0.15, "51 ornekte ayirt esigi yirmi puan civarindadir"


def test_eight_hundred_samples_can() -> None:
    """Bes puanlik bir farki %80 gucle ayirt etmek ~800 ornek ister.

    Not: yalnizca ISTATISTIKSEL ANLAMLILIK arayan (guc gozetmeyen) bir
    hesap ~500 der. Buradaki esik daha katidir cunku "farki gercekten
    yakalama olasiligi" da sarttir.
    """
    assert unc.minimum_detectable_difference(800) <= 0.05
    assert unc.minimum_detectable_difference(500) > 0.05


def test_detectable_difference_shrinks_with_samples() -> None:
    values = [unc.minimum_detectable_difference(n) for n in (100, 500, 2000)]
    assert all(v is not None for v in values)
    assert values == sorted(values, reverse=True)  # type: ignore[type-var]


# --- Ozet ve bicimleme -------------------------------------------------


def test_summary_flags_small_gold_sets() -> None:
    summary = unc.summarize(sample_count=51, intervals={"accuracy": (0.77, 0.95)})
    assert summary["underpowered"] is True
    assert summary["minimum_detectable_difference"] > 0.05


def test_summary_does_not_flag_large_gold_sets() -> None:
    assert unc.summarize(sample_count=2000, intervals={})["underpowered"] is False


def test_summary_drops_missing_intervals() -> None:
    """Hesaplanamayan aralik rapora BOS olarak girmez."""
    summary = unc.summarize(sample_count=100, intervals={"a": (0.1, 0.2), "b": None})
    assert set(summary["intervals"]) == {"a"}
