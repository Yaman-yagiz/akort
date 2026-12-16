"""Yap/satin al: tek kosunun fiyati degil, tekrarlayan hacmin karari.

Belgede olculen gercek: 6 saatlik bir egitimin elektrigi 14 senttir.
"Bu kosu $0.14'e mal oldu" dogru ama hicbir karar verdirmez. Karari
veren, PESIN donanim bedelinin aylik hacme bolunmesidir.
"""

from __future__ import annotations

import pytest
from app.services import make_or_buy

# Bu makinede olculen gercek hiz (llm-sft-lora, 402 sn, 182.897 token).
MEASURED_TOKENS_PER_SECOND = 455.0

# RTX 4060: uretici TDP 115 W, tipik perakende ~300 USD.
BASE = {
    "tokens_per_second": MEASURED_TOKENS_PER_SECOND,
    "hardware_price": 300.0,
    "amortization_months": 36,
    "electricity_price_per_kwh": 0.15,
    "power_watts": 115.0,
}


def test_electricity_alone_is_noise() -> None:
    """Analizin cikis noktasi: marjinal maliyet sentlerle olculur."""
    result = make_or_buy.analyze(tokens_per_month=10_000_000, **BASE)
    assert result["own"]["marginal_cost_per_hour"] < 0.02
    # 10M token ~6 saat; elektrik bir dolarin altinda.
    assert result["own"]["electricity_per_month"] < 1.0
    # Ama toplam maliyetin neredeyse tamami amortismandir.
    assert result["own"]["monthly_amortization"] > 8.0


def test_breakeven_is_reported_in_tokens_not_dollars() -> None:
    """Karar verdiren rakam: "ayda kac token'da kendini amorti eder"."""
    result = make_or_buy.analyze(tokens_per_month=10_000_000, **BASE)
    rental = next(c for c in result["cloud"] if c["key"] == "rtx-4090-community")
    assert rental["breakeven_tokens_per_month"] is not None
    assert rental["breakeven_hours_per_month"] == pytest.approx(25.0, abs=1.0)


def test_low_volume_favours_the_cloud() -> None:
    """Ayda yarim saat egitim yapan biri kart almamali."""
    result = make_or_buy.analyze(tokens_per_month=500_000, **BASE)
    rental = next(c for c in result["cloud"] if c["key"] == "rtx-4090-community")
    assert rental["own_is_cheaper"] is False


def test_high_volume_favours_owning() -> None:
    result = make_or_buy.analyze(tokens_per_month=200_000_000, **BASE)
    rental = next(c for c in result["cloud"] if c["key"] == "rtx-4090-community")
    assert rental["own_is_cheaper"] is True


def test_demand_beyond_the_machine_is_flagged_before_price() -> None:
    """Talep donanimin kapasitesini asiyorsa sorun fiyat DEGILDIR."""
    result = make_or_buy.analyze(tokens_per_month=5_000_000_000, **BASE)
    assert result["demand"]["exceeds_capacity"] is True
    assert result["demand"]["practical_capacity_tokens_per_month"] > 0


def test_token_priced_services_scale_with_measured_speed() -> None:
    """Yonetilen hizmetin saatlik karsiligi bizim hizimiza baglidir."""
    slow = make_or_buy.analyze(tokens_per_month=10_000_000, **{**BASE, "tokens_per_second": 100.0})
    fast = make_or_buy.analyze(tokens_per_month=10_000_000, **{**BASE, "tokens_per_second": 1000.0})
    slow_hour = next(c for c in slow["cloud"] if c["key"] == "together-lora-16b")
    fast_hour = next(c for c in fast["cloud"] if c["key"] == "together-lora-16b")
    assert fast_hour["cloud_cost_per_hour"] > slow_hour["cloud_cost_per_hour"]
    # Ayni token hacmi icin AYLIK toplam degismemeli: token basina odeniyor.
    assert slow_hour["cloud_cost_per_month"] == pytest.approx(
        fast_hour["cloud_cost_per_month"], rel=0.01
    )


# --- Onyargi --------------------------------------------------------------


def test_the_speed_assumption_is_declared() -> None:
    """Kiralanan kartin hizi OLCULMEDI ve bu yanitta yazili.

    Hesap, bulutun ayni surede kostugunu varsayar. Gercekte daha hizli
    bir kart isi daha kisa surede bitirir; yani hesap kendi donanimin
    lehine onyargilidir ve bunu SOYLEMESI gerekir.
    """
    result = make_or_buy.analyze(tokens_per_month=10_000_000, **BASE)
    assumptions = result["assumptions"]
    assert assumptions["cloud_speed_is_measured"] is False
    assert assumptions["cloud_relative_speed"] == 1.0
    assert "onyargilidir" in assumptions["bias"]
    # Kullanici oran girerse "ayni hiz" varsayimi artik yazilmaz.
    faster = make_or_buy.analyze(tokens_per_month=10_000_000, **{**BASE, "cloud_relative_speed": 3})
    assert "onyargilidir" not in faster["assumptions"]["bias"]
    assert "3 kat" in faster["assumptions"]["bias"]


def test_a_faster_rented_gpu_shifts_the_answer() -> None:
    """Kullanici gercek hiz farkini verirse sonuc degismeli."""
    same = make_or_buy.analyze(tokens_per_month=50_000_000, **BASE)
    faster = make_or_buy.analyze(tokens_per_month=50_000_000, cloud_relative_speed=4.0, **BASE)
    same_rental = next(c for c in same["cloud"] if c["key"] == "rtx-4090-community")
    fast_rental = next(c for c in faster["cloud"] if c["key"] == "rtx-4090-community")
    assert fast_rental["cloud_cost_per_month"] < same_rental["cloud_cost_per_month"]
    assert fast_rental["cloud_hours_per_month"] < same_rental["cloud_hours_per_month"]


def test_every_reference_price_carries_its_date() -> None:
    """Fiyat tarihsiz yazilirsa bir yil sonra sessizce yanlis olur."""
    for option in make_or_buy.CLOUD_OPTIONS:
        assert option.as_of, option.key
        assert option.note, option.key


def test_measured_throughput_is_required() -> None:
    """Uydurulmus bir hiz tum tabloyu yanlis yapar."""
    with pytest.raises(ValueError):
        make_or_buy.analyze(tokens_per_month=10_000_000, **{**BASE, "tokens_per_second": 0.0})
