"""Enerji integrali ve karbon: olculmeyen deger iddia edilmemeli.

Bulunan sorun soyleydi: guc ornekleri yamuk kuraliyla toplaniyordu ama
telemetrinin kosunun TAMAMINI kapsayip kapsamadigi hic sorulmuyordu. Bu
makinede 351 ornegin yalnizca 19'unda guc degeri var; o 19 ornegi
toplayip "kosunun enerjisi" demek, kosunun %5'ini olcup tamamini
soylemektir.
"""

from __future__ import annotations

from app.services import resources


def _samples(start: float, count: int, *, step: float = 5.0, watts: float = 100.0):
    return [{"ts": start + i * step, "power_watts": watts} for i in range(count)]


# --- Integral -------------------------------------------------------------


def test_constant_power_integrates_to_the_obvious_value() -> None:
    """100 W'ta 1 saat = 100 Wh. Hesabin taban dogrulugu."""
    samples = _samples(0.0, 721, step=5.0, watts=100.0)  # 3600 saniye
    assert resources.integrate_power(samples)["wh"] == 100.0


def test_ramp_uses_the_trapezoid_not_the_endpoints() -> None:
    """Guc degisiyorsa ortalama alinir; son deger kullanilmaz."""
    samples = [{"ts": 0.0, "power_watts": 0.0}, {"ts": 3600.0, "power_watts": 200.0}]
    assert resources.integrate_power(samples)["wh"] == 100.0


def test_a_gap_is_not_integrated_across() -> None:
    """Telemetri kesildiyse aradaki sureye guc UYDURULMAZ.

    Iki 5 saniyelik pencere arasinda bir saatlik bosluk var. Naif yamuk
    kurali o bosluga da 100 W yazar ve enerjiyi ~36 kat buyutur.
    """
    samples = _samples(0.0, 3) + _samples(3600.0, 3)
    result = resources.integrate_power(samples)
    # Iki pencere: 10 + 10 = 20 saniye. 100 W x 20 sn = 0.5556 Wh.
    assert result["covered_seconds"] == 20.0
    assert result["wh"] < 1.0


def test_single_sample_yields_nothing() -> None:
    """Tek nokta bir integral tanimlamaz."""
    assert resources.integrate_power(_samples(0.0, 1))["wh"] is None


def test_samples_are_sorted_before_integrating() -> None:
    """Girdi sirali gelmezse hesap negatif aralik gormemeli."""
    ordered = _samples(0.0, 5)
    shuffled = [ordered[3], ordered[0], ordered[4], ordered[1], ordered[2]]
    assert resources.integrate_power(shuffled) == resources.integrate_power(ordered)


# --- Kapsama --------------------------------------------------------------


def test_partial_coverage_is_not_reported_as_the_run_total() -> None:
    """Asil bulgu: kosunun %5'ini olcup tamamini soylemek.

    3600 saniyelik bir kosuda yalnizca 100 saniye olculmus. Deger
    tasinir ama `measured` False kalir ve kWh/karbon URETILMEZ.
    """
    energy = resources.energy_summary(_samples(0.0, 21), duration_seconds=3600.0, region="TR")
    assert energy["measured"] is False
    assert energy["reason"] == "partial_coverage"
    assert energy["kwh"] is None
    assert energy["carbon"] is None
    assert energy["wh"] is not None, "olculen pencere yine de gosterilmeli"
    assert energy["coverage_ratio"] < 0.1


def test_full_coverage_is_reported() -> None:
    energy = resources.energy_summary(_samples(0.0, 721), duration_seconds=3600.0, region="TR")
    assert energy["measured"] is True
    assert energy["kwh"] == 0.1
    assert energy["coverage_ratio"] >= resources.MIN_COVERAGE


def test_missing_power_says_why() -> None:
    """MPS guc sayaci vermez. Sessiz None degil, NEDEN donmeli."""
    samples = [{"ts": float(i), "power_watts": None} for i in range(50)]
    energy = resources.energy_summary(samples, duration_seconds=50.0)
    assert energy["measured"] is False
    assert energy["reason"] == "power_not_reported"
    assert energy["power_sample_count"] == 0
    assert energy["telemetry_sample_count"] == 50


# --- Karbon ---------------------------------------------------------------


def test_carbon_follows_the_regional_grid() -> None:
    """Ayni enerji Fransa'da Turkiye'dekinin ~sekizde biri karbon eder."""
    turkey = resources.carbon_grams(1.0, "TR")
    france = resources.carbon_grams(1.0, "FR")
    assert turkey is not None and france is not None
    assert turkey["grams_co2e"] == 437.0
    assert france["grams_co2e"] == 56.0
    assert turkey["as_of"] == resources.CARBON_AS_OF


def test_unknown_region_produces_no_carbon() -> None:
    """Tanimsiz bolge icin dunya ortalamasina DUSULMEZ; sessiz kalinir."""
    assert resources.carbon_grams(1.0, "XX") is None


def test_carbon_needs_measured_energy() -> None:
    """Olculmemis enerjiyi bir yogunlukla carpmak iki katmanli uydurmadir."""
    assert resources.carbon_grams(None, "TR") is None


def test_summary_hides_energy_when_it_is_not_measured() -> None:
    """Eski `energy_wh` alani, kismi olcumde dolu GORUNMEMELI."""
    summary = resources.summarize(
        duration_seconds=3600,
        throughput={"tokens_per_sec": 455.0},
        final_metrics={"train/total_flos": 8.75e13},
        telemetry=_samples(0.0, 21),
    )
    assert summary["energy_wh"] is None
    assert summary["energy"]["reason"] == "partial_coverage"
    # Diger alanlar etkilenmemeli.
    assert summary["total_tokens"] == 1_638_000
    assert summary["gpu_hours"] == 1.0
