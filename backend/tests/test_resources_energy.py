"""Energy integral and carbon: an unmeasured value must not be claimed.

The problem found was this: power samples were summed with the trapezoid rule,
but nobody asked whether the telemetry covered the WHOLE run. On this machine
only 19 of 351 samples have a power value; summing those 19 samples and calling
it "the energy of the run" means measuring 5% of the run and claiming all of it.
"""

from __future__ import annotations

from app.services import resources


def _samples(start: float, count: int, *, step: float = 5.0, watts: float = 100.0):
    return [{"ts": start + i * step, "power_watts": watts} for i in range(count)]


# --- Integral -------------------------------------------------------------


def test_constant_power_integrates_to_the_obvious_value() -> None:
    """1 hour at 100 W = 100 Wh. The baseline accuracy of the calculation."""
    samples = _samples(0.0, 721, step=5.0, watts=100.0)  # 3600 seconds
    assert resources.integrate_power(samples)["wh"] == 100.0


def test_ramp_uses_the_trapezoid_not_the_endpoints() -> None:
    """If power changes, the average is taken; the last value is not used."""
    samples = [{"ts": 0.0, "power_watts": 0.0}, {"ts": 3600.0, "power_watts": 200.0}]
    assert resources.integrate_power(samples)["wh"] == 100.0


def test_a_gap_is_not_integrated_across() -> None:
    """If telemetry was interrupted, no power is MADE UP for the gap.

    There is a one-hour gap between two 5-second windows. The naive trapezoid
    rule writes 100 W into that gap too and inflates the energy ~36 times.
    """
    samples = _samples(0.0, 3) + _samples(3600.0, 3)
    result = resources.integrate_power(samples)
    # Two windows: 10 + 10 = 20 seconds. 100 W x 20 s = 0.5556 Wh.
    assert result["covered_seconds"] == 20.0
    assert result["wh"] < 1.0


def test_single_sample_yields_nothing() -> None:
    """A single point does not define an integral."""
    assert resources.integrate_power(_samples(0.0, 1))["wh"] is None


def test_samples_are_sorted_before_integrating() -> None:
    """If the input is not ordered, the calculation must not see a negative interval."""
    ordered = _samples(0.0, 5)
    shuffled = [ordered[3], ordered[0], ordered[4], ordered[1], ordered[2]]
    assert resources.integrate_power(shuffled) == resources.integrate_power(ordered)


# --- Coverage -------------------------------------------------------------


def test_partial_coverage_is_not_reported_as_the_run_total() -> None:
    """The core finding: measuring 5% of the run and claiming all of it.

    In a 3600-second run only 100 seconds were measured. The value is carried
    but `measured` stays False and no kWh/carbon is PRODUCED.
    """
    energy = resources.energy_summary(_samples(0.0, 21), duration_seconds=3600.0, region="TR")
    assert energy["measured"] is False
    assert energy["reason"] == "partial_coverage"
    assert energy["kwh"] is None
    assert energy["carbon"] is None
    assert energy["wh"] is not None, "the measured window must still be shown"
    assert energy["coverage_ratio"] < 0.1


def test_full_coverage_is_reported() -> None:
    energy = resources.energy_summary(_samples(0.0, 721), duration_seconds=3600.0, region="TR")
    assert energy["measured"] is True
    assert energy["kwh"] == 0.1
    assert energy["coverage_ratio"] >= resources.MIN_COVERAGE


def test_missing_power_says_why() -> None:
    """MPS gives no power counter. It must return a REASON, not a silent None."""
    samples = [{"ts": float(i), "power_watts": None} for i in range(50)]
    energy = resources.energy_summary(samples, duration_seconds=50.0)
    assert energy["measured"] is False
    assert energy["reason"] == "power_not_reported"
    assert energy["power_sample_count"] == 0
    assert energy["telemetry_sample_count"] == 50


# --- Carbon ---------------------------------------------------------------


def test_carbon_follows_the_regional_grid() -> None:
    """The same energy in France emits ~one eighth of the carbon it does in Turkey."""
    turkey = resources.carbon_grams(1.0, "TR")
    france = resources.carbon_grams(1.0, "FR")
    assert turkey is not None and france is not None
    assert turkey["grams_co2e"] == 437.0
    assert france["grams_co2e"] == 56.0
    assert turkey["as_of"] == resources.CARBON_AS_OF


def test_unknown_region_produces_no_carbon() -> None:
    """An undefined region does NOT FALL BACK to the world average; it stays silent."""
    assert resources.carbon_grams(1.0, "XX") is None


def test_carbon_needs_measured_energy() -> None:
    """Multiplying unmeasured energy by an intensity is a two-layer fabrication."""
    assert resources.carbon_grams(None, "TR") is None


def test_summary_hides_energy_when_it_is_not_measured() -> None:
    """The old `energy_wh` field must NOT APPEAR filled on a partial measurement."""
    summary = resources.summarize(
        duration_seconds=3600,
        throughput={"tokens_per_sec": 455.0},
        final_metrics={"train/total_flos": 8.75e13},
        telemetry=_samples(0.0, 21),
    )
    assert summary["energy_wh"] is None
    assert summary["energy"]["reason"] == "partial_coverage"
    # Other fields must not be affected.
    assert summary["total_tokens"] == 1_638_000
    assert summary["gpu_hours"] == 1.0
