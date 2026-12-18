"""Make or buy: the decision is about recurring volume, not the price of one run.

Measured fact from the docs: the electricity of a 6-hour training run is 14 cents.
"This run cost $0.14" is true but drives no decision. What drives it is the
UPFRONT hardware price divided over the monthly volume.
"""

from __future__ import annotations

import pytest
from app.services import make_or_buy

# Real speed measured on this machine (llm-sft-lora, 402 s, 182,897 tokens).
MEASURED_TOKENS_PER_SECOND = 455.0

# RTX 4060: vendor TDP 115 W, typical retail ~300 USD.
BASE = {
    "tokens_per_second": MEASURED_TOKENS_PER_SECOND,
    "hardware_price": 300.0,
    "amortization_months": 36,
    "electricity_price_per_kwh": 0.15,
    "power_watts": 115.0,
}


def test_electricity_alone_is_noise() -> None:
    """Starting point of the analysis: the marginal cost is measured in cents."""
    result = make_or_buy.analyze(tokens_per_month=10_000_000, **BASE)
    assert result["own"]["marginal_cost_per_hour"] < 0.02
    # 10M tokens ~6 hours; electricity under one dollar.
    assert result["own"]["electricity_per_month"] < 1.0
    # But almost all of the total cost is amortization.
    assert result["own"]["monthly_amortization"] > 8.0


def test_breakeven_is_reported_in_tokens_not_dollars() -> None:
    """The figure that decides: "at how many tokens per month it pays for itself"."""
    result = make_or_buy.analyze(tokens_per_month=10_000_000, **BASE)
    rental = next(c for c in result["cloud"] if c["key"] == "rtx-4090-community")
    assert rental["breakeven_tokens_per_month"] is not None
    assert rental["breakeven_hours_per_month"] == pytest.approx(25.0, abs=1.0)


def test_low_volume_favours_the_cloud() -> None:
    """Someone who trains half an hour a month should not buy a card."""
    result = make_or_buy.analyze(tokens_per_month=500_000, **BASE)
    rental = next(c for c in result["cloud"] if c["key"] == "rtx-4090-community")
    assert rental["own_is_cheaper"] is False


def test_high_volume_favours_owning() -> None:
    result = make_or_buy.analyze(tokens_per_month=200_000_000, **BASE)
    rental = next(c for c in result["cloud"] if c["key"] == "rtx-4090-community")
    assert rental["own_is_cheaper"] is True


def test_demand_beyond_the_machine_is_flagged_before_price() -> None:
    """If demand exceeds the hardware capacity, the problem is NOT the price."""
    result = make_or_buy.analyze(tokens_per_month=5_000_000_000, **BASE)
    assert result["demand"]["exceeds_capacity"] is True
    assert result["demand"]["practical_capacity_tokens_per_month"] > 0


def test_token_priced_services_scale_with_measured_speed() -> None:
    """The hourly equivalent of the managed service depends on our speed."""
    slow = make_or_buy.analyze(tokens_per_month=10_000_000, **{**BASE, "tokens_per_second": 100.0})
    fast = make_or_buy.analyze(tokens_per_month=10_000_000, **{**BASE, "tokens_per_second": 1000.0})
    slow_hour = next(c for c in slow["cloud"] if c["key"] == "together-lora-16b")
    fast_hour = next(c for c in fast["cloud"] if c["key"] == "together-lora-16b")
    assert fast_hour["cloud_cost_per_hour"] > slow_hour["cloud_cost_per_hour"]
    # For the same token volume the MONTHLY total must not change: billing is per token.
    assert slow_hour["cloud_cost_per_month"] == pytest.approx(
        fast_hour["cloud_cost_per_month"], rel=0.01
    )


# --- Bias -----------------------------------------------------------------


def test_the_speed_assumption_is_declared() -> None:
    """The speed of the rented card was NOT MEASURED and this response says so.

    The calculation assumes the cloud runs for the same time. In reality a
    faster card finishes the job sooner; so the calculation is biased in
    favour of own hardware and it MUST SAY so.
    """
    result = make_or_buy.analyze(tokens_per_month=10_000_000, **BASE)
    assumptions = result["assumptions"]
    assert assumptions["cloud_speed_is_measured"] is False
    assert assumptions["cloud_relative_speed"] == 1.0
    assert "biased in favour" in assumptions["bias"]
    # If the user enters a ratio, the "same speed" assumption is no longer written.
    faster = make_or_buy.analyze(tokens_per_month=10_000_000, **{**BASE, "cloud_relative_speed": 3})
    assert "biased in favour" not in faster["assumptions"]["bias"]
    assert "(3x)" in faster["assumptions"]["bias"]


def test_a_faster_rented_gpu_shifts_the_answer() -> None:
    """If the user gives the real speed difference, the result must change."""
    same = make_or_buy.analyze(tokens_per_month=50_000_000, **BASE)
    faster = make_or_buy.analyze(tokens_per_month=50_000_000, cloud_relative_speed=4.0, **BASE)
    same_rental = next(c for c in same["cloud"] if c["key"] == "rtx-4090-community")
    fast_rental = next(c for c in faster["cloud"] if c["key"] == "rtx-4090-community")
    assert fast_rental["cloud_cost_per_month"] < same_rental["cloud_cost_per_month"]
    assert fast_rental["cloud_hours_per_month"] < same_rental["cloud_hours_per_month"]


def test_every_reference_price_carries_its_date() -> None:
    """A price written without a date silently becomes wrong a year later."""
    for option in make_or_buy.CLOUD_OPTIONS:
        assert option.as_of, option.key
        assert option.note, option.key


def test_measured_throughput_is_required() -> None:
    """A made-up speed makes the whole table wrong."""
    with pytest.raises(ValueError):
        make_or_buy.analyze(tokens_per_month=10_000_000, **{**BASE, "tokens_per_second": 0.0})
