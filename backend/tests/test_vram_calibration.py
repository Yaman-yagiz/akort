"""Preflight calibration: did the estimate hold.

The estimate was produced before the run, the peak was measured during the
run and the measurement was written back to calibrate the next estimate. The
loop worked, but the user could not see whether the estimate held.
"""

from __future__ import annotations

from typing import Any

from app.services.vram import CALIBRATION_TOLERANCE, calibration_report

ESTIMATE: dict[str, Any] = {
    "total_mb": 4000,
    "capacity_mb": 8192,
    "zone": "green",
    "method": "analytic",
    "breakdown": {"model_weights_mb": 1500.0},
}
CONFIG: dict[str, Any] = {
    "quantization": "4bit-nf4",
    "max_seq_length": 1024,
    "per_device_batch_size": 2,
    "optim": "paged_adamw_8bit",
    "gradient_checkpointing": True,
}


def test_the_conditions_travel_with_the_numbers() -> None:
    """Two deviations can only be compared under the SAME conditions.

    A different deviation at a different seq length is normal; if
    seq/batch/quantization is not in the report, the size of the deviation
    alone says nothing.
    """
    report = calibration_report(estimate=ESTIMATE, peak_vram_mb=4200, config=CONFIG)
    assert report["conditions"] == {
        "quantization": "4bit-nf4",
        "optim": "paged_adamw_8bit",
        "gradient_checkpointing": True,
        "seq_len": 1024,
        "batch_size": 2,
    }


def test_a_dimension_the_template_does_not_have_is_left_out_not_invented() -> None:
    """Audio and vision templates have NO `max_seq_length`.

    Writing None makes the profile unreadable (the same rule applies in
    `runner._write_back_vram_profile`).
    """
    report = calibration_report(
        estimate=ESTIMATE, peak_vram_mb=4200, config={"quantization": "none"}
    )
    assert "seq_len" not in report["conditions"]
    assert "batch_size" not in report["conditions"]


def test_an_underestimate_is_named_as_such() -> None:
    """If the estimate fell short, the zone shown was OPTIMISTIC; this must be said."""
    report = calibration_report(estimate=ESTIMATE, peak_vram_mb=6000, config=CONFIG)
    assert report["direction"] == "under"
    assert report["within_tolerance"] is False
    assert report["error_mb"] == 2000
    assert "optimistic" in report["note"].lower()


def test_an_overestimate_suggests_there_is_room_left() -> None:
    report = calibration_report(estimate=ESTIMATE, peak_vram_mb=2000, config=CONFIG)
    assert report["direction"] == "over"
    assert report["error_mb"] == -2000
    assert "a larger batch" in report["note"].lower()


def test_a_close_estimate_is_within_tolerance() -> None:
    inside = int(4000 * (1 + CALIBRATION_TOLERANCE / 2))
    report = calibration_report(estimate=ESTIMATE, peak_vram_mb=inside, config=CONFIG)
    assert report["within_tolerance"] is True


def test_a_zone_shift_is_reported_because_the_promise_was_wrong() -> None:
    """If a configuration shown green ran in yellow, the assurance given to the
    user was wrong. More important than the deviation itself."""
    report = calibration_report(estimate=ESTIMATE, peak_vram_mb=7500, config=CONFIG)
    assert report["predicted_zone"] == "green"
    assert report["measured_zone"] == "yellow"
    assert report["zone_shifted"] is True


def test_a_missing_measurement_is_not_reported_as_a_perfect_prediction() -> None:
    """Writing zero would mean "the estimate was exactly right".

    Some hosts (macOS) do not report GPU memory; an unmeasured value is not
    made up.
    """
    report = calibration_report(estimate=ESTIMATE, peak_vram_mb=None, config=CONFIG)
    assert report["measured"] is False
    assert "error_ratio" not in report
    assert report["reason"]


def test_a_run_from_before_this_field_existed_says_so() -> None:
    report = calibration_report(estimate=None, peak_vram_mb=4200, config=CONFIG)
    assert report["measured"] is False
    assert "No estimate" in report["reason"]


def test_the_host_ram_estimate_and_peak_travel_together() -> None:
    estimate = {**ESTIMATE, "host_ram_mb": 3000, "host_ram_calibrated_from": None}
    report = calibration_report(
        estimate=estimate, peak_vram_mb=4200, config=CONFIG, peak_host_ram_mb=3300
    )
    assert report["host_ram"] == {
        "estimated_mb": 3000,
        "measured_peak_mb": 3300,
        "calibrated_from": None,
        "error_ratio": 0.1,
        "error_mb": 300,
    }


def test_a_host_peak_without_an_estimate_has_no_deviation() -> None:
    """The Hugging Face path has no host RAM estimate; the measurement is still shown."""
    report = calibration_report(
        estimate=ESTIMATE, peak_vram_mb=4200, config=CONFIG, peak_host_ram_mb=2100
    )
    assert report["host_ram"] == {
        "estimated_mb": None,
        "measured_peak_mb": 2100,
        "calibrated_from": None,
    }
    assert (
        calibration_report(estimate=ESTIMATE, peak_vram_mb=4200, config=CONFIG)["host_ram"] is None
    )
