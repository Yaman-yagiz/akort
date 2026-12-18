"""Warnings section of the run report.

This section is the only thing the report adds besides formatting: the screen
shows the numbers, the report says what FOLLOWS from them. If automatic
shrinking happened, the user did not train with the settings they asked for;
if energy was not measured, there is no kWh; if no evaluation ran, the loss
curve does not show that the model is good.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from app.models.enums import JobStatus
from app.services import run_report


def _context(**overrides: Any) -> Any:
    context = run_report._Context()
    context.run = SimpleNamespace(
        is_mock=False,
        auto_downscaled=False,
        downscale_note=None,
        final_metrics_json={},
        repro_json={},
        seed=42,
        mlflow_run_id=None,
    )
    context.job = SimpleNamespace(
        status=str(JobStatus.COMPLETED),
        error_message=None,
        name="test",
        config_json={},
        template_key="llm-sft-lora",
        template_version="1",
        provider_kind="local-process",
        hardware_profile_key="rtx-4060-8gb",
    )
    context.dataset_version = SimpleNamespace(split_hash="abc123", content_hash="def456")
    context.versions = [SimpleNamespace(version_no=1, status="draft")]
    context.evaluations = [
        (
            SimpleNamespace(results_json={"accuracy": 0.9, "confidence": {"underpowered": False}}),
            SimpleNamespace(name="gold"),
        )
    ]
    context.resource_usage = {"energy": {"measured": True, "wh": 120.0, "kwh": 0.12}}
    for key, value in overrides.items():
        setattr(context, key, value)
    return context


def test_a_clean_run_produces_no_warnings() -> None:
    assert run_report.warnings(_context()) == []


def test_auto_downscale_is_surfaced() -> None:
    """The user did NOT TRAIN with the settings they asked for; they must know."""
    context = _context()
    context.run.auto_downscaled = True
    context.run.downscale_note = "batch 8 -> 2"
    notes = run_report.warnings(context)
    assert any("shrunk" in n and "batch 8 -> 2" in n for n in notes)


def test_the_retry_says_it_trained_with_reduced_settings() -> None:
    """Retry after OOM: the user did NOT TRAIN with the settings they asked for."""
    context = _context()
    context.job.retry_of_job_id = "kaynak-is"
    context.run.auto_downscaled = True
    context.run.downscale_note = "per_device_batch_size 8 -> 4"
    notes = run_report.warnings(context)
    assert any("settings that fit the hardware" in n and "8 -> 4" in n for n in notes)


def test_the_run_that_hit_oom_does_not_claim_reduced_training() -> None:
    """A run stopped by OOM was NOT TRAINED with shrunk settings; it was requeued."""
    context = _context()
    context.job.retry_of_job_id = None
    context.run.auto_downscaled = True
    context.run.downscale_note = "per_device_batch_size 8 -> 4"
    notes = run_report.warnings(context)
    assert any("OOM" in n and "requeued once" in n and "8 -> 4" in n for n in notes)
    assert not any("settings that fit the hardware" in n for n in notes)


def test_mock_run_is_the_first_thing_said() -> None:
    context = _context()
    context.run.is_mock = True
    notes = run_report.warnings(context)
    assert "mock" in notes[0]


def test_unmeasured_energy_says_why() -> None:
    """Not a silent gap, but a gap with its REASON written out."""
    context = _context()
    context.resource_usage = {
        "energy": {"measured": False, "reason": "power_not_reported", "coverage_ratio": None}
    }
    notes = run_report.warnings(context)
    assert any("Energy not measured" in n and "power counter" in n for n in notes)


def test_partial_energy_coverage_names_the_percentage() -> None:
    context = _context()
    context.resource_usage = {
        "energy": {"measured": False, "reason": "partial_coverage", "coverage_ratio": 0.05}
    }
    notes = run_report.warnings(context)
    assert any("5%" in n for n in notes)


def test_a_run_without_evaluation_is_called_out() -> None:
    """A falling loss does NOT SHOW that the model is good."""
    context = _context()
    context.evaluations = []
    notes = run_report.warnings(context)
    assert any("No evaluation was run" in n for n in notes)


def test_a_run_without_a_model_version_is_called_out() -> None:
    context = _context()
    context.versions = []
    context.evaluations = []
    notes = run_report.warnings(context)
    assert any("No model version was produced" in n for n in notes)


def test_a_small_gold_set_reports_its_resolution() -> None:
    """With 51 samples only a difference of 0.198 can be distinguished."""
    context = _context()
    context.evaluations = [
        (
            SimpleNamespace(
                results_json={
                    "accuracy": 0.882,
                    "confidence": {
                        "underpowered": True,
                        "sample_count": 51,
                        "minimum_detectable_difference": 0.1981,
                    },
                }
            ),
            SimpleNamespace(name="gold"),
        )
    ]
    notes = run_report.warnings(context)
    assert any("51 samples" in n and "0" in n for n in notes)


def test_a_failed_run_carries_its_error() -> None:
    context = _context()
    context.job.status = "failed"
    context.job.error_message = "CUDA out of memory"
    notes = run_report.warnings(context)
    assert any("CUDA out of memory" in n for n in notes)


def test_a_successful_run_is_not_called_a_failure() -> None:
    """A real bug in the first version of the report.

    The success status was written by hand as "succeeded"; the enum value is
    `completed`. Result: every run that finished SUCCESSFULLY was marked as
    "finished with an error". Status sets are now derived from the enum.
    """
    for status in (str(JobStatus.COMPLETED), "completed"):
        context = _context()
        context.job.status = status
        assert run_report.warnings(context) == [], status


def test_status_sets_come_from_the_enum_not_hand_written_strings() -> None:
    """A hand-written string silently goes wrong when the enum changes."""
    values = {str(s) for s in JobStatus}
    assert values.issuperset(run_report.FAILED_STATUSES)
    assert values.issuperset(run_report.TERMINAL_STATUSES)
    assert str(JobStatus.COMPLETED) not in run_report.FAILED_STATUSES


def test_an_unfinished_run_says_the_numbers_may_be_incomplete() -> None:
    context = _context()
    context.job.status = str(JobStatus.RUNNING)
    notes = run_report.warnings(context)
    assert any("has not finished yet" in n for n in notes)


def test_missing_split_hash_breaks_reproducibility() -> None:
    context = _context()
    context.dataset_version = SimpleNamespace(split_hash=None, content_hash="x")
    notes = run_report.warnings(context)
    assert any("Split hash" in n for n in notes)


def test_unknown_values_are_named_not_left_blank() -> None:
    """An empty cell suggests "zero"; the report writes the reason instead."""
    assert run_report._fmt(None) == run_report.UNKNOWN
    assert run_report._duration(None) == run_report.UNKNOWN
    assert run_report._moment(None) == run_report.UNKNOWN


# --- Repeated evaluations ---------------------------------------------------


def _pair(suite_id: str, score: float) -> Any:
    return (
        SimpleNamespace(results_json={"f1_macro": score}),
        SimpleNamespace(id=suite_id, name=f"set-{suite_id}"),
    )


def test_only_the_newest_evaluation_per_suite_is_written() -> None:
    """The same suite can be run many times on the same version.

    In the first version all five of five runs were written with a full table
    and the report became unreadable. Moreover, old runs carried LESS
    information because they had no uncertainty block.
    """
    evaluations = [_pair("a", 0.1), _pair("a", 0.2), _pair("a", 0.3), _pair("b", 0.9)]
    latest, repeats = run_report._latest_per_suite(evaluations)

    assert len(latest) == 2
    assert latest[0][0].results_json["f1_macro"] == 0.3, "the newest must stay"
    assert repeats["a"] == 2, "older runs must not be dropped silently; their count is stated"
    assert repeats["b"] == 0
