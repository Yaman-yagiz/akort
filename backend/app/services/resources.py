"""Aggregating the resources a run CONSUMED.

Until now the platform recorded resource data but aggregated it NOWHERE:
duration, peak VRAM, tokens/second and FLOPs sat separately, and the question
"how much data did this run see, how many GPU-hours did it use" went
unanswered.

No new measurement is TAKEN here; existing fields are combined. So no
migration is needed and past runs can be aggregated retroactively too.

Currency is deliberately ABSENT. At the measured real speed 10M tokens take
6.1 hours and the electricity of an RTX 4060 over that time is 14 cents;
"this run cost $0.14" is true but does not drive a decision. The figures
that drive decisions are tokens, GPU-hours and energy. A comparison in
currency makes sense not for a SINGLE RUN but for the make-or-buy decision;
that calculation is in `app/services/make_or_buy.py`.

Energy and coverage
-------------------
Power is sampled instantaneously, energy is the integral over time. But
telemetry does not always cover the WHOLE run: on this machine only 19 of 351
samples have a power value (MPS gives no power counter). Summing those 19
samples with the trapezoid rule and presenting the result as "the run's
energy" makes an unmeasured value look measured. So the integral is taken
only over CONTINUOUSLY measured windows, the coverage ratio is reported
separately and, if coverage is below the threshold, no total energy is
CLAIMED.
"""

from __future__ import annotations

import itertools
import statistics
from typing import Any

# Watt-hours -> kilowatt-hours
WH_PER_KWH = 1000.0

# If the gap between two samples exceeds this multiple of the typical sampling
# interval, there is NO measurement in between: telemetry was cut. The trapezoid
# rule would invent constant power for that gap, so the interval is skipped.
GAP_TOLERANCE = 3.0

# Floor used when the sampling interval is unknown (single interval). The worker
# writes telemetry every ~5 seconds; a 60-second gap is an outage.
FALLBACK_GAP_SECONDS = 60.0

# If the ratio of measured windows to run duration is below this, total energy is
# NOT REPORTED. Measuring a third of the run and stating the whole would be wrong.
MIN_COVERAGE = 0.80

# Grid carbon intensity (gCO2e/kWh), annual AVERAGE values.
# Source: Ember, Global Electricity Review 2024 (2023 data).
# These are annual averages, not real-time; hourly variation can be
# +-50%. The figure is an order-of-magnitude indicator.
GRID_CARBON_INTENSITY: dict[str, int] = {
    "TR": 437,
    "EU": 242,
    "DE": 381,
    "FR": 56,
    "US": 369,
    "WORLD": 480,
}
CARBON_SOURCE = "Ember Global Electricity Review 2024 (2023 annual average)"
CARBON_AS_OF = 2023


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


# --- GPU-hours: ONE definition -----------------------------------------------
#
# The same name used to be two different numbers: the dashboard `total_gpu_hours`
# summed ALL runs of all time (demo/mock included, 608 s); the quota did NOT
# count orphaned runs (duration NULL) AT ALL. The definition now lives here; the
# dashboard and the quota use the same per-run rule, only their PERIODS differ
# (dashboard: all time, quota: this calendar month, UTC).

ACTIVE_RUN_STATUSES = frozenset({"preparing", "running"})

GPU_HOURS_DEFINITION = (
    "GPU-seconds per run: the measured duration for a finished run; the time since "
    "start for a running run; from start to the last heartbeat for an orphaned run "
    "(lost before its duration was written); 0 for demo (mock) runs. GPU-hours = "
    "total / 3600. On a single-accelerator node the run duration equals the GPU time."
)


def gpu_seconds_expression(now: Any) -> Any:
    """SQL expression for run GPU-seconds (`GPU_HOURS_DEFINITION`); TrainingRun JOIN TrainingJob.

    The run starts at `TrainingRun.created_at`: the run row is created in the
    transaction that starts the job. `TrainingJob.started_at` is overwritten on
    retry; it cannot be used as the start of old runs.
    """
    from sqlalchemy import Float, case, cast, func, literal

    from app.models.training import TrainingJob, TrainingRun

    started = TrainingRun.created_at
    elapsed_now = func.extract("epoch", literal(now) - started)
    until_heartbeat = func.extract("epoch", TrainingRun.last_heartbeat_at - started)
    return case(
        (TrainingRun.is_mock.is_(True), 0.0),
        (
            TrainingRun.duration_seconds.is_not(None),
            func.greatest(cast(TrainingRun.duration_seconds, Float), 0.0),
        ),
        (
            TrainingJob.status.in_(sorted(ACTIVE_RUN_STATUSES)),
            func.greatest(cast(elapsed_now, Float), 0.0),
        ),
        (
            TrainingRun.last_heartbeat_at.is_not(None),
            func.greatest(cast(until_heartbeat, Float), 0.0),
        ),
        else_=0.0,
    )


def gpu_hours(seconds: float | None) -> float | None:
    return round(seconds / 3600, 4) if seconds else None


# --- Peak memory: WHAT is measured, explicitly ------------------------------


def peak_memory_label(
    peak_mb: int | None,
    backend: str | None,
    *,
    unified_memory: bool = False,
    method: str | None = None,
) -> dict[str, Any] | None:
    """WHAT the `peak_vram_mb` number measures.

    The same field comes from three different measurements; the label is
    carried next to the number:

    - Mac (MPS): RSS sum of the training process tree. NOT a GPU memory measurement.
    - Multiple slots (`process`): the training process's own report; the torch
      allocator peak, plus the process's RSS peak on unified memory.
    - Single slot (`device_delta`): increase in device usage (usage before the
      job is subtracted). On unified memory (DGX Spark) this is the increase in
      SYSTEM memory; other jobs running at the same time are included too.

    Every unified-memory machine (Linux GB10 included) used to be labeled with
    the Mac's "Metal/RSS" text.
    """
    if peak_mb is None:
        return None
    kind = (backend or "").lower()
    if kind == "mps" or method == "process_rss":
        return {
            "value_mb": peak_mb,
            "kind": "process_rss",
            "label": (
                "Peak resident memory (RSS) of the training process tree; Apple Silicon has "
                "no separate VRAM counter. This is NOT a GPU VRAM measurement: Metal "
                "allocations may not be fully reflected, and shared pages may be counted "
                "twice."
            ),
        }
    if kind in {"cuda", "rocm"}:
        if method == "process":
            return {
                "value_mb": peak_mb,
                "kind": "process_unified" if unified_memory else "process_allocator",
                "label": (
                    "Peak reported by the training process: the torch allocator peak + the "
                    "process RSS peak (on unified memory both come from the same pool; RSS "
                    "also counts shared library pages)."
                    if unified_memory
                    else "Peak reported by the training process: GPU memory allocated by the "
                    "torch allocator."
                ),
            }
        if unified_memory:
            return {
                "value_mb": peak_mb,
                "kind": "unified_device_delta",
                "label": (
                    "Peak increase of system memory use on unified memory over the value "
                    "before the job; includes the training process's host memory. Other jobs "
                    "or sessions using memory at the same time are counted too."
                ),
            }
        return {
            "value_mb": peak_mb,
            "kind": "gpu_memory" if method != "device_total" else "gpu_memory_total",
            "label": (
                "Peak increase of GPU memory use measured by the driver (NVML/ROCm SMI) "
                "over the value before the job."
                if method != "device_total"
                else "Peak GPU memory use measured by the driver (the use before the job "
                "could not be measured; the desktop and other processes are included)."
            ),
        }
    return {
        "value_mb": peak_mb,
        "kind": "unknown",
        "label": "Unknown measurement source (no accelerator backend recorded).",
    }


def _power_points(samples: list[dict[str, Any]]) -> list[tuple[float, float]]:
    points = [
        (float(s["ts"]), power)
        for s in samples
        if s.get("ts") is not None and (power := _numeric(s.get("power_watts"))) is not None
    ]
    points.sort(key=lambda p: p[0])
    return points


def _gap_limit(points: list[tuple[float, float]]) -> float:
    """Gap threshold that counts as an outage, derived from the sampling rhythm."""
    intervals = [t1 - t0 for (t0, _), (t1, _) in itertools.pairwise(points) if t1 > t0]
    if not intervals:
        return FALLBACK_GAP_SECONDS
    return max(statistics.median(intervals) * GAP_TOLERANCE, 1.0)


def integrate_power(
    samples: list[dict[str, Any]], *, window: tuple[float, float] | None = None
) -> dict[str, Any]:
    """Energy (Wh) and MEASUREMENT COVERAGE from power samples.

    Returns: `wh` (sum over measured windows), `covered_seconds` (duration of
    those windows), `sample_count`. Outages are skipped; so `wh` only covers
    `covered_seconds` worth of time and the caller must compare it with the
    run duration.

    If `window` (start, end) is given, the integral is clipped to the RUN
    WINDOW; for intervals extending outside the window only the part inside
    (with linear interpolation at the boundary) is counted. Coverage used to
    come out as 1.98 when telemetry was longer than the run: energy that did
    not belong to the run was attributed to it.
    """
    points = _power_points(samples)
    if len(points) < 2:
        return {"wh": None, "covered_seconds": 0.0, "sample_count": len(points)}

    limit = _gap_limit(points)
    total_wh = 0.0
    covered = 0.0
    for (t0, p0), (t1, p1) in itertools.pairwise(points):
        seconds = t1 - t0
        if seconds <= 0 or seconds > limit:
            continue
        start, end = t0, t1
        if window is not None:
            start, end = max(t0, window[0]), min(t1, window[1])
            if end <= start:
                continue
        slope = (p1 - p0) / seconds
        power_start = p0 + slope * (start - t0)
        power_end = p0 + slope * (end - t0)
        total_wh += (power_start + power_end) / 2 * (end - start)
        covered += end - start
    return {
        "wh": round(total_wh / 3600, 4) if total_wh > 0 else None,
        "covered_seconds": round(covered, 2),
        "sample_count": len(points),
    }


def carbon_grams(energy_kwh: float | None, region: str) -> dict[str, Any] | None:
    """Carbon equivalent of the energy.

    If energy was not measured there is NO carbon either - multiplying an
    unmeasured energy by an estimated grid value would be a two-layer fabrication.
    """
    if energy_kwh is None:
        return None
    key = (region or "").upper()
    intensity = GRID_CARBON_INTENSITY.get(key)
    if intensity is None:
        return None
    return {
        "grams_co2e": round(energy_kwh * intensity, 3),
        "region": key,
        "intensity_g_per_kwh": intensity,
        "source": CARBON_SOURCE,
        "as_of": CARBON_AS_OF,
    }


# When the window is unknown and telemetry duration exceeds the run duration by
# more than this ratio, coverage cannot be computed: how much of the measured
# energy belongs to the run is unknown. A small excess (second rounding) is tolerated.
COVERAGE_OVERRUN_TOLERANCE = 1.05


def energy_summary(
    samples: list[dict[str, Any]],
    *,
    duration_seconds: float | None,
    total_samples: int | None = None,
    region: str = "TR",
    window_start: float | None = None,
) -> dict[str, Any]:
    """Energy block: value, coverage and, if not measured, the REASON.

    If the duration is unknown (the run is ONGOING) energy is NOT counted as
    "measured": previously the coverage check was skipped when
    `duration_seconds` was None, and the part of an ongoing run so far was
    presented as the run's energy. If `window_start` is given, telemetry is
    clipped to the [start, start + duration] window; so coverage cannot exceed 1.
    """
    duration = float(duration_seconds) if duration_seconds and duration_seconds > 0 else None
    window = (
        (float(window_start), float(window_start) + duration)
        if window_start is not None and duration is not None
        else None
    )
    integral = integrate_power(samples, window=window)
    power_samples = int(integral["sample_count"])
    covered = float(integral["covered_seconds"])
    coverage = round(covered / duration, 4) if duration and covered > 0 else None

    block: dict[str, Any] = {
        "measured": False,
        "reason": None,
        "wh": None,
        "kwh": None,
        "power_sample_count": power_samples,
        "telemetry_sample_count": (
            int(total_samples) if total_samples is not None else len(samples)
        ),
        "covered_seconds": covered or None,
        "coverage_ratio": coverage,
        "carbon": None,
    }

    if integral["wh"] is None:
        block["reason"] = "power_not_reported" if power_samples < 2 else "no_continuous_window"
        return block
    if duration is None:
        # There is no total energy before the run ends; the value so far is carried
        # but it is NOT the RUN's energy.
        block["reason"] = "run_in_progress"
        block["wh"] = integral["wh"]
        return block
    if coverage is not None and coverage > 1.0:
        if window is None and coverage > COVERAGE_OVERRUN_TOLERANCE:
            # Cannot clip without knowing the window: the part of the measured energy
            # that belongs to the run is unknown. Rounding coverage to 1 would be made up.
            block["reason"] = "telemetry_exceeds_run"
            block["wh"] = integral["wh"]
            block["coverage_ratio"] = None
            return block
        # Coverage clipped by the window can exceed 1 only by second rounding.
        coverage = 1.0
        block["coverage_ratio"] = coverage
    if coverage is not None and coverage < MIN_COVERAGE:
        # The measured window is a small part of the run. The value is carried but
        # it is NOT THE RUN'S ENERGY; so `measured` stays False.
        block["reason"] = "partial_coverage"
        block["wh"] = integral["wh"]
        return block

    wh = float(integral["wh"])
    block["measured"] = True
    block["wh"] = round(wh, 4)
    block["kwh"] = round(wh / WH_PER_KWH, 6)
    block["carbon"] = carbon_grams(block["kwh"], region)
    return block


def summarize(
    *,
    duration_seconds: int | None,
    throughput: dict[str, Any] | None,
    final_metrics: dict[str, Any] | None,
    peak_vram_mb: int | None = None,
    peak_host_ram_mb: int | None = None,
    telemetry: list[dict[str, Any]] | None = None,
    region: str = "TR",
    window_start: float | None = None,
    accelerator_backend: str | None = None,
    unified_memory: bool = False,
    is_mock: bool = False,
    peak_method: str | None = None,
) -> dict[str, Any]:
    """Resource summary of the run. Fields that cannot be computed stay None, not made up."""
    throughput = throughput or {}
    final_metrics = final_metrics or {}
    telemetry = telemetry or []

    duration = _numeric(duration_seconds)
    tokens_per_second = _numeric(throughput.get("tokens_per_sec"))
    energy = energy_summary(
        telemetry, duration_seconds=duration, region=region, window_start=window_start
    )

    return {
        "duration_seconds": int(duration) if duration is not None else None,
        # The SAME per-run definition as the dashboard and quota (a demo run uses no GPU).
        "gpu_hours": None if is_mock else gpu_hours(duration),
        "gpu_hours_definition": GPU_HOURS_DEFINITION,
        "peak_vram_mb": peak_vram_mb,
        "peak_memory": peak_memory_label(
            peak_vram_mb, accelerator_backend, unified_memory=unified_memory, method=peak_method
        ),
        # Host memory peak of the job container (cgroup anon + shmem).
        "peak_host_ram_mb": peak_host_ram_mb,
        "tokens_per_second": tokens_per_second,
        # Total tokens seen by training. Derived from the average speed measured over
        # the run, so it is an ESTIMATE and is marked as such.
        "total_tokens": (
            int(tokens_per_second * duration)
            if tokens_per_second is not None and duration
            else None
        ),
        "total_tokens_is_estimate": True,
        "total_flops": _numeric(final_metrics.get("train/total_flos")),
        # Old fields: filled only if energy was REALLY measured.
        "energy_wh": energy["wh"] if energy["measured"] else None,
        "energy_kwh": energy["kwh"],
        "energy": energy,
    }


async def run_usage(session: Any, run: Any) -> dict[str, Any]:
    """Resource summary of a run - reads telemetry and passes it to `summarize`.

    This read was copied the same way in TWO places (run API and run report).
    It was moved to one place when a third reader (compliance file) was added:
    if the energy calculation were done under different conditions in three
    places, the screen, the report and the file could show different energy
    values for the same run.
    """
    from sqlalchemy import select

    from app.core.config import settings
    from app.models.infra import ComputeNode
    from app.models.training import GpuTelemetry, TrainingJob

    rows = (
        await session.execute(
            select(GpuTelemetry.ts, GpuTelemetry.power_watts)
            .where(GpuTelemetry.run_id == run.id)
            .order_by(GpuTelemetry.ts)
        )
    ).all()
    node = (
        await session.execute(
            select(ComputeNode.backend, ComputeNode.unified_memory)
            .join(TrainingJob, TrainingJob.node_id == ComputeNode.id)
            .where(TrainingJob.id == run.job_id)
        )
    ).first()
    created_at = getattr(run, "created_at", None)
    return summarize(
        duration_seconds=run.duration_seconds,
        throughput=run.throughput_json,
        final_metrics=run.final_metrics_json,
        peak_vram_mb=run.peak_vram_mb,
        peak_host_ram_mb=getattr(run, "peak_host_ram_mb", None),
        telemetry=[{"ts": ts.timestamp(), "power_watts": power} for ts, power in rows],
        region=settings.carbon_intensity_region,
        # Telemetry is clipped to the RUN WINDOW: the run row is created when the job
        # starts and the duration is measured from that moment (see runner._record_outcome).
        window_start=created_at.timestamp() if created_at is not None else None,
        accelerator_backend=node.backend if node is not None else None,
        unified_memory=bool(node.unified_memory) if node is not None else False,
        is_mock=bool(getattr(run, "is_mock", False)),
        peak_method=getattr(run, "peak_vram_method", None),
    )
