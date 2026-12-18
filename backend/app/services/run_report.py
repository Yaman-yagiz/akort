"""Report of a single training run (Markdown).

Why it exists - and how it differs from the model card
------------------------------------------------------
`model_card.py` describes a model VERSION, is in English and uses the Hugging
Face format: it goes outside, to others. This document describes a single
RUN and stays inside - a page of the lab notebook.

The platform data is already visible on screen; this report adds three things:

  1. **One piece.** Configuration, data, resources, results and
     reproducibility info sit in five separate tabs today. After thirty runs,
     nobody browses five tabs to answer "which one was what".
  2. **A frozen moment.** Checkpoints get deleted, the dataset moves to a new
     version, the profile changes. The report carries the truth at the moment
     it was generated.
  3. **The interpreted form.** The screen shows the numbers; the report also
     writes the warnings DERIVED from them: was an automatic shrink done, was
     energy really measured, was an evaluation run, is the gold set big
     enough.

Of the three, only the last is new information; the first two are format.
The report PRODUCES no new numbers - a field that is not recorded says
"not measured".
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.base import utcnow
from app.models.dataset import Dataset, DatasetVersion
from app.models.enums import TERMINAL_JOB_STATUSES, EvaluationStatus, JobStatus
from app.models.evaluation import EvaluationRun, EvaluationSuite
from app.models.identity import Project
from app.models.model import BaseModelCatalog, FineTunedModel, ModelVersion
from app.models.outputs import Checkpoint
from app.models.training import TrainingJob, TrainingRun
from app.services import hardware, resources
from app.services import registry as registry_service

# The number of configuration fields written to the report is not limited: the
# template's whole resolved config is carried. A field left out could be the
# one that explains why the run gave that result.

# A single spelling for an unknown value. "-" or leaving it empty gives the
# impression that the value is zero.
UNKNOWN = "not measured"

# Statuses are derived from the ENUM. A hand-written string (like "succeeded")
# silently becomes wrong when the enum changes; exactly that happened in the
# first version of this report and every successful run was marked "failed".
FAILED_STATUSES = frozenset(
    {str(JobStatus.FAILED), str(JobStatus.CANCELLED), str(JobStatus.ORPHANED)}
)
TERMINAL_STATUSES = frozenset(str(status) for status in TERMINAL_JOB_STATUSES) | {
    str(JobStatus.ORPHANED)
}


def _fmt(value: Any, suffix: str = "") -> str:
    if value is None:
        return UNKNOWN
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:,.4f}".rstrip("0").rstrip(".") + suffix
    if isinstance(value, int):
        return f"{value:,}" + suffix
    return f"{value}{suffix}"


def _table(rows: list[tuple[str, str]], headers: tuple[str, str] = ("Field", "Value")) -> list[str]:
    lines = [f"| {headers[0]} | {headers[1]} |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in rows]
    return lines


def _moment(value: Any) -> str:
    return value.strftime("%Y-%m-%d %H:%M") if value else UNKNOWN


def _duration(seconds: int | None) -> str:
    if not seconds:
        return UNKNOWN
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes} min {secs} s"
    if minutes:
        return f"{minutes} min {secs} s"
    return f"{secs} s"


class _Context:
    """Everything that goes into the report. Collected in one query, then formatted."""

    def __init__(self) -> None:
        self.run: TrainingRun
        self.job: TrainingJob
        self.project: Project | None = None
        self.dataset: Dataset | None = None
        self.dataset_version: DatasetVersion | None = None
        self.base_model: BaseModelCatalog | None = None
        self.fine_tuned: FineTunedModel | None = None
        self.versions: list[ModelVersion] = []
        self.checkpoints: list[Checkpoint] = []
        self.evaluations: list[tuple[EvaluationRun, EvaluationSuite]] = []
        self.resource_usage: dict[str, Any] = {}


async def _load(session: AsyncSession, run: TrainingRun) -> _Context:
    context = _Context()
    context.run = run
    context.job = (
        await session.execute(select(TrainingJob).where(TrainingJob.id == run.job_id))
    ).scalar_one()
    context.project = (
        await session.execute(select(Project).where(Project.id == run.project_id))
    ).scalar_one_or_none()

    if context.job.dataset_version_id:
        context.dataset_version = (
            await session.execute(
                select(DatasetVersion).where(DatasetVersion.id == context.job.dataset_version_id)
            )
        ).scalar_one_or_none()
        if context.dataset_version:
            context.dataset = (
                await session.execute(
                    select(Dataset).where(Dataset.id == context.dataset_version.dataset_id)
                )
            ).scalar_one_or_none()
    if context.job.base_model_id:
        context.base_model = (
            await session.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.id == context.job.base_model_id)
            )
        ).scalar_one_or_none()
    if context.job.fine_tuned_model_id:
        context.fine_tuned = (
            await session.execute(
                select(FineTunedModel).where(FineTunedModel.id == context.job.fine_tuned_model_id)
            )
        ).scalar_one_or_none()

    context.checkpoints = list(
        (
            await session.execute(
                select(Checkpoint)
                .where(Checkpoint.run_id == run.id, Checkpoint.deleted_at.is_(None))
                .order_by(Checkpoint.step)
            )
        ).scalars()
    )
    context.versions = list(
        (
            await session.execute(
                select(ModelVersion)
                .where(ModelVersion.source_run_id == run.id)
                .order_by(ModelVersion.version_no)
            )
        ).scalars()
    )
    if context.versions:
        rows = (
            await session.execute(
                select(EvaluationRun, EvaluationSuite)
                .join(EvaluationSuite, EvaluationSuite.id == EvaluationRun.suite_id)
                .where(
                    EvaluationRun.model_version_id.in_([v.id for v in context.versions]),
                    EvaluationRun.status == str(EvaluationStatus.COMPLETED),
                )
                .order_by(EvaluationRun.finished_at)
            )
        ).all()
        context.evaluations = [(run, suite) for run, suite in rows]

    context.resource_usage = await _resource_usage(session, run)
    return context


async def _resource_usage(session: AsyncSession, run: TrainingRun) -> dict[str, Any]:
    return await resources.run_usage(session, run)


def warnings(context: _Context) -> list[str]:
    """Warnings DERIVED from the recorded data.

    This is the only section of the report that goes beyond the screen: instead
    of showing the numbers it says what they mean.
    """
    notes: list[str] = []
    run, job = context.run, context.job

    if run.is_mock:
        notes.append(
            "**This is a mock run.** No real training was done; the numbers "
            "say nothing about any model."
        )
    if run.auto_downscaled:
        change = run.downscale_note or "no note"
        if getattr(job, "retry_of_job_id", None) is not None:
            # This run is a shrunk retry after an OOM.
            notes.append(
                "**The configuration was shrunk automatically.** It trained not with the "
                f"settings you asked for but with settings that fit the hardware: {change}"
            )
        else:
            # This run stopped with OOM; the shrunk attempt is queued as a separate job.
            notes.append(
                "**The run stopped for running out of memory (OOM).** The configuration was "
                f"shrunk and the job was requeued once: {change}"
            )
    if job.status in FAILED_STATUSES:
        notes.append(
            f"**The run ended in the `{job.status}` state.** "
            f"{job.error_message or 'No error message was recorded.'}"
        )
    elif job.status not in TERMINAL_STATUSES:
        notes.append(
            f"**The run has not finished yet** (`{job.status}`). The numbers below "
            "may be incomplete; generate the report again after the run finishes."
        )

    energy = context.resource_usage.get("energy") or {}
    if not energy.get("measured"):
        reason = {
            "power_not_reported": (
                "the hardware does not report power measurements (Apple MPS and "
                "some NVIDIA cards without a power counter)"
            ),
            "partial_coverage": (
                f"telemetry covers only {(energy.get('coverage_ratio') or 0) * 100:.0f}% of the run"
            ),
            "no_continuous_window": "no continuous measurement window",
            "run_in_progress": "the run is still going; the value so far is not the run's energy",
            "telemetry_exceeds_run": (
                "telemetry is longer than the run and the run's window is unknown; the part of "
                "the measured energy that belongs to the run cannot be separated"
            ),
        }.get(str(energy.get("reason")), "reason not recorded")
        notes.append(f"**Energy not measured:** {reason}. kWh and carbon are not reported.")

    if not context.versions:
        notes.append(
            "**No model version was produced from this run.** A run that is not in "
            "the registry cannot be evaluated or exported."
        )
    elif not context.evaluations:
        notes.append(
            "**No evaluation was run.** Training metrics (loss) do not say how good "
            "the model is; that needs an evaluation set."
        )
    else:
        for eval_run, suite in context.evaluations:
            confidence = (eval_run.results_json or {}).get("confidence") or {}
            if confidence.get("underpowered"):
                detectable = confidence.get("minimum_detectable_difference")
                notes.append(
                    f"**The `{suite.name}` set is small** ({confidence.get('sample_count')} "
                    f"samples): at this size only a difference of {_fmt(detectable)} "
                    "or more can be told apart from noise."
                )

    if context.dataset_version and not context.dataset_version.split_hash:
        notes.append("**Split hash missing.** Retraining with the same split cannot be guaranteed.")
    return notes


def _config_section(context: _Context) -> list[str]:
    config = context.job.config_json or {}
    if not config:
        return ["## Configuration", "", "No configuration recorded.", ""]
    rows = [(f"`{k}`", _fmt(v)) for k, v in sorted(config.items())]
    return ["## Configuration", "", *_table(rows, ("Parameter", "Value")), ""]


def _resource_section(context: _Context) -> list[str]:
    usage = context.resource_usage
    energy = usage.get("energy") or {}
    rows = [
        ("Duration", _duration(usage.get("duration_seconds"))),
        ("GPU hours", _fmt(usage.get("gpu_hours"))),
        (
            # On MPS this number is not GPU VRAM but the RSS of the process tree
            # (see resources.peak_memory_label).
            "Peak memory (process RSS, unified memory)"
            if (usage.get("peak_memory") or {}).get("kind") == "process_rss"
            else "Peak VRAM",
            _fmt(usage.get("peak_vram_mb"), " MB"),
        ),
        ("Peak host RAM (job container)", _fmt(usage.get("peak_host_ram_mb"), " MB")),
        ("Speed", _fmt(usage.get("tokens_per_second"), " tokens/s")),
        (
            "Total tokens",
            f"{_fmt(usage.get('total_tokens'))} (estimate derived from the average speed)"
            if usage.get("total_tokens")
            else UNKNOWN,
        ),
        ("Total FLOPs", _fmt(usage.get("total_flops"))),
    ]
    if energy.get("measured"):
        rows.append(("Energy", f"{_fmt(energy.get('wh'))} Wh ({_fmt(energy.get('kwh'))} kWh)"))
        carbon = energy.get("carbon")
        if carbon:
            rows.append(
                (
                    "Carbon",
                    f"{_fmt(carbon['grams_co2e'])} gCO2e "
                    f"({carbon['region']} grid, {carbon['intensity_g_per_kwh']} g/kWh, "
                    f"{carbon['as_of']} annual average)",
                )
            )
    else:
        rows.append(
            (
                "Energy",
                f"{UNKNOWN} — power samples: {energy.get('power_sample_count', 0)}/"
                f"{energy.get('telemetry_sample_count', 0)}",
            )
        )
    return ["## Resource usage", "", *_table(rows, ("Measurement", "Value")), ""]


def _data_section(context: _Context) -> list[str]:
    version, dataset = context.dataset_version, context.dataset
    if version is None:
        return ["## Data", "", "No dataset version is linked to this run.", ""]
    rows = [
        ("Dataset", dataset.name if dataset else UNKNOWN),
        ("Version", f"v{version.version_no}"),
        ("Rows", _fmt(version.row_count)),
        ("Format", dataset.dataset_format if dataset else UNKNOWN),
        ("Content hash", f"`{version.content_hash[:16]}…`" if version.content_hash else UNKNOWN),
        ("Split hash", f"`{version.split_hash[:16]}…`" if version.split_hash else UNKNOWN),
    ]
    return ["## Data", "", *_table(rows, ("Field", "Value")), ""]


def _result_section(context: _Context) -> list[str]:
    lines = ["## Results", ""]
    metrics = context.run.final_metrics_json or {}
    numeric = {k: v for k, v in metrics.items() if isinstance(v, int | float)}
    if numeric:
        lines += [
            "### Training metrics",
            "",
            "> Training metrics do not show that the model is **good**; they only "
            "show that the optimization is progressing.",
            "",
            *_table([(f"`{k}`", _fmt(v)) for k, v in sorted(numeric.items())], ("Metric", "Value")),
            "",
        ]

    best = next((c for c in context.checkpoints if c.is_best), None)
    if context.checkpoints:
        lines += [
            "### Checkpoint",
            "",
            *_table(
                [
                    ("Count", _fmt(len(context.checkpoints))),
                    (
                        "Best",
                        f"step {best.step} ({best.metric_key}={_fmt(best.metric_value)})"
                        if best
                        else "not marked",
                    ),
                ]
            ),
            "",
        ]

    if context.evaluations:
        latest, repeats = _latest_per_suite(context.evaluations)
        lines += ["### Evaluation", ""]
        for eval_run, suite in latest:
            results = eval_run.results_json or {}
            confidence = results.get("confidence") or {}
            intervals = confidence.get("intervals") or {}
            primary = registry_service.guess_primary_metric(results)
            rows = []
            for key, value in sorted(results.items()):
                if not isinstance(value, int | float):
                    continue
                interval = intervals.get(key)
                if isinstance(interval, list) and len(interval) == 2:
                    half = (interval[1] - interval[0]) / 2
                    shown = f"{value:.4f} ± {half:.4f} ({interval[0]:.3f} – {interval[1]:.3f})"
                else:
                    shown = _fmt(float(value))
                rows.append((f"`{key}`" + (" ⬅" if key == primary else ""), shown))
            # The sample count is read from the uncertainty block first, otherwise
            # from the `support` field: evaluations run before uncertainty was added
            # do not carry that block, and writing "?" is unnecessary.
            sample_count = confidence.get("sample_count") or results.get("support")
            earlier = repeats.get(str(suite.id), 0)
            heading = f"**{suite.name}** — {_fmt(sample_count)} samples"
            if earlier:
                heading += f" · {earlier} older runs of this set exist; the newest is shown"
            lines += [heading, "", *_table(rows, ("Metric", "Value")), ""]
    return lines


def _latest_per_suite(
    evaluations: list[tuple[EvaluationRun, EvaluationSuite]],
) -> tuple[list[tuple[EvaluationRun, EvaluationSuite]], dict[str, int]]:
    """ONLY the newest evaluation for each set.

    The same set can be run many times on the same version. Writing all of them
    with full tables makes the report unreadable; besides, old runs give less
    information because they do not carry the uncertainty block. The NUMBER of
    older ones is still stated - they are not dropped silently.
    """
    # `_load` returns these in ascending `finished_at` order, so the last one
    # written wins.
    newest: dict[str, tuple[EvaluationRun, EvaluationSuite]] = {}
    counts: dict[str, int] = {}
    for eval_run, suite in evaluations:
        key = str(suite.id)
        counts[key] = counts.get(key, 0) + 1
        newest[key] = (eval_run, suite)
    return list(newest.values()), {k: v - 1 for k, v in counts.items()}


def _repro_section(context: _Context) -> list[str]:
    repro = context.run.repro_json or {}
    git = repro.get("git") or {}
    host = repro.get("host") or {}
    profile = hardware.get_profile(context.job.hardware_profile_key or "")
    rows: list[tuple[str, str]] = [
        ("Template", f"`{context.job.template_key}` v{context.job.template_version}"),
        ("Base model", str(context.base_model.hf_id) if context.base_model else UNKNOWN),
        ("Seed", _fmt(context.run.seed)),
        ("Deterministic", _fmt(repro.get("deterministic"))),
        ("Git commit", f"`{git.get('commit', '')[:12]}`" if git.get("commit") else UNKNOWN),
        ("Provider", context.job.provider_kind),
        (
            "Hardware profile",
            profile.name if profile else (context.job.hardware_profile_key or UNKNOWN),
        ),
        ("Host", str(host.get("platform") or UNKNOWN)),
        ("MLflow run", f"`{context.run.mlflow_run_id}`" if context.run.mlflow_run_id else UNKNOWN),
    ]
    return ["## Reproducibility", "", *_table(rows), ""]


async def build_report(session: AsyncSession, run: TrainingRun) -> str:
    """Markdown report of the run."""
    context = await _load(session, run)
    job = context.job

    lines = [
        f"# Run report — {job.name}",
        "",
        f"> Generated: {utcnow().strftime('%Y-%m-%d %H:%M UTC')} · "
        f"Run `{run.id}` · Status `{job.status}`",
        "",
        *_table(
            [
                ("Project", context.project.name if context.project else UNKNOWN),
                ("Model", context.fine_tuned.name if context.fine_tuned else UNKNOWN),
                (
                    "Version",
                    ", ".join(f"v{v.version_no} ({v.status})" for v in context.versions)
                    or "not produced",
                ),
                ("Started", _moment(job.started_at)),
                ("Finished", _moment(job.finished_at)),
            ]
        ),
        "",
    ]

    notes = warnings(context)
    if notes:
        lines += ["## Warnings", "", *[f"- {n}" for n in notes], ""]
    else:
        lines += [
            "## Warnings",
            "",
            "Nothing in the recorded data calls for a warning.",
            "",
        ]

    lines += _result_section(context)
    lines += _resource_section(context)
    lines += _data_section(context)
    lines += _config_section(context)
    lines += _repro_section(context)
    lines += [
        "---",
        "",
        "This report is generated only from **recorded** values. Every unmeasured "
        "field says `not measured`; no number is estimated.",
        "",
    ]
    return "\n".join(lines)
