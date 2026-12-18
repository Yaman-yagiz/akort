"""Report of a single training run (Markdown).

Why it exists - and how it differs from the model card
------------------------------------------------------
`model_card.py` describes a model VERSION, is in English and uses the Hugging
Face format: it goes outside, to others. This document describes a single
RUN, is in Turkish and stays inside - a page of the lab notebook.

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
"olculmedi" (not measured).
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
UNKNOWN = "ölçülmedi"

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
        return "evet" if value else "hayır"
    if isinstance(value, float):
        return f"{value:,.4f}".rstrip("0").rstrip(".") + suffix
    if isinstance(value, int):
        return f"{value:,}".replace(",", ".") + suffix
    return f"{value}{suffix}"


def _table(rows: list[tuple[str, str]], headers: tuple[str, str] = ("Alan", "Değer")) -> list[str]:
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
        return f"{hours} sa {minutes} dk {secs} sn"
    if minutes:
        return f"{minutes} dk {secs} sn"
    return f"{secs} sn"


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
            "**Bu bir mock koşudur.** Gerçek eğitim yapılmadı; sayılar "
            "hiçbir model hakkında bilgi vermez."
        )
    if run.auto_downscaled:
        change = run.downscale_note or "not yok"
        if getattr(job, "retry_of_job_id", None) is not None:
            # This run is a shrunk retry after an OOM.
            notes.append(
                "**Yapılandırma otomatik küçültüldü.** İstediğiniz ayarlarla değil, "
                f"donanıma sığan ayarlarla eğitildi: {change}"
            )
        else:
            # This run stopped with OOM; the shrunk attempt is queued as a separate job.
            notes.append(
                "**Koşu bellek yetersizliğiyle (OOM) durdu.** Yapılandırma küçültüldü ve "
                f"iş bir kez yeniden kuyruğa alındı: {change}"
            )
    if job.status in FAILED_STATUSES:
        notes.append(
            f"**Koşu `{job.status}` durumunda bitti.** "
            f"{job.error_message or 'Hata mesajı kayıtlı değil.'}"
        )
    elif job.status not in TERMINAL_STATUSES:
        notes.append(
            f"**Koşu henüz bitmedi** (`{job.status}`). Aşağıdaki sayılar "
            "eksik olabilir; rapor koşu bittikten sonra yeniden üretilmelidir."
        )

    energy = context.resource_usage.get("energy") or {}
    if not energy.get("measured"):
        reason = {
            "power_not_reported": (
                "donanım güç ölçümü bildirmiyor (Apple MPS ve güç sayacı sunmayan bazı NVIDIA "
                "kartları)"
            ),
            "partial_coverage": (
                f"telemetri koşunun yalnızca %{(energy.get('coverage_ratio') or 0) * 100:.0f}"
                "'ini kapsıyor"
            ),
            "no_continuous_window": "kesintisiz ölçüm penceresi yok",
            "run_in_progress": "koşu sürüyor; o ana kadarki değer koşunun enerjisi değildir",
            "telemetry_exceeds_run": (
                "telemetri koşudan uzun ve koşunun penceresi bilinmiyor; ölçülen enerjinin "
                "koşuya ait kısmı ayrılamıyor"
            ),
        }.get(str(energy.get("reason")), "nedeni kayıtlı değil")
        notes.append(f"**Enerji ölçülmedi:** {reason}. kWh ve karbon raporlanmıyor.")

    if not context.versions:
        notes.append(
            "**Bu koşudan model versiyonu üretilmemiş.** Kayıt defterine girmeyen "
            "bir koşu değerlendirilemez ve export edilemez."
        )
    elif not context.evaluations:
        notes.append(
            "**Değerlendirme yapılmamış.** Eğitim metrikleri (loss) modelin ne kadar "
            "iyi olduğunu söylemez; bunun için bir değerlendirme seti gerekir."
        )
    else:
        for eval_run, suite in context.evaluations:
            confidence = (eval_run.results_json or {}).get("confidence") or {}
            if confidence.get("underpowered"):
                detectable = confidence.get("minimum_detectable_difference")
                notes.append(
                    f"**`{suite.name}` seti küçük** ({confidence.get('sample_count')} örnek): "
                    f"bu boyutta ancak {_fmt(detectable)} büyüklüğünde bir fark "
                    "gürültüden ayrılabilir."
                )

    if context.dataset_version and not context.dataset_version.split_hash:
        notes.append("**Split hash'i yok.** Aynı bölünmeyle tekrar eğitim garanti edilemez.")
    return notes


def _config_section(context: _Context) -> list[str]:
    config = context.job.config_json or {}
    if not config:
        return ["## Yapılandırma", "", "Kayıtlı yapılandırma yok.", ""]
    rows = [(f"`{k}`", _fmt(v)) for k, v in sorted(config.items())]
    return ["## Yapılandırma", "", *_table(rows, ("Parametre", "Değer")), ""]


def _resource_section(context: _Context) -> list[str]:
    usage = context.resource_usage
    energy = usage.get("energy") or {}
    rows = [
        ("Süre", _duration(usage.get("duration_seconds"))),
        ("GPU-saat", _fmt(usage.get("gpu_hours"))),
        (
            # On MPS this number is not GPU VRAM but the RSS of the process tree
            # (see resources.peak_memory_label).
            "Tepe bellek (süreç RSS, birleşik bellek)"
            if (usage.get("peak_memory") or {}).get("kind") == "process_rss"
            else "Tepe VRAM",
            _fmt(usage.get("peak_vram_mb"), " MB"),
        ),
        ("Tepe host RAM (iş konteyneri)", _fmt(usage.get("peak_host_ram_mb"), " MB")),
        ("Hız", _fmt(usage.get("tokens_per_second"), " token/sn")),
        (
            "Toplam token",
            f"{_fmt(usage.get('total_tokens'))} (ortalama hızdan türetilmiş tahmin)"
            if usage.get("total_tokens")
            else UNKNOWN,
        ),
        ("Toplam FLOP", _fmt(usage.get("total_flops"))),
    ]
    if energy.get("measured"):
        rows.append(("Enerji", f"{_fmt(energy.get('wh'))} Wh ({_fmt(energy.get('kwh'))} kWh)"))
        carbon = energy.get("carbon")
        if carbon:
            rows.append(
                (
                    "Karbon",
                    f"{_fmt(carbon['grams_co2e'])} gCO2e "
                    f"({carbon['region']} şebekesi, {carbon['intensity_g_per_kwh']} g/kWh, "
                    f"{carbon['as_of']} yıllık ortalama)",
                )
            )
    else:
        rows.append(
            (
                "Enerji",
                f"{UNKNOWN} — güç örneği: {energy.get('power_sample_count', 0)}/"
                f"{energy.get('telemetry_sample_count', 0)}",
            )
        )
    return ["## Kaynak tüketimi", "", *_table(rows, ("Ölçüm", "Değer")), ""]


def _data_section(context: _Context) -> list[str]:
    version, dataset = context.dataset_version, context.dataset
    if version is None:
        return ["## Veri", "", "Bu koşuya bağlı bir veri seti versiyonu yok.", ""]
    rows = [
        ("Veri seti", dataset.name if dataset else UNKNOWN),
        ("Versiyon", f"v{version.version_no}"),
        ("Satır", _fmt(version.row_count)),
        ("Format", dataset.dataset_format if dataset else UNKNOWN),
        ("İçerik hash", f"`{version.content_hash[:16]}…`" if version.content_hash else UNKNOWN),
        ("Split hash", f"`{version.split_hash[:16]}…`" if version.split_hash else UNKNOWN),
    ]
    return ["## Veri", "", *_table(rows, ("Alan", "Değer")), ""]


def _result_section(context: _Context) -> list[str]:
    lines = ["## Sonuç", ""]
    metrics = context.run.final_metrics_json or {}
    numeric = {k: v for k, v in metrics.items() if isinstance(v, int | float)}
    if numeric:
        lines += [
            "### Eğitim metrikleri",
            "",
            "> Eğitim metrikleri modelin **iyi** olduğunu göstermez; yalnızca "
            "optimizasyonun ilerlediğini gösterir.",
            "",
            *_table([(f"`{k}`", _fmt(v)) for k, v in sorted(numeric.items())], ("Metrik", "Değer")),
            "",
        ]

    best = next((c for c in context.checkpoints if c.is_best), None)
    if context.checkpoints:
        lines += [
            "### Checkpoint",
            "",
            *_table(
                [
                    ("Sayı", _fmt(len(context.checkpoints))),
                    (
                        "En iyi",
                        f"adım {best.step} ({best.metric_key}={_fmt(best.metric_value)})"
                        if best
                        else "işaretlenmemiş",
                    ),
                ]
            ),
            "",
        ]

    if context.evaluations:
        latest, repeats = _latest_per_suite(context.evaluations)
        lines += ["### Değerlendirme", ""]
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
            heading = f"**{suite.name}** — {_fmt(sample_count)} örnek"
            if earlier:
                heading += f" · bu sette {earlier} daha eski koşu var, en yenisi gösteriliyor"
            lines += [heading, "", *_table(rows, ("Metrik", "Değer")), ""]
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
        ("Şablon", f"`{context.job.template_key}` v{context.job.template_version}"),
        ("Taban model", str(context.base_model.hf_id) if context.base_model else UNKNOWN),
        ("Seed", _fmt(context.run.seed)),
        ("Deterministik", _fmt(repro.get("deterministic"))),
        ("Git commit", f"`{git.get('commit', '')[:12]}`" if git.get("commit") else UNKNOWN),
        ("Sağlayıcı", context.job.provider_kind),
        (
            "Donanım profili",
            profile.name if profile else (context.job.hardware_profile_key or UNKNOWN),
        ),
        ("Host", str(host.get("platform") or UNKNOWN)),
        ("MLflow run", f"`{context.run.mlflow_run_id}`" if context.run.mlflow_run_id else UNKNOWN),
    ]
    return ["## Tekrarlanabilirlik", "", *_table(rows), ""]


async def build_report(session: AsyncSession, run: TrainingRun) -> str:
    """Markdown report of the run."""
    context = await _load(session, run)
    job = context.job

    lines = [
        f"# Koşu raporu — {job.name}",
        "",
        f"> Üretildi: {utcnow().strftime('%Y-%m-%d %H:%M UTC')} · "
        f"Koşu `{run.id}` · Durum `{job.status}`",
        "",
        *_table(
            [
                ("Proje", context.project.name if context.project else UNKNOWN),
                ("Model", context.fine_tuned.name if context.fine_tuned else UNKNOWN),
                (
                    "Versiyon",
                    ", ".join(f"v{v.version_no} ({v.status})" for v in context.versions)
                    or "üretilmedi",
                ),
                ("Başladı", _moment(job.started_at)),
                ("Bitti", _moment(job.finished_at)),
            ]
        ),
        "",
    ]

    notes = warnings(context)
    if notes:
        lines += ["## Dikkat", "", *[f"- {n}" for n in notes], ""]
    else:
        lines += [
            "## Dikkat",
            "",
            "Kayıtlı veride uyarı gerektiren bir durum yok.",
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
        "Bu rapor yalnızca **kayıtlı** değerlerden üretilir. Ölçülmemiş her alan "
        "`ölçülmedi` yazar; hiçbir sayı tahmin edilmez.",
        "",
    ]
    return "\n".join(lines)
