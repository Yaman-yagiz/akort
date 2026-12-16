"""Model card uretimi (Bolum 5.3 / 9.3).

Kart iki yerde kullanilir ve bu yuzden **Hugging Face Hub bicimindedir**:

1. Arayuzde model versiyonu sayfasinda gosterilir.
2. Hub'a yayinlanirken deponun `README.md` dosyasi olur.

Bu nedenle kart YAML frontmatter tasir (`license`, `base_model`, `tags`,
`model-index`...) ve govdesi Ingilizcedir — Hub'in ortak dili budur ve kart
platformdan cikip baskalarinin okuyacagi bir belgeye donusur.

Dogruluk kurali: karta yalnizca GERCEKTEN olculmus veya kayitli degerler
yazilir. Bilinmeyen alan "bilinmiyor" olarak isaretlenir, uydurulmaz. Ornegin
degerlendirilmemis bir model icin `model-index` bolumu hic uretilmez;
bos bir metrik listesi Hub'da "degerlendirilmis" gibi gorunurdu.
"""

from __future__ import annotations

import json
import re
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.dataset import Dataset, DatasetVersion
from app.models.evaluation import EvaluationRun, EvaluationSuite
from app.models.model import BaseModelCatalog, FineTunedModel, ModelCard, ModelVersion
from app.models.outputs import ExportJob
from app.models.training import TrainingJob, TrainingRun
from app.services import dataset_facts

# Platform gorev tipi -> Hub `pipeline_tag`. Hub'in tanidigi etiketler
# sinirlidir; eslesmeyen gorevler icin etiket YAZILMAZ (yanlis etiket,
# modelin Hub'da yanlis arayuzle acilmasina yol acar).
PIPELINE_TAGS = {
    "llm-sft": "text-generation",
    "llm-preference": "text-generation",
    "llm-cpt": "text-generation",
    "text-classification": "text-classification",
    "token-classification": "token-classification",
    "reranking": "text-classification",
    "embedding": "sentence-similarity",
    "image-classification": "image-classification",
    "asr": "automatic-speech-recognition",
    "audio-classification": "audio-classification",
}

# Hub'in `model-index` icinde tanidigi metrik tipleri.
METRIC_TYPES = {
    "accuracy": "accuracy",
    "f1": "f1",
    "f1_macro": "f1",
    "f1_micro": "f1",
    "precision": "precision",
    "recall": "recall",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "wer": "wer",
    "cer": "cer",
    "perplexity": "perplexity",
    "exact_match": "exact_match",
    "rouge": "rouge",
    "mrr": "mrr",
}

_TEMPLATE_TAGS = {
    "llm-sft-lora": ("peft", "lora", "qlora", "sft"),
    "llm-orpo-lora": ("peft", "lora", "orpo", "dpo", "preference-optimization"),
    "llm-continued-pretrain": ("peft", "lora", "continued-pretraining"),
    "text-classification": ("transformers", "text-classification"),
    "token-classification": ("transformers", "token-classification", "ner"),
    "cross-encoder-rerank": ("transformers", "cross-encoder", "reranker"),
    "embedding-finetune": ("sentence-transformers", "feature-extraction"),
    "vision-classification": ("transformers", "vision", "image-classification"),
    "tabular-classification": ("tabular", "gradient-boosting"),
    "asr-whisper-lora": ("peft", "lora", "whisper", "asr"),
    "audio-classification": ("transformers", "audio-classification"),
}

_ADAPTER_TEMPLATES = {
    "llm-sft-lora",
    "llm-orpo-lora",
    "llm-continued-pretrain",
    "asr-whisper-lora",
}

UNKNOWN = "not recorded"


def _yaml_scalar(value: Any) -> str:
    """Tek satirlik YAML degeri. Ozel karakter varsa tirnaklanir."""
    text = str(value)
    if text == "":
        return '""'
    if re.search(r"[:#\[\]{}&*!|>'\"%@`,]|^\s|\s$", text):
        return json.dumps(text, ensure_ascii=False)
    return text


def _yaml_list(name: str, values: list[str], indent: int = 0) -> list[str]:
    pad = " " * indent
    if not values:
        return []
    return [f"{pad}{name}:", *(f"{pad}- {_yaml_scalar(v)}" for v in values)]


def _table(rows: list[tuple[str, str]], headers: tuple[str, str] = ("Field", "Value")) -> str:
    lines = [f"| {headers[0]} | {headers[1]} |", "|---|---|"]
    lines.extend(f"| {name} | {value} |" for name, value in rows)
    return "\n".join(lines)


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


class _CardContext:
    """Karti uretmek icin gereken her sey tek yerde toplanir."""

    def __init__(self) -> None:
        self.model: FineTunedModel
        self.version: ModelVersion
        self.base_model: BaseModelCatalog | None = None
        self.run: TrainingRun | None = None
        self.job: TrainingJob | None = None
        self.dataset: Dataset | None = None
        self.dataset_version: DatasetVersion | None = None
        self.evaluations: list[tuple[EvaluationRun, EvaluationSuite | None]] = []
        self.exports: list[ExportJob] = []
        # Kaynak ozeti (sure, FLOP, enerji). Tek hesap yolu:
        # `resources.run_usage` - ekran, rapor ve dosya ayni sayiyi gorur.
        self.usage: dict[str, Any] = {}

    @property
    def template_key(self) -> str | None:
        return self.job.template_key if self.job is not None else None

    @property
    def is_adapter(self) -> bool:
        return (self.template_key or "") in _ADAPTER_TEMPLATES

    @property
    def base_ref(self) -> str | None:
        if self.base_model is None:
            return None
        return self.base_model.hf_id or self.base_model.local_path

    @property
    def config(self) -> dict[str, Any]:
        return dict(self.job.config_json or {}) if self.job is not None else {}


async def load_context(session: AsyncSession, version: ModelVersion) -> _CardContext:
    """Model versiyonunun soy agaci: model, taban, kosu, is, veri, degerlendirmeler.

    Kart VE uyum dosyasi bunu kullanir. Iki ayri yukleyici olsaydi biri
    bir iliskiyi izler, digeri izlemezdi.
    """
    context = _CardContext()
    context.version = version
    context.model = (
        await session.execute(
            select(FineTunedModel).where(FineTunedModel.id == version.fine_tuned_model_id)
        )
    ).scalar_one()

    if context.model.base_model_id:
        context.base_model = (
            await session.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.id == context.model.base_model_id)
            )
        ).scalar_one_or_none()

    if version.source_run_id:
        context.run = (
            await session.execute(
                select(TrainingRun).where(TrainingRun.id == version.source_run_id)
            )
        ).scalar_one_or_none()
        if context.run is not None:
            context.job = (
                await session.execute(
                    select(TrainingJob).where(TrainingJob.id == context.run.job_id)
                )
            ).scalar_one_or_none()

    if context.job is not None and context.job.dataset_version_id:
        context.dataset_version = (
            await session.execute(
                select(DatasetVersion).where(DatasetVersion.id == context.job.dataset_version_id)
            )
        ).scalar_one_or_none()
        if context.dataset_version is not None:
            context.dataset = (
                await session.execute(
                    select(Dataset).where(Dataset.id == context.dataset_version.dataset_id)
                )
            ).scalar_one_or_none()

    runs = list(
        (
            await session.execute(
                select(EvaluationRun)
                .where(
                    EvaluationRun.model_version_id == version.id,
                    EvaluationRun.status == "completed",
                )
                .order_by(EvaluationRun.finished_at.desc())
            )
        ).scalars()
    )
    for evaluation in runs:
        suite = (
            await session.execute(
                select(EvaluationSuite).where(EvaluationSuite.id == evaluation.suite_id)
            )
        ).scalar_one_or_none()
        context.evaluations.append((evaluation, suite))

    context.exports = list(
        (
            await session.execute(
                select(ExportJob).where(
                    ExportJob.model_version_id == version.id,
                    ExportJob.status == "completed",
                )
            )
        ).scalars()
    )
    if context.run is not None:
        from app.services import resources

        context.usage = await resources.run_usage(session, context.run)
    return context


# --- YAML frontmatter -------------------------------------------------------


def _collect_metrics(context: _CardContext) -> dict[str, float]:
    """Degerlendirme sonuclarindan sayisal metrikleri toplar."""
    metrics: dict[str, float] = {}
    for evaluation, _suite in context.evaluations:
        for key, value in (evaluation.results_json or {}).items():
            if isinstance(value, int | float) and not isinstance(value, bool):
                metrics.setdefault(key, float(value))
    for key, value in (context.version.metrics_snapshot_json or {}).items():
        if isinstance(value, int | float) and not isinstance(value, bool):
            metrics.setdefault(key, float(value))
    return metrics


def _frontmatter(context: _CardContext) -> str:
    lines: list[str] = ["---"]

    license_name = context.base_model.license if context.base_model else None
    if license_name:
        lines.append(f"license: {_yaml_scalar(license_name)}")
        if context.base_model and context.base_model.license_url:
            lines.append(f"license_link: {_yaml_scalar(context.base_model.license_url)}")
    else:
        # Lisans bilinmiyorsa `other` yazilir. Uydurma bir lisans adi
        # (ornegin 'apache-2.0') hukuki olarak yanlis bilgi olurdu.
        lines.append("license: other")

    if context.base_ref:
        lines.append(f"base_model: {_yaml_scalar(context.base_ref)}")

    library = "peft" if context.is_adapter else None
    if context.template_key == "embedding-finetune":
        library = "sentence-transformers"
    elif context.template_key == "tabular-classification":
        library = None
    elif library is None and context.model.modality in {"text", "image", "audio"}:
        library = "transformers"
    if library:
        lines.append(f"library_name: {library}")

    pipeline = PIPELINE_TAGS.get(context.model.task_type)
    if pipeline:
        lines.append(f"pipeline_tag: {pipeline}")

    tags = ["akort", *_TEMPLATE_TAGS.get(context.template_key or "", ())]
    if context.job is not None and context.job.training_backend == "unsloth":
        # Hub'daki yerlesik etiket: Unsloth ile egitilmis modeller.
        tags.append("unsloth")
    if context.job is not None and (context.config.get("quantization") or "").startswith("4bit"):
        tags.append("4-bit")
    lines += _yaml_list("tags", list(dict.fromkeys(tags)))

    if context.dataset is not None:
        # Veri seti bu platformda yereldir; Hub'da bir karsiligi olmayabilir.
        # `datasets` alanina yalnizca ADI yazilir, sahte bir Hub kimligi degil.
        lines += _yaml_list("datasets", [_slug(context.dataset.name)])

    metrics = _collect_metrics(context)
    metric_names = sorted({METRIC_TYPES[k] for k in metrics if k in METRIC_TYPES})
    lines += _yaml_list("metrics", metric_names)

    # model-index YALNIZCA gercek degerlendirme sonucu varsa uretilir.
    if context.evaluations and metric_names:
        lines += [
            "model-index:",
            f"- name: {_yaml_scalar(context.model.name)}",
            "  results:",
        ]
        _first_run, suite = context.evaluations[0]
        lines += [
            "  - task:",
            f"      type: {PIPELINE_TAGS.get(context.model.task_type, context.model.task_type)}",
            "    dataset:",
            f"      name: {_yaml_scalar(suite.name if suite else 'evaluation set')}",
            f"      type: {_yaml_scalar(_slug(suite.name) if suite else 'custom')}",
            "    metrics:",
        ]
        for key, value in sorted(metrics.items()):
            if key not in METRIC_TYPES:
                continue
            lines += [
                f"    - type: {METRIC_TYPES[key]}",
                f"      name: {_yaml_scalar(key)}",
                f"      value: {round(value, 6)}",
            ]

    lines.append("---")
    return "\n".join(lines)


# --- Govde ------------------------------------------------------------------


def _usage_snippet(context: _CardContext) -> list[str]:
    """Modelin nasil yuklenecegini gosteren calisir ornek."""
    base = context.base_ref or "<base-model>"
    template = context.template_key or ""

    if context.is_adapter:
        return [
            "```python",
            "from peft import PeftModel",
            "from transformers import AutoModelForCausalLM, AutoTokenizer",
            "",
            f'base_id = "{base}"',
            'adapter_id = "<your-username>/<this-repo>"',
            "",
            "tokenizer = AutoTokenizer.from_pretrained(base_id)",
            "model = AutoModelForCausalLM.from_pretrained(base_id, device_map='auto')",
            "model = PeftModel.from_pretrained(model, adapter_id)",
            "model.eval()",
            "```",
            "",
            "> This repository contains **LoRA adapter weights only**, not a full model. "
            "The base model above is downloaded separately and must be available to you "
            "under its own license.",
        ]

    if template == "embedding-finetune":
        return [
            "```python",
            "from sentence_transformers import SentenceTransformer",
            "",
            'model = SentenceTransformer("<your-username>/<this-repo>")',
            'vectors = model.encode(["first sentence", "second sentence"])',
            "```",
        ]

    if template == "cross-encoder-rerank":
        return [
            "```python",
            "from sentence_transformers import CrossEncoder",
            "",
            'model = CrossEncoder("<your-username>/<this-repo>")',
            'scores = model.predict([("query", "candidate document")])',
            "```",
        ]

    if template == "tabular-classification":
        return [
            "```python",
            "import joblib",
            "from huggingface_hub import hf_hub_download",
            "",
            'path = hf_hub_download("<your-username>/<this-repo>", "model.joblib")',
            "model = joblib.load(path)",
            "```",
            "",
            "> Feature order and categorical encodings are in `preprocessing.json`. "
            "Inputs must be built the same way or predictions will be meaningless.",
        ]

    auto_class = {
        "text-classification": "AutoModelForSequenceClassification",
        "token-classification": "AutoModelForTokenClassification",
        "image-classification": "AutoModelForImageClassification",
        "audio-classification": "AutoModelForAudioClassification",
        "asr": "AutoModelForSpeechSeq2Seq",
    }.get(context.model.task_type, "AutoModel")
    return [
        "```python",
        f"from transformers import {auto_class}, AutoTokenizer",
        "",
        'model_id = "<your-username>/<this-repo>"',
        "tokenizer = AutoTokenizer.from_pretrained(model_id)",
        f"model = {auto_class}.from_pretrained(model_id)",
        "```",
    ]


def _training_section(context: _CardContext) -> list[str]:
    if context.job is None:
        return []
    config = context.config
    interesting = [
        ("template", context.template_key),
        ("quantization", config.get("quantization")),
        ("lora_r", config.get("lora_r")),
        ("lora_alpha", config.get("lora_alpha")),
        ("lora_dropout", config.get("lora_dropout")),
        ("target_modules", ", ".join(config.get("target_modules", [])) or None),
        ("max_seq_length", config.get("max_seq_length")),
        ("learning_rate", config.get("learning_rate")),
        ("lr_scheduler", config.get("lr_scheduler")),
        ("warmup_ratio", config.get("warmup_ratio")),
        # `max_steps` verildiyse egitimi o belirler ve `num_epochs` ancak
        # bir ust sinirdir: 20 adimlik (0.91 epoch) bir kosu kartta
        # yalnizca "num_epochs 3.0" gorunuyordu.
        ("max_steps", config.get("max_steps") or None),
        ("num_epochs", config.get("num_epochs")),
        ("per_device_batch_size", config.get("per_device_batch_size")),
        ("gradient_accumulation_steps", config.get("gradient_accumulation_steps")),
        (
            "effective_batch_size",
            (config.get("per_device_batch_size") or 0)
            * (config.get("gradient_accumulation_steps") or 0)
            or None,
        ),
        ("optimizer", config.get("optim")),
        ("weight_decay", config.get("weight_decay")),
        ("max_grad_norm", config.get("max_grad_norm")),
        ("gradient_checkpointing", config.get("gradient_checkpointing")),
        ("bf16", config.get("bf16")),
        ("seed", config.get("seed")),
    ]
    rows = [(name, f"`{value}`") for name, value in interesting if value is not None]
    if not rows:
        return []

    section = ["## Training procedure", "", "### Hyperparameters", "", _table(rows), ""]

    if context.run is not None:
        run = context.run
        usage = context.usage or {}
        peak = usage.get("peak_memory") or {}
        # Sayinin neyi olctugu satirin adinda (services/resources.peak_memory_label);
        # degerler MiB'dir (eskiden "MB" yaziyordu).
        peak_names = {
            "process_rss": "Peak process memory (RSS, Apple Silicon unified memory)",
            "process_unified": "Peak training-process memory (allocator + RSS, unified memory)",
            "process_allocator": "Peak GPU memory (training-process allocator)",
            "unified_device_delta": "Peak system-memory increase (unified memory)",
            "gpu_memory": "Peak VRAM (increase over pre-run usage)",
            "gpu_memory_total": "Peak VRAM (device total)",
        }
        peak_row = (
            peak_names.get(str(peak.get("kind")), "Peak VRAM"),
            f"{run.peak_vram_mb} MiB" if run.peak_vram_mb else UNKNOWN,
        )
        measured = [
            ("Duration", f"{run.duration_seconds} s" if run.duration_seconds else UNKNOWN),
            peak_row,
            (
                "Mean GPU utilization",
                f"{run.avg_gpu_utilization:.0f}%" if run.avg_gpu_utilization else UNKNOWN,
            ),
            ("Total steps", str(run.total_steps) if run.total_steps else UNKNOWN),
            (
                "Steps / epochs completed",
                f"{run.current_step} steps, {run.current_epoch:.2f} epochs"
                if run.current_step
                else UNKNOWN,
            ),
            ("Final loss", str(run.final_metrics_json.get("train/loss", UNKNOWN))),
        ]
        flops = usage.get("total_flops")
        measured.append(
            ("Training compute", f"{flops:.3e} FLOP" if isinstance(flops, int | float) else UNKNOWN)
        )
        # Enerji birinci sinif alan: olculduyse deger ve kapsama,
        # olculmediyse NEDEN. Bos birakmak "sifir" sanilabilir.
        energy = usage.get("energy") or {}
        if energy.get("measured"):
            carbon = energy.get("carbon") or {}
            measured.append(
                (
                    "Energy",
                    f"{energy.get('kwh')} kWh (coverage "
                    f"{(energy.get('coverage_ratio') or 0) * 100:.0f}%)"
                    + (
                        f", ~{carbon.get('grams_co2e')} g CO2e ({carbon.get('region')})"
                        if carbon.get("grams_co2e") is not None
                        else ""
                    ),
                )
            )
        else:
            measured.append(
                (
                    "Energy",
                    f"not measured ({energy.get('reason') or 'no power telemetry'})",
                )
            )
        # Kokeni acik yaz: "Framework versions" tablosundaki `image_ref`
        # registry'nin BILDIRDIGI imajdir. Kosu `local-process` ile host
        # uzerinde yapildiysa o imaj hic calismamistir; ikisini ayirmadan
        # birakmak karti yaniltici yapar.
        if context.job is not None and context.job.provider_kind:
            measured.append(("Compute provider", f"`{context.job.provider_kind}`"))
        if context.job is not None and context.job.training_backend:
            # Hangi motorun egittigi (Hugging Face / Unsloth); surumu asagida.
            measured.append(("Training backend", f"`{context.job.training_backend}`"))
        section += [
            "### Measured during training",
            "",
            "These are recorded values, not estimates.",
            "",
            _table(measured, ("Measurement", "Value")),
            "",
        ]

    versions = ((context.run.repro_json or {}).get("library_versions") or {}) if context.run else {}
    if versions:
        section += [
            "### Framework versions",
            "",
            _table([(name, f"`{value}`") for name, value in sorted(versions.items())]),
            "",
        ]
    return section


def _evaluation_section(context: _CardContext) -> list[str]:
    if not context.evaluations:
        return [
            "## Evaluation",
            "",
            "> **This model has not been evaluated.** No held-out results are available, "
            "so nothing here says how well it performs. Evaluate it before relying on it.",
            "",
        ]

    section = ["## Evaluation", ""]
    for evaluation, suite in context.evaluations[:3]:
        section.append(f"### {suite.name if suite else 'Evaluation'}")
        section.append("")
        results = evaluation.results_json or {}
        evidence = results.get("evidence") or {}
        lines = evidence.get("lines") or {}
        if lines:
            # Degerlendirme KOSULLARI sayinin yaninda: kac ornek, hangi
            # aralik, hangi bolunme. Kosulsuz bir sayi, iki kartta ayni
            # sayiyi gorup ayni sey olculdu sanilmasina yol acar.
            evidence_context = evidence.get("context") or {}
            section += [
                "Evaluation conditions: "
                f"suite version `{evidence_context.get('suite_version') or UNKNOWN}`, "
                f"split hash `{(evidence_context.get('split_hash') or UNKNOWN)[:16]}`.",
                "",
                "| Metric | Value | n | 95% CI | Method |",
                "|---|---|---|---|---|",
            ]
            for key in sorted(lines):
                line = lines[key]
                interval = line.get("ci")
                ci_text = (
                    f"[{interval[0]:.4f}, {interval[1]:.4f}]" if interval else "**not measured**"
                )
                section.append(
                    f"| {key} | {float(line['value']):.4f} | "
                    f"{line.get('sample_count') or UNKNOWN} {line.get('unit') or ''} | "
                    f"{ci_text} | {line.get('ci_method') or '—'} |"
                )
            section.append("")
            if not evidence.get("complete"):
                section += [
                    "> Some metrics above are missing part of their evidence "
                    f"({', '.join(evidence.get('incomplete_keys') or [])}).",
                    "",
                ]
        else:
            numeric = {
                key: value
                for key, value in results.items()
                if isinstance(value, int | float) and not isinstance(value, bool)
            }
            if numeric:
                section.append(
                    _table(
                        [(key, f"{value:.4f}") for key, value in sorted(numeric.items())],
                        ("Metric", "Value"),
                    )
                )
                section += [
                    "",
                    "> This evaluation predates evidence lines: sample size and "
                    "confidence intervals were not recorded next to these numbers.",
                    "",
                ]

        section += _binary_task_lines(results)
        judge = results.get("judge") or {}
        verdict = (judge.get("validity") or {}).get("verdict")
        if verdict:
            section += [
                f"LLM-as-judge validity: **{verdict}**"
                + (
                    " — not-measured checks: "
                    + ", ".join((judge.get("validity") or {}).get("not_measured") or [])
                    if (judge.get("validity") or {}).get("not_measured")
                    else ""
                ),
                "",
            ]
            if judge.get("mean") is None:
                section += [
                    "> The judge was used but produced no readable score "
                    f"(parse failure rate {judge.get('parse_failure_rate')}); "
                    "no judge score is reported.",
                    "",
                ]

        definition = results.get("loss_definition") or {}
        if definition.get("text"):
            section += [f"`{definition.get('key')}`: {definition['text']}", ""]

        section += _baseline_lines(evaluation.baseline_comparison_json, evaluation.baseline_kind)
    return section


def _binary_task_lines(results: dict[str, Any]) -> list[str]:
    """ROC/PR/FPR@TPR HANGI sinif pozitif sayilarak hesaplandi.

    Pozitif sinif yazilmadan bir FPR@TPR sayisi okunamaz: eskiden
    alfabetik son etiket pozitifti ve `attack/benign` setinde gosterge
    normal trafik icin hesaplaniyordu.
    """
    task = results.get("binary_task")
    if not isinstance(task, dict):
        return []
    if not task.get("applicable"):
        return [
            f"> Threshold metrics (ROC-AUC, PR-AUC, FPR@TPR) not computed: {task.get('reason')}",
            "",
        ]
    positive = " + ".join(task.get("positive_labels") or [])
    negative = ", ".join(task.get("negative_labels") or [])
    return [
        f"Threshold metrics (ROC-AUC, PR-AUC, FPR@TPR) treat **{positive}** as the positive "
        f"class (negatives: {negative}; chosen by `{task.get('source')}`).",
        "",
    ]


def _baseline_lines(baseline: dict[str, Any] | None, kind: str | None) -> list[str]:
    """Baseline karsilastirmasi: metrik, baseline degeri, fark.

    Eskiden sozlugun UST anahtarlari tabloya dokuluyordu: `available`
    (bool, int sayildigi icin) `+1.0000`, `deltas` ham sozluk olarak
    gorunuyordu. Baseline hesaplanmadiysa nedeni yazilir.
    """
    baseline = baseline or {}
    label = baseline.get("kind") or kind or "unknown"
    if not baseline:
        return [
            "> No baseline was recorded for this run, so the numbers above have "
            "nothing to be compared against.",
            "",
        ]
    if not baseline.get("available"):
        reason = baseline.get("note") or "no baseline value could be computed"
        return [f"> Baseline `{label}` is not available: {reason}.", ""]
    metrics = baseline.get("metrics") or {}
    deltas = baseline.get("deltas") or {}
    rows = [
        (
            key,
            f"{float(value):.4f}",
            f"{float(deltas[key]):+.4f}" if isinstance(deltas.get(key), int | float) else "—",
        )
        for key, value in sorted(metrics.items())
        if isinstance(value, int | float) and not isinstance(value, bool)
    ]
    if not rows:
        return [f"> Baseline `{label}` recorded no numeric metrics.", ""]
    table = [
        "| Metric | Baseline | Model − baseline |",
        "|---|---|---|",
        *(f"| {metric} | {value} | {delta} |" for metric, value, delta in rows),
    ]
    return [f"Compared against baseline: `{label}`", "", *table, ""]


def _data_section(context: _CardContext) -> list[str]:
    if context.dataset is None or context.dataset_version is None:
        return []
    version = context.dataset_version
    dataset = context.dataset
    rows = [
        ("Name", dataset.name),
        ("Version", f"v{version.version_no}"),
        ("Format", dataset.dataset_format or UNKNOWN),
        ("Rows", str(version.row_count) if version.row_count else UNKNOWN),
        ("Content hash", f"`{(version.content_hash or '')[:16] or UNKNOWN}`"),
        ("Split hash", f"`{(version.split_hash or '')[:16] or UNKNOWN}`"),
        ("Classification", dataset.classification or UNKNOWN),
        ("De-identified", "yes" if dataset.deidentified else "no / not declared"),
    ]
    section = ["## Training data", "", _table(rows), ""]

    # Tek okuyucu: `dataset_facts`. Burada eskiden `stats["label_distribution"]`
    # okunuyordu; gercek anahtar `aggregate.label_distribution` oldugu icin
    # bu bolum HICBIR kartta gorunmuyordu.
    distribution = dataset_facts.label_distribution(version)
    if distribution:
        section += [
            "### Label distribution",
            "",
            _table([(str(k), str(v)) for k, v in distribution.items()], ("Label", "Count")),
            "",
        ]
    if not dataset.deidentified and dataset.classification in {"confidential", "restricted"}:
        section += [
            "> The source data is marked confidential or restricted and is **not** declared "
            "de-identified. Check your obligations before publishing weights trained on it.",
            "",
        ]
    return section


def _limitations_section(context: _CardContext) -> list[str]:
    points: list[str] = []
    if context.version.is_mock:
        points.append(
            "**This version came from a mock (DEMO) run.** Its weights are not the product "
            "of real training and it cannot be promoted or published."
        )
    if not context.evaluations:
        points.append("The model has no evaluation results; its quality is unmeasured.")
    if context.base_model is not None and not context.base_model.license:
        points.append(
            "The base model's license could not be determined. Verify it before "
            "redistributing these weights."
        )
    if context.dataset is not None and context.dataset_version is not None:
        # `stats["leakage_pairs"]` diye bir anahtar YOKTUR; bu uyari hic
        # tetiklenmiyordu. Gercek deger `leakage.pair_count`.
        leakage = dataset_facts.leakage_pairs(context.dataset_version)
        if leakage > 0:
            points.append(
                f"The training dataset reported {leakage} near-duplicate pairs between "
                "train and eval; evaluation numbers may be optimistic."
            )
    points.append(
        "The model inherits whatever biases and failure modes exist in the base model "
        "and in the fine-tuning data."
    )
    points.append(
        "It was fine-tuned on a single GPU with a narrow dataset; it is not expected "
        "to generalize outside that domain."
    )
    return ["## Limitations and intended use", "", *(f"- {point}" for point in points), ""]


def _failure_modes_section(context: _CardContext) -> list[str]:
    """Olculen basarisizlik kipleri: en sik karisan siniflar, en zayif alt grup.

    Sayilar karisiklik matrisinden gelir. Hata analizindeki `by_cell`
    listeleri 20 ornekle KIRPILMISTIR; onlardan sayim yapmak yanlis sayi
    uretirdi.
    """
    for evaluation, _suite in context.evaluations:
        results = evaluation.results_json or {}
        matrix = results.get("confusion_matrix")
        labels = results.get("labels")
        points: list[str] = []
        if isinstance(matrix, list) and isinstance(labels, list) and len(labels) == len(matrix):
            cells = [
                (int(matrix[i][j]), labels[i], labels[j])
                for i in range(len(labels))
                for j in range(len(labels))
                if i != j and int(matrix[i][j]) > 0
            ]
            cells.sort(reverse=True)
            total = sum(sum(int(v) for v in row) for row in matrix) or 1
            for count, true_label, predicted in cells[:5]:
                points.append(
                    f"`{true_label}` predicted as `{predicted}`: {count} of {total} "
                    f"examples ({count / total:.1%})."
                )
        subgroups = results.get("subgroups")
        if isinstance(subgroups, dict) and subgroups:
            scored = [
                (float(values["f1_macro"]), name)
                for name, values in subgroups.items()
                if isinstance(values, dict) and isinstance(values.get("f1_macro"), int | float)
            ]
            if scored:
                worst_value, worst_name = min(scored)
                points.append(f"Weakest subgroup: `{worst_name}` (macro-F1 {worst_value:.4f}).")
        if points:
            return [
                "## Measured failure modes",
                "",
                "From the most recent evaluation's confusion matrix and subgroup results.",
                "",
                *(f"- {point}" for point in points),
                "",
            ]
    return []


def _not_measured_section(dossier: dict[str, Any]) -> list[str]:
    """Olculmeyenler, adlariyla.

    Kart once yalnizca OLCULENI yaziyordu; olculmeyen seyler sessizdi.
    Okuyan kisi eksigi goremiyordu. Liste uyum dosyasindan gelir ki kart
    ile dosya "neyin olculmedigi" konusunda ayrismasin.
    """
    labels = {
        "missing": "missing",
        "derived": "not measured directly",
        "out_of_scope": "out of scope",
    }
    rows = [
        f"- **{item['title']}** ({labels[item['status']]}): {item['summary']}"
        for item in dossier.get("items") or []
        if item.get("status") in labels
    ]
    if not rows:
        return []
    return [
        "## Not measured",
        "",
        "Stated explicitly so that absence is not mistaken for a result.",
        "",
        *rows,
        "",
    ]


async def generate_model_card(session: AsyncSession, version: ModelVersion) -> str:
    context = await load_context(session, version)
    model = context.model

    parts: list[str] = [
        _frontmatter(context),
        "",
        f"# {model.name}",
        "",
        model.description
        or (
            f"Fine-tuned from `{context.base_ref}`."
            if context.base_ref
            else "No description was provided for this model version."
        ),
        "",
    ]

    if version.is_mock:
        parts += [
            "> ⚠️ **DEMO version.** Produced by the mock runner from a recorded event "
            "stream. It is not a real model and cannot be promoted or published.",
            "",
        ]

    parts += [
        "## Model details",
        "",
        _table(
            [
                ("Version", f"v{version.version_no}"),
                ("Status", version.status),
                ("Task", model.task_type),
                ("Modality", model.modality),
                ("Template", f"`{context.template_key}`" if context.template_key else UNKNOWN),
                ("Base model", f"`{context.base_ref}`" if context.base_ref else UNKNOWN),
                (
                    "Base model license",
                    (context.base_model.license if context.base_model else None) or "**unknown**",
                ),
                ("Weights", "LoRA adapter" if context.is_adapter else "full model"),
                ("Produced by", "Akort — single-GPU training lab"),
            ]
        ),
        "",
        "## Usage",
        "",
        *_usage_snippet(context),
        "",
        *_data_section(context),
        *_training_section(context),
        *_evaluation_section(context),
        *_failure_modes_section(context),
        *_limitations_section(context),
    ]

    from app.services import dossier as dossier_service

    parts += _not_measured_section(await dossier_service.build(session, version))

    if context.exports:
        parts += [
            "## Available export formats",
            "",
            "| Target | Produced | Tools |",
            "|---|---|---|",
        ]
        for export in context.exports:
            tools = ", ".join(f"{k}={v}" for k, v in (export.tool_versions_json or {}).items())
            finished = export.finished_at.strftime("%Y-%m-%d") if export.finished_at else UNKNOWN
            parts.append(f"| `{export.target}` | {finished} | {tools or '—'} |")
        parts.append("")

    license_name = context.base_model.license if context.base_model else None
    parts += ["## License", ""]
    if license_name:
        parts.append(
            f"Derived from a base model licensed under **{license_name}**. Those terms "
            "carry over to these weights."
        )
        if context.base_model and context.base_model.license_url:
            parts += ["", f"License text: {context.base_model.license_url}"]
    else:
        parts.append(
            "> **The base model's license is unknown.** Do not redistribute these weights "
            "until you have confirmed what it permits."
        )

    parts += [
        "",
        "---",
        "",
        "_Generated automatically by Akort. Manual edits are preserved and take "
        "precedence over the generated text._",
    ]
    return "\n".join(parts)


async def get_or_create_card(session: AsyncSession, version: ModelVersion) -> ModelCard:
    card = (
        await session.execute(select(ModelCard).where(ModelCard.model_version_id == version.id))
    ).scalar_one_or_none()
    if card is None:
        card = ModelCard(model_version_id=version.id, generated_markdown="")
        session.add(card)
        await session.flush()
    card.generated_markdown = await generate_model_card(session, version)
    await session.flush()
    return card


async def card_payload(
    session: AsyncSession, version: ModelVersion, *, persist: bool = False
) -> dict[str, Any]:
    """Kartin guncel hali.

    Varsayilan olarak YAZMAZ. Eskiden `GET /model-versions/{id}/card` her
    okumada karti yeniden uretip veritabanina yaziyordu: gozlemci ya da
    `read` kapsamli bir token bir okuma ile yazma tetikliyordu. Uretilen
    metin bellekte hesaplanir; kayitli kart varsa yalnizca elle yapilan
    duzenleme ondan okunur. Kaydetmek isteyen (versiyon olusturma, durum
    gecisi, duzenleme) `persist=True` verir ya da `get_or_create_card`
    cagirir.
    """
    if persist:
        card = await get_or_create_card(session, version)
        generated, edited = card.generated_markdown, card.edited_markdown
    else:
        stored = (
            await session.execute(select(ModelCard).where(ModelCard.model_version_id == version.id))
        ).scalar_one_or_none()
        generated = await generate_model_card(session, version)
        edited = stored.edited_markdown if stored is not None else None
    return {
        "model_version_id": str(version.id),
        "generated_markdown": generated,
        "edited_markdown": edited,
        "effective_markdown": edited or generated,
    }
