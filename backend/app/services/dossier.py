"""Compliance dossier: a technical file in the structure of EU AI Act Annex XI.

Why this module exists
----------------------
The platform already MEASURED most of the evidence on how a model was
produced: compute (FLOP), duration, energy, data hashes, leakage scan,
confidence intervals, judge validity, reproducibility verdict. But these
were spread over eight screens. There was no way to give an auditor,
customer or regulator the answer to "how was this model produced" in ONE
PIECE.

EU AI Act Annex XI asks for exactly this piece, and for general-purpose
models the obligations apply since 2 August 2025 and the penalties since
2 August 2026.

Five states, not mixed up
-------------------------
Each item carries one of five states:

- `measured`: the platform measured this ITSELF (FLOP, duration, hash, metric).
- `declared`: a human declared it (license, intended use). A declaration is
  not a measurement; the dossier does not show it as one.
- `derived`: could not be measured directly; based on another measurement
  the regulation ITSELF allows. The only example is 2(e): "where the energy
  consumption is unknown, it may be based on the computational resources used."
  The number is NOT MADE UP; the basis is shown.
- `missing`: required but absent. The evidence gate does not let it pass.
- `out_of_scope`: not within this platform's scope, and the REASON is written.

"Not measured" and "measured" are not the same thing; showing both with the
same badge is the class of bug this project avoids.

This dossier is NOT a legal conformity assessment. It follows the
STRUCTURE of Annex XI and shows the evidence for each item; who holds the
obligation (provider or downstream user) is a separate question.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.identity import AuditLog
from app.models.model import ModelVersion
from app.services import dataset_facts, datasheet, resources
from app.services import model_card as card_service
from app.services.questionnaire import Question, Section, completeness, describe, is_answered

SCHEMA = "dossier/1"

MEASURED = "measured"
DECLARED = "declared"
DERIVED = "derived"
MISSING = "missing"
OUT_OF_SCOPE = "out_of_scope"

# States that PASS the gate. `missing` does not pass; `out_of_scope` passes because
# its reason is written.
FILLED = frozenset({MEASURED, DECLARED, DERIVED, OUT_OF_SCOPE})

# Systemic risk threshold: cumulative training compute. Shown only for
# CONTEXT; this dossier makes no legal classification.
SYSTEMIC_RISK_FLOP_THRESHOLD = 1e25

DISCLAIMER = (
    "This file follows the structure of Annex XI of the EU AI Act and shows the "
    "evidence for each item. It is not a legal conformity assessment."
)

ENERGY_REASONS = {
    "power_not_reported": (
        "This hardware reports no power measurement (Apple MPS and some NVIDIA cards "
        "without a power counter); energy was not measured."
    ),
    "no_continuous_window": "The power samples do not form a continuous window.",
    "partial_coverage": "Power telemetry covers only part of the run.",
    "run_in_progress": "The run is still going; the value so far is not the run's energy.",
    "telemetry_exceeds_run": (
        "Telemetry is longer than the run and the run's window is unknown; the run's "
        "share of the energy cannot be separated."
    ),
}


# --- Model declarations -----------------------------------------------------

USE = Section("use", "Use")
LIMITATIONS = Section("limitations", "Limitations")
ACCOUNTABILITY = Section("accountability", "Accountability")

DECLARATION_QUESTIONS: tuple[Question, ...] = (
    Question(
        "intended_use",
        USE,
        "Which tasks was the model built for, and what kinds of systems is it meant to be "
        "integrated into?",
        annex_xi="1a",
    ),
    Question(
        "acceptable_use_policy",
        USE,
        "Acceptable use policy: which uses are PROHIBITED or unsuitable?",
        annex_xi="1b",
    ),
    Question(
        "known_limitations",
        LIMITATIONS,
        "Known limitations and failure modes (in addition to the measured ones)?",
        required=False,
    ),
    Question(
        "contact",
        ACCOUNTABILITY,
        "Where should questions and incident reports about the model be sent?",
        required=False,
    ),
)


@dataclass(frozen=True, slots=True)
class AnnexItem:
    id: str
    section: str
    title: str
    requirement: str


ITEMS: tuple[AnnexItem, ...] = (
    AnnexItem(
        "1a",
        "Section 1",
        "Tasks and integration",
        "The tasks the model is intended to perform and the type and nature of AI "
        "systems in which it can be integrated.",
    ),
    AnnexItem(
        "1b",
        "Section 1",
        "Acceptable use",
        "The acceptable use policies applicable.",
    ),
    AnnexItem(
        "1c",
        "Section 1",
        "Release and distribution",
        "The date of release and the methods of distribution.",
    ),
    AnnexItem(
        "1d",
        "Section 1",
        "Architecture and parameters",
        "The architecture and the number of parameters.",
    ),
    AnnexItem(
        "1e",
        "Section 1",
        "Modality and format",
        "The modality and format of inputs and outputs.",
    ),
    AnnexItem("1f", "Section 1", "License", "The license."),
    AnnexItem(
        "2a",
        "Section 1",
        "Integration tools",
        "The technical means (instructions of use, infrastructure, tools) required for "
        "the model to be integrated into AI systems.",
    ),
    AnnexItem(
        "2b",
        "Section 1",
        "Design and training method",
        "The design specifications and training process: methodologies, key design "
        "choices and what the model is designed to optimise for.",
    ),
    AnnexItem(
        "2c",
        "Section 1",
        "Data: type, provenance, curation",
        "Training, testing and validation data: type and provenance, curation "
        "methodologies, number of data points and scope; how the data was obtained "
        "and selected.",
    ),
    AnnexItem(
        "2c-bias",
        "Section 1",
        "Data unsuitability and bias detection",
        "Measures taken to detect the unsuitability of data sources and identifiable biases.",
    ),
    AnnexItem(
        "2d",
        "Section 1",
        "Computational resources",
        "The computational resources used to train the model (e.g. number of floating "
        "point operations), training time and other relevant details.",
    ),
    AnnexItem(
        "2e",
        "Section 1",
        "Energy consumption",
        "Known or estimated energy consumption. If unknown, it may be based on the "
        "computational resources used.",
    ),
    AnnexItem(
        "s2-1",
        "Section 2",
        "Evaluation strategy",
        "Evaluation strategies and results: criteria, metrics and the methodology for "
        "identifying limitations.",
    ),
    AnnexItem(
        "s2-2",
        "Section 2",
        "Adversarial testing",
        "Measures taken for internal and/or external adversarial testing (red teaming).",
    ),
    AnnexItem(
        "s2-3",
        "Section 2",
        "System architecture",
        "The system architecture, explaining how software components build on or feed "
        "into each other and integrate into the overall processing.",
    ),
)

# NIST AI RMF 1.0 mapping. Only subcategories that can be verified from their
# source are used; writing an id we are not sure of would lower the
# credibility of the dossier itself.
NIST_MAP: tuple[dict[str, Any], ...] = (
    {
        "function": "GOVERN",
        "subcategory": "GOVERN 1.1",
        "topic": "Legal and regulatory requirements are understood and managed",
        "items": ["1b", "1f"],
    },
    {
        "function": "GOVERN",
        "subcategory": "GOVERN 2.1",
        "topic": "Roles, responsibilities and lines of communication are documented",
        "items": ["promotion"],
    },
    {
        "function": "MAP",
        "subcategory": "MAP 1.1",
        "topic": "Intended purpose and context are documented",
        "items": ["1a", "1e"],
    },
    {
        "function": "MAP",
        "subcategory": "MAP 4.1",
        "topic": "Legal and technical risks of third-party data and components",
        "items": ["1f", "2c"],
    },
    {
        "function": "MEASURE",
        "subcategory": "MEASURE 2.5",
        "topic": "Validity and reliability are demonstrated",
        "items": ["s2-1", "2d"],
    },
    {
        "function": "MEASURE",
        "subcategory": "MEASURE 2.11",
        "topic": "Fairness and bias are evaluated",
        "items": ["2c-bias"],
    },
    {
        "function": "MEASURE",
        "subcategory": "MEASURE 2.12",
        "topic": "The environmental impact of training is assessed and documented",
        "items": ["2e"],
    },
    {
        "function": "MANAGE",
        "subcategory": "MANAGE 4.1",
        "topic": "Post-deployment monitoring",
        "items": [],
        "out_of_scope": (
            "The platform does not provide production serving (only time-limited "
            "development inference sessions); post-deployment monitoring is the "
            "responsibility of the system that runs the model."
        ),
    },
)


def _part(code: str, **params: Any) -> dict[str, Any]:
    """A coded sentence of the summary: the UI builds it from `dossierSummary.<code>`."""
    return {"code": code, "params": params}


def _item(
    spec: AnnexItem,
    status: str,
    summary: str,
    *,
    parts: list[dict[str, Any]] | None = None,
    details: dict[str, Any] | None = None,
    basis: list[str] | None = None,
    gaps: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": spec.id,
        "section": spec.section,
        "title": spec.title,
        "requirement": spec.requirement,
        "status": status,
        # `summary` is the server's fallback text. `summary_parts` are the coded sentences of
        # the same summary; if EMPTY, the summary is a human's declaration (not translated).
        "summary": summary,
        "summary_parts": parts or [],
        # What supports the item: measurement, declaration, or both.
        "basis": basis or ([status] if status in {MEASURED, DECLARED, DERIVED} else []),
        "gaps": gaps or [],
        "details": details or {},
    }


def _spec(item_id: str) -> AnnexItem:
    return next(item for item in ITEMS if item.id == item_id)


def _answer(answers: dict[str, Any], key: str) -> str | None:
    entry = answers.get(key)
    if isinstance(entry, dict) and str(entry.get("answer") or "").strip():
        return str(entry["answer"]).strip()
    return None


async def _promotion_record(session: AsyncSession, version: ModelVersion) -> dict[str, Any]:
    """Record of the promotion: who, when, was the gate applied, was it overridden."""
    rows = list(
        (
            await session.execute(
                select(AuditLog)
                .where(
                    AuditLog.object_type == "model_version",
                    AuditLog.object_id == str(version.id),
                    AuditLog.action.in_(
                        ["model_version.promote", "model_version.promote_override"]
                    ),
                )
                .order_by(AuditLog.ts.desc())
                .limit(5)
            )
        ).scalars()
    )
    return {
        "status": version.status,
        "promoted_at": version.promoted_at.isoformat() if version.promoted_at else None,
        "events": [
            {
                "ts": row.ts.isoformat(),
                "action": row.action,
                "actor": row.actor_email,
                "override_reason": (row.detail_json or {}).get("override_reason"),
            }
            for row in rows
        ],
    }


async def build(session: AsyncSession, version: ModelVersion) -> dict[str, Any]:
    """Compliance dossier of the model version."""
    context = await card_service.load_context(session, version)
    job, run = context.job, context.run
    dataset, dataset_version = context.dataset, context.dataset_version
    base = context.base_model
    config = context.config
    declarations = dict(version.declarations_json or {})
    sheet = dict(dataset.datasheet_json or {}) if dataset is not None else {}
    repro = dict(run.repro_json or {}) if run is not None else {}
    environment = repro.get("environment") or {}

    usage: dict[str, Any] = await resources.run_usage(session, run) if run is not None else {}

    items: list[dict[str, Any]] = []

    # --- 1(a) Tasks -------------------------------------------------------
    intended = _answer(declarations, "intended_use")
    task_facts = {
        "task_type": dataset.task_type if dataset else None,
        "template": job.template_key if job else None,
    }
    items.append(
        _item(
            _spec("1a"),
            DECLARED if intended else MISSING,
            intended or "The intended use has not been declared.",
            parts=None if intended else [_part("intended_use_missing")],
            details={"declared": intended, "measured": task_facts},
            basis=[DECLARED, MEASURED] if intended else [MEASURED],
            gaps=[] if intended else ["declarations.intended_use"],
        )
    )

    # --- 1(b) Acceptable use -----------------------------------------------
    policy = _answer(declarations, "acceptable_use_policy")
    items.append(
        _item(
            _spec("1b"),
            DECLARED if policy else MISSING,
            policy or "No acceptable use policy has been declared.",
            parts=None if policy else [_part("policy_missing")],
            gaps=[] if policy else ["declarations.acceptable_use_policy"],
        )
    )

    # --- 1(c) Release and distribution ------------------------------------
    exports = [
        {
            "target": export.target,
            "finished_at": export.finished_at.isoformat() if export.finished_at else None,
        }
        for export in context.exports
    ]
    created_date = version.created_at.date().isoformat()
    items.append(
        _item(
            _spec("1c"),
            MEASURED,
            (
                f"Version created on {created_date}; "
                + (
                    f"{len(exports)} distribution formats produced."
                    if exports
                    else "not exported yet."
                )
            ),
            parts=[
                _part("release_exported", created_date=created_date, export_count=len(exports))
                if exports
                else _part("release_not_exported", created_date=created_date)
            ],
            details={
                "created_at": version.created_at.isoformat(),
                "promoted_at": version.promoted_at.isoformat() if version.promoted_at else None,
                "status": version.status,
                "exports": exports,
            },
        )
    )

    # --- 1(d) Architecture and parameters ---------------------------------
    param_count = getattr(base, "param_count", None) if base is not None else None
    adapter = context.is_adapter
    architecture = {
        "base_model": context.base_ref,
        "family": getattr(base, "family", None) if base is not None else None,
        "parameters": param_count,
        "fine_tuning": "LoRA adapter" if adapter else "full weights",
        "lora_r": config.get("lora_r") if adapter else None,
        "lora_alpha": config.get("lora_alpha") if adapter else None,
        "target_modules": config.get("target_modules") if adapter else None,
    }
    if base is None or not param_count:
        items.append(
            _item(
                _spec("1d"),
                MISSING,
                "The base model's parameter count is not recorded.",
                parts=[_part("param_count_missing")],
                details=architecture,
                gaps=["base_model.param_count"],
            )
        )
    else:
        items.append(
            _item(
                _spec("1d"),
                MEASURED,
                f"{architecture['family']} family, {int(param_count):,} parameters; "
                f"{architecture['fine_tuning']}.",
                parts=[
                    _part(
                        "architecture",
                        family=str(architecture["family"] or "?"),
                        param_count=int(param_count),
                        # The fine-tuning form picks the sentence (LoRA adapter / full weights).
                        variant="adapter" if adapter else "full",
                    )
                ],
                details=architecture,
            )
        )

    # --- 1(e) Modality and format -----------------------------------------
    if dataset is None:
        items.append(
            _item(
                _spec("1e"),
                MISSING,
                "No record of the training data.",
                parts=[_part("training_data_missing")],
                gaps=["training_data"],
            )
        )
    else:
        items.append(
            _item(
                _spec("1e"),
                MEASURED,
                f"Modality: {dataset.modality}; task: {dataset.task_type}; "
                f"data format: {dataset.dataset_format}.",
                parts=[
                    _part(
                        "modality",
                        modality=str(dataset.modality),
                        task_type=str(dataset.task_type),
                        data_format=str(dataset.dataset_format),
                    )
                ],
                details={
                    "modality": dataset.modality,
                    "task_type": dataset.task_type,
                    "format": dataset.dataset_format,
                },
            )
        )

    # --- 1(f) License ------------------------------------------------------
    base_license = getattr(base, "license", None) if base is not None else None
    data_license = dataset.license if dataset is not None else None
    license_gaps = [
        name
        for name, value in (("base_model.license", base_license), ("dataset.license", data_license))
        if not value
    ]
    items.append(
        _item(
            _spec("1f"),
            MISSING if license_gaps else DECLARED,
            (f"Base model: {base_license or '?'}; dataset: {data_license or '?'}."),
            parts=[
                _part(
                    "licenses",
                    base_license=base_license or "?",
                    data_license=data_license or "?",
                )
            ],
            details={"base_model": base_license, "dataset": data_license},
            gaps=license_gaps,
        )
    )

    # --- 2(a) Integration tools -------------------------------------------
    versions = dict(repro.get("library_versions") or {})
    integration = {
        "loader": "PEFT adapter + base model" if adapter else "transformers",
        "base_model": context.base_ref,
        "library_versions": {
            key: versions.get(key)
            for key in ("torch", "transformers", "peft", "accelerate", "python")
            if versions.get(key)
        },
        "export_targets": [e["target"] for e in exports],
        "usage_in_model_card": True,
    }
    no_job = _part("no_training_job")
    if job is None:
        items.append(
            _item(
                _spec("2a"),
                MISSING,
                "No source training job.",
                parts=[no_job],
                gaps=["training_job"],
            )
        )
    else:
        items.append(
            _item(
                _spec("2a"),
                MEASURED,
                "A usage example is in the model card; the library versions needed to load "
                "it were measured in the training container.",
                parts=[_part("integration")],
                details=integration,
            )
        )

    # --- 2(b) Design and training method ----------------------------------
    if job is None:
        items.append(
            _item(
                _spec("2b"),
                MISSING,
                "No source training job.",
                parts=[no_job],
                gaps=["training_job"],
            )
        )
    else:
        design = {
            "template": {"key": job.template_key, "version": job.template_version},
            "seed": run.seed if run else None,
            "objective": "training loss minimization",
            "hyperparameters": {
                key: config.get(key)
                for key in (
                    "learning_rate",
                    "num_epochs",
                    "max_steps",
                    "per_device_batch_size",
                    "gradient_accumulation_steps",
                    "max_seq_length",
                    "quantization",
                    "optim",
                    "early_stopping_patience",
                )
                if config.get(key) is not None
            },
            "init_from_model_version_id": (
                str(job.init_from_model_version_id) if job.init_from_model_version_id else None
            ),
            "deterministic": bool(config.get("deterministic", False)),
        }
        items.append(
            _item(
                _spec("2b"),
                MEASURED,
                f"Template {job.template_key} v{job.template_version}; seed "
                f"{design['seed']}; the resolved configuration is recorded.",
                parts=[
                    _part(
                        "design",
                        template_key=job.template_key,
                        template_version=str(job.template_version),
                        # Read like an id: must not be formatted with a thousands separator.
                        seed=str(design["seed"]) if design["seed"] is not None else "?",
                    )
                ],
                details=design,
            )
        )

    # --- 2(c) Data ---------------------------------------------------------
    if dataset is None or dataset_version is None:
        items.append(
            _item(
                _spec("2c"),
                MISSING,
                "No record of the training data.",
                parts=[_part("training_data_missing")],
                gaps=["training_data"],
            )
        )
    else:
        sheet_state = completeness(datasheet.QUESTIONS, sheet)
        provenance = await datasheet.labeling_provenance(session, dataset_version)
        facts = datasheet.measured_facts(dataset, dataset_version)
        details = {
            "measured": facts,
            "labeling": provenance,
            "datasheet": describe(datasheet.QUESTIONS, sheet),
        }
        if sheet_state["complete"]:
            items.append(
                _item(
                    _spec("2c"),
                    MEASURED,
                    f"{dataset_version.row_count or '?'} examples, content hash and split "
                    "measured; provenance and curation declared in the datasheet.",
                    parts=[_part("data_documented", row_count=dataset_version.row_count or "?")],
                    details=details,
                    basis=[MEASURED, DECLARED],
                )
            )
        else:
            items.append(
                _item(
                    _spec("2c"),
                    MISSING,
                    "Unanswered required questions in the datasheet: "
                    f"{len(sheet_state['missing'])}.",
                    parts=[
                        _part("datasheet_incomplete", missing_count=len(sheet_state["missing"]))
                    ],
                    details=details,
                    basis=[MEASURED],
                    gaps=[f"datasheet.{key}" for key in sheet_state["missing"]],
                )
            )

    # --- 2(c) Unsuitability and bias detection -----------------------------
    leak = dataset_facts.leakage(dataset_version)
    balance = dataset_facts.class_balance(dataset_version)
    subgroup_runs = [
        evaluation.id
        for evaluation, _suite in context.evaluations
        if (evaluation.results_json or {}).get("subgroups")
    ]
    bias_details = {
        "leakage_scan": leak,
        "class_balance": balance,
        "duplicates": dataset_facts.duplicates(dataset_version),
        "subgroup_evaluations": [str(run_id) for run_id in subgroup_runs],
    }
    if not leak.get("measured"):
        items.append(
            _item(
                _spec("2c-bias"),
                MISSING,
                "No train/eval leakage scan has been run.",
                parts=[_part("leakage_not_scanned")],
                details=bias_details,
                gaps=["dataset.leakage_scan"],
            )
        )
    else:
        notes = [
            f"leakage scan ({leak.get('method')}, threshold {leak.get('threshold')}): "
            f"{leak.get('pair_count')} pairs"
        ]
        bias_parts = [
            _part(
                "leakage_scan",
                method=str(leak.get("method") or "?"),
                threshold=leak.get("threshold") if leak.get("threshold") is not None else "?",
                pair_count=leak.get("pair_count") if leak.get("pair_count") is not None else "?",
            )
        ]
        if balance.get("measured"):
            notes.append(f"minority class ratio {balance.get('minority_ratio')}")
            bias_parts.append(_part("minority_ratio", minority_ratio=balance.get("minority_ratio")))
        notes.append(
            f"subgroup analysis in {len(subgroup_runs)} evaluations"
            if subgroup_runs
            else "no subgroup analysis was done"
        )
        bias_parts.append(
            _part("subgroup_evaluations", evaluation_count=len(subgroup_runs))
            if subgroup_runs
            else _part("no_subgroup_analysis")
        )
        items.append(
            _item(
                _spec("2c-bias"),
                MEASURED,
                "; ".join(notes) + ".",
                parts=bias_parts,
                details=bias_details,
            )
        )

    # --- 2(d) Computational resources -------------------------------------
    accelerator = (environment.get("accelerator") or {}).get("effective")
    compute = {
        "total_flops": usage.get("total_flops"),
        "duration_seconds": usage.get("duration_seconds"),
        "gpu_hours": usage.get("gpu_hours"),
        "peak_vram_mb": usage.get("peak_vram_mb"),
        # WHAT the number measures (process RSS on MPS, GPU memory on CUDA).
        "peak_memory": usage.get("peak_memory"),
        "peak_host_ram_mb": usage.get("peak_host_ram_mb"),
        "gpu_hours_definition": usage.get("gpu_hours_definition"),
        "accelerator": accelerator,
        "reproducibility": (environment.get("reproducibility") or {}).get("verdict"),
    }
    flops = compute["total_flops"]
    if isinstance(flops, int | float):
        compute["systemic_risk_threshold_flops"] = SYSTEMIC_RISK_FLOP_THRESHOLD
        compute["share_of_threshold"] = flops / SYSTEMIC_RISK_FLOP_THRESHOLD
    if run is None or not compute["duration_seconds"]:
        items.append(
            _item(
                _spec("2d"),
                MISSING,
                "The training duration is not recorded.",
                parts=[_part("duration_missing")],
                details=compute,
                gaps=["run.duration_seconds"],
            )
        )
    else:
        flop_text = (
            f"{flops:.3e} FLOP"
            if isinstance(flops, int | float)
            else "the FLOP counter did not report"
        )
        items.append(
            _item(
                _spec("2d"),
                MEASURED,
                f"{flop_text}; {compute['duration_seconds']} s; accelerator "
                f"{accelerator or 'unknown'}.",
                parts=[
                    _part("flops", total_flops=flops)
                    if isinstance(flops, int | float)
                    else _part("no_flops"),
                    _part("duration", duration_seconds=compute["duration_seconds"]),
                    _part("accelerator", accelerator=str(accelerator))
                    if accelerator
                    else _part("unknown_accelerator"),
                ],
                details=compute,
            )
        )

    # --- 2(e) Energy -------------------------------------------------------
    energy = usage.get("energy") or {}
    if energy.get("measured"):
        carbon = energy.get("carbon") or {}
        items.append(
            _item(
                _spec("2e"),
                MEASURED,
                f"{energy.get('kwh')} kWh measured (coverage "
                f"{(energy.get('coverage_ratio') or 0) * 100:.0f}%)"
                + (f"; ~{carbon.get('grams')} g CO2e" if carbon.get("grams") is not None else "")
                + ".",
                parts=[
                    _part(
                        "energy_with_carbon",
                        kwh=energy.get("kwh"),
                        coverage_fraction=energy.get("coverage_ratio") or 0,
                        carbon_grams=carbon.get("grams"),
                    )
                    if carbon.get("grams") is not None
                    else _part(
                        "energy_measured",
                        kwh=energy.get("kwh"),
                        coverage_fraction=energy.get("coverage_ratio") or 0,
                    )
                ],
                details=energy,
            )
        )
    elif compute["duration_seconds"]:
        # The regulation's OWN allowance: "where unknown, it may be based on the
        # computational resources". No kWh number is PRODUCED; the basis is shown.
        reason_code = str(energy.get("reason"))
        reason = ENERGY_REASONS.get(reason_code, "Energy could not be measured.")
        items.append(
            _item(
                _spec("2e"),
                DERIVED,
                f"{reason} Based on the computational resources, as Annex XI 2(e) allows "
                "(see 2d); no kWh value was produced.",
                parts=[
                    # The reason's sentence is chosen by `variant`; an unknown reason
                    # falls back to the generic sentence (`energy_reason`).
                    _part("energy_reason", variant=reason_code)
                    if reason_code in ENERGY_REASONS
                    else _part("energy_reason"),
                    _part("energy_derived"),
                ],
                details={"energy": energy, "basis": "compute_resources", "see": "2d"},
            )
        )
    else:
        items.append(
            _item(
                _spec("2e"),
                MISSING,
                "Energy could not be measured and there is no compute record to base it on.",
                parts=[_part("energy_missing")],
                details={"energy": energy},
                gaps=["run.energy"],
            )
        )

    # --- Section 2.1 Evaluation -------------------------------------------
    evaluations = []
    for evaluation, suite in context.evaluations:
        if evaluation.is_mock:
            continue
        results = evaluation.results_json or {}
        evidence = results.get("evidence") or {}
        judge = results.get("judge") or {}
        evaluations.append(
            {
                "eval_run_id": str(evaluation.id),
                "suite": suite.name if suite else None,
                "is_gold": bool(suite.is_gold) if suite else False,
                "evidence_complete": bool(evidence.get("complete")),
                "suite_version": (evidence.get("context") or {}).get("suite_version"),
                "lines": evidence.get("lines") or {},
                "baseline_kind": evaluation.baseline_kind,
                "judge_verdict": (judge.get("validity") or {}).get("verdict"),
                "finished_at": (
                    evaluation.finished_at.isoformat() if evaluation.finished_at else None
                ),
            }
        )
    complete_evaluations = [e for e in evaluations if e["evidence_complete"]]
    if complete_evaluations:
        items.append(
            _item(
                _spec("s2-1"),
                MEASURED,
                f"{len(complete_evaluations)} evaluations; every metric comes with n, "
                "confidence interval, split hash and suite version.",
                parts=[_part("evaluations_complete", evaluation_count=len(complete_evaluations))],
                details={"evaluations": evaluations},
            )
        )
    else:
        items.append(
            _item(
                _spec("s2-1"),
                MISSING,
                (
                    "No evaluation has complete evidence lines; re-run the evaluation."
                    if evaluations
                    else "The model has not been evaluated."
                ),
                parts=[_part("evidence_incomplete") if evaluations else _part("not_evaluated")],
                details={"evaluations": evaluations},
                gaps=["evaluation.evidence_complete"],
            )
        )

    # --- Section 2.2 / 2.3 ------------------------------------------------
    items.append(
        _item(
            _spec("s2-2"),
            OUT_OF_SCOPE,
            "Adversarial testing (red teaming) is outside the platform's scope; bringing "
            "it in would need a separate architecture decision (ADR). Section 2 is "
            "mandatory only for models with systemic risk.",
            parts=[_part("red_teaming_out_of_scope")],
        )
    )
    items.append(
        _item(
            _spec("s2-3"),
            OUT_OF_SCOPE,
            "This file documents a MODEL; the architecture of the system that contains it "
            "is the integrator's responsibility.",
            parts=[_part("system_architecture_out_of_scope")],
        )
    )

    counts: dict[str, int] = {}
    for item in items:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    missing = [item["id"] for item in items if item["status"] not in FILLED]
    gaps = [gap for item in items for gap in item["gaps"]]
    promotion = await _promotion_record(session, version)

    nist = []
    by_id = {item["id"]: item for item in items}
    for entry in NIST_MAP:
        linked = [by_id[i] for i in entry["items"] if i in by_id]
        if entry.get("out_of_scope"):
            status = OUT_OF_SCOPE
        elif "promotion" in entry["items"]:
            # The audit log records every promotion. A promoted version without a
            # record is an inconsistency; no record for a version not yet promoted
            # is correct.
            status = (
                MISSING if version.status == "promoted" and not promotion["events"] else MEASURED
            )
        elif any(item["status"] == MISSING for item in linked):
            status = MISSING
        else:
            status = MEASURED
        nist.append(
            {
                **{k: v for k, v in entry.items() if k != "out_of_scope"},
                "status": status,
                "note": entry.get("out_of_scope"),
            }
        )

    return {
        "schema": SCHEMA,
        "generated_at": datetime.now(UTC).isoformat(),
        "disclaimer": DISCLAIMER,
        "model_version": {
            "id": str(version.id),
            "model": context.model.name,
            "version_no": version.version_no,
            "status": version.status,
            "is_mock": version.is_mock,
        },
        "items": items,
        "nist_ai_rmf": nist,
        "declarations": describe(DECLARATION_QUESTIONS, declarations),
        "promotion": promotion,
        "summary": {
            "total": len(items),
            "counts": counts,
            "missing_items": missing,
            "gaps": gaps,
            "complete": not missing,
        },
    }


def gate(dossier: dict[str, Any]) -> dict[str, Any]:
    """Summary for the evidence gate: are any items missing, and which."""
    summary = dossier.get("summary") or {}
    return {
        "complete": bool(summary.get("complete")),
        "missing_items": list(summary.get("missing_items") or []),
        "gaps": list(summary.get("gaps") or []),
    }


def render_markdown(dossier: dict[str, Any]) -> str:
    """Readable form of the dossier. Produced from the SAME data as the JSON."""
    labels = {
        MEASURED: "MEASURED",
        DECLARED: "DECLARED",
        DERIVED: "DERIVED",
        MISSING: "MISSING",
        OUT_OF_SCOPE: "OUT OF SCOPE",
    }
    head = dossier["model_version"]
    summary = dossier["summary"]
    lines = [
        f"# Technical file - {head['model']} v{head['version_no']}",
        "",
        f"> {dossier['disclaimer']}",
        "",
        f"Generated: {dossier['generated_at']} · Schema: `{dossier['schema']}` · "
        f"Status: {head['status']}",
        "",
        "## Summary",
        "",
        "| Status | Items |",
        "|---|---|",
    ]
    for status in (MEASURED, DECLARED, DERIVED, MISSING, OUT_OF_SCOPE):
        lines.append(f"| {labels[status]} | {summary['counts'].get(status, 0)} |")
    lines += [
        "",
        (
            "**Dossier complete.**"
            if summary["complete"]
            else f"**Dossier INCOMPLETE:** {', '.join(summary['missing_items'])}"
        ),
        "",
        "## Annex XI items",
        "",
    ]
    for item in dossier["items"]:
        lines += [
            f"### {item['id']} - {item['title']} · {labels[item['status']]}",
            "",
            f"_{item['requirement']}_",
            "",
            item["summary"],
            "",
        ]
        if item["gaps"]:
            lines += [f"Missing: {', '.join(item['gaps'])}", ""]
    lines += [
        "## NIST AI RMF mapping",
        "",
        "| Subcategory | Topic | Items | Status |",
        "|---|---|---|---|",
    ]
    for entry in dossier["nist_ai_rmf"]:
        lines.append(
            f"| {entry['subcategory']} | {entry['topic']} | "
            f"{', '.join(entry['items']) or '-'} | {labels[entry['status']]} |"
        )
    lines += ["", "## Promotion record", ""]
    events = dossier["promotion"]["events"]
    if not events:
        lines.append("Not promoted.")
    for event in events:
        reason = f" · reason: {event['override_reason']}" if event["override_reason"] else ""
        lines.append(f"- {event['ts']} · {event['action']} · {event['actor']}{reason}")
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "DECLARATION_QUESTIONS",
    "ITEMS",
    "build",
    "gate",
    "is_answered",
    "render_markdown",
]
