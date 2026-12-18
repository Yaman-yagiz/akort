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
    "Bu dosya AB Yapay Zeka Yasasi Ek XI'in yapisini izler ve her maddenin "
    "kanitini gosterir. Hukuki bir uygunluk degerlendirmesi degildir."
)

ENERGY_REASONS = {
    "power_not_reported": (
        "Bu donanim guc olcumu raporlamiyor (Apple MPS ve guc sayaci sunmayan bazi NVIDIA "
        "kartlari); enerji olculemedi."
    ),
    "no_continuous_window": "Guc ornekleri surekli bir pencere olusturmuyor.",
    "partial_coverage": "Guc telemetrisi kosunun yalnizca bir kismini kapsiyor.",
    "run_in_progress": "Kosu suruyor; o ana kadarki deger kosunun enerjisi degildir.",
    "telemetry_exceeds_run": (
        "Telemetri kosudan uzun ve kosunun penceresi bilinmiyor; enerjinin kosuya ait "
        "kismi ayrilamiyor."
    ),
}


# --- Model declarations -----------------------------------------------------

USE = Section("use", "Kullanim")
LIMITATIONS = Section("limitations", "Sinirlar")
ACCOUNTABILITY = Section("accountability", "Sorumluluk")

DECLARATION_QUESTIONS: tuple[Question, ...] = (
    Question(
        "intended_use",
        USE,
        "Model hangi gorevler icin ve hangi tur sistemlere entegre edilmek uzere uretildi?",
        annex_xi="1a",
    ),
    Question(
        "acceptable_use_policy",
        USE,
        "Kabul edilebilir kullanim politikasi: hangi kullanimlar YASAK ya da uygun degil?",
        annex_xi="1b",
    ),
    Question(
        "known_limitations",
        LIMITATIONS,
        "Bilinen sinirlar ve basarisizlik kipleri (olculenlere ek olarak)?",
        required=False,
    ),
    Question(
        "contact",
        ACCOUNTABILITY,
        "Model hakkinda sorular ve olay bildirimleri nereye iletilir?",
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
        "Bolum 1",
        "Gorevler ve entegrasyon",
        "Modelin yapmasi amaclanan gorevler ve entegre edilebilecegi yapay zeka "
        "sistemlerinin turu ve niteligi.",
    ),
    AnnexItem(
        "1b",
        "Bolum 1",
        "Kabul edilebilir kullanim",
        "Uygulanan kabul edilebilir kullanim politikalari.",
    ),
    AnnexItem("1c", "Bolum 1", "Yayin ve dagitim", "Yayin tarihi ve dagitim yontemleri."),
    AnnexItem("1d", "Bolum 1", "Mimari ve parametreler", "Mimari ve parametre sayisi."),
    AnnexItem("1e", "Bolum 1", "Modalite ve bicim", "Girdi ve ciktilarin modalitesi ve bicimi."),
    AnnexItem("1f", "Bolum 1", "Lisans", "Lisans."),
    AnnexItem(
        "2a",
        "Bolum 1",
        "Entegrasyon araclari",
        "Modelin sistemlere entegrasyonu icin gereken teknik araclar "
        "(kullanim talimati, altyapi, araclar).",
    ),
    AnnexItem(
        "2b",
        "Bolum 1",
        "Tasarim ve egitim yontemi",
        "Tasarim ozellikleri ve egitim sureci: yontemler, temel tasarim kararlari, "
        "modelin neyi optimize ettigi.",
    ),
    AnnexItem(
        "2c",
        "Bolum 1",
        "Veri: tur, koken, kuratorluk",
        "Egitim, test ve dogrulama verisi: tur ve koken, kuratorluk yontemleri, veri "
        "noktasi sayisi, kapsam; verinin nasil elde edildigi ve secildigi.",
    ),
    AnnexItem(
        "2c-bias",
        "Bolum 1",
        "Veri uygunsuzlugu ve yanlilik tespiti",
        "Veri kaynaklarinin uygunsuzlugunu ve tanimlanabilir yanliliklari tespit "
        "etmek icin alinan onlemler.",
    ),
    AnnexItem(
        "2d",
        "Bolum 1",
        "Hesaplama kaynaklari",
        "Egitimde kullanilan hesaplama kaynaklari (orn. kayan nokta islem sayisi), "
        "egitim suresi ve ilgili ayrintilar.",
    ),
    AnnexItem(
        "2e",
        "Bolum 1",
        "Enerji tuketimi",
        "Bilinen ya da tahmin edilen enerji tuketimi. Bilinmiyorsa kullanilan "
        "hesaplama kaynaklarina dayandirilabilir.",
    ),
    AnnexItem(
        "s2-1",
        "Bolum 2",
        "Degerlendirme stratejisi",
        "Degerlendirme stratejileri ve sonuclari: olcutler, metrikler ve sinirlarin "
        "belirlenme yontemi.",
    ),
    AnnexItem(
        "s2-2",
        "Bolum 2",
        "Cekismeli test",
        "Ic ve/veya dis cekismeli test (red teaming) icin alinan onlemler.",
    ),
    AnnexItem(
        "s2-3",
        "Bolum 2",
        "Sistem mimarisi",
        "Yazilim bilesenlerinin birbirini nasil besledigini ve genel isleme nasil "
        "entegre oldugunu aciklayan sistem mimarisi.",
    ),
)

# NIST AI RMF 1.0 mapping. Only subcategories that can be verified from their
# source are used; writing an id we are not sure of would lower the
# credibility of the dossier itself.
NIST_MAP: tuple[dict[str, Any], ...] = (
    {
        "function": "GOVERN",
        "subcategory": "GOVERN 1.1",
        "topic": "Yasal ve duzenleyici gereklilikler anlasilir ve yonetilir",
        "items": ["1b", "1f"],
    },
    {
        "function": "GOVERN",
        "subcategory": "GOVERN 2.1",
        "topic": "Roller, sorumluluklar ve iletisim hatlari belgelenir",
        "items": ["promotion"],
    },
    {
        "function": "MAP",
        "subcategory": "MAP 1.1",
        "topic": "Amaclanan kullanim ve baglam belgelenir",
        "items": ["1a", "1e"],
    },
    {
        "function": "MAP",
        "subcategory": "MAP 4.1",
        "topic": "Ucuncu taraf veri ve bilesenlerin hukuki ve teknik riskleri",
        "items": ["1f", "2c"],
    },
    {
        "function": "MEASURE",
        "subcategory": "MEASURE 2.5",
        "topic": "Gecerlilik ve guvenilirlik gosterilir",
        "items": ["s2-1", "2d"],
    },
    {
        "function": "MEASURE",
        "subcategory": "MEASURE 2.11",
        "topic": "Adillik ve yanlilik degerlendirilir",
        "items": ["2c-bias"],
    },
    {
        "function": "MEASURE",
        "subcategory": "MEASURE 2.12",
        "topic": "Egitimin cevresel etkisi degerlendirilir ve belgelenir",
        "items": ["2e"],
    },
    {
        "function": "MANAGE",
        "subcategory": "MANAGE 4.1",
        "topic": "Dagitim sonrasi izleme",
        "items": [],
        "out_of_scope": (
            "Platform uretim servisi sunmaz (yalnizca gelistirme amacli, sureli cikarim "
            "oturumlari vardir); dagitim sonrasi izleme modeli calistiran sistemin "
            "sorumlulugundadir."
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
        # `summary` is the ASCII Turkish fallback. `summary_parts` are the coded sentences of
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
            intended or "Amaclanan kullanim beyan edilmedi.",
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
            policy or "Kabul edilebilir kullanim politikasi beyan edilmedi.",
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
                f"Versiyon {created_date} tarihinde olusturuldu; "
                + (
                    f"{len(exports)} dagitim bicimi uretildi."
                    if exports
                    else "henuz disa aktarilmadi."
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
        "fine_tuning": "LoRA adaptoru" if adapter else "tam agirlik",
        "lora_r": config.get("lora_r") if adapter else None,
        "lora_alpha": config.get("lora_alpha") if adapter else None,
        "target_modules": config.get("target_modules") if adapter else None,
    }
    if base is None or not param_count:
        items.append(
            _item(
                _spec("1d"),
                MISSING,
                "Taban modelin parametre sayisi kayitli degil.",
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
                f"{architecture['family']} ailesi, {int(param_count):,} parametre; "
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
                "Egitim verisi kaydi yok.",
                parts=[_part("training_data_missing")],
                gaps=["training_data"],
            )
        )
    else:
        items.append(
            _item(
                _spec("1e"),
                MEASURED,
                f"Modalite: {dataset.modality}; gorev: {dataset.task_type}; "
                f"veri bicimi: {dataset.dataset_format}.",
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
            (f"Taban model: {base_license or '?'}; veri seti: {data_license or '?'}."),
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
        "loader": "PEFT adaptoru + taban model" if adapter else "transformers",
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
                "Kaynak egitim isi yok.",
                parts=[no_job],
                gaps=["training_job"],
            )
        )
    else:
        items.append(
            _item(
                _spec("2a"),
                MEASURED,
                "Kullanim ornegi model kartinda; yukleme icin gereken kutuphane surumleri "
                "egitim konteynerinde olculdu.",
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
                "Kaynak egitim isi yok.",
                parts=[no_job],
                gaps=["training_job"],
            )
        )
    else:
        design = {
            "template": {"key": job.template_key, "version": job.template_version},
            "seed": run.seed if run else None,
            "objective": "egitim kaybi (loss) minimizasyonu",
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
                f"Sablon {job.template_key} v{job.template_version}; seed "
                f"{design['seed']}; cozumlenmis yapilandirma kayitli.",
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
                "Egitim verisi kaydi yok.",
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
                    f"{dataset_version.row_count or '?'} ornek, icerik hash'i ve split "
                    "olculdu; koken ve kuratorluk datasheet'te beyan edildi.",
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
                    f"Datasheet'te {len(sheet_state['missing'])} zorunlu soru yanitsiz.",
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
                "Train/eval sizinti taramasi kosmamis.",
                parts=[_part("leakage_not_scanned")],
                details=bias_details,
                gaps=["dataset.leakage_scan"],
            )
        )
    else:
        notes = [
            f"sizinti taramasi ({leak.get('method')}, esik {leak.get('threshold')}): "
            f"{leak.get('pair_count')} cift"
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
            notes.append(f"azinlik sinif orani {balance.get('minority_ratio')}")
            bias_parts.append(_part("minority_ratio", minority_ratio=balance.get("minority_ratio")))
        notes.append(
            f"{len(subgroup_runs)} degerlendirmede alt grup analizi"
            if subgroup_runs
            else "alt grup analizi yapilmadi"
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
                "Egitim suresi kayitli degil.",
                parts=[_part("duration_missing")],
                details=compute,
                gaps=["run.duration_seconds"],
            )
        )
    else:
        flop_text = (
            f"{flops:.3e} FLOP" if isinstance(flops, int | float) else "FLOP sayaci raporlamadi"
        )
        items.append(
            _item(
                _spec("2d"),
                MEASURED,
                f"{flop_text}; {compute['duration_seconds']} sn; hizlandirici "
                f"{accelerator or 'bilinmiyor'}.",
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
                f"{energy.get('kwh')} kWh olculdu (kapsama "
                f"%{(energy.get('coverage_ratio') or 0) * 100:.0f})"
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
        reason = ENERGY_REASONS.get(reason_code, "Enerji olculemedi.")
        items.append(
            _item(
                _spec("2e"),
                DERIVED,
                f"{reason} Ek XI 2(e) geregi hesaplama kaynaklarina dayandirildi "
                "(bkz. 2d); kWh degeri uretilmedi.",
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
                "Enerji olculemedi ve dayandirilacak hesaplama kaydi yok.",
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
                f"{len(complete_evaluations)} degerlendirme; her metrik n, guven araligi, "
                "split hash ve set surumuyle birlikte.",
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
                    "Kanit satiri tam olan bir degerlendirme yok; degerlendirmeyi yeniden kosturun."
                    if evaluations
                    else "Model degerlendirilmedi."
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
            "Cekismeli test (red teaming) platformun kapsaminda degil; kapsama alinmasi "
            "ayri bir mimari karar (ADR) gerektirir. Bolum 2 yalnizca sistemik riskli "
            "modeller icin zorunludur.",
            parts=[_part("red_teaming_out_of_scope")],
        )
    )
    items.append(
        _item(
            _spec("s2-3"),
            OUT_OF_SCOPE,
            "Bu dosya bir MODELI belgeler; modeli iceren sistemin mimarisi onu entegre "
            "eden tarafin kapsamindadir.",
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
        MEASURED: "OLCULDU",
        DECLARED: "BEYAN",
        DERIVED: "DAYANDIRILDI",
        MISSING: "EKSIK",
        OUT_OF_SCOPE: "KAPSAM DISI",
    }
    head = dossier["model_version"]
    summary = dossier["summary"]
    lines = [
        f"# Teknik dosya - {head['model']} v{head['version_no']}",
        "",
        f"> {dossier['disclaimer']}",
        "",
        f"Uretildi: {dossier['generated_at']} · Sema: `{dossier['schema']}` · "
        f"Durum: {head['status']}",
        "",
        "## Ozet",
        "",
        "| Durum | Madde |",
        "|---|---|",
    ]
    for status in (MEASURED, DECLARED, DERIVED, MISSING, OUT_OF_SCOPE):
        lines.append(f"| {labels[status]} | {summary['counts'].get(status, 0)} |")
    lines += [
        "",
        (
            "**Dosya tam.**"
            if summary["complete"]
            else f"**Dosya EKSIK:** {', '.join(summary['missing_items'])}"
        ),
        "",
        "## Ek XI maddeleri",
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
            lines += [f"Eksik: {', '.join(item['gaps'])}", ""]
    lines += [
        "## NIST AI RMF eslemesi",
        "",
        "| Alt kategori | Konu | Maddeler | Durum |",
        "|---|---|---|---|",
    ]
    for entry in dossier["nist_ai_rmf"]:
        lines.append(
            f"| {entry['subcategory']} | {entry['topic']} | "
            f"{', '.join(entry['items']) or '-'} | {labels[entry['status']]} |"
        )
    lines += ["", "## Terfi kaydi", ""]
    events = dossier["promotion"]["events"]
    if not events:
        lines.append("Terfi edilmedi.")
    for event in events:
        reason = f" · gerekce: {event['override_reason']}" if event["override_reason"] else ""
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
