"""Dataset card generation (Section 5.2).

Generated automatically; the user can edit it by hand. The edited text is
stored in the `edited_markdown` field and automatic generation does not overwrite it.
"""

from __future__ import annotations

from typing import Any

from app.models.dataset import Dataset, DatasetVersion
from app.services import dataset_facts

_CLASSIFICATION_LABELS = {
    "public": "Public",
    "internal": "Internal",
    "confidential": "Confidential",
    "restricted": "Restricted",
}


def _fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}".replace(",", ".")
    except (TypeError, ValueError):
        return "-"


def _table(rows: list[tuple[str, str]]) -> str:
    lines = ["| Field | Value |", "|---|---|"]
    lines.extend(f"| {name} | {value} |" for name, value in rows)
    return "\n".join(lines)


_SOURCE_LABELS = {
    "huggingface": "Hugging Face",
    "kaggle": "Kaggle",
    "upload": "File upload",
}


def _provenance_section(dataset: Dataset, version: DatasetVersion) -> list[str]:
    """Where the data comes from: remote source, version it was derived from, labeling.

    The model comment (`models/dataset.py`) said the provenance would be written
    to the card, but the card never wrote it: the card of a dataset taken from HF
    did not show the source repo.
    """
    rows: list[tuple[str, str]] = []
    source_type = dataset.source_type or "upload"
    meta: dict[str, Any] = dataset.source_meta_json or {}
    if source_type != "upload":
        rows.append(("Source", _SOURCE_LABELS.get(source_type, source_type)))
        if dataset.source_ref:
            rows.append(("Source ID", f"`{dataset.source_ref}`"))
        for key, label in (("config", "Config"), ("split", "Split"), ("file", "File")):
            if meta.get(key):
                rows.append((label, f"`{meta[key]}`"))
        if meta.get("imported_rows") is not None:
            rows.append(("Imported rows", _fmt_int(meta.get("imported_rows"))))
        if meta.get("skipped_rows") is not None:
            rows.append(("Skipped rows (required field empty)", _fmt_int(meta.get("skipped_rows"))))
        if meta.get("drop_duplicates"):
            rows.append(("Removed duplicate rows", _fmt_int(meta.get("duplicate_rows") or 0)))
        kept = meta.get("keep_columns") or []
        if isinstance(kept, list) and kept:
            rows.append(("Kept extra columns", ", ".join(f"`{column}`" for column in kept)))
        mapping = meta.get("mapping") or {}
        if isinstance(mapping, dict) and mapping:
            rows.append(
                (
                    "Field mapping",
                    ", ".join(f"{field} <- {column}" for field, column in sorted(mapping.items())),
                )
            )
    lineage: dict[str, Any] = version.lineage_json or {}
    if lineage.get("source_dataset_version_id"):
        rows.append(("Derived from version", f"`{lineage['source_dataset_version_id']}`"))
    if lineage.get("label_project_id"):
        rows.append(("Labeling project", f"`{lineage['label_project_id']}`"))
        if lineage.get("annotated_rows") is not None:
            rows.append(("Labeled rows", _fmt_int(lineage.get("annotated_rows"))))
    if not rows:
        return []
    return ["## Provenance", "", _table(rows), ""]


def generate_dataset_card(dataset: Dataset, version: DatasetVersion) -> str:
    # Measured facts come from a single reader (see dataset_facts).
    stats: dict[str, Any] = version.stats_json or {}
    aggregate: dict[str, Any] = dataset_facts.aggregate(version)
    split: dict[str, Any] = stats.get("split") or {}
    leakage: dict[str, Any] = stats.get("leakage") or {}

    parts: list[str] = [f"# {dataset.name}", ""]
    if dataset.description:
        parts += [dataset.description, ""]

    parts += [
        "## Summary",
        "",
        _table(
            [
                ("Modality", dataset.modality),
                ("Task type", dataset.task_type),
                ("Format", dataset.dataset_format),
                ("Version", f"v{version.version_no}"),
                ("Row count", _fmt_int(version.row_count)),
                ("Size", f"{(version.size_bytes or 0) / 1_048_576:.2f} MB"),
                ("License", dataset.license or "Not specified"),
                (
                    "Classification",
                    _CLASSIFICATION_LABELS.get(dataset.classification, dataset.classification),
                ),
                ("content_hash", f"`{(version.content_hash or '')[:16]}`"),
                ("split_hash", f"`{(version.split_hash or '')[:16]}`"),
            ]
        ),
        "",
    ]

    parts += _provenance_section(dataset, version)

    counts = split.get("counts") or {}
    if counts:
        parts += [
            "## Split",
            "",
            _table(
                [
                    ("train", _fmt_int(counts.get("train"))),
                    ("validation", _fmt_int(counts.get("validation"))),
                    ("test", _fmt_int(counts.get("test"))),
                    ("Method", str(split.get("source", "-"))),
                    ("Seed", str((split.get("config") or {}).get("seed", "-"))),
                ]
            ),
            "",
            (
                "> Splits are computed once when the version is created and pinned "
                "with `split_hash`. Runs that carry the same `content_hash` + "
                "`split_hash` are comparable."
            ),
            "",
        ]

    label_distribution = aggregate.get("label_distribution")
    if isinstance(label_distribution, dict) and label_distribution:
        parts += ["## Class distribution", "", "| Label | Count | Ratio |", "|---|---|---|"]
        ratios = aggregate.get("label_ratio") or {}
        for label, count in label_distribution.items():
            ratio = ratios.get(label, 0)
            parts.append(f"| {label} | {_fmt_int(count)} | {ratio * 100:.2f}% |")
        parts.append("")

    char_length = aggregate.get("char_length")
    if isinstance(char_length, dict) and char_length:
        parts += [
            "## Length statistics (characters)",
            "",
            _table(
                [
                    ("Min", _fmt_int(char_length.get("min"))),
                    ("Mean", str(char_length.get("mean", "-"))),
                    ("p50", str(char_length.get("p50", "-"))),
                    ("p95", str(char_length.get("p95", "-"))),
                    ("Max", _fmt_int(char_length.get("max"))),
                ]
            ),
            "",
        ]

    duration = aggregate.get("total_duration_hours")
    if duration is not None:
        parts += [
            "## Audio statistics",
            "",
            _table(
                [
                    ("Total duration (hours)", str(duration)),
                    ("Speaker count", str(aggregate.get("speaker_count", "-"))),
                    (
                        "Sample rate distribution",
                        str(aggregate.get("sample_rate_distribution", "-")),
                    ),
                ]
            ),
            "",
        ]

    if leakage:
        pair_count = int(leakage.get("pair_count", 0))
        status = (
            "None detected."
            if pair_count == 0
            else (
                f"**{pair_count} near-duplicate pairs found** "
                f"(threshold {leakage.get('threshold')}). Evaluation results "
                "may be optimistic."
            )
        )
        parts += ["## Leakage scan", "", status, ""]

    # Datasheet: the DECLARED half. It sits under a heading separate from the
    # measured facts so that the reader does not confuse which is measurement
    # and which is declaration.
    from app.services import datasheet, questionnaire

    answers = dict(dataset.datasheet_json or {})
    state = questionnaire.completeness(datasheet.QUESTIONS, answers)
    parts += ["## Datasheet (declared)", ""]
    current_section = None
    for entry in questionnaire.describe(datasheet.QUESTIONS, answers):
        if entry["section"] != current_section:
            current_section = entry["section"]
            parts += [f"### {current_section}", ""]
        if entry["answer"]:
            prefix = "_Not applicable:_ " if entry["not_applicable"] else ""
            parts += [f"**{entry['question']}**", "", prefix + entry["answer"], ""]
        elif entry["required"]:
            parts += [f"**{entry['question']}**", "", "> Not answered.", ""]
    if not state["complete"]:
        parts += [
            f"> Datasheet incomplete: {len(state['missing'])} required questions are "
            "unanswered. The compliance dossier of models trained on this data cannot be "
            "completed.",
            "",
        ]

    parts += [
        "## Retention and responsibility",
        "",
        dataset.retention_note or "No retention note entered.",
        "",
    ]
    if dataset.deidentified is not None:
        marker = "done" if dataset.deidentified else "NOT DONE"
        parts.append(f"- De-identification: **{marker}**")
    parts += [
        (
            "- The platform does not de-identify data automatically; this is the "
            "responsibility of the user who uploads the dataset."
        ),
        "",
        "---",
        "",
        "_This card was generated automatically. Your edits are kept._",
    ]
    return "\n".join(parts)
