"""Dataset format detection from the first lines of a file (R20).

The user used to choose the format first and then upload the file; a wrong
choice only showed up at validation (after the upload finished).
Here the first lines of the file are read and the decision is made in two steps:

1. *Key signature:* the required fields of each format (`conversations` ->
   sharegpt, `chosen`+`rejected` -> preference ...). The signature that matches
   the most rows and is the MOST SPECIFIC (most keys) wins: `{"text",
   "label"}` fits the classification, raw text and table signatures alike;
   the two-key classification signature comes first.
2. *Real validator:* EACH candidate format is run through the platform's own
   validation pipeline (`dataset_validation.validate_content`). This way a row
   that looks "valid" in the preview is not rejected after the upload: both
   sides use the same code.

Nothing is saved; this is only a read operation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from app.models.enums import DatasetFormat
from app.services.dataset_validation import parse_jsonl, validate_content
from app.templates import all_templates

# Enough for a preview; validating the whole file is done after the upload.
MAX_SAMPLE_ROWS = 200
PREVIEW_ROWS = 5
# Minimum match ratio needed for a single decision.
DETECTION_THRESHOLD = 0.8


@dataclass(frozen=True, slots=True)
class FormatInfo:
    format: DatasetFormat
    signature: frozenset[str]
    example: str


# The order also decides which format comes first on equal scores.
FORMATS: tuple[FormatInfo, ...] = (
    FormatInfo(
        DatasetFormat.SHAREGPT,
        frozenset({"conversations"}),
        '{"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}',
    ),
    FormatInfo(
        DatasetFormat.MESSAGES,
        frozenset({"messages"}),
        '{"messages": [{"role": "user", "content": "..."}, '
        '{"role": "assistant", "content": "..."}]}',
    ),
    FormatInfo(
        DatasetFormat.PREFERENCE,
        frozenset({"prompt", "chosen", "rejected"}),
        '{"prompt": "...", "chosen": "...", "rejected": "...", "system": "... | null"}',
    ),
    FormatInfo(
        DatasetFormat.EMBEDDING_TRIPLET,
        frozenset({"anchor", "positive"}),
        '{"anchor": "...", "positive": "...", "negative": "... | null"}',
    ),
    FormatInfo(
        DatasetFormat.RERANK_PAIR,
        frozenset({"query", "document", "label"}),
        '{"query": "...", "document": "...", "label": 1.0}',
    ),
    FormatInfo(
        DatasetFormat.TOKEN_CLASSIFICATION,
        frozenset({"tokens", "tags"}),
        '{"tokens": ["...", "..."], "tags": ["B-IP", "O"]}',
    ),
    FormatInfo(
        DatasetFormat.INSTRUCTION,
        frozenset({"instruction", "output"}),
        '{"instruction": "...", "input": "... | null", "output": "..."}',
    ),
    FormatInfo(
        DatasetFormat.ASR_MANIFEST,
        frozenset({"audio_path", "text"}),
        '{"audio_path": "...", "text": "...", "duration": 3.2, "sample_rate": 16000, '
        '"language": "tr"}',
    ),
    FormatInfo(
        DatasetFormat.AUDIO_CLASSIFICATION,
        frozenset({"audio_path", "label"}),
        '{"audio_path": "...", "label": "...", "duration": 2.5}',
    ),
    FormatInfo(
        DatasetFormat.IMAGE_CLASSIFICATION,
        frozenset({"image_path", "label"}),
        '{"image_path": "...", "label": "...", "width": 224, "height": 224}',
    ),
    FormatInfo(
        DatasetFormat.TEXT_CLASSIFICATION,
        frozenset({"text", "label"}),
        '{"text": "...", "label": "..."}',
    ),
    FormatInfo(
        DatasetFormat.RAW_TEXT,
        frozenset({"text"}),
        '{"text": "... (at least 32 characters)"}',
    ),
    FormatInfo(
        DatasetFormat.TABULAR,
        frozenset({"label"}),
        '{"<feature>": 1.0, "<feature_2>": "tcp", "label": "..."}',
    ),
)


def _templates_by_format() -> dict[str, list[dict[str, str]]]:
    """Format -> templates that accept it (single source: the template registry)."""
    mapping: dict[str, list[dict[str, str]]] = {}
    for spec in all_templates():
        for accepted in spec.accepted_formats:
            mapping.setdefault(str(accepted), []).append(
                {
                    "key": spec.key,
                    "name": spec.name,
                    "modality": str(spec.modality),
                    "task_type": str(spec.task_type),
                }
            )
    return mapping


def format_catalog(sample_files: set[str] | None = None) -> list[dict[str, Any]]:
    """All formats: modality/task (from the template), signature, example row."""
    templates = _templates_by_format()
    items: list[dict[str, Any]] = []
    for info in FORMATS:
        accepting = templates.get(str(info.format), [])
        first = accepting[0] if accepting else None
        items.append(
            {
                "format": str(info.format),
                "modality": first["modality"] if first else None,
                "task_type": first["task_type"] if first else None,
                "required_keys": sorted(info.signature),
                "example": info.example,
                "templates": [{"key": t["key"], "name": t["name"]} for t in accepting],
                "sample_available": bool(sample_files and str(info.format) in sample_files),
            }
        )
    return items


def _clean(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if not key.startswith("__")}


def _preview_value(value: Any) -> Any:
    """Preview cell: long text and nested structures are shortened."""
    if isinstance(value, str):
        return value if len(value) <= 240 else value[:240] + "…"
    if isinstance(value, dict | list):
        text = json.dumps(value, ensure_ascii=False)
        return text if len(text) <= 240 else text[:240] + "…"
    return value


def detect(sample: str) -> dict[str, Any]:
    """Format detection from sample text; saves nothing."""
    lines = [line for line in sample.replace("\r\n", "\n").split("\n") if line.strip()]
    content = "\n".join(lines[:MAX_SAMPLE_ROWS]).encode("utf-8")
    rows, parse_errors = parse_jsonl(content)

    columns: list[str] = []
    for row in rows:
        for key in row:
            if not key.startswith("__") and key not in columns:
                columns.append(key)

    templates = _templates_by_format()
    candidates: list[dict[str, Any]] = []
    if rows:
        for order, info in enumerate(FORMATS):
            matched = sum(1 for row in rows if info.signature <= row.keys())
            if not matched:
                continue
            report = validate_content(content, info.format)
            candidates.append(
                {
                    "format": str(info.format),
                    "matched_rows": matched,
                    "match_ratio": round(matched / len(rows), 4),
                    "specificity": len(info.signature),
                    "valid_rows": report.valid_row_count,
                    "checked_rows": report.row_count,
                    "errors": [error.to_dict() for error in report.errors[:3]],
                    "templates": [
                        {"key": t["key"], "name": t["name"]}
                        for t in templates.get(str(info.format), [])
                    ],
                    "_order": order,
                }
            )
    candidates.sort(key=lambda c: (-c["match_ratio"], -c["specificity"], c["_order"]))
    for candidate in candidates:
        candidate.pop("_order", None)

    detected = None
    if candidates and candidates[0]["match_ratio"] >= DETECTION_THRESHOLD:
        detected = candidates[0]["format"]

    return {
        "detected": detected,
        "candidates": candidates,
        "sampled_rows": len(rows),
        "parse_errors": [error.to_dict() for error in parse_errors[:3]],
        "columns": columns,
        "preview": [
            {key: _preview_value(value) for key, value in _clean(row).items()}
            for row in rows[:PREVIEW_ROWS]
        ],
    }
