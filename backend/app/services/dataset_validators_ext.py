"""Additional dataset format validators (Phase 9 templates).

For modalities other than text/audio and for new task types. The main registry
`dataset_validation.VALIDATORS` also picks up this module.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from app.models.enums import DatasetFormat
from app.services.dataset_validation import (
    MIN_TEXT_LENGTH,
    ValidationReport,
    _length_stats,
    _multi_label_value,
    add_multi_label_summary,
)


def validate_preference(rows: list[dict[str, Any]]) -> ValidationReport:
    """JSONL: {"prompt": str, "chosen": str, "rejected": str, "system": str|null}

    Preference data for ORPO/DPO/KTO.
    """
    report = ValidationReport(format=str(DatasetFormat.PREFERENCE))
    chosen_lengths: list[int] = []
    rejected_lengths: list[int] = []
    identical = 0
    valid: list[dict[str, Any]] = []

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        prompt = row.get("prompt")
        chosen = row.get("chosen")
        rejected = row.get("rejected")
        system = row.get("system")

        if not isinstance(prompt, str) or len(prompt.strip()) < MIN_TEXT_LENGTH:
            report.add_error(line, "missing_prompt", "'prompt' must not be empty.")
            continue
        if not isinstance(chosen, str) or not chosen.strip():
            report.add_error(line, "missing_chosen", "'chosen' must not be empty.")
            continue
        if not isinstance(rejected, str) or not rejected.strip():
            report.add_error(line, "missing_rejected", "'rejected' must not be empty.")
            continue
        if system is not None and not isinstance(system, str):
            report.add_error(line, "invalid_system", "'system' must be a string or null.")
            continue
        if chosen.strip() == rejected.strip():
            report.add_error(
                line,
                "identical_pair",
                "'chosen' and 'rejected' are the same; there is no preference signal.",
            )
            identical += 1
            continue

        chosen_lengths.append(len(chosen.strip()))
        rejected_lengths.append(len(rejected.strip()))
        valid.append(
            {
                "prompt": prompt.strip(),
                "chosen": chosen.strip(),
                "rejected": rejected.strip(),
                "system": (system or "").strip() or None,
                "__line__": line,
            }
        )

    report.valid_row_count = len(valid)
    report.rows = valid
    report.stats = {
        "chosen_length": _length_stats(chosen_lengths),
        "rejected_length": _length_stats(rejected_lengths),
        "identical_pairs": identical,
        "mean_length_gap": (
            round((sum(chosen_lengths) - sum(rejected_lengths)) / max(1, len(valid)), 2)
        ),
    }

    # Length bias: the model may learn "pick the longer one".
    if valid:
        longer = sum(1 for c, r in zip(chosen_lengths, rejected_lengths, strict=True) if c > r)
        ratio = longer / len(valid)
        if ratio > 0.8 or ratio < 0.2:
            report.warnings.append(
                {
                    "code": "length_bias",
                    "message": (
                        f"In {ratio * 100:.0f}% of the examples the chosen answer is the "
                        "longer one. The model may learn length instead of content."
                    ),
                    "longer_chosen_ratio": round(ratio, 4),
                }
            )
    return report


def validate_raw_text(rows: list[dict[str, Any]]) -> ValidationReport:
    """JSONL: {"text": str} — for continued pretraining."""
    report = ValidationReport(format=str(DatasetFormat.RAW_TEXT))
    lengths: list[int] = []
    valid: list[dict[str, Any]] = []

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        text = row.get("text")
        if not isinstance(text, str):
            report.add_error(line, "missing_text", "The 'text' field is required.")
            continue
        stripped = text.strip()
        if len(stripped) < 32:
            report.add_error(
                line,
                "text_too_short",
                "For continued pretraining the text must be at least 32 characters.",
            )
            continue
        lengths.append(len(stripped))
        valid.append({"text": stripped, "__line__": line})

    report.valid_row_count = len(valid)
    report.rows = valid
    total_chars = sum(lengths)
    report.stats = {
        "char_length": _length_stats(lengths),
        "total_characters": total_chars,
        # Rough estimate: ~3.5 characters/token in mixed Turkish/English text.
        "approx_tokens": int(total_chars / 3.5),
    }
    if total_chars < 500_000:
        report.warnings.append(
            {
                "code": "small_corpus",
                "message": (
                    "The corpus is under 500 thousand characters; continued pretraining may "
                    "have a limited effect."
                ),
            }
        )
    return report


def validate_token_classification(rows: list[dict[str, Any]]) -> ValidationReport:
    """JSONL: {"tokens": [str], "tags": [str]} — NER and similar."""
    report = ValidationReport(format=str(DatasetFormat.TOKEN_CLASSIFICATION))
    tags: Counter[str] = Counter()
    lengths: list[int] = []
    valid: list[dict[str, Any]] = []
    entity_count = 0

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        tokens = row.get("tokens")
        row_tags = row.get("tags")

        if not isinstance(tokens, list) or not tokens:
            report.add_error(line, "missing_tokens", "'tokens' must be a non-empty array.")
            continue
        if not isinstance(row_tags, list):
            report.add_error(line, "missing_tags", "The 'tags' array is required.")
            continue
        if len(tokens) != len(row_tags):
            report.add_error(
                line,
                "length_mismatch",
                f"'tokens' ({len(tokens)}) and 'tags' ({len(row_tags)}) must have the same length.",
            )
            continue
        if not all(isinstance(t, str) and t for t in tokens):
            report.add_error(line, "invalid_token", "Every token must be non-empty text.")
            continue
        if not all(isinstance(t, str) and t for t in row_tags):
            report.add_error(line, "invalid_tag", "Every tag must be non-empty text.")
            continue

        for tag in row_tags:
            tags[tag] += 1
            if tag != "O" and tag.startswith("B-"):
                entity_count += 1
        lengths.append(len(tokens))
        valid.append({"tokens": list(tokens), "tags": list(row_tags), "__line__": line})

    report.valid_row_count = len(valid)
    report.rows = valid
    scheme = "BIO" if any(t.startswith(("B-", "I-")) for t in tags) else "duz"
    report.stats = {
        "tag_count": len(tags),
        "tag_distribution": dict(tags.most_common()),
        "sequence_length": _length_stats(lengths),
        "scheme": scheme,
        "entity_count": entity_count,
        "outside_ratio": round(tags.get("O", 0) / max(1, sum(tags.values())), 4),
    }

    # BIO consistency: an I- tag must start with a B- of its own type.
    if scheme == "BIO":
        broken = 0
        for row in valid:
            previous = "O"
            for tag in row["tags"]:
                if tag.startswith("I-"):
                    entity = tag[2:]
                    if previous not in {f"B-{entity}", f"I-{entity}"}:
                        broken += 1
                previous = tag
        if broken:
            report.warnings.append(
                {
                    "code": "broken_bio_sequence",
                    "message": (
                        f"{broken} 'I-' tags start without a matching 'B-'. The BIO "
                        "scheme is inconsistent."
                    ),
                }
            )
    return report


def validate_rerank_pair(rows: list[dict[str, Any]]) -> ValidationReport:
    """JSONL: {"query": str, "document": str, "label": float|int}

    Cross-encoder reranking. `label` can be binary (0/1) or graded
    (0.0-1.0).
    """
    report = ValidationReport(format=str(DatasetFormat.RERANK_PAIR))
    labels: list[float] = []
    query_lengths: list[int] = []
    document_lengths: list[int] = []
    queries: Counter[str] = Counter()
    valid: list[dict[str, Any]] = []

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        query = row.get("query")
        document = row.get("document")
        label = row.get("label")

        if not isinstance(query, str) or not query.strip():
            report.add_error(line, "missing_query", "'query' must not be empty.")
            continue
        if not isinstance(document, str) or not document.strip():
            report.add_error(line, "missing_document", "'document' must not be empty.")
            continue
        if not isinstance(label, int | float) or isinstance(label, bool):
            report.add_error(line, "missing_label", "'label' must be numeric.")
            continue
        if not 0.0 <= float(label) <= 1.0:
            report.add_error(line, "label_out_of_range", "'label' must be between 0 and 1.")
            continue

        labels.append(float(label))
        query_lengths.append(len(query.strip()))
        document_lengths.append(len(document.strip()))
        queries[query.strip()] += 1
        valid.append(
            {
                "query": query.strip(),
                "document": document.strip(),
                "label": float(label),
                "__line__": line,
            }
        )

    report.valid_row_count = len(valid)
    report.rows = valid
    positives = sum(1 for label in labels if label >= 0.5)
    report.stats = {
        "unique_queries": len(queries),
        "pairs_per_query": round(len(valid) / max(1, len(queries)), 2),
        "positive_ratio": round(positives / max(1, len(valid)), 4),
        "query_length": _length_stats(query_lengths),
        "document_length": _length_stats(document_lengths),
    }
    if valid and positives == len(valid):
        report.warnings.append(
            {
                "code": "no_negatives",
                "message": "There are no negative examples; reranking cannot be learned.",
            }
        )
    if queries and len(valid) / max(1, len(queries)) < 2:
        report.warnings.append(
            {
                "code": "too_few_pairs_per_query",
                "message": (
                    "There are fewer than 2 documents per query on average; contrastive "
                    "learning will be weak."
                ),
            }
        )
    return report


def validate_image_classification(rows: list[dict[str, Any]]) -> ValidationReport:
    """JSONL: {"image_path": str, "label": str | [str, ...], "width": int?, "height": int?}

    A list label is multi-label (`problem_type = multi_label`); the training
    script reads this form. The list used to be rejected: multi-label image
    classification, selectable in the template, could not be used at all.
    """
    report = ValidationReport(format=str(DatasetFormat.IMAGE_CLASSIFICATION))
    labels: Counter[str] = Counter()
    seen: set[str] = set()
    valid: list[dict[str, Any]] = []
    dimensions: list[int] = []
    multi_rows = 0
    label_total = 0

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        image_path = row.get("image_path")
        label = row.get("label")

        if not isinstance(image_path, str) or not image_path.strip():
            report.add_error(line, "missing_image_path", "'image_path' must not be empty.")
            continue
        if image_path.startswith("/") or ".." in image_path:
            report.add_error(
                line,
                "unsafe_image_path",
                "'image_path' must be relative to the dataset root.",
            )
            continue
        if image_path in seen:
            report.add_error(line, "duplicate_image_path", "The same image appears more than once.")
            continue
        normalized: str | list[str]
        if isinstance(label, list):
            multi = _multi_label_value(label)
            if multi is None:
                report.add_error(
                    line,
                    "invalid_label_list",
                    "In a multi-label row 'label' must be a non-empty list of text/numbers.",
                )
                continue
            normalized = multi
        elif label is None or not isinstance(label, str | int):
            report.add_error(line, "missing_label", "'label' is required.")
            continue
        else:
            normalized = str(label)

        seen.add(image_path)
        if isinstance(normalized, list):
            multi_rows += 1
            labels.update(normalized)
            label_total += len(normalized)
        else:
            labels[normalized] += 1
            label_total += 1
        width, height = row.get("width"), row.get("height")
        if isinstance(width, int) and isinstance(height, int):
            dimensions.append(min(width, height))
        valid.append(
            {
                "image_path": image_path,
                "label": normalized,
                "width": width,
                "height": height,
                "__line__": line,
            }
        )

    report.valid_row_count = len(valid)
    report.rows = valid
    total = max(1, len(valid))
    report.stats = {
        "label_count": len(labels),
        "label_distribution": dict(labels.most_common()),
        "label_ratio": {k: round(v / total, 4) for k, v in labels.most_common()},
        "min_dimension": _length_stats(dimensions) if dimensions else {},
    }
    add_multi_label_summary(report, multi_rows=multi_rows, label_total=label_total, total=total)
    if len(labels) < 2:
        report.warnings.append({"code": "single_class", "message": "There is only one class."})
    if labels:
        minority = min(labels.values()) / total
        if minority < 0.02:
            report.warnings.append(
                {
                    "code": "severe_class_imbalance",
                    "message": "The minority class ratio is below 2%.",
                    "minority_ratio": round(minority, 5),
                }
            )
    return report


def validate_tabular(rows: list[dict[str, Any]]) -> ValidationReport:
    """JSONL: {"<feature>": number|text, ..., "label": str|int}

    Table data. Feature columns are derived from the rows; all rows are expected
    to carry the same set of columns.
    """
    report = ValidationReport(format=str(DatasetFormat.TABULAR))
    labels: Counter[str] = Counter()
    valid: list[dict[str, Any]] = []
    column_sets: Counter[frozenset[str]] = Counter()
    numeric_columns: dict[str, list[float]] = {}
    missing_counts: Counter[str] = Counter()

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        payload = {k: v for k, v in row.items() if not k.startswith("__")}
        label = payload.get("label")
        if label is None:
            report.add_error(line, "missing_label", "The 'label' column is required.")
            continue
        features = {k: v for k, v in payload.items() if k != "label"}
        if not features:
            report.add_error(line, "no_features", "At least one feature column is required.")
            continue

        column_sets[frozenset(features)] += 1
        for name, value in features.items():
            if value is None:
                missing_counts[name] += 1
            elif isinstance(value, int | float) and not isinstance(value, bool):
                numeric_columns.setdefault(name, []).append(float(value))
        labels[str(label)] += 1
        valid.append({**payload, "__line__": line})

    report.valid_row_count = len(valid)
    report.rows = valid
    total = max(1, len(valid))
    dominant = column_sets.most_common(1)[0][0] if column_sets else frozenset()
    report.stats = {
        "feature_count": len(dominant),
        "features": sorted(dominant),
        "label_count": len(labels),
        "label_distribution": dict(labels.most_common()),
        "label_ratio": {k: round(v / total, 4) for k, v in labels.most_common()},
        "numeric_features": sorted(numeric_columns),
        "missing_values": dict(missing_counts.most_common()),
        "column_variants": len(column_sets),
    }
    if len(column_sets) > 1:
        report.warnings.append(
            {
                "code": "inconsistent_columns",
                "message": (
                    f"There are {len(column_sets)} different column sets; missing columns "
                    "will be treated as empty values."
                ),
            }
        )
    if len(labels) < 2:
        report.warnings.append({"code": "single_class", "message": "There is only one class."})
    return report


EXTENDED_VALIDATORS = {
    DatasetFormat.PREFERENCE: validate_preference,
    DatasetFormat.RAW_TEXT: validate_raw_text,
    DatasetFormat.TOKEN_CLASSIFICATION: validate_token_classification,
    DatasetFormat.RERANK_PAIR: validate_rerank_pair,
    DatasetFormat.IMAGE_CLASSIFICATION: validate_image_classification,
    DatasetFormat.TABULAR: validate_tabular,
}
