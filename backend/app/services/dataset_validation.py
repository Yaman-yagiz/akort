"""Dataset format validators (Section 6.3).

Validation is done AT UPLOAD TIME, not when training starts. The format each
template accepts is declared explicitly and has its own validator.
"""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from app.models.enums import DatasetFormat

MAX_REPORTED_ERRORS = 100
MIN_TEXT_LENGTH = 3
VALID_MESSAGE_ROLES = {"system", "user", "assistant", "tool"}
VALID_SHAREGPT_ROLES = {"system", "human", "gpt", "user", "assistant", "tool", "function"}


@dataclass(slots=True)
class RowError:
    line: int
    code: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"line": self.line, "code": self.code, "message": self.message}


@dataclass(slots=True)
class ValidationReport:
    format: str
    row_count: int = 0
    valid_row_count: int = 0
    errors: list[RowError] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    rows: list[dict[str, Any]] = field(default_factory=list)
    # Physical form of the file: "jsonl" or "json-array". The pipeline looks at
    # this to normalise a JSON array to a single format (JSON Lines).
    layout: str = "jsonl"
    # The file started with a UTF-8 BOM (accepted; the pipeline removes it).
    had_bom: bool = False

    @property
    def is_valid(self) -> bool:
        return not self.errors and self.valid_row_count > 0

    def add_error(self, line: int, code: str, message: str) -> None:
        if len(self.errors) < MAX_REPORTED_ERRORS:
            self.errors.append(RowError(line, code, message))

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "row_count": self.row_count,
            "valid_row_count": self.valid_row_count,
            "errors": [e.to_dict() for e in self.errors],
            "warnings": self.warnings,
            "stats": self.stats,
            "truncated_errors": len(self.errors) >= MAX_REPORTED_ERRORS,
        }


def split_jsonl_lines(text: str) -> list[str]:
    """Splits JSONL ONLY on the line feed character.

    `str.splitlines()` cannot be used: it also treats Unicode separators such as
    U+0085 (NEL), U+2028 and U+2029 as line breaks. These characters occur in
    natural text (e.g. IMDB reviews contain U+0085) and `json.dumps(...,
    ensure_ascii=False)` leaves them RAW - so a single line of a valid JSONL
    file is split in two and gives an "Unterminated string" error. The JSONL
    contract separates lines with `\n`.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


UTF8_BOM = b"\xef\xbb\xbf"

# Letters specific to Turkish (s, g, i with cedilla/breve/dotless). If a file that
# cannot be decoded as UTF-8 is decoded with cp1254 and contains these, it is most
# likely Windows-1254 encoded.
_TURKISH_LETTERS = frozenset(chr(code) for code in (0x15F, 0x15E, 0x11F, 0x11E, 0x131, 0x130))


@dataclass(slots=True)
class ParsedContent:
    """Decoded form of the raw file (not yet validated against the format)."""

    rows: list[dict[str, Any]]
    errors: list[RowError]
    layout: str = "jsonl"
    had_bom: bool = False


def _encoding_hint(raw: bytes) -> str:
    try:
        guess = raw.decode("cp1254")
    except UnicodeDecodeError:
        return "The file seems to be saved in another encoding (e.g. UTF-16)."
    if _TURKISH_LETTERS & set(guess):
        return "The file was most likely saved in the Windows-1254 (Turkish) encoding."
    return "The file seems to be saved in a non-UTF-8 encoding (e.g. Windows-1252/Latin-1)."


def decode_content(content: bytes) -> tuple[str | None, bool, RowError | None]:
    """Decodes the content with STRICT UTF-8: (text, had_bom, error).

    `errors="replace"` used to be used: in a cp1254-encoded file a Turkish label
    silently turned into a string with U+FFFD, the dataset looked `ready`, and
    training, opening the same file with strict UTF-8, failed in the MIDDLE with
    UnicodeDecodeError. Training must be able to read what validation accepts;
    so decoding is strict here too and the error is reported with the LINE
    number.

    A UTF-8 BOM is accepted (Windows tools write it); training also reads with
    `utf-8-sig` and the pipeline normalises the file to a form without BOM.
    """
    had_bom = content.startswith(UTF8_BOM)
    raw = content[len(UTF8_BOM) :] if had_bom else content
    try:
        return raw.decode("utf-8"), had_bom, None
    except UnicodeDecodeError as exc:
        line = raw[: exc.start].count(b"\n") + 1
        byte = raw[exc.start] if exc.start < len(raw) else 0
        return (
            None,
            had_bom,
            RowError(
                line,
                "invalid_encoding",
                (
                    f"The file is not UTF-8 encoded: invalid byte 0x{byte:02x} on line "
                    f"{line}. {_encoding_hint(raw)} Save the file as UTF-8 and upload it "
                    "again (Excel: 'CSV UTF-8', Notepad: 'UTF-8')."
                ),
            ),
        )


def _loads(text: str) -> tuple[Any, RowError | None]:
    """Decodes a single JSON value: (value, error). If there is an error, value is None."""
    try:
        return json.loads(text), None
    except json.JSONDecodeError as exc:
        return None, RowError(0, "invalid_json", f"Invalid JSON: {exc.msg}")
    except RecursionError:
        # A single malicious (or corrupt) line used to raise RecursionError in the
        # worker and leave the version in `validating` forever. Now it is only that
        # line's error.
        return None, RowError(
            0,
            "too_deeply_nested",
            "The JSON is nested too deeply (hundreds of levels); this line cannot be processed.",
        )
    except ValueError as exc:
        # For example integers longer than 4300 digits.
        return None, RowError(0, "invalid_json", f"Invalid JSON: {exc}")


def _try_json_array(text: str) -> list[Any] | None:
    """Is the whole file a SINGLE JSON array? If not, None (JSON Lines is assumed)."""
    if not text.lstrip().startswith("["):
        return None
    value, error = _loads(text)
    return value if error is None and isinstance(value, list) else None


def parse_rows(content: bytes) -> ParsedContent:
    """Decodes the file into rows: JSON Lines or a single JSON array.

    Files with a `.json` extension are often in the `[{...}, {...}]` form.
    These used to be parsed line by line, producing meaningless errors, while
    `.json` files containing JSON Lines became `ready` and were never read in
    training. Both forms are read here; the pipeline normalises a JSON array
    to a single format (JSON Lines). The `__line__` value of array items is
    their 1-based position; in the normalised file the same number becomes the
    line number.
    """
    text, had_bom, encoding_error = decode_content(content)
    if encoding_error is not None or text is None:
        errors = [encoding_error] if encoding_error is not None else []
        return ParsedContent(rows=[], errors=errors, had_bom=had_bom)

    array = _try_json_array(text)
    if array is not None:
        rows: list[dict[str, Any]] = []
        errors = []
        for index, item in enumerate(array, start=1):
            if not isinstance(item, dict):
                if len(errors) < MAX_REPORTED_ERRORS:
                    errors.append(
                        RowError(
                            index,
                            "not_an_object",
                            f"Item {index} of the JSON array must be a JSON object.",
                        )
                    )
                continue
            item["__line__"] = index
            rows.append(item)
        return ParsedContent(rows=rows, errors=errors, layout="json-array", had_bom=had_bom)

    rows, errors = _parse_lines(text)
    return ParsedContent(rows=rows, errors=errors, layout="jsonl", had_bom=had_bom)


def _parse_lines(text: str) -> tuple[list[dict[str, Any]], list[RowError]]:
    rows: list[dict[str, Any]] = []
    errors: list[RowError] = []
    for index, raw_line in enumerate(split_jsonl_lines(text), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parsed, error = _loads(line)
        if error is not None:
            if len(errors) < MAX_REPORTED_ERRORS:
                errors.append(RowError(index, error.code, error.message))
            continue
        if not isinstance(parsed, dict):
            if len(errors) < MAX_REPORTED_ERRORS:
                errors.append(RowError(index, "not_an_object", "Every line must be a JSON object."))
            continue
        parsed["__line__"] = index
        rows.append(parsed)
    return rows, errors


def parse_jsonl(content: bytes) -> tuple[list[dict[str, Any]], list[RowError]]:
    """Decodes JSONL (or a single JSON array); collects broken lines as errors."""
    parsed = parse_rows(content)
    return parsed.rows, parsed.errors


def _percentiles(
    values: list[float], points: tuple[int, ...] = (50, 90, 95, 99)
) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    out: dict[str, float] = {}
    for p in points:
        index = min(len(ordered) - 1, max(0, math.ceil(p / 100 * len(ordered)) - 1))
        out[f"p{p}"] = round(float(ordered[index]), 2)
    return out


def _length_stats(lengths: list[int]) -> dict[str, Any]:
    if not lengths:
        return {}
    return {
        "min": min(lengths),
        "max": max(lengths),
        "mean": round(sum(lengths) / len(lengths), 2),
        **_percentiles([float(x) for x in lengths]),
        "histogram": _histogram(lengths),
    }


def _histogram(values: list[int], bins: int = 12) -> list[dict[str, Any]]:
    if not values:
        return []
    low, high = min(values), max(values)
    if low == high:
        return [{"from": low, "to": high, "count": len(values)}]
    width = (high - low) / bins
    counts = [0] * bins
    for value in values:
        idx = min(bins - 1, int((value - low) / width))
        counts[idx] += 1
    return [
        {
            "from": round(low + i * width, 2),
            "to": round(low + (i + 1) * width, 2),
            "count": counts[i],
        }
        for i in range(bins)
    ]


# --- Per-format validators -------------------------------------------------


def _multi_label_value(label: list[Any]) -> list[str] | None:
    """Label list of a multi-label row; None if invalid.

    The labeling output (multi_label project) writes `"label": ["a", "b"]` and
    the training template (`problem_type=multi_label`) reads this form. The
    validator used to reject the list: the output of multi-label labeling
    could NEVER be used.
    """
    if not label or not all(
        isinstance(item, str | int) and not isinstance(item, bool) for item in label
    ):
        return None
    values = [str(item).strip() for item in label]
    if any(not value for value in values):
        return None
    # Order is kept, duplicates dropped: ["a", "a"] is a single label.
    return list(dict.fromkeys(values))


def add_multi_label_summary(
    report: ValidationReport, *, multi_rows: int, label_total: int, total: int
) -> None:
    """If there are multi-label rows, writes them to the statistics and warnings.

    The pre-check looks at `aggregate.multi_label`: with multi-label data,
    `problem_type = single_label` crashes the training script with KeyError.
    """
    if not multi_rows:
        return
    report.stats["multi_label"] = True
    report.stats["multi_label_rows"] = multi_rows
    report.stats["label_cardinality"] = round(label_total / max(1, total), 4)
    report.warnings.append(
        {
            "code": "multi_label",
            "message": (
                f"{multi_rows} rows carry more than one label (multi-label data). "
                "Choose 'problem_type = multi_label' for training."
            ),
            "multi_label_rows": multi_rows,
        }
    )


def validate_text_classification(rows: list[dict[str, Any]]) -> ValidationReport:
    """JSONL: {"text": str, "label": str | [str, ...]} (list = multi-label)"""
    report = ValidationReport(format=str(DatasetFormat.TEXT_CLASSIFICATION))
    labels: Counter[str] = Counter()
    lengths: list[int] = []
    valid: list[dict[str, Any]] = []
    multi_rows = 0
    label_total = 0

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        text = row.get("text")
        label = row.get("label")
        if not isinstance(text, str):
            report.add_error(line, "missing_text", "The 'text' field is required and must be text.")
            continue
        normalized_label: str | list[str]
        if isinstance(label, list):
            multi = _multi_label_value(label)
            if multi is None:
                report.add_error(
                    line,
                    "invalid_label_list",
                    "In a multi-label row 'label' must be a non-empty list of text/numbers.",
                )
                continue
            normalized_label = multi
        elif label is None or (not isinstance(label, str | int | bool)):
            report.add_error(
                line, "missing_label", "The 'label' field is required (text or number)."
            )
            continue
        else:
            normalized_label = str(label)
        stripped = text.strip()
        if len(stripped) < MIN_TEXT_LENGTH:
            report.add_error(
                line,
                "text_too_short",
                f"The text must be at least {MIN_TEXT_LENGTH} characters.",
            )
            continue
        if isinstance(normalized_label, list):
            multi_rows += 1
            for value in normalized_label:
                labels[value] += 1
            label_total += len(normalized_label)
        else:
            labels[normalized_label] += 1
            label_total += 1
        lengths.append(len(stripped))
        valid.append({"text": stripped, "label": normalized_label, "__line__": line})

    report.valid_row_count = len(valid)
    report.rows = valid
    total = max(1, report.valid_row_count)
    distribution = dict(labels.most_common())
    report.stats = {
        "label_count": len(labels),
        "label_distribution": distribution,
        "label_ratio": {k: round(v / total, 4) for k, v in distribution.items()},
        "char_length": _length_stats(lengths),
    }
    add_multi_label_summary(report, multi_rows=multi_rows, label_total=label_total, total=total)

    if len(labels) < 2:
        report.warnings.append(
            {"code": "single_class", "message": "The dataset has only one class."}
        )
    if labels:
        minority = min(labels.values()) / total
        if minority < 0.01:
            report.warnings.append(
                {
                    "code": "severe_class_imbalance",
                    "message": (
                        "The minority class ratio is below 1%. PR-AUC and FPR at a "
                        "fixed TPR will be reported instead of accuracy."
                    ),
                    "minority_ratio": round(minority, 5),
                }
            )
    return report


def _validate_instruction(rows: list[dict[str, Any]]) -> ValidationReport:
    report = ValidationReport(format=str(DatasetFormat.INSTRUCTION))
    lengths: list[int] = []
    valid: list[dict[str, Any]] = []
    with_input = 0

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        instruction = row.get("instruction")
        output = row.get("output")
        extra_input = row.get("input")
        if not isinstance(instruction, str) or not instruction.strip():
            report.add_error(line, "missing_instruction", "'instruction' must not be empty.")
            continue
        if not isinstance(output, str) or not output.strip():
            report.add_error(line, "missing_output", "'output' must not be empty.")
            continue
        if extra_input is not None and not isinstance(extra_input, str):
            report.add_error(line, "invalid_input", "'input' must be a string or null.")
            continue
        if extra_input:
            with_input += 1
        total_chars = len(instruction) + len(extra_input or "") + len(output)
        lengths.append(total_chars)
        valid.append(
            {
                "instruction": instruction.strip(),
                "input": (extra_input or "").strip() or None,
                "output": output.strip(),
                "__line__": line,
            }
        )

    report.valid_row_count = len(valid)
    report.rows = valid
    report.stats = {
        "char_length": _length_stats(lengths),
        "with_input_ratio": round(with_input / max(1, len(valid)), 4),
    }
    return report


def _normalize_messages(
    raw: list[Any], line: int, report: ValidationReport
) -> list[dict[str, str]] | None:
    messages: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            report.add_error(line, "invalid_message", "A message must be an object.")
            return None
        role = item.get("role")
        content = item.get("content")
        if role not in VALID_MESSAGE_ROLES:
            report.add_error(
                line,
                "invalid_role",
                f"Invalid role: {role!r}. Allowed: {sorted(VALID_MESSAGE_ROLES)}",
            )
            return None
        if not isinstance(content, str) or not content.strip():
            report.add_error(line, "empty_content", f"The '{role}' message is empty.")
            return None
        messages.append({"role": str(role), "content": content})
    return messages


def _check_role_order(messages: list[dict[str, str]], line: int, report: ValidationReport) -> bool:
    """Role order validity: system only at the start, user/assistant alternating,
    the last message must be assistant (SFT target)."""
    roles = [m["role"] for m in messages]
    if not roles:
        report.add_error(line, "empty_conversation", "The conversation is empty.")
        return False
    if "system" in roles[1:]:
        report.add_error(line, "system_not_first", "'system' can only be the first message.")
        return False
    body = [r for r in roles if r != "system"]
    if not body:
        report.add_error(line, "no_turns", "There are no messages besides system.")
        return False
    if body[0] != "user":
        report.add_error(line, "must_start_with_user", "The conversation must start with 'user'.")
        return False
    if body[-1] != "assistant":
        report.add_error(
            line, "must_end_with_assistant", "The conversation must end with 'assistant'."
        )
        return False
    for previous, current in itertools.pairwise(body):
        if previous == current and current in {"user", "assistant"}:
            report.add_error(
                line, "consecutive_same_role", f"There are two '{current}' messages in a row."
            )
            return False
    return True


def _validate_messages(rows: list[dict[str, Any]]) -> ValidationReport:
    report = ValidationReport(format=str(DatasetFormat.MESSAGES))
    lengths: list[int] = []
    turn_counts: list[int] = []
    valid: list[dict[str, Any]] = []

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        raw = row.get("messages")
        if not isinstance(raw, list) or not raw:
            report.add_error(line, "missing_messages", "'messages' must be a non-empty array.")
            continue
        messages = _normalize_messages(raw, line, report)
        if messages is None:
            continue
        if not _check_role_order(messages, line, report):
            continue
        lengths.append(sum(len(m["content"]) for m in messages))
        turn_counts.append(len(messages))
        valid.append({"messages": messages, "__line__": line})

    report.valid_row_count = len(valid)
    report.rows = valid
    report.stats = {
        "char_length": _length_stats(lengths),
        "turns": _length_stats(turn_counts),
    }
    return report


_SHAREGPT_ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
    "tool": "tool",
    "function": "tool",
}


def _validate_sharegpt(rows: list[dict[str, Any]]) -> ValidationReport:
    report = ValidationReport(format=str(DatasetFormat.SHAREGPT))
    lengths: list[int] = []
    turn_counts: list[int] = []
    valid: list[dict[str, Any]] = []

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        raw = row.get("conversations")
        if not isinstance(raw, list) or not raw:
            report.add_error(
                line, "missing_conversations", "'conversations' must be a non-empty array."
            )
            continue
        messages: list[dict[str, str]] = []
        broken = False
        for item in raw:
            if not isinstance(item, dict):
                report.add_error(line, "invalid_turn", "Every turn must be an object.")
                broken = True
                break
            source = item.get("from")
            value = item.get("value")
            if source not in VALID_SHAREGPT_ROLES:
                report.add_error(line, "invalid_role", f"Invalid 'from' value: {source!r}")
                broken = True
                break
            if not isinstance(value, str) or not value.strip():
                report.add_error(line, "empty_content", "Empty 'value' field.")
                broken = True
                break
            messages.append({"role": _SHAREGPT_ROLE_MAP[str(source)], "content": value})
        if broken:
            continue
        if not _check_role_order(messages, line, report):
            continue
        lengths.append(sum(len(m["content"]) for m in messages))
        turn_counts.append(len(messages))
        valid.append({"messages": messages, "__line__": line})

    report.valid_row_count = len(valid)
    report.rows = valid
    report.stats = {
        "char_length": _length_stats(lengths),
        "turns": _length_stats(turn_counts),
    }
    return report


def validate_embedding(rows: list[dict[str, Any]]) -> ValidationReport:
    """JSONL: {"anchor": str, "positive": str, "negative": str|null}"""
    report = ValidationReport(format=str(DatasetFormat.EMBEDDING_TRIPLET))
    lengths: list[int] = []
    valid: list[dict[str, Any]] = []
    with_negative = 0

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        anchor = row.get("anchor")
        positive = row.get("positive")
        negative = row.get("negative")
        if not isinstance(anchor, str) or not anchor.strip():
            report.add_error(line, "missing_anchor", "'anchor' must not be empty.")
            continue
        if not isinstance(positive, str) or not positive.strip():
            report.add_error(line, "missing_positive", "'positive' must not be empty.")
            continue
        if negative is not None and (not isinstance(negative, str) or not negative.strip()):
            report.add_error(line, "invalid_negative", "'negative' must be a string or null.")
            continue
        if negative:
            with_negative += 1
        lengths.append(len(anchor) + len(positive) + len(negative or ""))
        valid.append(
            {
                "anchor": anchor.strip(),
                "positive": positive.strip(),
                "negative": (negative or "").strip() or None,
                "__line__": line,
            }
        )

    report.valid_row_count = len(valid)
    report.rows = valid
    report.stats = {
        "char_length": _length_stats(lengths),
        "with_negative_ratio": round(with_negative / max(1, len(valid)), 4),
    }
    if with_negative == 0 and valid:
        report.warnings.append(
            {
                "code": "no_hard_negatives",
                "message": "No example has a negative; MNR loss should be used.",
            }
        )
    return report


VALIDATORS = {
    DatasetFormat.TEXT_CLASSIFICATION: validate_text_classification,
    DatasetFormat.INSTRUCTION: _validate_instruction,
    DatasetFormat.MESSAGES: _validate_messages,
    DatasetFormat.SHAREGPT: _validate_sharegpt,
    DatasetFormat.EMBEDDING_TRIPLET: validate_embedding,
}


def validate_content(content: bytes, dataset_format: DatasetFormat) -> ValidationReport:
    """Validates raw file content against the given format."""
    return validate_parsed(parse_rows(content), dataset_format)


def validate_parsed(parsed: ParsedContent, dataset_format: DatasetFormat) -> ValidationReport:
    """Validates decoded content against the format (the pipeline also uses the raw rows)."""
    from app.services.audio_validation import AUDIO_VALIDATORS
    from app.services.dataset_validators_ext import EXTENDED_VALIDATORS

    rows, parse_errors = parsed.rows, parsed.errors
    validator = (
        VALIDATORS.get(dataset_format)
        or AUDIO_VALIDATORS.get(dataset_format)
        or EXTENDED_VALIDATORS.get(dataset_format)
    )
    if validator is None:
        report = ValidationReport(format=str(dataset_format))
        report.add_error(0, "unsupported_format", f"Unsupported format: {dataset_format}")
        return report

    report = validator(rows)
    report.layout = parsed.layout
    report.had_bom = parsed.had_bom
    attach_metadata(report.rows, rows, consumed=_CONSUMED_FIELDS.get(dataset_format, frozenset()))
    if parse_errors:
        report.errors = (parse_errors + report.errors)[:MAX_REPORTED_ERRORS]
        report.row_count += len(parse_errors)
    elif not rows:
        # An empty file used to become `invalid` but the error list stayed EMPTY:
        # the UI could not show the reason and the user did not know what to do.
        report.add_error(
            0,
            "empty_file",
            "The file is empty: no records (blank lines do not count). Make sure you uploaded "
            "the right file.",
        )
    return report


# Fields of a normalised row outside the format's schema fields are carried here.
# Since the key starts with `__`, `row_key` / `content_hash` ignore it: extra
# fields do not change the hash or the split assignment.
META_KEY = "__meta__"

# Source fields the validator renames: they do not count as extra fields
# (sharegpt `conversations` -> normalised `messages`).
_CONSUMED_FIELDS: dict[DatasetFormat, frozenset[str]] = {
    DatasetFormat.SHAREGPT: frozenset({"conversations"}),
}


def attach_metadata(
    normalized: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    *,
    consumed: frozenset[str] = frozenset(),
) -> None:
    """Keeps the extra fields the validator drops (source_document, user...).

    Validators reduce a row to the schema fields. `group_by` / `stratify_by`,
    however, point exactly to these extra fields (source document, speaker, user):
    the error "not found in data" was given while the field DID exist in the
    data. Since training reads the raw file, these fields are already there; here
    they are only made visible for the pipeline's split step.
    """
    by_line = {int(row.get("__line__", 0)): row for row in raw_rows}
    for row in normalized:
        raw = by_line.get(int(row.get("__line__", 0)))
        if raw is None:
            continue
        extra = {
            key: value
            for key, value in raw.items()
            if not key.startswith("__") and key not in row and key not in consumed
        }
        if extra:
            row[META_KEY] = extra
