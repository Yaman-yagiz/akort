"""Dataset loading and applying splits (Section 6.3/6.5).

Splits are computed ONCE on the platform and passed as the `_splits.jsonl`
manifest; the container does not recompute them, it only applies them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from common.reporter import DATA_DIR

# File roles that hold no rows: the platform's split manifest and media.
NON_DATA_ROLES = frozenset({"manifest", "asset"})


def _split_lines(text: str) -> list[str]:
    """Same rule as the platform's `split_jsonl_lines`: line breaks ONLY.

    `str.splitlines()` also splits on separators like U+2028; these characters
    appear in natural text and would split a valid line in two.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a data file: JSON Lines or a single JSON array.

    Encoding `utf-8-sig`: the platform's validation accepts a UTF-8 BOM;
    training must be able to read the same file. Validation already rejects
    non-UTF-8 files; here decoding is strict too (no silent corruption).
    Line numbers match the platform (Nth array item = line N).
    """
    text = path.read_text(encoding="utf-8-sig")
    stripped = text.lstrip()
    if stripped.startswith("["):
        try:
            array = json.loads(text)
        except ValueError:
            array = None
        if isinstance(array, list):
            rows: list[dict[str, Any]] = []
            for index, item in enumerate(array, start=1):
                if isinstance(item, dict):
                    item["__line__"] = index
                    rows.append(item)
            return rows
    rows = []
    for index, line in enumerate(_split_lines(text), start=1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        row["__line__"] = index
        rows.append(row)
    return rows


def is_data_file(meta: dict[str, Any]) -> bool:
    """Every row file the platform validated is read; the extension does NOT decide.

    Previously only `.jsonl` was read: a file with a `.json` extension was
    `ready` in validation and SILENTLY skipped in training (0 rows).
    """
    return meta.get("role") not in NON_DATA_ROLES


def media_path(relative: str, root: Path | None = None) -> Path:
    """Where a media path from the manifest lives in the work directory.

    Validation matches a media file by the LAST part of its path
    (`gorseller/0001.png` -> uploaded `0001.png`) and the runner downloads
    assets flat under `data/`. The relative path as written is tried first,
    else the file name. Previously image training opened only the relative
    path: every manifest with a subfolder passed validation and failed in
    training with FileNotFoundError (live, 2026-10-09; the guide's own
    example is `gorseller/...`).
    """
    base = root if root is not None else DATA_DIR
    candidate = base / relative
    if candidate.exists():
        return candidate
    return base / Path(relative).name


def load_dataset_rows(
    config: dict[str, Any], *, data_dir: Path | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Return train/validation/test by applying the platform's split manifest.

    `data_dir`: used instead of the default data directory (e.g. the
    instruction guard mix lives under `data/mix/`).
    """
    base = data_dir or DATA_DIR
    dataset_meta = config.get("dataset") or {}
    files = dataset_meta.get("files") or []

    data_files = [f for f in files if is_data_file(f)]
    rows: list[dict[str, Any]] = []
    for meta in data_files:
        path = base / meta["filename"]
        if path.exists():
            rows.extend(read_jsonl(path))

    manifest_path = base / str(dataset_meta.get("split_manifest", "_splits.jsonl"))
    splits: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "validation": [],
        "test": [],
    }

    if manifest_path.exists():
        assignments = {}
        with manifest_path.open(encoding="utf-8-sig") as handle:
            for line in handle:
                if not line.strip():
                    continue
                entry = json.loads(line)
                assignments[int(entry["index"])] = entry["split"]
        for index, row in enumerate(rows):
            splits.setdefault(assignments.get(index, "train"), []).append(row)
    else:
        # Without a manifest, split by file roles.
        for meta in data_files:
            role = meta.get("role", "train")
            target = role if role in splits else "train"
            path = base / meta["filename"]
            if path.exists():
                splits[target].extend(read_jsonl(path))
        if not any(splits.values()):
            splits["train"] = rows

    return splits


# Formats that can be converted to chat messages. Any other format used to
# SILENTLY produce an empty list and `apply_chat_template([])` stopped
# with IndexError (both in SFT training and in evaluation).
CHAT_FORMATS = frozenset({"instruction", "messages", "sharegpt"})


def resolve_chat_format(spec: dict[str, Any], config: dict[str, Any]) -> str:
    """Chat format to read rows with: the dataset's STORED format.

    The format is set once when the dataset is validated and arrives in
    `config.json` as `dataset.format`; it is the single source of truth.
    Previously the script used `config.dataset_format` (default
    `instruction`): a `messages`-format dataset was trained with empty
    prompts/answers (BUG-training-22). The platform now fills the config
    from the dataset; if the two values still differ, training does not
    SILENTLY pick one, it stops.
    """
    registered = str((spec.get("dataset") or {}).get("format") or "")
    configured = config.get("dataset_format")
    if registered in CHAT_FORMATS:
        if configured and configured != registered:
            raise ValueError(
                f"The dataset is registered in '{registered}' format, but the configuration "
                f"says '{configured}'. Rows would be read incorrectly; "
                f"choose dataset_format='{registered}'."
            )
        return registered
    if configured in CHAT_FORMATS:
        # Stored format unknown (e.g. a hand-built workspace).
        return str(configured)
    raise ValueError(
        f"Could not determine the chat format (dataset: '{registered or '-'}', "
        f"configuration: '{configured or '-'}'). Valid: {', '.join(sorted(CHAT_FORMATS))}."
    )


def build_messages(
    row: dict[str, Any], dataset_format: str, system_prompt: str | None
) -> list[dict[str, str]]:
    """Same logic as the platform's `app.services.tokenization.build_messages`."""
    if dataset_format not in CHAT_FORMATS:
        raise ValueError(
            f"The '{dataset_format}' format cannot be converted to chat messages. "
            f"Convertible: {', '.join(sorted(CHAT_FORMATS))}."
        )
    messages: list[dict[str, str]] = []
    if dataset_format == "instruction":
        # The row's own system prompt (`system` field) comes first: in the
        # messages format too, the row's system message precedes the template's.
        # It used to be ignored; a field that import could map never reached
        # training.
        system = str(row.get("system") or "").strip() or system_prompt
        if system:
            messages.append({"role": "system", "content": system})
        content = str(row.get("instruction", "")).strip()
        extra = row.get("input")
        if extra:
            content = f"{content}\n\n{str(extra).strip()}"
        messages.append({"role": "user", "content": content})
        messages.append({"role": "assistant", "content": str(row.get("output", "")).strip()})
        return messages

    raw = row.get("messages") or row.get("conversations") or []
    mapping = {
        "human": "user",
        "gpt": "assistant",
        "system": "system",
        "tool": "tool",
        "function": "tool",
    }
    for item in raw:
        if "role" in item:
            messages.append({"role": str(item["role"]), "content": str(item.get("content", ""))})
        else:
            messages.append(
                {
                    "role": mapping.get(str(item.get("from")), "user"),
                    "content": str(item.get("value", "")),
                }
            )
    if system_prompt and not any(m["role"] == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": system_prompt})
    return messages
