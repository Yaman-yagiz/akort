"""Cross-check of media files uploaded with a manifest (B10).

Seen in an end-to-end test: a version created with a 6-row manifest and 5 images
became `ready`. The missing image surfaced in the MIDDLE of training, at step
5/10, as a `FileNotFoundError`, and the run failed.

The platform's own principle says the opposite: "learn about OOM at CLICK TIME,
not three hours later." Whether a file exists can be known without touching
the GPU at all; there is no need to start training for that.

The check works in both directions and the two directions weigh DIFFERENTLY:

- A file the manifest asks for but that is missing: ERROR. That row cannot be trained.
- A file that was uploaded but no row asks for: WARNING. It does no harm, but
  either the wrong file was uploaded or the manifest is incomplete; both are
  things the user should know.
"""

from __future__ import annotations

from typing import Any

from app.models.enums import DatasetFormat

# Format -> media path field in a manifest row. Formats that use no media are
# EXPLICITLY marked with `None`: not being in the list is not a decision,
# it is an oversight.
ASSET_PATH_FIELD: dict[DatasetFormat, str | None] = {
    DatasetFormat.TEXT_CLASSIFICATION: None,
    DatasetFormat.TOKEN_CLASSIFICATION: None,
    DatasetFormat.INSTRUCTION: None,
    DatasetFormat.MESSAGES: None,
    DatasetFormat.SHAREGPT: None,
    DatasetFormat.PREFERENCE: None,
    DatasetFormat.RAW_TEXT: None,
    DatasetFormat.EMBEDDING_TRIPLET: None,
    DatasetFormat.RERANK_PAIR: None,
    DatasetFormat.TABULAR: None,
    DatasetFormat.ASR_MANIFEST: "audio_path",
    DatasetFormat.AUDIO_CLASSIFICATION: "audio_path",
    DatasetFormat.IMAGE_CLASSIFICATION: "image_path",
}

# Maximum number of file names listed one by one in the report. So that thousands
# of missing files do not make the error message unreadable; the count is always exact.
MAX_LISTED = 20


def asset_field_for(dataset_format: DatasetFormat) -> str | None:
    return ASSET_PATH_FIELD.get(dataset_format)


def cross_check(
    *,
    dataset_format: DatasetFormat,
    rows: list[dict[str, Any]],
    asset_names: set[str],
) -> dict[str, Any]:
    """Compares manifest rows with the uploaded asset files.

    `asset_names`: names of the uploaded asset files. In the training workspace
    files are written flat under `data/` (see
    `workers/runner._prepare_workspace`), so they match the LAST PART of a
    `sub/dir/audio.wav` path in the manifest. The comparison has to use the
    same rule; otherwise the check would pass and training would still
    fail.
    """
    field = asset_field_for(dataset_format)
    if field is None:
        return {"checked": False}

    referenced: set[str] = set()
    missing: list[dict[str, Any]] = []
    for row in rows:
        value = row.get(field)
        if not isinstance(value, str) or not value.strip():
            continue
        name = value.rsplit("/", 1)[-1]
        referenced.add(name)
        if name not in asset_names:
            missing.append({"line": int(row.get("__line__", 0)), field: value})

    unused = sorted(asset_names - referenced)
    return {
        "checked": True,
        "field": field,
        "referenced_count": len(referenced),
        "asset_count": len(asset_names),
        "missing": missing,
        "missing_count": len(missing),
        "unused": unused[:MAX_LISTED],
        "unused_count": len(unused),
    }


def missing_errors(result: dict[str, Any], dataset_format: DatasetFormat) -> list[dict[str, Any]]:
    """Turns missing files into the validation error format."""
    if not result.get("checked") or not result.get("missing"):
        return []
    field = str(result["field"])
    return [
        {
            "line": int(entry.get("line", 0)),
            "code": "asset_not_found",
            "message": (
                f"A file named in the manifest was not uploaded: {entry[field]}. "
                f"{result['missing_count']} files are missing in total "
                f"({result['asset_count']} files uploaded). Upload the missing files "
                "or remove these rows from the manifest."
            ),
        }
        for entry in result["missing"][:MAX_LISTED]
    ]


def unused_warning(result: dict[str, Any]) -> dict[str, Any] | None:
    """Warning for files that no row asks for."""
    if not result.get("checked") or not result.get("unused_count"):
        return None
    return {
        "code": "unused_assets",
        "message": (
            f"{result['unused_count']} files were uploaded but no manifest row asks "
            "for them. Training will not use these files."
        ),
        "detail": {"examples": result["unused"], "count": result["unused_count"]},
    }
