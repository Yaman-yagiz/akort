"""Model upload from the browser: in chunks, resumable from where it stopped.

The "local" model of a user on the office network is on their own computer; they
cannot copy it to the server's disk over SSH. The upload accumulates under
`LOCAL_MODELS_DIR/uploads/.partial/<id>/` and when complete is moved with a single
`rename` to `uploads/<name>-<id>/` (a half-written file never shows up in a scan).
The model is then inspected with `local_models.inspect` and added to the catalog.

Two forms are accepted:
  - a single `.gguf` file (parts of a split GGUF are fine too),
  - a Hugging Face folder: `config.json` + at least one `.safetensors` +
    tokenizer files.

Not accepted: `.py` (remote code; the platform runs with `trust_remote_code=False`)
and pickle weights (`.bin`, `.pt`, `.pth`, `.ckpt`): opening them can run
code.

Chunk rule: each chunk starts at the file's current size (`offset`). If the same
chunk arrives twice (network dropped, client retried) it is not written, the
current size is returned; the client continues from where it stopped.
"""

from __future__ import annotations

import dataclasses
import json
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.services import local_models

# Cap on a chunk arriving in one request (well below nginx `client_max_body_size` 512m).
MAX_CHUNK_BYTES = 64 * 2**20
CHUNK_BYTES = 32 * 2**20
MAX_FILES = 64
MAX_TOTAL_BYTES = 512 * 2**30
# Margin that must remain on disk after the upload (for the system itself).
FREE_SPACE_MARGIN_BYTES = 5 * 2**30
# Incomplete uploads older than this are deleted when a new upload starts.
STALE_SECONDS = 48 * 3600

ALLOWED_SUFFIXES = frozenset(
    {
        ".gguf",
        ".safetensors",
        ".json",
        ".txt",
        ".model",
        ".tiktoken",
        ".jinja",
        ".md",
        ".vocab",
    }
)
_SAFE_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,199}$")
MANIFEST = "manifest.json"
FILES_DIR = "files"


@dataclasses.dataclass
class UploadFile:
    path: str
    size_bytes: int


def _partial_root() -> Path:
    return local_models.uploads_root() / local_models.PARTIAL_DIRNAME


def _upload_dir(upload_id: str) -> Path:
    try:
        parsed = uuid.UUID(upload_id)
    except ValueError as exc:
        raise NotFoundError("Upload not found.", code="local_upload_not_found") from exc
    directory = _partial_root() / str(parsed)
    if not (directory / MANIFEST).is_file():
        raise NotFoundError("Upload not found.", code="local_upload_not_found")
    return directory


def safe_relative(path_text: str) -> str:
    """Relative path of an uploaded file in the folder; no `..`, absolute path or hidden file."""
    parts = [part for part in path_text.replace("\\", "/").split("/") if part not in ("", ".")]
    if not parts or len(parts) > 3 or any(not _SAFE_PART.match(part) for part in parts):
        raise ValidationError(f"Invalid file name: {path_text!r}.", code="local_upload_bad_name")
    suffix = Path(parts[-1]).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise ValidationError(
            f"'{parts[-1]}' cannot be uploaded: only model files are accepted "
            f"({', '.join(sorted(ALLOWED_SUFFIXES))}). Pickle weights and .py "
            "files are rejected for security reasons.",
            code="local_upload_bad_type",
            detail={"file": parts[-1]},
        )
    return "/".join(parts)


def _layout(files: list[UploadFile]) -> str:
    names = [Path(item.path).name for item in files]
    ggufs = [name for name in names if name.lower().endswith(".gguf")]
    if ggufs:
        if len(ggufs) != len(names):
            raise ValidationError(
                "A GGUF file is uploaded on its own; no other files go with it.",
                code="local_upload_bad_layout",
            )
        return local_models.FORMAT_GGUF
    top = {item.path for item in files if "/" not in item.path}
    if "config.json" not in top or not any(name.endswith(".safetensors") for name in names):
        raise ValidationError(
            "A Hugging Face folder needs `config.json` and at least one `.safetensors` "
            "file; or choose a single `.gguf` file.",
            code="local_upload_bad_layout",
        )
    return local_models.FORMAT_HF


def _clean_stale(now: float) -> None:
    root = _partial_root()
    if not root.is_dir():
        return
    for directory in root.iterdir():
        try:
            stale = now - directory.stat().st_mtime > STALE_SECONDS
        except OSError:
            continue
        if stale:
            shutil.rmtree(directory, ignore_errors=True)


def start(name: str, files: list[UploadFile], *, user_id: str) -> dict[str, Any]:
    """Opens an upload session. Disk margin, file names and format are checked here."""
    if not files or len(files) > MAX_FILES:
        raise ValidationError(
            f"Choose between 1 and {MAX_FILES} files.", code="local_upload_bad_layout"
        )
    cleaned = [UploadFile(safe_relative(item.path), int(item.size_bytes)) for item in files]
    if len({item.path for item in cleaned}) != len(cleaned):
        raise ValidationError("The same file was chosen twice.", code="local_upload_bad_layout")
    if any(item.size_bytes < 0 for item in cleaned):
        raise ValidationError("A file size cannot be negative.", code="local_upload_bad_layout")
    total = sum(item.size_bytes for item in cleaned)
    if total > MAX_TOTAL_BYTES:
        raise ValidationError("The upload is too large.", code="local_upload_too_large")
    fmt = _layout(cleaned)
    root = local_models.uploads_root()
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    if total + FREE_SPACE_MARGIN_BYTES > free:
        raise ConflictError(
            f"No room on the disk: upload {total // 2**20} MB, free {free // 2**20} MB "
            f"(a margin of at least {FREE_SPACE_MARGIN_BYTES // 2**30} GB must remain).",
            code="local_upload_disk_full",
            detail={"required_bytes": total, "free_bytes": free},
        )
    now = time.time()
    _clean_stale(now)
    upload_id = str(uuid.uuid4())
    directory = _partial_root() / upload_id
    (directory / FILES_DIR).mkdir(parents=True)
    display = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-.")[:80] or "model"
    manifest = {
        "id": upload_id,
        "name": display,
        "format": fmt,
        "files": [dataclasses.asdict(item) for item in cleaned],
        "user_id": user_id,
        "created_at": now,
    }
    (directory / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    return status(upload_id)


def _manifest(directory: Path) -> dict[str, Any]:
    return json.loads((directory / MANIFEST).read_text(encoding="utf-8"))


def status(upload_id: str) -> dict[str, Any]:
    directory = _upload_dir(upload_id)
    manifest = _manifest(directory)
    files = []
    for item in manifest["files"]:
        target = directory / FILES_DIR / item["path"]
        received = target.stat().st_size if target.is_file() else 0
        files.append({**item, "received_bytes": received})
    return {
        "id": manifest["id"],
        "name": manifest["name"],
        "format": manifest["format"],
        "files": files,
        "chunk_bytes": CHUNK_BYTES,
        "complete": all(item["received_bytes"] == item["size_bytes"] for item in files),
    }


def write_chunk(upload_id: str, index: int, offset: int, data: bytes) -> dict[str, Any]:
    """Writes the chunk starting at `offset`; returns the file's new size."""
    if len(data) > MAX_CHUNK_BYTES:
        raise ValidationError(
            f"A chunk can be at most {MAX_CHUNK_BYTES // 2**20} MB.",
            code="local_upload_chunk_too_large",
        )
    directory = _upload_dir(upload_id)
    files = _manifest(directory)["files"]
    if not 0 <= index < len(files):
        raise NotFoundError("The file is not in this upload.", code="local_upload_not_found")
    item = files[index]
    target = directory / FILES_DIR / item["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    current = target.stat().st_size if target.is_file() else 0
    if offset + len(data) <= current:
        # Duplicate chunk (retry): not written.
        return {"index": index, "received_bytes": current}
    if offset != current:
        raise ConflictError(
            f"The chunk starts at byte {offset}; the file has {current} bytes.",
            code="local_upload_offset_mismatch",
            detail={"received_bytes": current},
        )
    if current + len(data) > int(item["size_bytes"]):
        raise ValidationError(
            "The chunk goes past the file's declared size.", code="local_upload_size_mismatch"
        )
    with open(target, "ab") as handle:
        handle.write(data)
    directory.touch()
    return {"index": index, "received_bytes": current + len(data)}


def complete(upload_id: str) -> dict[str, Any]:
    """If all files are complete, opens the folder to scanning; returns the path to inspect."""
    current = status(upload_id)
    missing = [
        item["path"] for item in current["files"] if item["received_bytes"] != item["size_bytes"]
    ]
    if missing:
        raise ConflictError(
            "The upload is not complete: " + ", ".join(missing[:5]),
            code="local_upload_incomplete",
            detail={"missing": missing},
        )
    directory = _upload_dir(upload_id)
    files_dir = directory / FILES_DIR
    # Empty files get no chunks (e.g. an empty `added_tokens.json`); they must still exist.
    for item in current["files"]:
        if item["size_bytes"] == 0:
            empty = files_dir / item["path"]
            empty.parent.mkdir(parents=True, exist_ok=True)
            empty.touch()
    target = local_models.uploads_root() / f"{current['name']}-{upload_id[:8]}"
    if target.exists():
        raise ConflictError("The target directory already exists.", code="local_upload_exists")
    files_dir.rename(target)
    shutil.rmtree(directory, ignore_errors=True)
    if current["format"] == local_models.FORMAT_GGUF:
        ggufs = sorted(target.rglob("*.gguf"))
        first = next((path for path in ggufs if _is_first_shard(path)), ggufs[0])
        return {"path": str(first), "format": current["format"]}
    return {"path": str(target), "format": current["format"]}


def _is_first_shard(path: Path) -> bool:
    match = local_models.SPLIT_SHARD.search(path.name)
    return match is None or int(match.group(1)) == 1


def abort(upload_id: str) -> None:
    shutil.rmtree(_upload_dir(upload_id), ignore_errors=True)
