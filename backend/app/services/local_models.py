"""Local models: into the catalog from a server directory, the Ollama store or an upload.

Why it exists: every model in the catalog came from the Hugging Face Hub. A model
already on the machine (a GGUF from LM Studio/Ollama, an HF folder trained
elsewhere, the platform's own GGUF export) could not be used (GitHub #4).

Sources (`.env`, both ABSOLUTE host paths):
  LOCAL_MODELS_DIR    HF folders and `.gguf` files; models uploaded from the browser
                      are written to its `uploads/` subdirectory.
  OLLAMA_MODELS_DIR   Ollama's model store (`manifests/` + `blobs/`), read-only.

The directories are mounted into the API, workers and job containers at the SAME
absolute host path (Docker-out-of-Docker path parity, see docker-compose.datadir.yml).
So the catalog's `local_path` is valid everywhere: the engine in a container, the
host worker on a Mac and the API see the same path; there is no translation.

Security limits:
  - A path is data, not a COMMAND; only paths inside the configured roots are
    accepted. Symlinks are resolved; a link that leaves the root is rejected.
  - No file is executed and no pickle (`.bin`) is opened: the parameter count is
    read from the safetensors header (JSON) or the GGUF header.
  - Uploads accept only file extensions of model formats;
    `.py` (remote code) and pickle weights are rejected.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import os
import re
import shutil
import struct
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.services import gguf_reader

FORMAT_HF = "hf"
FORMAT_GGUF = "gguf"
SOURCE_HUB = "hf"
SOURCE_LOCAL = "local"
SOURCE_OLLAMA = "ollama"
SOURCE_UPLOAD = "upload"
LOCAL_SOURCES = frozenset({SOURCE_LOCAL, SOURCE_OLLAMA, SOURCE_UPLOAD})

UPLOADS_DIRNAME = "uploads"
# Incomplete uploads; not visible in a scan.
PARTIAL_DIRNAME = ".partial"

# GGUF in the catalog is for inference only: quantized weights cannot be trained.
INFERENCE_ONLY_TASK = "inference"

MAX_SCAN_DEPTH = 6
MAX_CANDIDATES = 500
MAX_CONFIG_BYTES = 4 * 2**20
MAX_SAFETENSORS_HEADER_BYTES = 100 * 2**20
# File name `-00001-of-00003.gguf`: split GGUF; llama.cpp opens it from the first part.
SPLIT_SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
# Image projector of vision-language models: not a model on its own.
MMPROJ = re.compile(r"(^|[-_.])mmproj", re.IGNORECASE)
OLLAMA_MODEL_LAYER = "application/vnd.ollama.image.model"
OLLAMA_DEFAULT_REGISTRY = "registry.ollama.ai"

# torch_dtype -> bytes per parameter (for the estimate when there is no safetensors header).
_DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2, "float8_e4m3fn": 1, "int8": 1}
_SAFETENSORS_DTYPE_BYTES = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}


@dataclasses.dataclass(frozen=True)
class Root:
    """A scanned root: the local model directory or the Ollama store."""

    source: str
    path: Path
    writable: bool


@dataclasses.dataclass(frozen=True)
class Candidate:
    """A local model that can be added to the catalog (file info only)."""

    path: str
    format: str
    source: str
    name: str
    size_bytes: int
    file_count: int


def configured_roots() -> list[Root]:
    """Configured roots that exist. Empty setting = that source is off."""
    roots: list[Root] = []
    for source, raw, writable in (
        (SOURCE_LOCAL, settings.local_models_dir, True),
        (SOURCE_OLLAMA, settings.ollama_models_dir, False),
    ):
        text = (raw or "").strip()
        if not text:
            continue
        path = Path(text)
        if path.is_absolute() and path.is_dir():
            roots.append(Root(source=source, path=path, writable=writable))
    return roots


def uploads_root() -> Path:
    """Directory uploads are written to; error if the local model directory is not set."""
    for root in configured_roots():
        if root.writable:
            return root.path / UPLOADS_DIRNAME
    raise ConflictError(
        "The local model directory is not set: set LOCAL_MODELS_DIR in .env to an absolute "
        "path and restart the services (docs/install.md).",
        code="local_models_disabled",
    )


def resolve(path_text: str) -> tuple[Root, Path]:
    """Validates a user-given path: (root, normalized path).

    The path must be absolute and stay inside a root even after its symlinks are
    resolved. The returned path is the unresolved one (what the user sees): in the
    HF cache layout, `snapshots/<rev>` links point to the same root's `blobs/`.
    """
    text = (path_text or "").strip()
    path = Path(os.path.normpath(text)) if text else Path()
    if not text or not path.is_absolute() or "\x00" in text:
        raise ValidationError("The path must be absolute.", code="local_model_path_invalid")
    if not path.exists():
        raise NotFoundError(f"Path not found: {path}", code="local_model_not_found")
    real = path.resolve()
    for root in configured_roots():
        root_real = root.path.resolve()
        inside = path == root.path or root.path in path.parents
        if inside and (real == root_real or root_real in real.parents):
            if _is_partial(root, path):
                break
            return root, path
    raise ValidationError(
        "The path is outside the configured local model directories (LOCAL_MODELS_DIR, "
        "OLLAMA_MODELS_DIR), or it contains a symbolic link that leads outside the root.",
        code="local_model_path_outside",
        detail={"roots": [str(root.path) for root in configured_roots()]},
    )


def _is_partial(root: Root, path: Path) -> bool:
    partial = root.path / UPLOADS_DIRNAME / PARTIAL_DIRNAME
    return path == partial or partial in path.parents


# --- Scanning -------------------------------------------------------------------


def scan() -> list[Candidate]:
    """Models in all roots (at most `MAX_CANDIDATES`)."""
    found: list[Candidate] = []
    for root in configured_roots():
        found.extend(_scan_ollama(root) if root.source == SOURCE_OLLAMA else _scan_dir(root))
        if len(found) >= MAX_CANDIDATES:
            break
    return found[:MAX_CANDIDATES]


def _weight_files(names: list[str]) -> list[str]:
    return [name for name in names if name.endswith(".safetensors")]


def is_hf_dir(path: Path) -> bool:
    try:
        names = os.listdir(path)
    except OSError:
        return False
    return "config.json" in names and bool(_weight_files(names))


def _scan_dir(root: Root) -> list[Candidate]:
    found: list[Candidate] = []
    uploads = root.path / UPLOADS_DIRNAME
    base_depth = len(root.path.parts)
    for current, dirs, files in os.walk(root.path, followlinks=False):
        here = Path(current)
        depth = len(here.parts) - base_depth
        # Hidden directories and incomplete uploads are not walked.
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and depth < MAX_SCAN_DEPTH)
        source = SOURCE_UPLOAD if here == uploads or uploads in here.parents else root.source
        if "config.json" in files and _weight_files(files):
            found.append(
                Candidate(
                    path=str(here),
                    format=FORMAT_HF,
                    source=source,
                    name=_hf_display_name(here),
                    size_bytes=sum(_size(here / name) for name in files),
                    file_count=len(files),
                )
            )
            dirs[:] = []
            continue
        for name in sorted(files):
            if not name.lower().endswith(".gguf") or MMPROJ.search(name):
                continue
            shard = SPLIT_SHARD.search(name)
            if shard and int(shard.group(1)) != 1:
                continue
            file_path = here / name
            shards = _split_shards(file_path) if shard else [file_path]
            found.append(
                Candidate(
                    path=str(file_path),
                    format=FORMAT_GGUF,
                    source=source,
                    name=SPLIT_SHARD.sub("", name).removesuffix(".gguf").removesuffix(".GGUF"),
                    size_bytes=sum(_size(part) for part in shards),
                    file_count=len(shards),
                )
            )
        if len(found) >= MAX_CANDIDATES:
            break
    return found


def _split_shards(first: Path) -> list[Path]:
    match = SPLIT_SHARD.search(first.name)
    if match is None:
        return [first]
    total = int(match.group(2))
    stem = first.name[: match.start()]
    return [
        first.with_name(f"{stem}-{index:05d}-of-{total:05d}.gguf")
        for index in range(1, total + 1)
        if first.with_name(f"{stem}-{index:05d}-of-{total:05d}.gguf").exists()
    ]


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _hf_display_name(path: Path) -> str:
    """Repo name in the HF cache layout (`models--org--name/snapshots/<rev>`), else the dir name."""
    parts = path.parts
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        return parts[-3].removeprefix("models--").replace("--", "/")
    return path.name


def _scan_ollama(root: Root) -> list[Candidate]:
    found: list[Candidate] = []
    manifests = root.path / "manifests"
    if not manifests.is_dir():
        return found
    for current, dirs, files in os.walk(manifests, followlinks=False):
        dirs.sort()
        for tag in sorted(files):
            manifest = Path(current) / tag
            model = ollama_model(root, manifest)
            if model is not None:
                found.append(model)
    return found


def ollama_model(root: Root, manifest: Path) -> Candidate | None:
    """Ollama manifest -> GGUF blob (the model layer)."""
    try:
        if manifest.stat().st_size > MAX_CONFIG_BYTES:
            return None
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    layers = data.get("layers") if isinstance(data, dict) else None
    layer = next(
        (
            item
            for item in layers or []
            if isinstance(item, dict) and item.get("mediaType") == OLLAMA_MODEL_LAYER
        ),
        None,
    )
    digest = str((layer or {}).get("digest") or "")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        return None
    blob = root.path / "blobs" / digest.replace(":", "-")
    if not blob.is_file():
        return None
    relative = manifest.relative_to(root.path / "manifests").parts
    if len(relative) < 2:
        return None
    *repo, tag = relative
    if repo and repo[0] == OLLAMA_DEFAULT_REGISTRY:
        repo = repo[1:]
    if repo and repo[0] == "library":
        repo = repo[1:]
    return Candidate(
        path=str(blob),
        format=FORMAT_GGUF,
        source=SOURCE_OLLAMA,
        name=f"{'/'.join(repo)}:{tag}",
        size_bytes=_size(blob),
        file_count=1,
    )


def ollama_name(path: Path) -> str | None:
    """Ollama name of a blob path (`qwen2.5:7b`); None if it has no manifest."""
    for root in configured_roots():
        if root.source == SOURCE_OLLAMA and root.path / "blobs" in path.parents:
            for candidate in _scan_ollama(root):
                if candidate.path == str(path):
                    return candidate.name
    return None


# --- Inspection -----------------------------------------------------------------

# Fields in the preview that have no column in the catalog row.
PREVIEW_ONLY_KEYS = frozenset(
    {"param_count_estimated", "has_chat_template", "missing_for_vram", "warnings", "gguf"}
)


def catalog_fields(preview: dict[str, Any]) -> dict[str, Any]:
    """Fields from the `inspect` result to write to the catalog row."""
    return {key: value for key, value in preview.items() if key not in PREVIEW_ONLY_KEYS}


def catalog_key(name: str, path: Path) -> str:
    """Catalog key: name + a short digest of the path (two files with one name do not clash)."""
    slug = re.sub(r"[^a-z0-9._-]+", "-", name.lower()).strip("-")[:120] or "model"
    digest = hashlib.sha1(str(path).encode(), usedforsecurity=False).hexdigest()[:8]
    return f"local-{slug}-{digest}"


def inspect(path_text: str) -> dict[str, Any]:
    """Preview of the catalog row. Does NOT CREATE a record; does not read weights."""
    root, path = resolve(path_text)
    source = SOURCE_UPLOAD if root.path / UPLOADS_DIRNAME in path.parents else root.source
    if path.is_dir():
        if not is_hf_dir(path):
            raise ValidationError(
                "The directory is not a Hugging Face model: it needs `config.json` and at "
                "least one `.safetensors` file (pickle `.bin` weights are not opened).",
                code="local_model_unrecognized",
            )
        return _inspect_hf(path, source)
    if path.is_file():
        return _inspect_gguf(path, source)
    raise ValidationError(
        "The path is neither a file nor a directory.", code="local_model_unrecognized"
    )


def _read_json(path: Path) -> dict[str, Any]:
    if _size(path) > MAX_CONFIG_BYTES:
        raise ValidationError(f"{path.name} is too large.", code="local_model_unrecognized")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValidationError(
            f"{path.name} could not be read: {exc}", code="local_model_unrecognized"
        ) from exc
    if not isinstance(data, dict):
        raise ValidationError(f"{path.name} is not a JSON object.", code="local_model_unrecognized")
    return data


def safetensors_params(path: Path) -> int:
    """Number of elements in a safetensors file (only the JSON header is read)."""
    with open(path, "rb") as handle:
        raw = handle.read(8)
        if len(raw) != 8:
            raise ValueError("safetensors header is truncated")
        (length,) = struct.unpack("<Q", raw)
        if length > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError("safetensors header is too large")
        header = json.loads(handle.read(length))
    total = 0
    for name, tensor in header.items():
        if name == "__metadata__" or not isinstance(tensor, dict):
            continue
        shape = tensor.get("shape") or []
        count = 1
        for dim in shape:
            count *= int(dim)
        total += count
    return total


def _hf_param_count(path: Path, config: dict[str, Any]) -> tuple[int, bool]:
    """(parameters, is_estimate). If the header is unreadable, estimated from size / dtype bytes."""
    files = sorted(path.glob("*.safetensors"))
    try:
        return sum(safetensors_params(file) for file in files), False
    except (OSError, ValueError):
        dtype = str(config.get("torch_dtype") or config.get("dtype") or "bfloat16")
        per_param = _DTYPE_BYTES.get(dtype, 2)
        return sum(_size(file) for file in files) // per_param, True


def _chat_template(path: Path) -> str | None:
    jinja = path / "chat_template.jinja"
    if jinja.is_file() and _size(jinja) <= MAX_CONFIG_BYTES:
        return jinja.read_text(encoding="utf-8", errors="replace")
    tokenizer_config = path / "tokenizer_config.json"
    if tokenizer_config.is_file():
        try:
            template = _read_json(tokenizer_config).get("chat_template")
        except ValidationError:
            return None
        if isinstance(template, str):
            return template
        if isinstance(template, list) and template:
            first = template[0]
            return str(first.get("template")) if isinstance(first, dict) else None
    return None


def _inspect_hf(path: Path, source: str) -> dict[str, Any]:
    from app.services.hf_import import build_catalog_fields, missing_vram_fields

    config = _read_json(path / "config.json")
    params, estimated = _hf_param_count(path, config)
    name = _hf_display_name(path)
    template = _chat_template(path)
    fields = build_catalog_fields(name, config, {"param_count": params}, chat_template=template)
    fields.update(
        key=catalog_key(name, path),
        display_name=name.split("/")[-1],
        hf_id=None,
        local_path=str(path),
        license_url=None,
        requires_hf_token=False,
        source=source,
        weights_format=FORMAT_HF,
        weights_bytes=sum(_size(file) for file in path.iterdir() if file.is_file()),
        weights_quantization=_hf_quantization(config),
    )
    return {
        **fields,
        "param_count_estimated": estimated,
        "has_chat_template": template is not None,
        "missing_for_vram": missing_vram_fields(fields),
        "warnings": ["param_count_estimated"] if estimated else [],
    }


def _hf_quantization(config: dict[str, Any]) -> str | None:
    quant = config.get("quantization_config")
    if isinstance(quant, dict):
        method = quant.get("quant_method")
        return str(method)[:40] if method else "quantized"
    return None


def _inspect_gguf(path: Path, source: str) -> dict[str, Any]:
    from app.services.hf_import import REASONING_PARSER_KEY, reasoning_parser_for_template

    try:
        info = gguf_reader.read_gguf(path)
    except (gguf_reader.GgufError, OSError) as exc:
        raise ValidationError(
            f"GGUF could not be read: {exc}", code="local_model_unrecognized"
        ) from exc
    if info.split_count > 1 and not SPLIT_SHARD.search(path.name):
        raise ValidationError(
            "Choose the first part of a split GGUF (`-00001-of-0000N.gguf`).",
            code="local_model_unrecognized",
        )
    shards = _split_shards(path)
    name = ollama_name(path) if source == SOURCE_OLLAMA else None
    name = name or info.name or SPLIT_SHARD.sub("", path.name).removesuffix(".gguf")
    tokenizer_info: dict[str, Any] = {"chat_template": bool(info.chat_template)}
    if parser := reasoning_parser_for_template(info.chat_template):
        tokenizer_info[REASONING_PARSER_KEY] = parser
    fields: dict[str, Any] = {
        "key": catalog_key(f"{name}-{info.quantization or 'gguf'}", path),
        "display_name": f"{name} ({info.quantization})" if info.quantization else name,
        "hf_id": None,
        "local_path": str(path),
        "family": info.architecture,
        "modality": "text",
        "task_types": [INFERENCE_ONLY_TASK],
        "param_count": info.param_count,
        "context_length": info.context_length or 0,
        "hidden_size": info.embedding_length,
        "num_layers": info.block_count,
        "num_attention_heads": info.head_count,
        "num_key_value_heads": info.head_count_kv or info.head_count,
        "vocab_size": info.vocab_size,
        "tie_word_embeddings": None,
        "license": info.license,
        "license_url": info.base_model_repo,
        "requires_hf_token": False,
        "supported_quantizations": ["none"],
        "is_verified_on_this_gpu": False,
        "verified_configs_json": [],
        "tokenizer_info_json": tokenizer_info,
        "vram_profile_json": {},
        "notes": None,
        "source": source,
        "weights_format": FORMAT_GGUF,
        "weights_bytes": sum(_size(part) for part in shards),
        "weights_quantization": info.quantization,
    }
    from app.services.hf_import import missing_vram_fields

    warnings = [] if info.chat_template else ["no_chat_template"]
    return {
        **fields,
        "param_count_estimated": False,
        "has_chat_template": bool(info.chat_template),
        "missing_for_vram": missing_vram_fields(fields),
        "warnings": warnings,
        "gguf": {
            "version": info.version,
            "architecture": info.architecture,
            "quantization": info.quantization,
            "split_count": info.split_count,
            "base_model_repo": info.base_model_repo,
            "size_label": info.size_label,
        },
    }


# --- Upload directory -----------------------------------------------------------


def upload_dir_of(path_text: str) -> Path | None:
    """Upload folder the path belongs to (`uploads/<name>-<id>`); None if not an upload."""
    try:
        root = uploads_root()
    except ConflictError:
        return None
    path = Path(os.path.normpath(path_text)) if path_text else None
    if path is None or root not in path.parents:
        return None
    relative = path.relative_to(root).parts
    if not relative or relative[0] == PARTIAL_DIRNAME:
        return None
    return root / relative[0]


async def delete_upload(path_text: str) -> bool:
    """Deletes the folder of a model uploaded from the browser; leaves any other path alone."""
    directory = upload_dir_of(path_text)
    if directory is None or not directory.exists():
        return False
    await asyncio.to_thread(shutil.rmtree, directory)
    return True
