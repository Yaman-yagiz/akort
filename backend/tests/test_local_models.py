"""Local models (GitHub #4): GGUF/safetensors header, scan, path safety, upload.

Files are in the real format (`local_model_files`); weight data is zeros but the
reader does not look at it. The API flow that needs Docker is in `test_api_local_models.py`.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any

import pytest

from .local_model_files import QWEN2_CONFIG, write_gguf, write_hf_dir, write_safetensors


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    from app.core.config import settings

    local = tmp_path / "models"
    ollama = tmp_path / "ollama"
    local.mkdir()
    ollama.mkdir()
    monkeypatch.setattr(settings, "local_models_dir", str(local))
    monkeypatch.setattr(settings, "ollama_models_dir", str(ollama))
    return {"local": local, "ollama": ollama, "tmp": tmp_path}


# --- GGUF header ----------------------------------------------------------------


def test_gguf_header_gives_architecture_shape_and_quantization(tmp_path: Path) -> None:
    from app.services.gguf_reader import read_gguf

    path = write_gguf(
        tmp_path / "m.gguf",
        tensors=[("token_embd.weight", [64, 10]), ("blk.0.attn_q.weight", [64, 64])],
        extra={"general.license": "apache-2.0", "general.size_label": "1B"},
    )
    info = read_gguf(path)

    assert (info.architecture, info.quantization, info.file_type) == ("qwen2", "Q4_K_M", 15)
    assert info.param_count == 64 * 10 + 64 * 64
    assert (info.context_length, info.embedding_length, info.block_count) == (32768, 64, 2)
    assert (info.head_count, info.head_count_kv, info.vocab_size) == (4, 2, 10)
    assert info.chat_template and info.license == "apache-2.0" and info.size_label == "1B"
    assert info.split_count == 1


def test_per_layer_head_counts_use_the_largest(tmp_path: Path) -> None:
    from app.services.gguf_reader import read_gguf

    info = read_gguf(write_gguf(tmp_path / "m.gguf", head_count=[4, 8, 8, 2]))
    assert info.head_count == 8


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda data: b"GGML" + data[4:], "is not GGUF"),
        (lambda data: data[:4] + struct.pack("<I", 1) + data[8:], "version 1"),
        (lambda data: data[:40], "truncated"),
        # The first key's length is huge: memory cannot be inflated.
        (lambda data: data[:24] + struct.pack("<Q", 2**40) + data[32:], "Overly long"),
    ],
)
def test_a_broken_or_hostile_header_is_refused(tmp_path: Path, mutate: Any, message: str) -> None:
    from app.services.gguf_reader import GgufError, read_gguf

    good = write_gguf(tmp_path / "ok.gguf").read_bytes()
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(mutate(good))
    with pytest.raises(GgufError, match=message):
        read_gguf(bad)


def test_safetensors_parameters_come_from_the_header_only(tmp_path: Path) -> None:
    from app.services.local_models import safetensors_params

    path = write_safetensors(tmp_path / "w.safetensors", {"a": [3, 4], "b": [5]})
    assert safetensors_params(path) == 17


# --- Scan -----------------------------------------------------------------------


def test_scan_finds_hf_folders_gguf_files_and_ollama_models(roots: dict[str, Path]) -> None:
    from app.services import local_models

    local, ollama = roots["local"], roots["ollama"]
    write_hf_dir(local / "qwen-local")
    write_gguf(local / "lmstudio" / "phi" / "phi-Q4_K_M.gguf")
    # A vision projector alone is not a model; hidden directories are not walked.
    write_gguf(local / "lmstudio" / "phi" / "mmproj-phi-f16.gguf")
    write_gguf(local / ".cache" / "hidden.gguf")
    # A split GGUF is a single candidate; size is the sum of the parts.
    first = write_gguf(local / "big" / "big-00001-of-00002.gguf")
    second = write_gguf(local / "big" / "big-00002-of-00002.gguf")
    # An unfinished upload is not visible.
    write_gguf(local / "uploads" / ".partial" / "x" / "files" / "half.gguf")
    # HF cache layout: the repository name is read.
    write_hf_dir(local / "hub" / "models--Qwen--Qwen2.5-0.5B" / "snapshots" / "abc123")
    blob = write_gguf(ollama / "blobs" / ("sha256-" + "a" * 64))
    manifest = ollama / "manifests" / "registry.ollama.ai" / "library" / "qwen2.5" / "7b"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "layers": [
                    {"mediaType": "application/vnd.ollama.image.template", "digest": "x"},
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": "sha256:" + "a" * 64,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    found = {item.name: item for item in local_models.scan()}

    assert set(found) == {"qwen-local", "phi-Q4_K_M", "big", "Qwen/Qwen2.5-0.5B", "qwen2.5:7b"}
    assert found["qwen-local"].format == "hf" and found["qwen-local"].source == "local"
    assert found["big"].file_count == 2
    assert found["big"].size_bytes == first.stat().st_size + second.stat().st_size
    assert found["qwen2.5:7b"].path == str(blob) and found["qwen2.5:7b"].source == "ollama"


def test_without_configured_directories_nothing_is_scanned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import settings
    from app.core.errors import ConflictError
    from app.services import local_models

    monkeypatch.setattr(settings, "local_models_dir", "")
    monkeypatch.setattr(settings, "ollama_models_dir", "")
    assert local_models.configured_roots() == []
    assert local_models.scan() == []
    with pytest.raises(ConflictError) as raised:
        local_models.uploads_root()
    assert raised.value.code == "local_models_disabled"


# --- Path safety ----------------------------------------------------------------


def test_paths_outside_the_roots_are_refused(roots: dict[str, Path]) -> None:
    from app.core.errors import NotFoundError, ValidationError
    from app.services import local_models

    outside = write_gguf(roots["tmp"] / "elsewhere" / "m.gguf")
    with pytest.raises(ValidationError) as raised:
        local_models.resolve(str(outside))
    assert raised.value.code == "local_model_path_outside"
    with pytest.raises(ValidationError) as raised:
        local_models.resolve("models/m.gguf")
    assert raised.value.code == "local_model_path_invalid"
    with pytest.raises(ValidationError) as raised:
        local_models.resolve(str(roots["local"] / ".." / "elsewhere" / "m.gguf"))
    assert raised.value.code == "local_model_path_outside"
    with pytest.raises(NotFoundError):
        local_models.resolve(str(roots["local"] / "yok.gguf"))


def test_a_symlink_that_leaves_the_root_is_refused(roots: dict[str, Path]) -> None:
    from app.core.errors import ValidationError
    from app.services import local_models

    secret = roots["tmp"] / "secret.gguf"
    write_gguf(secret)
    link = roots["local"] / "link.gguf"
    os.symlink(secret, link)
    with pytest.raises(ValidationError) as raised:
        local_models.resolve(str(link))
    assert raised.value.code == "local_model_path_outside"
    # A link pointing inside the root (HF cache layout) is accepted.
    inner = write_gguf(roots["local"] / "real.gguf")
    os.symlink(inner, roots["local"] / "alias.gguf")
    assert local_models.resolve(str(roots["local"] / "alias.gguf"))[1].name == "alias.gguf"


def test_an_unfinished_upload_cannot_be_inspected(roots: dict[str, Path]) -> None:
    from app.core.errors import ValidationError
    from app.services import local_models

    half = write_gguf(roots["local"] / "uploads" / ".partial" / "id" / "files" / "m.gguf")
    with pytest.raises(ValidationError):
        local_models.inspect(str(half))


# --- Inspection -----------------------------------------------------------------


def test_inspecting_a_gguf_makes_an_inference_only_catalog_row(roots: dict[str, Path]) -> None:
    from app.services import local_models

    path = write_gguf(roots["local"] / "xiyan" / "model-Q4_K_M.gguf", name="Merged")
    preview = local_models.inspect(str(path))

    assert preview["weights_format"] == "gguf" and preview["source"] == "local"
    assert preview["task_types"] == ["inference"]
    assert preview["weights_quantization"] == "Q4_K_M"
    assert preview["display_name"] == "Merged (Q4_K_M)"
    assert (preview["hidden_size"], preview["num_layers"]) == (64, 2)
    assert preview["num_key_value_heads"] == 2 and preview["hf_id"] is None
    assert preview["local_path"] == str(path)
    assert preview["weights_bytes"] == path.stat().st_size
    assert preview["missing_for_vram"] == []
    # The key is tied to the path: a same-named file does not clash, same path gives the same key.
    other = write_gguf(roots["local"] / "copy" / "model-Q4_K_M.gguf", name="Merged")
    assert local_models.inspect(str(other))["key"] != preview["key"]
    assert local_models.inspect(str(path))["key"] == preview["key"]
    fields = local_models.catalog_fields(preview)
    assert "warnings" not in fields and "gguf" not in fields


def test_a_gguf_without_chat_template_is_flagged(roots: dict[str, Path]) -> None:
    from app.services import local_models

    preview = local_models.inspect(str(write_gguf(roots["local"] / "m.gguf", chat_template=None)))
    assert preview["warnings"] == ["no_chat_template"]
    assert preview["has_chat_template"] is False


def test_an_ollama_blob_takes_its_ollama_name(roots: dict[str, Path]) -> None:
    from app.services import local_models

    digest = "b" * 64
    blob = write_gguf(roots["ollama"] / "blobs" / f"sha256-{digest}", name=None)
    manifest = roots["ollama"] / "manifests" / "registry.ollama.ai" / "library" / "llama3.2" / "1b"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": f"sha256:{digest}",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    preview = local_models.inspect(str(blob))
    assert preview["source"] == "ollama"
    assert preview["display_name"] == "llama3.2:1b (Q4_K_M)"


def test_inspecting_an_hf_folder_reads_config_and_safetensors_headers(
    roots: dict[str, Path],
) -> None:
    from app.services import local_models

    folder = write_hf_dir(roots["local"] / "my-qwen", shards=2)
    preview = local_models.inspect(str(folder))

    assert preview["weights_format"] == "hf" and preview["family"] == "qwen2"
    assert "llm-sft" in preview["task_types"]
    # Two parts, each with 64x128 + 64 elements.
    assert preview["param_count"] == 2 * (64 * 128 + 64)
    assert preview["param_count_estimated"] is False
    assert preview["context_length"] == 4096 and preview["has_chat_template"] is True
    assert preview["requires_hf_token"] is False and preview["license_url"] is None


def test_a_folder_with_only_pickle_weights_is_not_opened(roots: dict[str, Path]) -> None:
    from app.core.errors import ValidationError
    from app.services import local_models

    folder = roots["local"] / "old"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(QWEN2_CONFIG), encoding="utf-8")
    (folder / "pytorch_model.bin").write_bytes(b"pickle")
    with pytest.raises(ValidationError) as raised:
        local_models.inspect(str(folder))
    assert raised.value.code == "local_model_unrecognized"


def test_an_unsupported_architecture_is_explained(roots: dict[str, Path]) -> None:
    from app.core.errors import AppError
    from app.services import local_models

    folder = write_hf_dir(roots["local"] / "mamba", config={**QWEN2_CONFIG, "model_type": "mamba"})
    with pytest.raises(AppError):
        local_models.inspect(str(folder))


# --- Upload ---------------------------------------------------------------------


def _start(name: str, files: list[tuple[str, int]]) -> dict[str, Any]:
    from app.services import local_model_uploads as uploads

    return uploads.start(
        name, [uploads.UploadFile(path, size) for path, size in files], user_id="u1"
    )


@pytest.mark.parametrize(
    ("files", "code"),
    [
        ([("model.gguf", 10), ("README.md", 5)], "local_upload_bad_layout"),
        ([("tokenizer.json", 5), ("model.safetensors", 10)], "local_upload_bad_layout"),
        ([("config.json", 5), ("modeling_qwen.py", 5)], "local_upload_bad_type"),
        ([("config.json", 5), ("pytorch_model.bin", 10)], "local_upload_bad_type"),
        ([("../escape.gguf", 10)], "local_upload_bad_name"),
        ([(".hidden.gguf", 10)], "local_upload_bad_name"),
    ],
)
def test_upload_layouts_and_names_are_checked(
    roots: dict[str, Path], files: list[tuple[str, int]], code: str
) -> None:
    from app.core.errors import ValidationError

    with pytest.raises(ValidationError) as raised:
        _start("m", files)
    assert raised.value.code == code


def test_an_upload_that_does_not_fit_the_disk_is_refused(
    roots: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    from app.core.errors import ConflictError

    monkeypatch.setattr(shutil, "disk_usage", lambda _path: shutil._ntuple_diskusage(1, 0, 2**30))  # type: ignore[attr-defined]
    with pytest.raises(ConflictError) as raised:
        _start("m", [("model.gguf", 2**30)])
    assert raised.value.code == "local_upload_disk_full"


def test_a_gguf_upload_resumes_ignores_duplicates_and_lands_in_uploads(
    roots: dict[str, Path], tmp_path: Path
) -> None:
    from app.core.errors import ConflictError, ValidationError
    from app.services import local_model_uploads as uploads
    from app.services import local_models

    data = write_gguf(tmp_path / "src.gguf").read_bytes()
    status = _start("Benim Modelim", [("benim.gguf", len(data))])
    upload_id = status["id"]
    assert status["format"] == "gguf" and status["complete"] is False

    head, tail = data[:50], data[50:]
    assert uploads.write_chunk(upload_id, 0, 0, head)["received_bytes"] == 50
    # The network dropped and the same chunk came again: not written.
    assert uploads.write_chunk(upload_id, 0, 0, head)["received_bytes"] == 50
    with pytest.raises(ConflictError) as raised:
        uploads.write_chunk(upload_id, 0, 10, tail)
    assert raised.value.code == "local_upload_offset_mismatch"
    with pytest.raises(ConflictError):
        uploads.complete(upload_id)
    with pytest.raises(ValidationError):
        uploads.write_chunk(upload_id, 0, 50, tail + b"fazla")
    uploads.write_chunk(upload_id, 0, 50, tail)
    assert uploads.status(upload_id)["complete"] is True

    done = uploads.complete(upload_id)
    final = Path(done["path"])
    assert final.read_bytes() == data
    assert final.parent.parent == roots["local"] / "uploads"
    assert final.parent.name.startswith("Benim-Modelim-")
    # A completed upload shows up in the scan as an "upload" source.
    found = [item for item in local_models.scan() if item.path == str(final)]
    assert found and found[0].source == "upload"
    assert local_models.inspect(str(final))["source"] == "upload"
    assert local_models.upload_dir_of(str(final)) == final.parent


def test_an_hf_folder_upload_keeps_its_layout(roots: dict[str, Path], tmp_path: Path) -> None:
    from app.services import local_model_uploads as uploads
    from app.services import local_models

    source = write_hf_dir(tmp_path / "src")
    files = sorted(path for path in source.iterdir())
    status = _start("qwen", [(path.name, path.stat().st_size) for path in files])
    assert status["format"] == "hf"
    for index, path in enumerate(files):
        uploads.write_chunk(status["id"], index, 0, path.read_bytes())
    folder = Path(uploads.complete(status["id"])["path"])
    assert sorted(path.name for path in folder.iterdir()) == [path.name for path in files]
    assert local_models.inspect(str(folder))["weights_format"] == "hf"


def test_an_empty_file_in_a_folder_upload_still_lands(
    roots: dict[str, Path], tmp_path: Path
) -> None:
    from app.services import local_model_uploads as uploads

    source = write_hf_dir(tmp_path / "src")
    (source / "added_tokens.json").write_text("", encoding="utf-8")
    files = sorted(path for path in source.iterdir())
    status = _start("bos", [(path.name, path.stat().st_size) for path in files])
    for index, path in enumerate(files):
        if path.stat().st_size:
            uploads.write_chunk(status["id"], index, 0, path.read_bytes())
    folder = Path(uploads.complete(status["id"])["path"])
    assert (folder / "added_tokens.json").is_file()


def test_the_frontend_offers_exactly_the_suffixes_the_server_accepts() -> None:
    import re

    from app.services.local_model_uploads import ALLOWED_SUFFIXES

    source = (
        Path(__file__).resolve().parents[2] / "frontend" / "src" / "lib" / "localModelUpload.ts"
    ).read_text(encoding="utf-8")
    block = source.split("export const ALLOWED_SUFFIXES = [", 1)[1].split("]", 1)[0]
    assert set(re.findall(r"'(\.[a-z]+)'", block)) == set(ALLOWED_SUFFIXES)


def test_an_aborted_upload_leaves_nothing_behind(roots: dict[str, Path]) -> None:
    from app.core.errors import NotFoundError
    from app.services import local_model_uploads as uploads

    status = _start("m", [("m.gguf", 100)])
    uploads.write_chunk(status["id"], 0, 0, b"GGUF")
    uploads.abort(status["id"])
    assert not any((roots["local"] / "uploads" / ".partial").iterdir())
    with pytest.raises(NotFoundError):
        uploads.status(status["id"])
    with pytest.raises(NotFoundError):
        uploads.status("not-a-uuid")
