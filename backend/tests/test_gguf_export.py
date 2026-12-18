"""Enabling GGUF export on the host path.

On the container path llama.cpp is inside the export image. On the host path
(`local-process`, Apple Silicon) its location VARIES BY MACHINE and cannot be
guessed; it has to be configured.

The check is deliberately split IN TWO:
  - API gate  -> is the setting filled in? (runs in a container, cannot see the host path)
  - provider  -> does the path really exist? (runs on the host)

The first attempt lacked this split and the API tried to verify, from inside a
container, that a host path existed.
"""

from __future__ import annotations

import pytest
from app.core.errors import ValidationError
from app.models.enums import ExportTarget
from app.services.exports import LLAMA_CPP_TARGETS, assert_llama_cpp_available


@pytest.fixture
def host_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.config import settings

    monkeypatch.setattr(settings, "compute_provider", "local-process")


def _configure(monkeypatch: pytest.MonkeyPatch, directory: str, binary: str) -> None:
    from app.core.config import settings

    monkeypatch.setattr(settings, "llama_cpp_dir", directory)
    monkeypatch.setattr(settings, "llama_quantize", binary)


# --- Which targets depend on llama.cpp --------------------------------


def test_gguf_and_ollama_depend_on_llama_cpp() -> None:
    assert ExportTarget.GGUF in LLAMA_CPP_TARGETS
    assert ExportTarget.OLLAMA_MODELFILE in LLAMA_CPP_TARGETS


@pytest.mark.parametrize(
    "target",
    [ExportTarget.ADAPTER_ONLY, ExportTarget.MERGED_SAFETENSORS, ExportTarget.HF_HUB],
)
def test_other_targets_are_untouched(
    target: ExportTarget, host_provider: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """These targets must not be blocked even when llama.cpp is not configured."""
    _configure(monkeypatch, "", "")
    assert_llama_cpp_available(target)


# --- API gate ----------------------------------------------------------


def test_unconfigured_host_refuses_gguf(
    host_provider: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure(monkeypatch, "", "")
    with pytest.raises(ValidationError) as exc:
        assert_llama_cpp_available(ExportTarget.GGUF)
    assert exc.value.code == "llama_cpp_not_configured"
    # The user must see WHICH setting is missing.
    assert "LLAMA_CPP_DIR" in exc.value.detail["missing"]
    assert "LLAMA_QUANTIZE" in exc.value.detail["missing"]


def test_partial_configuration_is_refused(
    host_provider: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also refused when only one is set; both are required."""
    _configure(monkeypatch, "/opt/llama.cpp", "")
    with pytest.raises(ValidationError) as exc:
        assert_llama_cpp_available(ExportTarget.GGUF)
    assert exc.value.detail["missing"] == ["LLAMA_QUANTIZE"]


def test_configured_host_allows_gguf(host_provider: None, monkeypatch: pytest.MonkeyPatch) -> None:
    _configure(monkeypatch, "/opt/llama.cpp", "/opt/llama.cpp/build/bin/llama-quantize")
    assert_llama_cpp_available(ExportTarget.GGUF)


def test_container_path_needs_no_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    """On the `local-docker` path llama.cpp is inside the image; no setting is expected."""
    from app.core.config import settings

    monkeypatch.setattr(settings, "compute_provider", "local-docker")
    _configure(monkeypatch, "", "")
    assert_llama_cpp_available(ExportTarget.GGUF)


# --- Provider side (host) ----------------------------------------------


def test_provider_checks_that_paths_exist(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the setting is filled in but the path is missing, it stops before running."""
    from app.compute.local_process import _assert_llama_cpp_paths

    _configure(monkeypatch, "/yok/boyle/bir/dizin", "/yok/boyle/bir/ikili")
    with pytest.raises(FileNotFoundError) as exc:
        _assert_llama_cpp_paths("export-gguf")
    assert "LLAMA_CPP_DIR" in str(exc.value)


def test_provider_requires_the_converter_script(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LLAMA_CPP_DIR must point to the SOURCE repository, not the brew-installed binary."""
    from pathlib import Path

    from app.compute.local_process import _assert_llama_cpp_paths

    empty = Path(str(tmp_path)) / "llama.cpp"
    empty.mkdir()
    binary = Path(str(tmp_path)) / "llama-quantize"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")

    _configure(monkeypatch, str(empty), str(binary))
    with pytest.raises(FileNotFoundError) as exc:
        _assert_llama_cpp_paths("export-gguf")
    assert "convert_hf_to_gguf.py" in str(exc.value)


def test_provider_accepts_a_complete_installation(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pathlib import Path

    from app.compute.local_process import _assert_llama_cpp_paths

    repo = Path(str(tmp_path)) / "llama.cpp"
    repo.mkdir()
    (repo / "convert_hf_to_gguf.py").write_text("# donusturucu\n", encoding="utf-8")
    binary = Path(str(tmp_path)) / "llama-quantize"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")

    _configure(monkeypatch, str(repo), str(binary))
    _assert_llama_cpp_paths("export-gguf")


def test_provider_ignores_non_gguf_templates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Training templates must not trip over the llama.cpp check."""
    from app.compute.local_process import _assert_llama_cpp_paths

    _configure(monkeypatch, "", "")
    _assert_llama_cpp_paths("llm-sft-lora")
    _assert_llama_cpp_paths("export-adapter-only")


# --- A large base model built in parts (keep_series / release_series) -----


def test_series_options_are_only_for_base_model_series() -> None:
    from app.services.exports import _resolve_config

    # Trained version: no series; absent options leave the config as it was.
    plain = _resolve_config(ExportTarget.GGUF, {"quantizations": ["Q4_K_M"]})
    assert "keep_series" not in plain and "release_series" not in plain
    with pytest.raises(ValidationError) as exc:
        _resolve_config(ExportTarget.GGUF, {"keep_series": True})
    assert exc.value.code == "gguf_series_needs_base_model"

    # Base model: kept, released, and the rules between the two.
    kept = _resolve_config(ExportTarget.GGUF, {"keep_series": True}, from_base=True)
    assert (kept["keep_series"], kept["release_series"]) == (True, False)
    last = _resolve_config(
        ExportTarget.GGUF, {"keep_series": True, "release_series": True}, from_base=True
    )
    assert last["release_series"] is True
    off = _resolve_config(ExportTarget.GGUF, {"keep_series": False}, from_base=True)
    assert "keep_series" not in off
    with pytest.raises(ValidationError) as exc:
        _resolve_config(ExportTarget.GGUF, {"release_series": True}, from_base=True)
    assert exc.value.code == "gguf_series_release_needs_keep"
    with pytest.raises(ValidationError) as exc:
        _resolve_config(ExportTarget.GGUF, {"keep_series": "yes"}, from_base=True)
    assert exc.value.code == "invalid_gguf_series_option"


def test_keeping_files_needs_the_shared_model_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.config import settings
    from app.services.exports import assert_series_cache_available

    monkeypatch.setattr(settings, "compute_provider", "local-docker")
    monkeypatch.setattr(settings, "training_hf_cache_volume", "akort_hf-cache")
    assert_series_cache_available()
    monkeypatch.setattr(settings, "training_hf_cache_volume", " ")
    with pytest.raises(ValidationError) as exc:
        assert_series_cache_available()
    assert exc.value.code == "gguf_series_needs_shared_cache"
    # On the host path the model cache is the host's own, shared by every job.
    monkeypatch.setattr(settings, "compute_provider", "local-process")
    assert_series_cache_available()


def test_an_inference_only_language_model_can_be_converted() -> None:
    """A vision-language model kept for its language model is converted; a GGUF is not."""
    from app.models.model import BaseModelCatalog
    from app.services.exports import assert_base_model_exportable

    def row(**fields: object) -> BaseModelCatalog:
        defaults: dict[str, object] = {
            "is_enabled": True,
            "weights_format": "hf",
            "hf_id": "BILGEM-AI/Bilge-gemma3-27b-translate",
            "modality": "text",
            "task_types": ["inference"],
        }
        return BaseModelCatalog(**{**defaults, **fields})

    assert_base_model_exportable(row())
    with pytest.raises(ValidationError) as exc:
        assert_base_model_exportable(row(weights_format="gguf", hf_id=None, local_path="/m.gguf"))
    assert exc.value.code == "base_export_not_convertible"
    with pytest.raises(ValidationError) as exc:
        assert_base_model_exportable(row(task_types=["embedding"]))
    assert exc.value.code == "base_export_not_causal_lm"
