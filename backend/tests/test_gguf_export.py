"""GGUF export'unun host yolunda acilmasi.

Konteyner yolunda llama.cpp export imajinin icindedir. Host yolunda
(`local-process`, Apple Silicon) nerede oldugu MAKINEYE GORE degisir ve
tahmin edilemez; bildirilmek zorundadir.

Kontrol bilerek IKIYE bolundu:
  - API kapisi  -> ayar dolu mu? (konteynerde kosar, host yolunu goremez)
  - saglayici   -> yol gercekten var mi? (host uzerinde kosar)

Ilk denemede bu ayrim yoktu ve API, konteyner icinden bir host yolunun
varligini dogrulamaya calisiyordu.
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


# --- Hangi hedefler llama.cpp'ye bagli --------------------------------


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
    """llama.cpp yapilandirilmamis olsa da bu hedefler engellenmemeli."""
    _configure(monkeypatch, "", "")
    assert_llama_cpp_available(target)


# --- API kapisi --------------------------------------------------------


def test_unconfigured_host_refuses_gguf(
    host_provider: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure(monkeypatch, "", "")
    with pytest.raises(ValidationError) as exc:
        assert_llama_cpp_available(ExportTarget.GGUF)
    assert exc.value.code == "llama_cpp_not_configured"
    # Kullanici HANGI ayarin eksik oldugunu gormeli.
    assert "LLAMA_CPP_DIR" in exc.value.detail["missing"]
    assert "LLAMA_QUANTIZE" in exc.value.detail["missing"]


def test_partial_configuration_is_refused(
    host_provider: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Yalnizca biri tanimliysa da reddedilir; ikisi de gerekir."""
    _configure(monkeypatch, "/opt/llama.cpp", "")
    with pytest.raises(ValidationError) as exc:
        assert_llama_cpp_available(ExportTarget.GGUF)
    assert exc.value.detail["missing"] == ["LLAMA_QUANTIZE"]


def test_configured_host_allows_gguf(host_provider: None, monkeypatch: pytest.MonkeyPatch) -> None:
    _configure(monkeypatch, "/opt/llama.cpp", "/opt/llama.cpp/build/bin/llama-quantize")
    assert_llama_cpp_available(ExportTarget.GGUF)


def test_container_path_needs_no_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    """`local-docker` yolunda llama.cpp imajin icindedir; ayar beklenmez."""
    from app.core.config import settings

    monkeypatch.setattr(settings, "compute_provider", "local-docker")
    _configure(monkeypatch, "", "")
    assert_llama_cpp_available(ExportTarget.GGUF)


# --- Saglayici tarafi (host) -------------------------------------------


def test_provider_checks_that_paths_exist(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ayar dolu ama yol yoksa, calistirmadan once durulur."""
    from app.compute.local_process import _assert_llama_cpp_paths

    _configure(monkeypatch, "/yok/boyle/bir/dizin", "/yok/boyle/bir/ikili")
    with pytest.raises(FileNotFoundError) as exc:
        _assert_llama_cpp_paths("export-gguf")
    assert "LLAMA_CPP_DIR" in str(exc.value)


def test_provider_requires_the_converter_script(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LLAMA_CPP_DIR brew ile kurulan ikiliyi degil, KAYNAK deposunu gostermeli."""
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
    """Egitim sablonlari llama.cpp kontrolune takilmamali."""
    from app.compute.local_process import _assert_llama_cpp_paths

    _configure(monkeypatch, "", "")
    _assert_llama_cpp_paths("llm-sft-lora")
    _assert_llama_cpp_paths("export-adapter-only")
