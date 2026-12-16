"""Export artifact kayitlarinin dogru boyutu bildirmesi.

Gercek hata: `adapter-only` export'u 48,7 MiB'lik bir paket uretti ama
arayuzde "2,5 KB" gorundu. Neden: dizin artifact'lerinde `s3_key` yuke degil
`_manifest.json` dosyasina isaret eder ve boyut HEAD ile o dosyadan okunuyordu.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from app.workers.export_runner import directory_artifact_size

TRAINING_ROOT = Path(__file__).resolve().parents[2] / "training"


@pytest.fixture
def export_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """`training/export/common.py` modulunu yalitilmis sekilde yukler.

    Iki tuzak var. Birincisi: `common.reporter` calisma alanini MODUL
    seviyesinde `WORKSPACE` ortam degiskeninden okur ve tanimli degilse
    `/workspace` kullanir - macOS'ta yazilamaz bir yol. Ikincisi: modul bir
    kez sys.modules'a girdiginde o yol donar ve SONRAKI test dosyalari
    kendi WORKSPACE'ini ayarlasa bile eskisini gorur. Bu yuzden calisma
    alani once ayarlanir, modul kayitlari sonra temizlenir.
    """
    monkeypatch.setenv("WORKSPACE", str(tmp_path))
    monkeypatch.syspath_prepend(str(TRAINING_ROOT))
    cached = [name for name in sys.modules if name.split(".")[0] in {"common", "export"}]
    for name in cached:
        del sys.modules[name]

    import export.common as module

    yield module

    for name in [n for n in sys.modules if n.split(".")[0] in {"common", "export"}]:
        del sys.modules[name]


def test_directory_artifact_uses_the_reported_total_not_the_manifest() -> None:
    artifact = {
        "name": "adapter",
        "s3_key": "exports/.../adapter/_manifest.json",
        "size_bytes": 51_117_515,
        "file_count": 11,
    }
    assert directory_artifact_size(artifact) == 51_117_515


def test_single_file_artifact_defers_to_head_object() -> None:
    """Tek dosya artifact'inde None donulur; cagiran HEAD ile olcer."""
    artifact = {"name": "model.gguf", "s3_key": "exports/.../model.gguf", "size_bytes": 0}
    assert directory_artifact_size(artifact) is None


def test_zero_file_count_is_not_treated_as_a_directory() -> None:
    assert directory_artifact_size({"file_count": 0, "size_bytes": 99}) is None


def test_training_state_never_ships_in_an_export_package(export_rules: Any) -> None:
    """Optimizer/scheduler durumu TESLIM paketine girmez.

    Gercek hata: "yalnizca adapter" export'u 117 MiB'ti cunku 67 MiB'lik
    `optimizer.pt` ve devam durumu dosyalari da kopyalaniyordu. Bunlar
    checkpoint'ten devam etmek icin gerekli, dagitim icin degil.
    """
    is_deliverable = export_rules.is_deliverable

    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
        assert not is_deliverable(name), name
    for name in ("trainer_state.json", "training_args.bin"):
        assert not is_deliverable(name), name


def test_platform_metadata_never_ships_either(export_rules: Any) -> None:
    is_deliverable = export_rules.is_deliverable

    assert not is_deliverable("_manifest.json")
    assert not is_deliverable("manifest.json")


def test_model_files_do_ship(export_rules: Any) -> None:
    is_deliverable = export_rules.is_deliverable

    for name in (
        "adapter_model.safetensors",
        "adapter_config.json",
        "tokenizer.json",
        "README.md",
        "LICENSE_NOTICE.txt",
    ):
        assert is_deliverable(name), name


def test_hub_publish_applies_the_same_rule_as_the_adapter_package(export_rules: Any) -> None:
    """Iki yol ayrisirsa, HF deposuna optimizer durumu sizabilir."""
    from export.hf_hub_export import SKIP_NAMES

    assert SKIP_NAMES == (export_rules.TRAINING_STATE_NAMES | export_rules.PLATFORM_METADATA_NAMES)
