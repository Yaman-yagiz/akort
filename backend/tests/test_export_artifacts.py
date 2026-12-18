"""Export artifact records must report the correct size.

The real bug: an `adapter-only` export produced a 48.7 MiB package but the UI
showed "2,5 KB". Cause: for directory artifacts `s3_key` points to the
`_manifest.json` file, not the payload, and the size was read from that file
with HEAD.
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
    """Loads the `training/export/common.py` module in isolation.

    There are two traps. First: `common.reporter` reads the workspace from the
    `WORKSPACE` environment variable at MODULE level and, if it is not set,
    uses `/workspace` - an unwritable path on macOS. Second: once the module is
    in sys.modules that path freezes and LATER test files see the old one even
    if they set their own WORKSPACE. So the workspace is set first and the
    module entries are cleared afterwards.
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
    """For a single-file artifact None is returned; the caller measures with HEAD."""
    artifact = {"name": "model.gguf", "s3_key": "exports/.../model.gguf", "size_bytes": 0}
    assert directory_artifact_size(artifact) is None


def test_zero_file_count_is_not_treated_as_a_directory() -> None:
    assert directory_artifact_size({"file_count": 0, "size_bytes": 99}) is None


def test_training_state_never_ships_in_an_export_package(export_rules: Any) -> None:
    """Optimizer/scheduler state does not go into the DELIVERY package.

    The real bug: the "adapter only" export was 117 MiB because the 67 MiB
    `optimizer.pt` and the resume state files were copied too. These are needed
    to resume from the checkpoint, not for deployment.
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
    """If the two paths diverge, optimizer state can leak into the HF repo."""
    from export.hf_hub_export import SKIP_NAMES

    assert SKIP_NAMES == (export_rules.TRAINING_STATE_NAMES | export_rules.PLATFORM_METADATA_NAMES)
