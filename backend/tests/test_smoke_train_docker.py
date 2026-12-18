"""`make smoke-train-docker` (M7): the container-path smoke test itself.

This machine has no NVIDIA and no training images; the pure decision-making parts
of the script (prerequisite check, workspace, result check) and the Makefile target
are checked. The real run is done on the target machine (docs/hardware/nvidia-linux.tr.md,
docs/hardware/dgx-spark.tr.md).
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def smoke() -> Any:
    spec = importlib.util.spec_from_file_location(
        "smoke_train_docker_under_test", REPO / "scripts/smoke_train_docker.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.DEMO_DATA_DIRS = (REPO / "scripts" / "demo_data",)
    yield module
    sys.modules.pop(spec.name, None)


def _ready(smoke: Any, **changes: Any) -> Any:
    facts = smoke.Facts(
        provider="local-docker",
        image="akort/training-llm-sft-lora:1",
        image_allowed=True,
        image_present=True,
        network="akort_egress",
        network_present=True,
        workspace_volume="akort_workspaces",
        workspace_volume_present=True,
        api_version="1.47",
        hf_cache="akort_hf-cache",
        hf_cache_present=True,
        wants_gpu=True,
        nvidia_runtime=True,
        gpu_visible=True,
    )
    for key, value in changes.items():
        setattr(facts, key, value)
    return facts


def test_a_ready_node_has_no_problems(smoke: Any) -> None:
    assert smoke.prerequisite_problems(_ready(smoke)) == []


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"provider": "mock"}, "needs local-docker"),
        ({"docker_error": "ConnectionError: refused"}, "docker-proxy"),
        ({"image_allowed": False}, "allowlist"),
        ({"image_present": False}, "make build-training"),
        ({"network_present": False}, "No training network"),
        ({"api_version": "1.43"}, "1.45"),
        ({"workspace_volume_present": False}, "No job directory volume"),
        ({"hf_cache_present": False}, "No HF cache"),
        ({"nvidia_runtime": False, "gpu_visible": False}, "No NVIDIA GPU access"),
    ],
)
def test_each_missing_prerequisite_is_named(
    smoke: Any, changes: dict[str, Any], expected: str
) -> None:
    problems = smoke.prerequisite_problems(_ready(smoke, **changes))
    assert any(expected in problem for problem in problems), problems


def test_the_toolkit_hook_without_a_runtime_entry_is_enough(smoke: Any) -> None:
    """DGX OS 7.4 (Spark): no `nvidia` runtime registered, the worker sees the GPU."""
    assert smoke.prerequisite_problems(_ready(smoke, nvidia_runtime=False)) == []


def test_a_cpu_run_does_not_need_the_nvidia_runtime(smoke: Any) -> None:
    facts = _ready(smoke, wants_gpu=False, nvidia_runtime=False)
    assert smoke.prerequisite_problems(facts) == []


def test_the_data_dir_layer_needs_no_subpath_support(smoke: Any) -> None:
    facts = _ready(smoke, workspace_volume="", api_version="1.41")
    assert smoke.prerequisite_problems(facts) == []


def test_the_workspace_matches_what_the_runner_writes(smoke: Any, tmp_path: Path) -> None:
    payload = smoke.build_workspace(tmp_path, smoke.CASES["llm-sft-lora"], "rid", gpu=True)
    written = json.loads((tmp_path / "config.json").read_text())
    assert written == payload
    assert written["template"] == "llm-sft-lora"
    assert written["base_model"] == {"hf_id": smoke.TINY_CAUSAL}
    assert written["artifact_prefix"] == "smoke/rid"
    assert written["config"]["max_steps"] == 5
    # On a GPU `auto` resolves to 4-bit: the bitsandbytes path is tried too.
    assert written["config"]["quantization"] == "4bit-nf4"
    rows = (tmp_path / "data" / "cyber_sft_instruction.jsonl").read_text().splitlines()
    splits = (tmp_path / "data" / "_splits.jsonl").read_text().splitlines()
    assert len(rows) == len(splits) == 40


def test_a_cpu_workspace_avoids_bitsandbytes(smoke: Any, tmp_path: Path) -> None:
    payload = smoke.build_workspace(tmp_path, smoke.CASES["llm-sft-lora"], "rid", gpu=False)
    assert payload["config"]["quantization"] == "none"
    assert payload["config"]["optim"] == "adamw_torch"
    assert payload["config"]["bf16"] is False


def test_the_cpu_tabular_case_needs_no_model(smoke: Any, tmp_path: Path) -> None:
    """On a machine that cannot build the CUDA image (Mac, CPU server): container path and container hardening."""
    payload = smoke.build_workspace(
        tmp_path, smoke.CASES["tabular-classification"], "rid", gpu=False
    )
    assert payload["template"] == "tabular-classification"
    assert payload["base_model"] == {}
    assert payload["config"]["algorithm"] == "lightgbm"
    rows = (tmp_path / "data" / "network_flows_tabular.jsonl").read_text().splitlines()
    assert len(rows) == 300


def test_the_hardening_verdict(smoke: Any) -> None:
    hardened = {
        "IpcMode": "private",
        "CapDrop": ["ALL"],
        "SecurityOpt": ["no-new-privileges:true"],
        "PidsLimit": 8192,
        "ReadonlyRootfs": True,
        "Privileged": False,
    }
    assert smoke.hardening_problems(hardened, read_only_expected=True) == []
    # Old container settings (before the hardening): each missing one is reported separately.
    old = {"IpcMode": "host", "CapDrop": None, "SecurityOpt": None, "PidsLimit": 0}
    problems = smoke.hardening_problems(old, read_only_expected=True)
    assert len(problems) == 5, problems
    writable = {**hardened, "ReadonlyRootfs": False}
    assert smoke.hardening_problems(writable, read_only_expected=False) == []


def test_the_verdict(smoke: Any) -> None:
    ok, messages = smoke.evaluate(exit_code=0, output_files=["output/final/a"], cache_hit=True)
    assert ok and any("M2 ok" in m for m in messages) and any("M3" in m for m in messages)
    ok, messages = smoke.evaluate(exit_code=0, output_files=[], cache_hit=None)
    assert not ok and any("M2" in m for m in messages)
    ok, _ = smoke.evaluate(exit_code=2, output_files=["output/x"], cache_hit=None)
    assert not ok
    ok, _ = smoke.evaluate(exit_code=0, output_files=["output/x"], cache_hit=False)
    assert not ok
    assert smoke.hf_cache_entry("org/ad") == "models--org--ad"


@pytest.mark.skipif(shutil.which("make") is None, reason="no make")
def test_the_make_target_runs_the_script_inside_the_worker() -> None:
    out = subprocess.run(
        ["make", "-n", "smoke-train-docker", "t=llm-sft-lora", "CPU=1"],  # noqa: S607
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    assert "exec -T worker-gpu" in out
    assert "--case llm-sft-lora --cpu < scripts/smoke_train_docker.py" in out
    # The install profile picks the layers (Spark included); the target calls the wrapper.
    assert "./scripts/compose.sh exec -T worker-gpu" in out
    spark_files = subprocess.run(
        ["bash", "scripts/compose.sh", "--print-files"],  # noqa: S607
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "AKORT_PROFILE": "spark"},
    ).stdout
    assert "docker-compose.spark.yml" in spark_files


def test_the_unsloth_case_uses_a_model_its_kernels_accept(smoke: Any, tmp_path: Path) -> None:
    """tiny-random Llama has head size 4; xformers needs a multiple of 8.

    That is why `make smoke-train-docker UNSLOTH=1` failed at the first step (Arch,
    RTX 4060). The Hugging Face path keeps the same small model.
    """
    case = smoke.CASES["llm-sft-lora"]
    unsloth = smoke.build_workspace(tmp_path / "u", case, "rid", gpu=True, backend="unsloth")
    hf = smoke.build_workspace(tmp_path / "h", case, "rid", gpu=True)
    assert unsloth["base_model"] == {"hf_id": smoke.SMALL_UNSLOTH_CAUSAL}
    assert hf["base_model"] == {"hf_id": smoke.TINY_CAUSAL}
