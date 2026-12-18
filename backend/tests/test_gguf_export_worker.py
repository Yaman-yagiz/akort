"""GGUF export worker: conversion from a base model, imatrix, quality measurement, disk layout.

The tools (convert, llama-quantize, llama-imatrix, llama-perplexity) are fakes:
what is verified is the order and the files the worker calls them with, how it
reads the measurement, and whether it deletes the local copy after uploading
each type.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

TRAINING_ROOT = Path(__file__).resolve().parents[2] / "training"

KLD_OUTPUT = """
====== Perplexity statistics ======
Mean PPL(Q)                   :   6.407115 ±   0.039119
Mean PPL(base)                :   6.233997 ±   0.037680
Cor(ln(PPL(Q)), ln(PPL(base))):  99.16%
Mean ln(PPL(Q)/PPL(base))     :   0.027392 ±   0.000920
Mean PPL(Q)/PPL(base)         :   1.027770 ±   0.000945
Mean PPL(Q)-PPL(base)         :   0.173118 ±   0.006233

====== KL divergence statistics ======
Mean    KLD:   0.033478 ±   0.000247
Maximum KLD:   5.290092
99.9%   KLD:   1.103116
99.0%   KLD:   0.375014
Median  KLD:   0.007567

====== Token probability statistics ======
Mean    Δp: -0.736 ± 0.032 %
RMS Δp    :  6.231 ± 0.059 %
Same top p: 93.479 ± 0.065 %
"""


@pytest.fixture
def worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Load the `training/export` modules with an isolated workspace (see test_export_artifacts)."""
    monkeypatch.setenv("WORKSPACE", str(tmp_path))
    monkeypatch.syspath_prepend(str(TRAINING_ROOT))
    for name in [n for n in sys.modules if n.split(".")[0] in {"common", "export"}]:
        del sys.modules[name]
    import export.gguf_export as module

    yield module
    for name in [n for n in sys.modules if n.split(".")[0] in {"common", "export"}]:
        del sys.modules[name]


def test_the_kld_summary_is_read() -> None:
    sys.path.insert(0, str(TRAINING_ROOT))
    try:
        from export.gguf_quality import parse_final_ppl, parse_kld
    finally:
        sys.path.remove(str(TRAINING_ROOT))
    values = parse_kld(KLD_OUTPUT)
    assert values == {
        "ppl": 6.407115,
        "ppl_base": 6.233997,
        "ppl_ratio": 1.02777,
        "kld_mean": 0.033478,
        "kld_max": 5.290092,
        "kld_p999": 1.103116,
        "kld_p99": 0.375014,
        "kld_median": 0.007567,
        "same_top_p": 93.479,
        "rms_dp": 6.231,
    }
    assert parse_final_ppl("[1]5.1,[2]6.0\nFinal estimate: PPL = 6.2340 +/- 0.03768\n") == 6.234
    assert parse_final_ppl("no estimate") is None


def test_a_base_model_series_with_imatrix_and_evaluation(
    worker: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "hub" / "Bilge-9B-base"
    source.mkdir(parents=True)
    (source / "config.json").write_text("{}", encoding="utf-8")
    for name in ("LICENSE", "NOTICE", "TRADEMARK.md", "README.md"):
        (source / name).write_text(name, encoding="utf-8")
    inputs = tmp_path / "input"
    inputs.mkdir()
    (inputs / "imatrix.txt").write_text("calibration", encoding="utf-8")
    (inputs / "evaluation.txt").write_text("evaluation", encoding="utf-8")

    calls: list[list[str]] = []
    uploaded: list[tuple[str, str, bool]] = []

    def fake_run(command: list[str]) -> str:
        calls.append(command)
        tool = Path(command[0]).name
        if tool.endswith(("python", "python3")) or command[1].endswith("convert_hf_to_gguf.py"):
            Path(command[command.index("--outfile") + 1]).write_bytes(b"r" * 100)
            return ""
        if tool == "llama-quantize":
            Path(command[-3]).write_bytes(b"q" * 10)
            return ""
        if tool == "llama-imatrix":
            Path(command[command.index("-o") + 1]).write_bytes(b"i")
            return ""
        if tool == "llama-perplexity":
            if "--kl-divergence" in command:
                return KLD_OUTPUT
            Path(command[command.index("--kl-divergence-base") + 1]).write_bytes(b"l")
            return "Final estimate: PPL = 6.2340 +/- 0.03768"
        raise AssertionError(command)

    def fake_upload(path: Path, spec: dict[str, Any], kind: str, extra: dict[str, Any]) -> Any:
        uploaded.append((path.name, kind, path.exists()))
        return {"name": path.name, "type": kind, "s3_key": f"x/{path.name}", **extra}

    monkeypatch.setattr(worker, "_run", fake_run)
    monkeypatch.setattr(worker, "_base_model_dir", lambda spec: source)
    monkeypatch.setattr(worker, "upload_artifact_file", fake_upload)
    monkeypatch.setattr(worker, "llama_cpp_commit", lambda: "b13355")
    monkeypatch.setattr(worker, "_threads", lambda: 8)

    spec = {
        "target": "gguf",
        "source": "base_model",
        "output_prefix": "exports/base-models/b/gguf/j",
        "base_model": {"hf_id": "BILGEM-AI/Bilge-9B-base", "license": "other"},
        "config": {
            "quantizations": ["BF16", "Q8_0", "Q4_K_M", "IQ2_XS"],
            "outtype": "bf16",
            "file_prefix": "Akort-Bilge-9B-base",
            "imatrix": {"dataset_version_id": "v", "chunks": 100, "context": 512},
            "evaluation": {"dataset_version_id": "w", "chunks": 20, "context": 512},
        },
        "inputs": {
            "imatrix": {"file": "imatrix.txt", "rows": 3, "sha256": "a" * 64},
            "evaluation": {"file": "evaluation.txt", "rows": 2, "sha256": "b" * 64},
        },
    }
    worker.run(spec)

    tools = [Path(c[0]).name if not c[1].endswith(".py") else "convert" for c in calls]
    # Conversion, Q8_0 for the imatrix, imatrix, reference probabilities, then the types.
    assert tools[:4] == ["convert", "llama-quantize", "llama-imatrix", "llama-perplexity"]
    convert = calls[0]
    assert convert[convert.index("--outtype") + 1] == "bf16"
    # The name comes from the prefix, not the folder (a commit id on the Hub); the
    # converted repo is recorded.
    assert convert[convert.index("--model-name") + 1] == "Akort-Bilge-9B-base"
    metadata = json.loads(Path(convert[convert.index("--metadata") + 1]).read_text())
    assert metadata["general.name"] == "Akort-Bilge-9B-base"
    assert metadata["general.finetune"] == ""
    assert metadata["general.source.repo_url"] == "https://huggingface.co/BILGEM-AI/Bilge-9B-base"
    assert "general.base_model.count" not in metadata
    imatrix = calls[2]
    assert imatrix[imatrix.index("-m") + 1].endswith("Akort-Bilge-9B-base-Q8_0.gguf")
    assert imatrix[imatrix.index("-f") + 1].endswith("input/imatrix.txt")
    quantize_iq2 = next(c for c in calls if c[-2:] == ["IQ2_XS", "8"])
    assert "--imatrix" in quantize_iq2
    # Q8_0 is produced once (for the imatrix) and reused in the series.
    assert sum(1 for c in calls if c[-2:] == ["Q8_0", "8"]) == 1

    names = [name for name, _kind, _exists in uploaded]
    assert names[:3] == ["LICENSE", "NOTICE", "TRADEMARK.md"]
    assert "Akort-Bilge-9B-base.imatrix.gguf" in names
    for quant in ("BF16", "Q8_0", "Q4_K_M", "IQ2_XS"):
        assert f"Akort-Bilge-9B-base-{quant}.gguf" in names
    # Every file existed while being uploaded; once the job is done no GGUF is left in
    # the workspace.
    assert all(exists for _name, _kind, exists in uploaded)
    gguf_dir = tmp_path / "output" / "gguf"
    assert not list(gguf_dir.glob("*-Q*.gguf")) and not list(gguf_dir.glob("*-IQ*.gguf"))
    assert not (gguf_dir / "Akort-Bilge-9B-base-BF16.gguf").exists()
    assert not (gguf_dir / "reference-logits.bin").exists()

    result = json.loads((tmp_path / "output" / "result.json").read_text(encoding="utf-8"))
    quality = result["quality"]
    assert quality["reference"] == {"type": "BF16", "ppl": 6.234}
    assert quality["imatrix"]["computed_on"] == "Q8_0"
    assert quality["imatrix"]["sha256"] == "a" * 64
    assert quality["evaluation"]["chunks"] == 20
    assert "kld_mean" not in quality["quantizations"]["BF16"]
    assert quality["quantizations"]["Q4_K_M"]["kld_mean"] == 0.033478
    assert quality["quantizations"]["IQ2_XS"]["same_top_p"] == 93.479
    assert result["tool_versions"]["llama_cpp_commit"] == "b13355"
    assert ("Akort-Bilge-9B-base.quality.json", "quality-report", True) in uploaded


def test_a_trained_model_keeps_the_old_defaults(
    worker: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Trained version: F16 intermediate file, `model-<type>.gguf`, no imatrix or measurement."""
    merged = tmp_path / "merged"
    merged.mkdir()
    calls: list[list[str]] = []

    def fake_run(command: list[str]) -> str:
        calls.append(command)
        if command[1].endswith("convert_hf_to_gguf.py"):
            Path(command[command.index("--outfile") + 1]).write_bytes(b"r")
        else:
            Path(command[-3]).write_bytes(b"q")
        return ""

    monkeypatch.setattr(worker, "_run", fake_run)
    monkeypatch.setattr(worker, "_merged_model_dir", lambda spec: merged)
    monkeypatch.setattr(
        worker,
        "upload_artifact_file",
        lambda path, spec, kind, extra: {"name": path.name, "type": kind, "s3_key": path.name},
    )
    monkeypatch.setattr(worker, "llama_cpp_commit", lambda: "x")
    worker.run(
        {
            "target": "gguf",
            "output_prefix": "exports/v/gguf/j",
            "base_model": {"hf_id": "Qwen/Qwen3-1.7B"},
            "model_version": {"name": "m", "version_no": 1},
            "checkpoint": {"step": 10},
            "config": {"quantizations": ["Q4_K_M"]},
        }
    )
    convert = calls[0]
    assert convert[convert.index("--outtype") + 1] == "f16"
    assert convert[convert.index("--model-name") + 1] == "m-v1"
    assert calls[1][-3].endswith("model-Q4_K_M.gguf")
    assert not any("llama-imatrix" in c[0] or "llama-perplexity" in c[0] for c in calls)
    result = json.loads((tmp_path / "output" / "result.json").read_text(encoding="utf-8"))
    assert result["quality"] == {}


def test_tool_output_is_streamed_and_returned(
    worker: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """Long steps' output (imatrix, measurement) is streamed; the measurement is read from it."""
    script = (
        "import sys; print('[1]5.1,[2]6.0'); print('Final estimate: PPL = 6.2340', file=sys.stderr)"
    )
    output = worker._run([sys.executable, "-c", script])
    assert "[1]5.1,[2]6.0" in capsys.readouterr().out
    assert "Final estimate: PPL = 6.2340" in output
    with pytest.raises(RuntimeError, match="exit 3"):
        worker._run([sys.executable, "-c", "import sys; print('boom'); sys.exit(3)"])
