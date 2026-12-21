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

    # The disk check reads the repository from the Hub; the tests that need it fake it.
    monkeypatch.setattr(module, "_hub_download_plan", lambda spec, series_scratch: None)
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


def test_the_saved_reference_is_checked_against_the_reference_pass() -> None:
    """llama.cpp stores reference log-probabilities only down to 16 below the top token.

    On text the model finds unlikely the perplexity recomputed from that file falls below
    the reference pass's own; the report says so and gives each type's ratio to the
    reference pass. Live values: Gemma 4 12B on raw Turkish text (127.7 vs 106.3) and
    BİLGE 27B on translation text (6.071 vs 6.061).
    """
    sys.path.insert(0, str(TRAINING_ROOT))
    try:
        from export.gguf_quality import quality_report
    finally:
        sys.path.remove(str(TRAINING_ROOT))
    gemma = quality_report(
        reference={"type": "BF16", "ppl": 127.6654},
        rows={"Q4_K_M": {"size_bytes": 1, "ppl": 147.675229, "ppl_base": 106.26167}},
        evaluation={"chunks": 10, "context": 512},
        imatrix=None,
    )
    assert gemma["reference_check"] == {
        "ppl": 127.6654,
        "stored_ppl": 106.2617,
        "gap": -0.1677,
        "consistent": False,
    }
    assert gemma["quantizations"]["Q4_K_M"]["ppl_ratio_reference"] == 1.156737

    bilge = quality_report(
        reference={"type": "BF16", "ppl": 6.0706},
        rows={
            "Q8_0": {"size_bytes": 1, "ppl": 6.0611, "ppl_base": 6.061},
            "Q4_K_M": {"size_bytes": 1, "ppl": 6.1234, "ppl_base": 6.061},
        },
        evaluation={"chunks": 20, "context": 512},
        imatrix=None,
    )
    assert bilge["reference_check"]["consistent"] is True
    # Nothing measured: no check, no ratio.
    sizes = quality_report(
        reference={"type": "BF16"}, rows={"Q4_K_M": {"size_bytes": 1}}, evaluation=None, imatrix={}
    )
    assert "reference_check" not in sizes
    assert sizes["quantizations"]["Q4_K_M"] == {"size_bytes": 1}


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

    def fake_download(item: dict[str, Any]) -> tuple[Path, int, str]:
        if item["repo_id"] == "someone/Other-Model-GGUF":
            raise RuntimeError("llama-perplexity: vocab mismatch")
        path = worker.COMPARE_DIR / item["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"c" * 7)
        return path, 7, "abc1234"

    monkeypatch.setattr(worker, "_run", fake_run)
    monkeypatch.setattr(worker, "_base_model_dir", lambda spec, scratch=None: (source, None))
    monkeypatch.setattr(worker, "upload_artifact_file", fake_upload)
    monkeypatch.setattr(worker, "llama_cpp_commit", lambda: "b13355")
    monkeypatch.setattr(worker, "_threads", lambda: 8)
    monkeypatch.setattr(worker, "_download_comparison", fake_download)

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
            "compare": [
                {"repo_id": "someone/Bilge-9B-GGUF", "file": "Q4_K_M/Bilge-9B-Q4_K_M.gguf"},
                {"repo_id": "someone/Other-Model-GGUF", "file": "other-Q4_K_M.gguf"},
            ],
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

    # Other GGUF files: measured against the same reference probabilities, never uploaded.
    compared = quality["comparisons"]
    measured = compared["someone/Bilge-9B-GGUF/Q4_K_M/Bilge-9B-Q4_K_M.gguf"]
    assert measured["kld_mean"] == 0.033478 and measured["revision"] == "abc1234"
    assert measured["size_bytes"] == 7 and measured["ppl_ratio_reference"] == 1.027769
    assert (
        "could not be measured" in compared["someone/Other-Model-GGUF/other-Q4_K_M.gguf"]["error"]
    )
    kld_of_comparison = next(
        c for c in calls if "-m" in c and c[c.index("-m") + 1].endswith("Bilge-9B-Q4_K_M.gguf")
    )
    assert kld_of_comparison[kld_of_comparison.index("--kl-divergence-base") + 1].endswith(
        "reference-logits.bin"
    )
    assert not any(name == "Bilge-9B-Q4_K_M.gguf" for name, _kind, _exists in uploaded)
    assert not worker.COMPARE_DIR.exists()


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


# --- A large model in parts (keep_series) ---------------------------------


class FakeTools:
    """Fake llama.cpp tools that record the calls and write the files the worker expects."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.q8_on_disk_during_quantize: list[bool] = []

    def __call__(self, command: list[str]) -> str:
        self.calls.append(command)
        tool = Path(command[0]).name
        if command[1].endswith("convert_hf_to_gguf.py"):
            Path(command[command.index("--outfile") + 1]).write_bytes(b"r" * 100)
            return ""
        if tool == "llama-quantize":
            target = Path(command[-3])
            q8 = target.with_name(target.name.rsplit("-", 1)[0] + "-Q8_0.gguf")
            self.q8_on_disk_during_quantize.append(q8.exists())
            target.write_bytes(b"q" * 10)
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

    def tools(self) -> list[str]:
        return [
            "convert" if c[1].endswith(".py") else Path(c[0]).name.removeprefix("llama-")
            for c in self.calls
        ]


@pytest.fixture
def series_env(worker: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A shared model cache outside the job workspace, a downloaded model and fake tools."""
    shared = tmp_path.parent / f"{tmp_path.name}-shared-hf"
    monkeypatch.setenv("HF_HOME", str(shared))
    source = tmp_path / "download" / "snapshot"
    source.mkdir(parents=True)
    (source / "config.json").write_text("{}", encoding="utf-8")
    for name in ("LICENSE", "NOTICE", "BILGE_ADDITIONAL_TERMS.txt", "prohibited_use_policy.md"):
        (source / name).write_text(name, encoding="utf-8")
    inputs = tmp_path / "input"
    inputs.mkdir()
    (inputs / "imatrix.txt").write_text("calibration", encoding="utf-8")
    (inputs / "evaluation.txt").write_text("evaluation", encoding="utf-8")

    downloads: list[Path | None] = []

    def fake_base_model_dir(spec: dict[str, Any], scratch: Path | None = None) -> Any:
        downloads.append(scratch)
        if scratch is not None:
            scratch.mkdir(parents=True, exist_ok=True)
            (scratch / "weights.safetensors").write_bytes(b"w" * 50)
        return source, scratch

    uploaded: list[tuple[str, str]] = []

    def fake_upload(path: Path, spec: dict[str, Any], kind: str, extra: dict[str, Any]) -> Any:
        assert path.exists()
        uploaded.append((path.name, kind))
        return {"name": path.name, "type": kind, "s3_key": f"x/{path.name}", **extra}

    monkeypatch.setattr(worker, "_base_model_dir", fake_base_model_dir)
    monkeypatch.setattr(worker, "upload_artifact_file", fake_upload)
    monkeypatch.setattr(worker, "llama_cpp_commit", lambda: "b13355")
    monkeypatch.setattr(worker, "_threads", lambda: 8)
    return {"shared": shared, "downloads": downloads, "uploaded": uploaded}


def _part(quantizations: list[str], **options: Any) -> dict[str, Any]:
    evaluation_sha = options.pop("evaluation_sha", "b" * 64)
    return {
        "target": "gguf",
        "source": "base_model",
        "output_prefix": "exports/base-models/b/gguf/j",
        "base_model": {"hf_id": "BILGEM-AI/Bilge-gemma3-27b-translate", "license": "gemma"},
        "config": {
            "quantizations": quantizations,
            "outtype": "bf16",
            "file_prefix": "Akort-Bilge-gemma3-27b-translate",
            "imatrix": {"dataset_version_id": "v", "chunks": 160, "context": 512},
            "evaluation": {"dataset_version_id": "w", "chunks": 20, "context": 512},
            "keep_series": True,
            **options,
        },
        "inputs": {
            "imatrix": {"file": "imatrix.txt", "rows": 3, "sha256": "a" * 64},
            "evaluation": {"file": "evaluation.txt", "rows": 2, "sha256": evaluation_sha},
        },
    }


def _series_dir(shared: Path) -> Path:
    (directory,) = (shared / "akort-gguf-series").iterdir()
    return directory


def _quality(tmp_path: Path) -> dict[str, Any]:
    result = json.loads((tmp_path / "output" / "result.json").read_text(encoding="utf-8"))
    return dict(result["quality"])


def test_a_series_in_parts_converts_once_and_reuses_the_kept_files(
    worker: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    series_env: dict[str, Any],
) -> None:
    tools = FakeTools()
    monkeypatch.setattr(worker, "_run", tools)

    # Part 1: download, convert, Q8_0 for the imatrix, imatrix, reference, then the types.
    worker.run(_part(["Q8_0", "Q4_K_M"]))
    assert tools.tools() == [
        "convert",
        "quantize",
        "imatrix",
        "perplexity",
        "perplexity",
        "quantize",
        "perplexity",
    ]
    kept = _series_dir(series_env["shared"])
    assert kept.name.startswith("Akort-Bilge-gemma3-27b-translate-BF16-")
    reference = kept / "Akort-Bilge-gemma3-27b-translate-BF16.gguf"
    assert reference.is_file()
    assert (kept / "Akort-Bilge-gemma3-27b-translate.imatrix.gguf").is_file()
    assert (kept / "reference-logits.bin").is_file()
    # The download went to the workspace and is gone once the reference exists.
    assert series_env["downloads"] == [tmp_path / "download"]
    assert not (tmp_path / "download").exists()
    # Nothing but the kept files remains: the types were uploaded and deleted.
    assert not list((tmp_path / "output" / "gguf").glob("*-Q*.gguf"))
    meta = json.loads((kept / "series.json").read_text(encoding="utf-8"))
    assert meta["reference"]["llama_cpp_commit"] == "b13355"
    assert meta["source"]["hf_id"] == "BILGEM-AI/Bilge-gemma3-27b-translate"
    assert sorted(meta["license_files"]) == [
        "BILGE_ADDITIONAL_TERMS.txt",
        "LICENSE",
        "NOTICE",
        "prohibited_use_policy.md",
    ]
    first = _quality(tmp_path)
    assert first["reference"] == {"type": "BF16", "ppl": 6.234}

    # Part 2: no download, conversion, imatrix or reference run; only its own type.
    series_env["uploaded"].clear()
    tools.calls.clear()
    worker.run(_part(["Q6_K"]))
    assert tools.tools() == ["quantize", "perplexity"]
    quantize = tools.calls[0]
    assert quantize[quantize.index("--imatrix") + 1] == str(
        kept / "Akort-Bilge-gemma3-27b-translate.imatrix.gguf"
    )
    assert quantize[-4] == str(reference)
    kld = tools.calls[1]
    assert kld[kld.index("--kl-divergence-base") + 1] == str(kept / "reference-logits.bin")
    assert series_env["downloads"] == [tmp_path / "download"]
    names = [name for name, _kind in series_env["uploaded"]]
    # Every part carries the license files and the importance matrix.
    assert "LICENSE" in names and "BILGE_ADDITIONAL_TERMS.txt" in names
    assert "Akort-Bilge-gemma3-27b-translate.imatrix.gguf" in names
    second = _quality(tmp_path)
    assert second["reference"] == first["reference"]
    assert second["imatrix"] == first["imatrix"]
    assert second["evaluation"] == first["evaluation"]
    assert second["source"] == first["source"]
    assert list(second["quantizations"]) == ["Q6_K"]
    assert reference.is_file()

    # Last part: reuses the kept files, then deletes them.
    tools.calls.clear()
    worker.run(_part(["IQ2_M"], release_series=True))
    assert tools.tools() == ["quantize", "perplexity"]
    assert not kept.exists()


def test_a_kept_file_is_rebuilt_when_its_inputs_change(
    worker: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    series_env: dict[str, Any],
) -> None:
    tools = FakeTools()
    monkeypatch.setattr(worker, "_run", tools)
    worker.run(_part(["Q4_K_M"]))

    # Another evaluation text: the reference probabilities are measured again,
    # the conversion and the importance matrix are reused.
    tools.calls.clear()
    worker.run(_part(["Q5_K_M"], evaluation_sha="c" * 64))
    assert tools.tools() == ["perplexity", "quantize", "perplexity"]

    # Another llama.cpp build: everything is rebuilt from a fresh download.
    tools.calls.clear()
    monkeypatch.setattr(worker, "llama_cpp_commit", lambda: "b14000")
    worker.run(_part(["Q5_K_M"]))
    assert tools.tools()[:4] == ["convert", "quantize", "imatrix", "perplexity"]
    assert len(series_env["downloads"]) == 2


def test_q8_0_is_deleted_after_the_imatrix_when_the_series_does_not_include_it(
    worker: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    series_env: dict[str, Any],
) -> None:
    tools = FakeTools()
    monkeypatch.setattr(worker, "_run", tools)
    worker.run(_part(["Q4_K_M", "IQ2_M"]))
    # The first quantize call makes Q8_0 for the imatrix; by the time the series types
    # are made it is gone (a 27B Q8_0 is 29 GB of disk).
    assert tools.q8_on_disk_during_quantize[1:] == [False, False]
    names = [name for name, _kind in series_env["uploaded"]]
    assert not any(name.endswith("-Q8_0.gguf") for name in names)


def test_a_model_too_large_for_the_memory_is_read_without_repacking(
    worker: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    series_env: dict[str, Any],
) -> None:
    # The fake reference is 100 bytes, the fake quantized files 10 bytes. With 40 bytes
    # of memory only the reference is above the 75% share: a repacked copy of it would
    # be killed (OOM) while loading, so its pass keeps the weights memory-mapped.
    tools = FakeTools()
    monkeypatch.setattr(worker, "_run", tools)
    monkeypatch.setattr(worker, "_memory_limit_bytes", lambda: 40)
    worker.run(_part(["Q8_0", "Q4_K_M"]))
    passes = [
        (tool, "--no-repack" in call)
        for tool, call in zip(tools.tools(), tools.calls, strict=True)
        if tool in {"imatrix", "perplexity"}
    ]
    # imatrix on Q8_0, the reference pass, then the Q8_0 and Q4_K_M measurements.
    assert passes == [
        ("imatrix", False),
        ("perplexity", True),
        ("perplexity", False),
        ("perplexity", False),
    ]

    # With less memory than a quantized file, every pass reads from disk.
    tools.calls.clear()
    monkeypatch.setattr(worker, "_memory_limit_bytes", lambda: 8)
    worker.run(_part(["Q4_K_M"]))
    assert tools.tools() == ["quantize", "perplexity"]
    assert "--no-repack" in tools.calls[1]


def test_the_quantize_slab_follows_the_memory_limit(worker: Any) -> None:
    # llama-quantize keeps up to 8 GiB of a tensor in memory by default; Muse Glimmer 1.5's
    # embedding filled it and the process was OOM-killed at 10.2 GiB under a 10.9 GiB limit.
    assert worker.quantize_buffer_mib(None) is None
    assert worker.quantize_buffer_mib(0) is None
    # Room for the default slab and the rest: the flag is not passed.
    assert worker.quantize_buffer_mib(16 * 1024) is None
    assert worker.quantize_buffer_mib(12 * 1024) is None
    # The 16 GB machine's limit: the slab leaves 4 GiB for the model's own structures.
    assert worker.quantize_buffer_mib(11_141) == 11_141 - 4096
    # A small limit still gets the minimum slab; small models never fill it.
    assert worker.quantize_buffer_mib(3000) == 1024


def test_quantize_is_run_with_the_slab_the_memory_allows(
    worker: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    series_env: dict[str, Any],
) -> None:
    tools = FakeTools()
    monkeypatch.setattr(worker, "_run", tools)
    monkeypatch.setattr(worker, "_memory_limit_bytes", lambda: 11_141 * 2**20)
    worker.run(_part(["Q5_K_M"]))
    quantize = [call for call in tools.calls if Path(call[0]).name == "llama-quantize"]
    # Q8_0 for the importance matrix and the Q5_K_M itself, both under the limit.
    assert len(quantize) == 2
    for call in quantize:
        assert call[1:3] == ["--max-buffer-size", "7045"]

    # A machine with room for the default slab: llama-quantize runs as before.
    tools.calls.clear()
    monkeypatch.setattr(worker, "_memory_limit_bytes", lambda: 64 * 2**30)
    worker.run(_part(["Q5_K_M"]))
    assert not any("--max-buffer-size" in call for call in tools.calls)


def test_the_memory_limit_is_the_cgroup_limit_else_the_machine_memory(
    worker: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cgroup = tmp_path / "memory.max"
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       16000000 kB\nMemFree: 1 kB\n", encoding="utf-8")
    monkeypatch.setattr(worker, "MEMORY_LIMIT_FILES", (cgroup,))
    monkeypatch.setattr(worker, "MEMINFO", meminfo)

    cgroup.write_text("12240000000\n", encoding="utf-8")
    assert worker._memory_limit_bytes() == 12_240_000_000
    # No limit: cgroup v2 says "max", v1 a value near 2^63.
    for unlimited in ("max\n", "9223372036854771712\n"):
        cgroup.write_text(unlimited, encoding="utf-8")
        assert worker._memory_limit_bytes() == 16_000_000 * 1024
    meminfo.unlink()
    assert worker._memory_limit_bytes() is None


def test_keeping_files_needs_a_shared_model_cache(
    worker: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "cache" / "hf"))
    with pytest.raises(RuntimeError, match="shared model cache"):
        worker.run(_part(["Q4_K_M"]))


def test_two_exports_cannot_use_the_same_kept_files(
    worker: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    series_env: dict[str, Any],
) -> None:
    from export import gguf_series

    holder = gguf_series.open_series(_part(["Q4_K_M"]), "BF16", "Akort-Bilge-gemma3-27b-translate")
    try:
        with pytest.raises(RuntimeError, match="Another export is using the kept files"):
            worker.run(_part(["Q4_K_M"]))
    finally:
        holder.close()


def test_a_series_downloads_into_the_workspace_unless_the_cache_is_complete(
    worker: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cached = tmp_path / "shared" / "snapshots" / "abc"
    cached.mkdir(parents=True)
    (cached / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}}),
        encoding="utf-8",
    )
    (cached / "model-1.safetensors").write_bytes(b"1")
    calls: list[dict[str, Any]] = []

    def fake_snapshot_download(**kwargs: Any) -> str:
        calls.append(kwargs)
        if kwargs.get("local_files_only") or "cache_dir" not in kwargs:
            return str(cached)
        return str(Path(kwargs["cache_dir"]) / "snapshots" / "abc")

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)
    spec = {"base_model": {"hf_id": "BILGEM-AI/Bilge-gemma3-27b-translate"}}
    scratch = tmp_path / "download"

    # One shard is missing from the shared cache: the model is downloaded into the workspace.
    path, downloaded = worker._base_model_dir(spec, scratch=scratch)
    assert downloaded == scratch
    assert calls[-1]["cache_dir"] == str(scratch)
    assert path == scratch / "snapshots" / "abc"

    # Complete in the shared cache: used as it is, nothing to delete afterwards.
    (cached / "model-2.safetensors").write_bytes(b"2")
    calls.clear()
    path, downloaded = worker._base_model_dir(spec, scratch=scratch)
    assert (path, downloaded) == (cached, None)
    assert len(calls) == 1 and calls[0]["local_files_only"] is True

    # Without a series the shared cache is used as before.
    calls.clear()
    worker._base_model_dir(spec)
    assert "cache_dir" not in calls[0] and "local_files_only" not in calls[0]


GB = 1_000_000_000


def test_a_conversion_the_disk_cannot_hold_stops_before_the_download(
    worker: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BİLGE 27B: 55 GB to download, a 55 GB BF16 reference and a 29 GB Q8_0."""
    plans: list[bool] = []

    def plan(spec: dict[str, Any], *, series_scratch: bool) -> tuple[int, int]:
        plans.append(series_scratch)
        return 55 * GB, 27_432_406_640

    monkeypatch.setattr(worker, "_hub_download_plan", plan)
    monkeypatch.setattr(worker, "_hf_cache_dir", lambda: tmp_path / "hf" / "hub")
    free = {"bytes": 100 * GB}
    monkeypatch.setattr(
        worker.shutil, "disk_usage", lambda path: type("Usage", (), {"free": free["bytes"]})()
    )
    spec = {"base_model": {"hf_id": "BILGEM-AI/Bilge-gemma3-27b-translate"}}
    arguments = {
        "download_dir": tmp_path / "hf" / "hub",
        "reference_dir": tmp_path / "output" / "gguf",
        "work_dir": tmp_path / "output" / "gguf",
        "reference_type": "BF16",
        "needs_q8": True,
    }
    with pytest.raises(RuntimeError, match="Not enough free disk") as refused:
        worker.check_disk_for_conversion(spec, **arguments)
    assert "the conversion needs at least 102.32 GiB" in str(refused.value)
    assert "download 51.22 GiB" in str(refused.value)
    assert plans == [False]

    free["bytes"] = 200 * GB
    worker.check_disk_for_conversion(spec, **arguments)
    # Without an importance matrix there is no Q8_0: 55 + 54.9 GB fit in 110 GB.
    free["bytes"] = 110 * GB
    worker.check_disk_for_conversion(spec, **{**arguments, "needs_q8": False})
    # A series downloads into its workspace.
    series = {**arguments, "download_dir": tmp_path / "work" / "download"}
    worker.check_disk_for_conversion(spec, **{**series, "needs_q8": False})
    assert plans[-1] is True
    # A series deletes the download once the reference exists: its Q8_0 never sits next
    # to the download. 115 GB hold the conversion (102 GiB) and then reference + Q8_0
    # (78 GiB); without parts the cached download stays and the importance matrix needs
    # 130 GiB.
    free["bytes"] = 115 * GB
    worker.check_disk_for_conversion(spec, **series)
    with pytest.raises(RuntimeError, match=r"the importance matrix needs at least 129\.46 GiB"):
        worker.check_disk_for_conversion(spec, **arguments)
    # A local model is not downloaded and not checked here.
    worker.check_disk_for_conversion({"base_model": {"local_path": "/m"}}, **arguments)
    assert len(plans) == 6


def test_the_download_plan_counts_only_what_is_not_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same files as the download; a series re-downloads an incomplete snapshot."""
    monkeypatch.syspath_prepend(str(TRAINING_ROOT))
    import huggingface_hub

    sibling = type("Sibling", (), {})
    files = []
    for name, size in (
        ("config.json", 2_000),
        ("model-00001-of-00002.safetensors", 30 * GB),
        ("model-00002-of-00002.safetensors", 25 * GB),
        ("modeling_custom.py", 9_000),
    ):
        item = sibling()
        item.rfilename, item.size = name, size
        files.append(item)
    info = type(
        "Info",
        (),
        {"siblings": files, "sha": "e9e6fcf", "safetensors": type("S", (), {"total": 27 * GB})()},
    )()

    class FakeApi:
        def __init__(self, token: str | None = None) -> None:
            pass

        def model_info(self, repo_id: str, files_metadata: bool) -> Any:
            assert files_metadata
            return info

    cached = {"config.json", "model-00001-of-00002.safetensors"}
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda repo, name, revision=None: f"/cache/{name}" if name in cached else None,
    )
    for name in [n for n in sys.modules if n.split(".")[0] in {"common", "export"}]:
        del sys.modules[name]
    monkeypatch.setenv("WORKSPACE", str(tmp_path))
    import export.gguf_export as module

    spec = {"base_model": {"hf_id": "BILGEM-AI/Bilge-gemma3-27b-translate"}}
    assert module._hub_download_plan(spec, series_scratch=False) == (25 * GB, 27 * GB)
    assert module._hub_download_plan(spec, series_scratch=True) == (55 * GB + 2_000, 27 * GB)

    def unreachable(token: str | None = None) -> Any:
        raise OSError("offline")

    monkeypatch.setattr(huggingface_hub, "HfApi", unreachable)
    assert module._hub_download_plan(spec, series_scratch=False) is None
    for name in [n for n in sys.modules if n.split(".")[0] in {"common", "export"}]:
        del sys.modules[name]


def test_usage_policies_ship_with_the_license(worker: Any, tmp_path: Path) -> None:
    """Muse Glimmer's model card names USAGE_POLICY.md next to its license; it was left out."""
    source = tmp_path / "source"
    source.mkdir()
    for name in ("LICENSE", "USAGE_POLICY.md", "USE_POLICY.md", "README.md", "config.json"):
        (source / name).write_text(name, encoding="utf-8")
    assert [path.name for path in worker._license_paths(source)] == [
        "LICENSE",
        "USE_POLICY.md",
        "USAGE_POLICY.md",
    ]
