"""GGUF and Ollama Modelfile exports (Section 9.1).

Uses llama.cpp `convert_hf_to_gguf.py` + `llama-quantize`. Each
quantization is saved as a SEPARATE artifact.

The source is one of two kinds: a trained version (the adapter is merged with
the base model on the CPU) or a base model from the catalog (untrained;
downloaded from the Hub). Two optional steps:

- imatrix: importance matrix from calibration text (computed on Q8_0);
  improves low-bit types; IQ1/IQ2 types cannot be produced without it.
- evaluation: each type is measured on the same text against the reference
  (BF16/F16) with KLD, perplexity and the same-token rate (gguf_quality).

Disk: each type is produced, measured, uploaded and its local copy deleted
right away; a 9B model's full series (~100 GB) does not pile up in the workspace.
A larger model is built in parts (`keep_series`, see gguf_series): the reference,
the importance matrix and the reference probabilities are kept between the parts.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, "/app")

from common.reporter import OUTPUT_DIR, WORKSPACE

from export import gguf_series
from export.common import (
    human_size,
    llama_cpp_commit,
    log,
    tool_versions,
    upload_artifact_file,
    write_license_files,
    write_result,
)
from export.gguf_quality import (
    imatrix_command,
    kld_command,
    parse_final_ppl,
    parse_kld,
    quality_report,
    reference_command,
)

LLAMA_CPP = Path(os.environ.get("LLAMA_CPP_DIR", "/opt/llama.cpp"))
QUANTIZE_BIN = Path(os.environ.get("LLAMA_QUANTIZE", "/opt/llama.cpp/build/bin/llama-quantize"))

# llama-quantize keeps a slab of each tensor in memory: the source rows, their float copy and
# the quantized rows, up to `--max-buffer-size` (8 GiB by default, LLAMA_QUANT_MAX_BUF_SIZE in
# llama-quant.cpp). A large embedding fills the whole slab: on Muse Glimmer 1.5's 202,048 x
# 6,656 token table llama-quantize reached 10.2 GiB with the model's own structures and was
# OOM-killed under a 10.9 GiB job limit on a 16 GB machine. Under a memory limit the slab is
# made smaller; that costs only more passes over the tensor, not quality.
QUANTIZE_DEFAULT_BUFFER_MIB = 8192
# What llama-quantize needs besides the slab (model structures, tokenizer, importance matrix,
# threads): about 2.2 GiB for Muse Glimmer 1.5 (its 10.2 GiB less the 8 GiB slab), with room.
QUANTIZE_RESERVE_MIB = 4096
QUANTIZE_MIN_BUFFER_MIB = 1024


def quantize_buffer_mib(limit_mib: int | None) -> int | None:
    """`--max-buffer-size` for llama-quantize under the container's memory limit (MiB).

    None: no limit, or one large enough for the default slab; the flag is not passed.
    A very small limit still gets the minimum slab: small models never fill it, and a
    large one fails with the OOM message that names the limit.
    """
    if not limit_mib or limit_mib <= 0:
        return None
    budget = limit_mib - QUANTIZE_RESERVE_MIB
    if budget >= QUANTIZE_DEFAULT_BUFFER_MIB:
        return None
    return max(QUANTIZE_MIN_BUFFER_MIB, budget)


def _llama_tool(name: str, variable: str) -> Path:
    """llama.cpp tool: if not given in the environment, looked up next to `llama-quantize`.

    In the container the image provides all of them; on a Mac (local-process) only
    LLAMA_QUANTIZE is declared and Homebrew installs the tools into the same `bin` directory.
    """
    value = os.environ.get(variable)
    return Path(value) if value else QUANTIZE_BIN.with_name(name)


IMATRIX_BIN = _llama_tool("llama-imatrix", "LLAMA_IMATRIX")
PERPLEXITY_BIN = _llama_tool("llama-perplexity", "LLAMA_PERPLEXITY")
INPUT_DIR = WORKSPACE / "input"
# What is downloaded from the base model: weights, config, tokenizer and license/notice
# files. Custom code (*.py) is not downloaded: the converter knows the architecture itself.
SNAPSHOT_PATTERNS = [
    "*.json",
    "*.safetensors",
    "tokenizer*",
    "*.model",
    "*.tiktoken",
    "*.jinja",
    "*.txt",
    "*.md",
    "LICENSE*",
    "NOTICE*",
    "TRADEMARK*",
]
# Files that must ship with the weights when published (license, notice, extra terms).
LICENSE_PATTERNS = (
    "LICENSE*",
    "NOTICE*",
    "TRADEMARK*",
    "*ADDITIONAL_TERMS*",
    "*prohibited_use*",
    "USE_POLICY*",
    # Muse Glimmer ships its acceptable use policy as USAGE_POLICY.md.
    "USAGE_POLICY*",
)


def _run(command: list[str]) -> str:
    """Runs the command; writes the output LIVE and returns the combined output.

    On a 9B model the imatrix and measurement steps take hours; if the output were
    held until the step ended, the job log would show no progress for that whole time.
    The measured values (gguf_quality) are read from the returned text.
    """
    log(" ".join(command))
    lines: list[str] = []
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            lines.append(line)
            print(line, end="", flush=True)
        returncode = process.wait()
    if returncode != 0:
        print("".join(lines[-60:]), file=sys.stderr, flush=True)
        raise RuntimeError(f"Command failed (exit {returncode}): {command[0]}")
    return "".join(lines)


def _threads() -> int:
    return int(os.environ.get("LLAMA_THREADS") or os.cpu_count() or 4)


# The CPU backend copies some quantized types (Q4_0, Q4_K and IQ4_NL; Q8_0 on Arm) into
# a faster layout in anonymous memory. That copy cannot be paged out, so a model larger
# than the container's memory is killed (OOM) while it loads: a 27B Q4_K_M is 15 GB.
# Without the copy the weights stay memory-mapped and the kernel reads them from disk.
REPACK_MEMORY_SHARE = 0.75
MEMORY_LIMIT_FILES = (
    Path("/sys/fs/cgroup/memory.max"),
    Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
)
MEMINFO = Path("/proc/meminfo")


def _memory_limit_bytes() -> int | None:
    """Memory this container may use: its cgroup limit, else the machine's RAM."""
    for path in MEMORY_LIMIT_FILES:
        with contextlib.suppress(OSError, ValueError):
            value = path.read_text(encoding="utf-8").strip()
            # cgroup v2 writes "max", v1 a value near 2^63 when there is no limit.
            if value != "max" and int(value) < 1 << 60:
                return int(value)
    with contextlib.suppress(OSError, ValueError, IndexError):
        for line in MEMINFO.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    return None


def _no_repack(model: Path, size: int | None = None) -> bool:
    """Whether llama.cpp should leave the weights memory-mapped (`--no-repack`).

    `size` is the whole model when it is split into several files.
    """
    limit = _memory_limit_bytes()
    size = model.stat().st_size if size is None else size
    if limit is None or size <= limit * REPACK_MEMORY_SHARE:
        return False
    log(
        f"{model.name} ({human_size(size)}) is large for {human_size(limit)} of memory: "
        "weight repacking is off, the weights are read from disk."
    )
    return True


def _snapshot_complete(path: Path) -> bool:
    """Does a cached snapshot hold every weight shard its index lists?"""
    index = path / "model.safetensors.index.json"
    if index.is_file():
        try:
            shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        except (OSError, ValueError, KeyError):
            return False
        return all((path / shard).is_file() for shard in shards)
    return any(path.glob("*.safetensors"))


def _base_model_dir(
    spec: dict[str, Any], *, scratch: Path | None = None
) -> tuple[Path, Path | None]:
    """Untrained conversion: the base model's HF folder (local or downloaded from the Hub).

    Returns the folder and, when the download went to `scratch`, the directory to delete
    once the conversion is done. With `scratch` (a series in parts) a model that is not
    already complete in the shared cache is downloaded into the job workspace instead:
    the kept reference replaces it, so 55 GB of a 27B model do not stay in the cache.
    """
    base_model = spec["base_model"]
    if base_model.get("local_path"):
        path = Path(base_model["local_path"])
        if not (path / "config.json").is_file():
            raise RuntimeError(f"No config.json in the local model folder: {path}")
        return path, None
    from huggingface_hub import snapshot_download

    token = os.environ.get("HF_TOKEN") or None
    if scratch is not None:
        try:
            cached = Path(
                snapshot_download(
                    repo_id=base_model["hf_id"],
                    token=token,
                    allow_patterns=SNAPSHOT_PATTERNS,
                    local_files_only=True,
                )
            )
        except Exception:
            cached = None
        if cached is not None and _snapshot_complete(cached):
            log(f"The base model is already in the shared cache: {cached}")
            return cached, None
    log(f"Downloading the base model: {base_model['hf_id']}")
    started = time.time()
    path = Path(
        snapshot_download(
            repo_id=base_model["hf_id"],
            token=token,
            allow_patterns=SNAPSHOT_PATTERNS,
            **({"cache_dir": str(scratch)} if scratch is not None else {}),
        )
    )
    log(f"Downloaded: {path} ({time.time() - started:.0f} s)")
    return path, scratch


def _log_free_space(label: str, path: Path) -> None:
    with contextlib.suppress(OSError):
        free = shutil.disk_usage(path).free
        log(f"Free disk ({label}): {human_size(free)}")


# Bytes per parameter of the reference GGUF, and of the Q8_0 the importance matrix is
# computed on (8.5 bits per weight).
REFERENCE_BYTES_PER_PARAM = {"BF16": 2.0, "F16": 2.0, "F32": 4.0}
Q8_0_BYTES_PER_PARAM = 8.5 / 8


def _existing_dir(path: Path) -> Path:
    """The path itself or its nearest existing parent (for `disk_usage` and the device)."""
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def _hub_download_plan(
    spec: dict[str, Any], *, series_scratch: bool
) -> tuple[int, int | None] | None:
    """(bytes still to download, parameter count) of the base model; None if unknown.

    The same files as `_base_model_dir` (SNAPSHOT_PATTERNS). Files already in the shared
    cache are not downloaded again, except for a series in parts, which downloads into
    its workspace unless the whole snapshot is cached (see `_base_model_dir`).
    """
    from huggingface_hub import HfApi, try_to_load_from_cache
    from huggingface_hub.utils import filter_repo_objects

    repo_id = spec["base_model"]["hf_id"]
    token = os.environ.get("HF_TOKEN") or None
    try:
        info = HfApi(token=token).model_info(repo_id, files_metadata=True)
    except Exception as exc:  # a disk check never stops an export on its own
        log(f"Disk check skipped: the repository could not be read ({type(exc).__name__}).")
        return None
    files = list(
        filter_repo_objects(
            info.siblings or [], allow_patterns=SNAPSHOT_PATTERNS, key=lambda s: s.rfilename
        )
    )
    cached = {
        s.rfilename
        for s in files
        if isinstance(try_to_load_from_cache(repo_id, s.rfilename, revision=info.sha), str)
    }
    if series_scratch and len(cached) < len(files):
        cached = set()
    remaining = sum(int(s.size or 0) for s in files if s.rfilename not in cached)
    params = getattr(info.safetensors, "total", None) if info.safetensors else None
    return remaining, int(params) if params else None


def check_disk_for_conversion(
    spec: dict[str, Any],
    *,
    download_dir: Path | None,
    reference_dir: Path,
    work_dir: Path,
    reference_type: str,
    needs_q8: bool,
) -> None:
    """Stops a base-model conversion before its download when the disk cannot hold it.

    A 27B model's download (55 GB) and BF16 reference (55 GB) used to fill the disk an
    hour into the job. Two moments are checked, each a lower bound:

    - the conversion: the download still missing and the reference;
    - the importance matrix: the reference and the Q8_0 it is computed on, plus the
      download when the shared cache keeps it. A series in parts downloads into its
      workspace and deletes the download once the reference exists, so its Q8_0 never
      sits next to the download: Muse Glimmer 1.5 30B needs 111 GiB that way, not 140.

    The finished types come on top (each is uploaded and deleted in turn), as does object
    storage on the same disk. Directories on one file system share its free space.
    """
    if spec["base_model"].get("local_path") or download_dir is None:
        return
    series_scratch = download_dir != _hf_cache_dir()
    plan = _hub_download_plan(spec, series_scratch=series_scratch)
    if plan is None:
        return
    download, params = plan
    if not params:
        log("Disk check skipped: the repository does not report its parameter count.")
        return
    reference = int(params * REFERENCE_BYTES_PER_PARAM.get(reference_type, 2.0))
    q8 = int(params * Q8_0_BYTES_PER_PARAM) if needs_q8 else 0
    reference_part = (f"{reference_type} reference", reference, reference_dir)
    phases = [
        ("the conversion", [("download", download, download_dir), reference_part]),
        (
            "the importance matrix",
            [
                ("download", 0 if series_scratch else download, download_dir),
                reference_part,
                ("Q8_0 for the importance matrix", q8, work_dir),
            ],
        ),
    ]
    for phase, parts in phases:
        by_device: dict[int, list[tuple[str, int, Path]]] = {}
        for label, size, directory in parts:
            if size:
                path = _existing_dir(directory)
                by_device.setdefault(path.stat().st_dev, []).append((label, size, path))
        for items in by_device.values():
            need = sum(size for _label, size, _path in items)
            free = shutil.disk_usage(items[0][2]).free
            detail = ", ".join(f"{label} {human_size(size)}" for label, size, _path in items)
            log(
                f"Disk check for {phase}: {human_size(need)} needed at least ({detail}); "
                f"{human_size(free)} free."
            )
            if need > free:
                raise RuntimeError(
                    f"Not enough free disk for this conversion: {phase} needs at least "
                    f"{human_size(need)} ({detail}) and {human_size(free)} is free on the "
                    f"disk of {items[0][2]}. Free up space or use a machine with a larger "
                    "disk. Building a large model in parts deletes the download once the "
                    "reference exists and saves the space of the finished types."
                )


def _hf_cache_dir() -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE)


def _license_paths(source_dir: Path) -> list[Path]:
    """The base model's license and notice files (LICENSE_PATTERNS, each name once)."""
    seen: set[str] = set()
    paths: list[Path] = []
    for pattern in LICENSE_PATTERNS:
        for path in sorted(source_dir.glob(pattern)):
            if path.is_file() and path.name not in seen:
                seen.add(path.name)
                paths.append(path)
    return paths


def _license_artifacts(paths: list[Path], spec: dict[str, Any]) -> list[dict[str, Any]]:
    """The license and notice files are stored as separate artifacts."""
    return [upload_artifact_file(path, spec, "license", {}) for path in paths]


def _display_name(spec: dict[str, Any], prefix: str) -> str:
    """Model name in the GGUF: the prefix if given; for a trained version `<model>-v<n>`."""
    config = spec.get("config") or {}
    version = spec.get("model_version") or {}
    if config.get("file_prefix") or spec.get("source") == "base_model" or not version.get("name"):
        return prefix
    return f"{version['name']}-v{version.get('version_no', '')}".rstrip("-v")


def _gguf_metadata(spec: dict[str, Any], prefix: str) -> dict[str, Any]:
    """The GGUF's `general.*` fields (llama.cpp `--metadata` override file).

    The converter derives the name from the model folder: in a Hub snapshot the
    folder name is the commit id, and `80a1afcd...` was written as `general.name`;
    LM Studio and Ollama show the model under that name. For a trained version the
    folder is `merged`.
    """
    metadata: dict[str, Any] = {
        "general.name": prefix,
        "general.basename": prefix,
        "general.finetune": "",
        "general.quantized_by": "Akort",
    }
    # The converted repo is `general.source.*`; `general.base_model.*` are the models
    # this model derives from (the converter reads them from the model card; unchanged here).
    hf_id = str((spec.get("base_model") or {}).get("hf_id") or "")
    if spec.get("source") == "base_model" and "/" in hf_id:
        metadata["general.source.repo_url"] = f"https://huggingface.co/{hf_id}"
    return metadata


def _text_input(spec: dict[str, Any], section: str) -> Path:
    """The worker (export_runner) writes the text to the workspace before the container starts."""
    staged = (spec.get("inputs") or {}).get(section) or {}
    path = INPUT_DIR / str(staged.get("file") or f"{section}.txt")
    if not path.is_file():
        raise RuntimeError(f"The '{section}' text is not in the workspace: {path}")
    return path


def _merged_model_dir(spec: dict[str, Any]) -> Path:
    """GGUF needs a merged HF model.

    This image merges the adapter itself (on CPU, float16).
    """
    import torch
    from common.device import dtype_kwarg  # needs torch: loaded only when merging
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from export.common import fetch_checkpoint

    base_model = spec["base_model"]
    base_ref = base_model.get("local_path") or base_model.get("hf_id")
    adapter_dir = fetch_checkpoint(spec, OUTPUT_DIR / "checkpoint")

    log(f"Loading the base model on the CPU: {base_ref}")
    model = AutoModelForCausalLM.from_pretrained(
        base_ref,
        **dtype_kwarg(torch.float16),
        device_map="cpu",
        token=os.environ.get("HF_TOKEN") or None,
    )
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model = model.merge_and_unload()

    merged = OUTPUT_DIR / "merged"
    merged.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(merged), safe_serialization=True)
    AutoTokenizer.from_pretrained(
        base_ref, token=os.environ.get("HF_TOKEN") or None
    ).save_pretrained(str(merged))
    return merged


def _write_modelfile(spec: dict[str, Any], gguf_name: str) -> Path:
    config = spec.get("config") or {}
    lines = [
        f"FROM ./{gguf_name}",
        f"PARAMETER temperature {config.get('temperature', 0.7)}",
    ]
    if config.get("system_prompt"):
        lines.append(f'SYSTEM """{config["system_prompt"]}"""')
    base_model = spec.get("base_model") or {}
    lines.append(
        f"# Base model: {base_model.get('hf_id') or base_model.get('local_path')} "
        f"({base_model.get('license') or 'license unspecified'})"
    )
    path = OUTPUT_DIR / "Modelfile"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# Types produced straight from the reference: the importance matrix does not apply.
NO_IMATRIX_TYPES = frozenset({"F32", "F16", "BF16", "Q8_0"})


# A GGUF split into several files: `<stem>-00001-of-00003.gguf`; llama.cpp opens the first
# one and finds the rest next to it.
SPLIT_GGUF = re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<count>\d{5})\.gguf$")
COMPARE_DIR = WORKSPACE / "compare"


def _download_comparison(item: dict[str, Any]) -> tuple[Path, int, str]:
    """Downloads a GGUF to compare (every part of a split file) at the repository's
    current commit; (first file, total size, commit)."""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    token = os.environ.get("HF_TOKEN") or None
    revision = str(HfApi(token=token).model_info(item["repo_id"]).sha)
    relative = Path(item["file"])
    split = SPLIT_GGUF.match(relative.name)
    if split is None:
        path = Path(
            hf_hub_download(
                repo_id=item["repo_id"],
                filename=item["file"],
                revision=revision,
                local_dir=str(COMPARE_DIR),
                token=token,
            )
        )
        return path, path.stat().st_size, revision
    pattern = f"{split['stem']}-*-of-{split['count']}.gguf"
    if str(relative.parent) != ".":
        pattern = f"{relative.parent}/{pattern}"
    root = Path(
        snapshot_download(
            repo_id=item["repo_id"],
            revision=revision,
            allow_patterns=[pattern],
            local_dir=str(COMPARE_DIR),
            token=token,
        )
    )
    parts = sorted((root / relative.parent).glob(pattern.rsplit("/", 1)[-1]))
    return root / relative, sum(part.stat().st_size for part in parts), revision


def _measure_comparisons(
    spec: dict[str, Any], *, logits: Path, eval_cfg: dict[str, Any], threads: int
) -> dict[str, dict[str, Any]]:
    """Other GGUF files of the same model, measured against this reference on the same text.

    Each is downloaded, measured and deleted in turn; none is uploaded. A file that cannot
    be measured (another model, another tokenizer) gets the reason instead of stopping
    the export.
    """
    results: dict[str, dict[str, Any]] = {}
    for item in (spec.get("config") or {}).get("compare") or []:
        key = f"{item['repo_id']}/{item['file']}"
        row: dict[str, Any] = {"repo_id": item["repo_id"], "file": item["file"]}
        log(f"Comparing {key} with the reference on the evaluation text")
        try:
            path, size, revision = _download_comparison(item)
            row.update(size_bytes=size, revision=revision)
            row.update(
                parse_kld(
                    _run(
                        kld_command(
                            PERPLEXITY_BIN,
                            path,
                            logits,
                            chunks=int(eval_cfg["chunks"]),
                            context=int(eval_cfg["context"]),
                            threads=threads,
                            no_repack=_no_repack(path, size),
                        )
                    )
                )
            )
        except Exception as exc:
            log(f"{key} could not be compared: {type(exc).__name__}: {str(exc)[:300]}")
            row["error"] = (
                "It could not be measured against the reference (see the job log). A file "
                "of another model or with another tokenizer cannot be compared."
            )
        finally:
            shutil.rmtree(COMPARE_DIR, ignore_errors=True)
        results[key] = row
    return results


def run(spec: dict[str, Any]) -> None:
    config = spec.get("config") or {}
    from_base = spec.get("source") == "base_model"
    reference_type = str(config.get("outtype") or ("bf16" if from_base else "f16")).upper()
    prefix = str(config.get("file_prefix") or "model")
    series = (
        gguf_series.open_series(spec, reference_type, prefix)
        if from_base and config.get("keep_series")
        else None
    )
    try:
        _export(spec, series=series, reference_type=reference_type, prefix=prefix)
    finally:
        if series is not None:
            series.close()


def _convert(
    spec: dict[str, Any],
    *,
    series: gguf_series.Series | None,
    reference: Path,
    reference_type: str,
    display_name: str,
    gguf_dir: Path,
    needs_q8: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Converts the source to the reference GGUF; returns license artifacts and source info."""
    from_base = spec.get("source") == "base_model"
    artifacts: list[dict[str, Any]] = []
    source_info: dict[str, Any] | None = None
    downloaded: Path | None = None
    if from_base:
        scratch = WORKSPACE / "download" if series is not None else None
        if not (spec.get("base_model") or {}).get("local_path"):
            check_disk_for_conversion(
                spec,
                download_dir=scratch or _hf_cache_dir(),
                reference_dir=reference.parent,
                work_dir=gguf_dir,
                reference_type=reference_type,
                needs_q8=needs_q8,
            )
        source_dir, downloaded = _base_model_dir(spec, scratch=scratch)
        licenses = _license_paths(source_dir)
        if series is not None:
            series.keep_license_files(licenses)
            licenses = series.license_files()
        artifacts += _license_artifacts(licenses, spec)
        base_model = spec.get("base_model") or {}
        # The Hub snapshot's directory name is the commit (`.../snapshots/<sha>`).
        source_info = {
            "hf_id": base_model.get("hf_id"),
            "revision": source_dir.name if not base_model.get("local_path") else None,
        }
    else:
        source_dir = _merged_model_dir(spec)
        write_license_files(source_dir, spec)

    started = time.time()
    metadata = gguf_dir / "metadata.json"
    metadata.write_text(json.dumps(_gguf_metadata(spec, display_name)), encoding="utf-8")
    _run(
        [
            sys.executable,
            str(LLAMA_CPP / "convert_hf_to_gguf.py"),
            str(source_dir),
            "--outfile",
            str(reference),
            "--outtype",
            reference_type.lower(),
            "--model-name",
            display_name,
            "--metadata",
            str(metadata),
        ]
    )
    seconds = time.time() - started
    log(f"{reference_type} GGUF produced: {human_size(reference.stat().st_size)} ({seconds:.1f} s)")
    if series is not None:
        series.record_reference(
            source=source_info, llama_cpp_commit=llama_cpp_commit(), seconds=seconds
        )
    if downloaded is not None:
        # The kept reference replaces the download; the next part does not need it.
        shutil.rmtree(downloaded, ignore_errors=True)
        log("Downloaded weights removed from the workspace (the kept reference replaces them).")
        _log_free_space("after the conversion", gguf_dir)
    return artifacts, source_info


def _export(
    spec: dict[str, Any],
    *,
    series: gguf_series.Series | None,
    reference_type: str,
    prefix: str,
) -> None:
    config = spec.get("config") or {}
    quantizations = list(config.get("quantizations") or ["Q4_K_M"])
    display_name = _display_name(spec, prefix)
    threads = _threads()
    artifacts: list[dict[str, Any]] = []

    gguf_dir = OUTPUT_DIR / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    _log_free_space("at the start", gguf_dir)

    # --- reference (converted, or kept from an earlier part) -----------------
    if series is not None and series.reference_ready(llama_cpp_commit()):
        reference = series.reference_path
        source_info = series.source
        artifacts += _license_artifacts(series.license_files(), spec)
        log(
            f"Reusing the kept {reference_type} reference from an earlier part: "
            f"{human_size(reference.stat().st_size)}"
        )
    else:
        if series is not None:
            series.reset()
        reference = (
            series.reference_path
            if series is not None
            else gguf_dir / f"{prefix}-{reference_type}.gguf"
        )
        license_artifacts, source_info = _convert(
            spec,
            series=series,
            reference=reference,
            reference_type=reference_type,
            display_name=display_name,
            gguf_dir=gguf_dir,
            needs_q8=bool(config.get("imatrix")),
        )
        artifacts += license_artifacts

    limit_bytes = _memory_limit_bytes()
    memory_limit = limit_bytes // 2**20 if limit_bytes else None
    buffer_mib = quantize_buffer_mib(memory_limit)
    if buffer_mib is not None:
        log(
            f"llama-quantize slabs limited to {buffer_mib} MiB "
            f"(memory limit {memory_limit} MiB; default {QUANTIZE_DEFAULT_BUFFER_MIB} MiB)."
        )

    def quantize(quantization: str, imatrix: Path | None) -> Path:
        target = gguf_dir / f"{prefix}-{quantization}.gguf"
        command = [str(QUANTIZE_BIN)]
        if buffer_mib is not None:
            command += ["--max-buffer-size", str(buffer_mib)]
        if imatrix is not None and quantization not in NO_IMATRIX_TYPES:
            command += ["--imatrix", str(imatrix)]
        command += [str(reference), str(target), quantization, str(threads)]
        quant_started = time.time()
        _run(command)
        log(
            f"{quantization} produced: {human_size(target.stat().st_size)} "
            f"({time.time() - quant_started:.1f} s)"
        )
        return target

    inputs = spec.get("inputs") or {}

    # --- imatrix (on Q8_0) --------------------------------------------------
    imatrix_cfg = config.get("imatrix")
    imatrix_file: Path | None = None
    imatrix_info: dict[str, Any] | None = None
    q8_path: Path | None = None
    if imatrix_cfg:
        staged = inputs.get("imatrix") or {}
        kept = series.kept_imatrix(staged, imatrix_cfg) if series is not None else None
        if kept is not None:
            assert series is not None
            imatrix_file, imatrix_info = series.imatrix_path, kept
            log("Reusing the kept importance matrix (same calibration text and settings).")
        else:
            q8_path = quantize("Q8_0", None)
            imatrix_file = (
                series.imatrix_path if series is not None else gguf_dir / f"{prefix}.imatrix.gguf"
            )
            imatrix_started = time.time()
            _run(
                imatrix_command(
                    IMATRIX_BIN,
                    q8_path,
                    _text_input(spec, "imatrix"),
                    imatrix_file,
                    chunks=int(imatrix_cfg["chunks"]),
                    context=int(imatrix_cfg["context"]),
                    threads=threads,
                    no_repack=_no_repack(q8_path),
                )
            )
            imatrix_info = {
                **staged,
                "chunks": int(imatrix_cfg["chunks"]),
                "context": int(imatrix_cfg["context"]),
                "computed_on": "Q8_0",
                "seconds": round(time.time() - imatrix_started, 1),
            }
            if series is not None:
                series.record_imatrix(imatrix_info)
            if "Q8_0" not in quantizations:
                # Not part of this series: a 27B Q8_0 is 29 GB of disk until the end.
                q8_path.unlink(missing_ok=True)
                q8_path = None
        artifacts.append(upload_artifact_file(imatrix_file, spec, "imatrix", {}))

    # --- reference probabilities -------------------------------------------
    eval_cfg = config.get("evaluation")
    logits: Path | None = None
    reference_info: dict[str, Any] = {"type": reference_type}
    evaluation_info: dict[str, Any] | None = None
    if eval_cfg:
        staged = inputs.get("evaluation") or {}
        kept_eval = series.kept_evaluation(staged, eval_cfg) if series is not None else None
        if kept_eval is not None:
            assert series is not None
            logits = series.logits_path
            reference_info["ppl"], evaluation_info = kept_eval
            log("Reusing the kept reference probabilities (same evaluation text and settings).")
        else:
            logits = series.logits_path if series is not None else gguf_dir / "reference-logits.bin"
            eval_started = time.time()
            output = _run(
                reference_command(
                    PERPLEXITY_BIN,
                    reference,
                    _text_input(spec, "evaluation"),
                    logits,
                    chunks=int(eval_cfg["chunks"]),
                    context=int(eval_cfg["context"]),
                    threads=threads,
                    no_repack=_no_repack(reference),
                )
            )
            reference_info["ppl"] = parse_final_ppl(output)
            evaluation_info = {
                **staged,
                "chunks": int(eval_cfg["chunks"]),
                "context": int(eval_cfg["context"]),
                "reference_seconds": round(time.time() - eval_started, 1),
            }
            if series is not None:
                series.record_evaluation(reference_info["ppl"], evaluation_info)

    # --- types: produce, measure, upload, delete ----------------------------
    rows: dict[str, dict[str, Any]] = {}
    for quantization in quantizations:
        if quantization == reference_type:
            path = reference
        elif quantization == "Q8_0" and q8_path is not None:
            path = q8_path
        else:
            path = quantize(quantization, imatrix_file)
        row: dict[str, Any] = {"size_bytes": path.stat().st_size}
        if logits is not None and path != reference and eval_cfg:
            row.update(
                parse_kld(
                    _run(
                        kld_command(
                            PERPLEXITY_BIN,
                            path,
                            logits,
                            chunks=int(eval_cfg["chunks"]),
                            context=int(eval_cfg["context"]),
                            threads=threads,
                            no_repack=_no_repack(path),
                        )
                    )
                )
            )
        rows[quantization] = row
        artifacts.append(upload_artifact_file(path, spec, "gguf", {"quantization": quantization}))
        if path != reference:
            path.unlink(missing_ok=True)
            if path == q8_path:
                q8_path = None
    if q8_path is not None:
        q8_path.unlink(missing_ok=True)
    comparisons: dict[str, dict[str, Any]] = {}
    if logits is not None and eval_cfg and config.get("compare"):
        comparisons = _measure_comparisons(spec, logits=logits, eval_cfg=eval_cfg, threads=threads)
    if series is None:
        for leftover in (logits, reference):
            if leftover is not None:
                leftover.unlink(missing_ok=True)

    quality: dict[str, Any] = {}
    if imatrix_info or evaluation_info:
        quality = quality_report(
            reference=reference_info,
            rows=rows,
            evaluation=evaluation_info,
            imatrix=imatrix_info,
            comparisons=comparisons,
        )
        if source_info:
            quality["source"] = source_info
        report = gguf_dir / f"{prefix}.quality.json"
        report.write_text(json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8")
        artifacts.append(upload_artifact_file(report, spec, "quality-report", {}))

    if spec["target"] == "ollama-modelfile":
        ggufs = [a for a in artifacts if a.get("type") == "gguf"]
        primary = next((a for a in ggufs if a.get("quantization") != reference_type), ggufs[0])
        modelfile = _write_modelfile(spec, Path(primary["s3_key"]).name)
        artifacts.append(
            upload_artifact_file(modelfile, spec, "modelfile", {"gguf": primary["name"]})
        )

    if series is not None:
        if config.get("release_series"):
            series.release()
        else:
            log(
                f"Kept for the next part: {human_size(series.size_bytes())} in {series.dir}. "
                "The last part deletes them (release_series)."
            )
    write_result(
        artifacts,
        tool_versions({"llama_cpp_commit": llama_cpp_commit()}),
        spec,
        {"quality": quality},
    )
