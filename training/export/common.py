"""Shared helpers for the export containers (Section 9.2).

Required metadata for every export output: file size, SHA256, production
time, tool used and its version, source ModelVersion and source_run_id,
base model license.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, "/app")

from common.reporter import (
    OUTPUT_DIR,
    download_prefix,
    upload_directory,
    upload_file,
)

EXPORT_BUCKET = os.environ.get("S3_BUCKET_EXPORTS", "exports")
ARTIFACT_BUCKET = os.environ.get("S3_BUCKET", "artifacts")


def log(message: str) -> None:
    print(f"[export] {message}", flush=True)


def human_size(num_bytes: float) -> str:
    """Size in binary (IEC) units: 1 MiB = 1024 KiB.

    The UI computes sizes in base 1024; the log used to write "443.5 MB" in
    base 1000 while the same file showed as "422,98" on screen.
    One definition: binary unit and its label (KiB/MiB/GiB).
    """
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(value) < 1024 or unit == "GiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} GiB"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_checkpoint(spec: dict[str, Any], destination: Path) -> Path:
    prefix = spec["checkpoint"]["s3_prefix"]
    count = download_prefix(prefix, destination, bucket=ARTIFACT_BUCKET)
    log(f"Checkpoint downloaded: {count} files -> {destination}")
    adapter_config = next(destination.rglob("adapter_config.json"), None)
    return adapter_config.parent if adapter_config else destination


def tool_versions(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    versions: dict[str, Any] = {"python": sys.version.split()[0]}
    for module_name in ("torch", "transformers", "peft", "safetensors", "vllm"):
        try:
            module = __import__(module_name)
            versions[module_name] = getattr(module, "__version__", "unknown")
        except Exception:
            continue
    if extra:
        versions.update(extra)
    return versions


def llama_cpp_commit() -> str:
    # The path comes from the environment: `/opt/llama.cpp` in the container,
    # machine-dependent on the host path. The commit record ties the artifact to
    # the llama.cpp version that produced the GGUF.
    path = Path(os.environ.get("LLAMA_CPP_DIR") or "/opt/llama.cpp")
    try:
        return (
            subprocess.run(
                ["git", "-C", str(path), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            ).stdout.strip()
            or "unknown"
        )
    except Exception:
        return "unknown"


def write_license_files(target_dir: Path, spec: dict[str, Any]) -> None:
    """Carry the base model license into the output directory and README (Section 9.3)."""
    base_model = spec.get("base_model") or {}
    license_name = base_model.get("license")
    model_version = spec.get("model_version") or {}
    lines = [
        f"# {model_version.get('name', 'model')} v{model_version.get('version_no', '?')}",
        "",
        f"- Target: `{spec.get('target')}`",
        f"- Source run: `{spec.get('source_run_id')}`",
        f"- Source checkpoint: step {spec.get('checkpoint', {}).get('step')}",
        f"- Base model: `{base_model.get('hf_id') or base_model.get('local_path')}`",
        f"- Base model license: **{license_name or 'UNSPECIFIED'}**",
        "",
    ]
    if license_name:
        lines += [
            "The base model's license terms also apply to these derived weights.",
            f"License source: {base_model.get('license_url') or '-'}",
        ]
    else:
        lines += [
            "> **WARNING:** The base model license is missing. Verify it before distributing.",
        ]
    (target_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (target_dir / "LICENSE_NOTICE.txt").write_text(
        f"Base model: {base_model.get('hf_id') or base_model.get('local_path')}\n"
        f"License: {license_name or 'UNSPECIFIED'}\n"
        f"Source: {base_model.get('license_url') or '-'}\n",
        encoding="utf-8",
    )


# Training state files: needed to resume from a checkpoint but have no place in
# the DELIVERED package. `optimizer.pt` alone can be larger than the weights;
# taking up more than half of an archive downloaded as "adapter only" is
# misleading and needless.
TRAINING_STATE_NAMES = {
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "trainer_state.json",
    "training_args.bin",
}
# Platform-internal metadata: not included in the package sent to the user.
PLATFORM_METADATA_NAMES = {"_manifest.json", "manifest.json"}


def is_deliverable(name: str) -> bool:
    """Should the file go into the delivered export package?"""
    return name not in TRAINING_STATE_NAMES and name not in PLATFORM_METADATA_NAMES


def upload_artifact_dir(
    local_dir: Path, spec: dict[str, Any], name: str, artifact_type: str
) -> dict[str, Any]:
    started = time.time()
    prefix = f"{spec['output_prefix']}/{name}"
    size = upload_directory(local_dir, prefix, bucket=EXPORT_BUCKET)
    manifest = {
        "files": [
            {
                "name": p.relative_to(local_dir).as_posix(),
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            for p in sorted(local_dir.rglob("*"))
            if p.is_file()
        ]
    }
    manifest_path = local_dir / "_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    upload_file(manifest_path, f"{prefix}/_manifest.json", bucket=EXPORT_BUCKET)
    return {
        "name": name,
        "type": artifact_type,
        "s3_key": f"{prefix}/_manifest.json",
        "bucket": EXPORT_BUCKET,
        "size_bytes": size,
        "sha256": sha256_file(manifest_path),
        "duration_seconds": round(time.time() - started, 2),
        "file_count": len(manifest["files"]),
    }


def upload_artifact_file(
    local_file: Path, spec: dict[str, Any], artifact_type: str, extra: dict[str, Any]
) -> dict[str, Any]:
    started = time.time()
    key = f"{spec['output_prefix']}/{local_file.name}"
    upload_file(local_file, key, bucket=EXPORT_BUCKET)
    return {
        "name": local_file.name,
        "type": artifact_type,
        "s3_key": key,
        "bucket": EXPORT_BUCKET,
        "size_bytes": local_file.stat().st_size,
        "sha256": sha256_file(local_file),
        "duration_seconds": round(time.time() - started, 2),
        **extra,
    }


def write_result(
    artifacts: list[dict[str, Any]],
    versions: dict[str, Any],
    spec: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> None:
    """`extra`: target-specific result (GGUF: `quality` - quality measurement, imatrix summary)."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "result.json").write_text(
        json.dumps(
            {
                "artifacts": artifacts,
                "tool_versions": versions,
                "source_run_id": spec.get("source_run_id"),
                "base_model_license": (spec.get("base_model") or {}).get("license"),
                **(extra or {}),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
