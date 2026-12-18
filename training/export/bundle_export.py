"""Packaged model archive: the one output that works for EVERY template (B13).

Five of the six existing targets required either a LoRA adapter or a causal
LM. Only publishing to the Hub was left - so there was NO WAY to get a BERT
classifier, ViT, Whisper or tabular model on the internal network as a
package. Eight of the twelve templates were affected.

The weights were not "locked in": they could be downloaded one by one from the
Files tab (12 files in one run). What was missing was ONE deliverable package -
carrying the hashes, license, metrics and how to load it, together.

This target needs no GPU, no adapter, no architecture: the input is a
checkpoint directory.
"""

from __future__ import annotations

import json
import zipfile
from typing import Any

from export.common import (
    OUTPUT_DIR,
    fetch_checkpoint,
    human_size,
    is_deliverable,
    log,
    sha256_file,
    tool_versions,
    upload_artifact_file,
    write_license_files,
    write_result,
)

# How to load the model, per task type. The user must know what to do when
# they open the package; "the files are here" is not enough.
LOADER_HINT = {
    "text-classification": "AutoModelForSequenceClassification",
    "token-classification": "AutoModelForTokenClassification",
    "image-classification": "AutoModelForImageClassification",
    "audio-classification": "AutoModelForAudioClassification",
    "asr": "AutoModelForSpeechSeq2Seq",
    "embedding": "SentenceTransformer",
    "rerank": "CrossEncoder",
    "llm-sft": "AutoModelForCausalLM",
    "llm-preference": "AutoModelForCausalLM",
    "llm-pretrain": "AutoModelForCausalLM",
}


def loader_for(task_type: str | None) -> str | None:
    return LOADER_HINT.get(str(task_type or ""))


def usage_markdown(spec: dict[str, Any]) -> str:
    version = spec.get("model_version") or {}
    task_type = version.get("task_type")
    loader = loader_for(task_type)
    lines = [
        "",
        "## Usage",
        "",
        "Extract the archive; the `model/` directory loads directly with `from_pretrained`.",
        "",
    ]
    if loader == "SentenceTransformer":
        lines += [
            "```python",
            "from sentence_transformers import SentenceTransformer",
            'model = SentenceTransformer("model")',
            "```",
        ]
    elif loader == "CrossEncoder":
        lines += [
            "```python",
            "from sentence_transformers import CrossEncoder",
            'model = CrossEncoder("model")',
            "```",
        ]
    elif loader:
        lines += [
            "```python",
            f"from transformers import {loader}, AutoTokenizer",
            f'model = {loader}.from_pretrained("model")',
            'tokenizer = AutoTokenizer.from_pretrained("model")',
            "```",
        ]
    else:
        # Unknown task type: writing a made-up loader name is worse than
        # writing none.
        lines += [
            "> No standard loader class is defined for this task type",
            f"> (`{task_type or 'unknown'}`). See the `architectures` field",
            "> in `model/config.json`.",
        ]
    lines += [
        "",
        "## Contents",
        "",
        "- `model/` — weights and configuration",
        "- `MANIFEST.json` — size and sha256 of every file",
        "- `metrics.json` — final metrics of the run",
        "- `training_config.json` — the configuration that produced the training",
        "- `LICENSE_NOTICE.txt` — base model license",
        "",
    ]
    return "\n".join(lines)


def run(spec: dict[str, Any]) -> None:
    workspace = OUTPUT_DIR.parent
    staging = workspace / "bundle"
    model_dir = staging / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    downloaded = fetch_checkpoint(spec, workspace / "input" / "checkpoint")

    # Training state files (optimizer.pt, scheduler.pt...) are left out of the
    # package: they are needed to resume from a checkpoint but have no place in
    # the DELIVERED package, and can be larger than the weights.
    copied = 0
    skipped = 0
    for path in sorted(downloaded.rglob("*")):
        if not path.is_file():
            continue
        if not is_deliverable(path.name):
            skipped += 1
            continue
        relative = path.relative_to(downloaded)
        destination = model_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
        copied += 1
    log(f"Files packaged: {copied} (training state skipped: {skipped})")

    if copied == 0:
        raise RuntimeError(
            "No files to package in the checkpoint. The weights may have been deleted "
            "(retention policy) or the checkpoint was written empty."
        )

    write_license_files(staging, spec)
    (staging / "README.md").write_text(
        (staging / "README.md").read_text(encoding="utf-8") + usage_markdown(spec),
        encoding="utf-8",
    )
    (staging / "metrics.json").write_text(
        json.dumps(spec.get("metrics") or {}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (staging / "training_config.json").write_text(
        json.dumps(spec.get("training_config") or {}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    card = spec.get("model_card")
    if card:
        (staging / "MODEL_CARD.md").write_text(str(card), encoding="utf-8")

    manifest = {
        "model_version": spec.get("model_version"),
        "source_run_id": spec.get("source_run_id"),
        "checkpoint_step": (spec.get("checkpoint") or {}).get("step"),
        "files": [
            {
                "name": p.relative_to(staging).as_posix(),
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            for p in sorted(staging.rglob("*"))
            if p.is_file()
        ],
    }
    (staging / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    version = spec.get("model_version") or {}
    safe = str(version.get("name", "model")).replace("/", "-").replace(" ", "-")
    archive = OUTPUT_DIR / f"{safe}-v{version.get('version_no', 0)}.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    # Weight files do not compress anyway; DEFLATE spends time on them for no
    # gain. Text files are small. STORED saves minutes on large models.
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as bundle:
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(staging).as_posix())
    log(f"Archive created: {archive.name} ({human_size(archive.stat().st_size)})")

    artifact = upload_artifact_file(
        archive,
        spec,
        "bundle",
        {"file_count": len(manifest["files"]), "format": "zip"},
    )
    write_result([artifact], tool_versions(), spec)
