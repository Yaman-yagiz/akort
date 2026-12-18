"""Publishing to the Hugging Face Hub (`huggingface-hub` target).

This container **computes nothing**: it takes the weights and model card the
platform already produced and uploads them to the Hub. Producing new weights
is the job of the merge/gguf exports.

Security notes:

- The token comes from an environment variable (`HF_TOKEN`); it is NOT
  written to config.json and never ends up in a log line.
- The repo id was validated in the platform (`app.services.hub_publish`);
  its format is checked a second time here, because this container is the
  only export target that leaves the network.
- The file list is printed before upload. The user sees what will leave
  before the job ends.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, "/app")

from common.reporter import OUTPUT_DIR, download_prefix

from export.common import (
    EXPORT_BUCKET,
    PLATFORM_METADATA_NAMES,
    TRAINING_STATE_NAMES,
    fetch_checkpoint,
    human_size,
    log,
    sha256_file,
    tool_versions,
    write_license_files,
    write_result,
)

REPO_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")

# Files that will NOT be uploaded to the repo. The list is defined in one place,
# export/common.py: the adapter package and the HF repo must apply the same rule.
SKIP_NAMES = TRAINING_STATE_NAMES | PLATFORM_METADATA_NAMES
SKIP_SUFFIXES = {".lock", ".tmp"}


def _staging_from_source(spec: dict[str, Any]) -> Path:
    """Gather the files to upload into a single directory."""
    config = spec.get("config") or {}
    source = str(config.get("source", "adapter"))
    staging = OUTPUT_DIR / "hub"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    if source == "adapter":
        # Adapter weights come directly from the checkpoint.
        adapter_dir = fetch_checkpoint(spec, OUTPUT_DIR / "checkpoint")
        for path in sorted(adapter_dir.rglob("*")):
            if not path.is_file():
                continue
            if path.name in SKIP_NAMES or path.suffix in SKIP_SUFFIXES:
                continue
            destination = staging / path.relative_to(adapter_dir)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        if not (staging / "adapter_config.json").exists():
            raise RuntimeError(
                "No adapter_config.json in the checkpoint; this is not a LoRA run. "
                "To publish a full model, run the 'merged-safetensors' export first."
            )
    else:
        # merged / gguf: the output of a previously completed export is downloaded.
        prefix = spec.get("source_prefix")
        if not prefix:
            raise RuntimeError(f"No export prefix (source_prefix) given for source '{source}'.")
        count = download_prefix(prefix, staging, bucket=EXPORT_BUCKET)
        if count == 0:
            raise RuntimeError(f"Source export is empty: {prefix}")
        for path in list(staging.rglob("*")):
            if path.is_file() and (path.name in SKIP_NAMES or path.suffix in SKIP_SUFFIXES):
                path.unlink()
        log(f"Source export downloaded: {count} files ({source})")

    write_license_files(staging, spec)
    return staging


def _write_model_card(staging: Path, spec: dict[str, Any]) -> None:
    card = spec.get("model_card")
    if not card:
        raise RuntimeError(
            "Could not generate the model card. Publishing stopped because the license "
            "and restrictions must travel with the weights."
        )
    (staging / "README.md").write_text(card, encoding="utf-8")


def _describe(staging: Path) -> list[dict[str, Any]]:
    files = []
    for path in sorted(staging.rglob("*")):
        if not path.is_file():
            continue
        files.append(
            {
                "name": path.relative_to(staging).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return files


# Files below this size go into the commit from memory (the Hub does not put them in
# LFS; the content is read at commit time). Larger ones are pre-uploaded one by one
# and deleted from disk.
SMALL_FILE_BYTES = 10 * 1024 * 1024

# In a long publication (9B series: ~70 GB, hours) a single network drop failed the
# whole job (live 2026-12-17: RemoteDisconnected during a Xet token refresh).
# Pre-upload and commit wait and retry; since Xet skips the chunks already sent,
# a retry continues where it left off.
RETRY_WAITS_SECONDS = (15, 30, 60, 120, 240)
# 4xx responses (permission, quota, invalid request) are not fixed by retrying.
_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
# Programming errors are not network errors.
_NOT_RETRYABLE = (TypeError, ValueError, KeyError, AttributeError, NotImplementedError)


def _retryable(exc: BaseException) -> bool:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return status in _RETRYABLE_STATUS
    return not isinstance(exc, _NOT_RETRYABLE)


def _with_retries(what: str, call: Any) -> Any:
    """`call()` is retried on a network error at RETRY_WAITS_SECONDS intervals."""
    for attempt, wait in enumerate((*RETRY_WAITS_SECONDS, None), start=1):
        try:
            return call()
        except Exception as exc:
            if wait is None or not _retryable(exc):
                raise
            detail = str(exc).splitlines()[0][:160] if str(exc) else ""
            log(
                f"  network error ({what}): {type(exc).__name__}: {detail}; "
                f"retrying in {wait} s ({attempt}/{len(RETRY_WAITS_SECONDS)})"
            )
            time.sleep(wait)
    raise AssertionError("unreachable")


def _stream_publish(
    api: Any,
    spec: dict[str, Any],
    *,
    repo_id: str,
    commit_message: str,
    create_pr: bool,
) -> tuple[Any, list[dict[str, Any]]]:
    """Downloads the source files one by one, pre-uploads them to the Hub and deletes
    them; makes a single commit.

    If a GGUF series produced from a base model (9B: ~70 GB) were first downloaded
    to the workspace in full, the disk would fill by a second copy.
    """
    from common.reporter import s3_client
    from huggingface_hub import CommitOperationAdd

    staging = OUTPUT_DIR / "hub"
    staging.mkdir(parents=True, exist_ok=True)
    client = s3_client()
    operations: list[Any] = []
    files: list[dict[str, Any]] = []
    for item in spec["source_files"]:
        name = str(item["name"])
        if name in SKIP_NAMES or Path(name).suffix in SKIP_SUFFIXES or "/" in name:
            continue
        local = staging / name
        client.download_file(EXPORT_BUCKET, item["s3_key"], str(local))
        size = local.stat().st_size
        digest = sha256_file(local)
        if item.get("sha256") and item["sha256"] != digest:
            raise RuntimeError(f"Checksum mismatch, publishing stopped: {name}")
        if size < SMALL_FILE_BYTES:
            operation = CommitOperationAdd(path_in_repo=name, path_or_fileobj=local.read_bytes())
        else:
            operation = CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(local))
            _with_retries(
                name,
                lambda op=operation: api.preupload_lfs_files(
                    repo_id, additions=[op], create_pr=create_pr
                ),
            )
        local.unlink()
        operations.append(operation)
        files.append({"name": name, "size_bytes": size, "sha256": digest})
        log(f"  uploaded: {name} ({human_size(size)})")

    card = spec.get("model_card")
    if not card:
        raise RuntimeError(
            "No model card; the license and restrictions must travel with the weights."
        )
    sums = "".join(f"{f['sha256']}  {f['name']}\n" for f in files)
    for name, body in (("README.md", card), ("SHA256SUMS", sums)):
        data = body.encode("utf-8")
        operations.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=data))
        files.append({"name": name, "size_bytes": len(data), "sha256": None})
    commit = _with_retries(
        "commit",
        lambda: api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=operations,
            commit_message=commit_message,
            create_pr=create_pr,
        ),
    )
    return commit, files


def run(spec: dict[str, Any]) -> None:
    config = spec.get("config") or {}
    repo_id = str(config.get("repo_id", "")).strip()
    if not REPO_ID_PATTERN.match(repo_id):
        raise RuntimeError(f"Invalid repository id: {repo_id!r}")

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN is not set. Enter a Hugging Face token with write access "
            "under Settings > Credentials."
        )

    private = bool(config.get("private", True))
    create_pr = bool(config.get("create_pr", False))
    commit_message = str(config.get("commit_message") or "Upload from Akort")

    if spec.get("source_files"):
        _run_streamed(spec, repo_id, token, private, create_pr, commit_message)
        return

    staging = _staging_from_source(spec)
    _write_model_card(staging, spec)
    files = _describe(staging)
    total_bytes = sum(item["size_bytes"] for item in files)

    log(f"Repository: {repo_id} ({'private' if private else 'PUBLIC'})")
    log(f"Uploading {len(files)} files, {human_size(total_bytes)} in total:")
    for item in files:
        log(f"  {item['name']}  ({human_size(item['size_bytes'])})")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    started = time.time()

    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    log(f"Repository ready: {repo_id}")

    commit = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(staging),
        commit_message=commit_message,
        create_pr=create_pr,
    )
    duration = round(time.time() - started, 2)

    commit_url = getattr(commit, "commit_url", None) or str(commit)
    pr_url = getattr(commit, "pr_url", None)
    log(f"Uploaded: {commit_url}")
    if pr_url:
        log(f"Pull request: {pr_url}")

    artifact = {
        "name": "huggingface-hub",
        "type": "hub-publication",
        # Files uploaded to the Hub are not copied to MinIO; the artifact record
        # documents where the publication went.
        "s3_key": None,
        "bucket": None,
        "size_bytes": total_bytes,
        "sha256": None,
        "duration_seconds": duration,
        "file_count": len(files),
        "repo_id": repo_id,
        "repo_url": f"https://huggingface.co/{repo_id}",
        "commit_url": commit_url,
        "pr_url": pr_url,
        "private": private,
        "source": str(config.get("source", "adapter")),
        "files": files,
    }

    import huggingface_hub

    versions = tool_versions({"huggingface_hub": huggingface_hub.__version__})
    write_result([artifact], versions, spec)


def _run_streamed(
    spec: dict[str, Any],
    repo_id: str,
    token: str,
    private: bool,
    create_pr: bool,
    commit_message: str,
) -> None:
    """Publishes a GGUF series produced from a base model (files are streamed one by one)."""
    config = spec.get("config") or {}
    total = sum(int(item.get("size_bytes") or 0) for item in spec["source_files"])
    log(f"Repository: {repo_id} ({'private' if private else 'PUBLIC'})")
    count = len(spec["source_files"])
    log(f"Uploading {count} files + README.md + SHA256SUMS, ~{human_size(total)} in total")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    started = time.time()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    commit, files = _stream_publish(
        api, spec, repo_id=repo_id, commit_message=commit_message, create_pr=create_pr
    )
    gated = bool(config.get("gated")) and not private
    if gated:
        # Whoever downloads accepts the terms (the license and restrictions in the model card).
        api.update_repo_settings(repo_id=repo_id, gated="auto")
    commit_url = getattr(commit, "commit_url", None) or str(commit)
    pr_url = getattr(commit, "pr_url", None)
    log(f"Uploaded: {commit_url}")

    artifact = {
        "name": "huggingface-hub",
        "type": "hub-publication",
        "s3_key": None,
        "bucket": None,
        "size_bytes": sum(f["size_bytes"] for f in files),
        "sha256": None,
        "duration_seconds": round(time.time() - started, 2),
        "file_count": len(files),
        "repo_id": repo_id,
        "repo_url": f"https://huggingface.co/{repo_id}",
        "commit_url": commit_url,
        "pr_url": pr_url,
        "private": private,
        "gated": gated,
        "source": "gguf",
        "files": files,
    }

    import huggingface_hub

    write_result([artifact], tool_versions({"huggingface_hub": huggingface_hub.__version__}), spec)
