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

import json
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


# What has to match for two parts of a series to share one quality report: the
# reference type and the exact evaluation and calibration text and chunk settings.
QUALITY_IDENTITY = {
    "reference": ("type",),
    "evaluation": ("sha256", "chunks", "context"),
    "imatrix": ("sha256", "chunks", "context"),
}
CHECKSUMS_NAME = "SHA256SUMS"


def merge_quality(existing: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """The repository's quality report plus this part's rows.

    The rows are only comparable if every part was measured against the same reference
    on the same text; a part that was not is refused rather than mixed in.
    """
    for section, keys in QUALITY_IDENTITY.items():
        old, current = existing.get(section), new.get(section)
        if (old is None) != (current is None) or (
            old is not None and any(old.get(k) != current.get(k) for k in keys)
        ):
            raise RuntimeError(
                f"This part's {section} settings differ from the series already in the "
                "repository, so its measurements cannot be compared with the others. Build "
                "the part with the same settings, or publish it to a new repository."
            )
    old_revision = (existing.get("source") or {}).get("revision")
    new_revision = (new.get("source") or {}).get("revision")
    if old_revision and new_revision and old_revision != new_revision:
        raise RuntimeError(
            f"This part was converted from revision {new_revision} of the original model, "
            f"the repository holds files from revision {old_revision}. Publish it to a new "
            "repository."
        )
    rows = {**(existing.get("quantizations") or {}), **(new.get("quantizations") or {})}
    merged = {**existing, "quantizations": rows}
    comparisons = {**(existing.get("comparisons") or {}), **(new.get("comparisons") or {})}
    if comparisons:
        merged["comparisons"] = comparisons
    # Same reference and text in every part (checked above): the first check stands.
    if "reference_check" in new:
        merged.setdefault("reference_check", new["reference_check"])
    return merged


def parse_checksums(text: str) -> dict[str, str]:
    """`<sha256>  <name>` lines (sha256sum format) as {name: sha256}."""
    sums: dict[str, str] = {}
    for line in text.splitlines():
        digest, _, name = line.strip().partition("  ")
        if digest and name:
            sums[name] = digest
    return sums


def _repo_text(api: Any, repo_id: str, name: str, existing: set[str]) -> str | None:
    """A small text file from the repository, or None if it is not there."""
    if name not in existing:
        return None
    target = OUTPUT_DIR / "hub-existing"
    target.mkdir(parents=True, exist_ok=True)
    path = _with_retries(
        name,
        lambda: api.hf_hub_download(
            repo_id=repo_id, filename=name, repo_type="model", local_dir=str(target)
        ),
    )
    return Path(path).read_text(encoding="utf-8")


def _existing_series(api: Any, repo_id: str) -> tuple[set[str], dict[str, str]]:
    """Files already in the repository and their checksums (empty for a new repository)."""
    if not _with_retries("repository check", lambda: api.repo_exists(repo_id, repo_type="model")):
        return set(), {}
    existing = set(_with_retries("file list", lambda: api.list_repo_files(repo_id)))
    sums_text = _repo_text(api, repo_id, CHECKSUMS_NAME, existing)
    log(f"Adding to the existing repository: {len(existing)} files already there")
    return existing, parse_checksums(sums_text or "")


def _stream_publish(
    api: Any,
    spec: dict[str, Any],
    *,
    repo_id: str,
    commit_message: str,
    create_pr: bool,
    append: bool = False,
) -> tuple[Any, list[dict[str, Any]]]:
    """Downloads the source files one by one, pre-uploads them to the Hub and deletes
    them; makes a single commit.

    If a GGUF series produced from a base model (9B: ~70 GB) were first downloaded
    to the workspace in full, the disk would fill by a second copy.

    `append` (a series built in parts): the files are added to what the repository
    already holds; `SHA256SUMS` keeps the earlier entries and the quality report is
    merged (`merge_quality`, checked before any large file is uploaded).
    """
    from common.reporter import s3_client
    from huggingface_hub import CommitOperationAdd

    staging = OUTPUT_DIR / "hub"
    staging.mkdir(parents=True, exist_ok=True)
    client = s3_client()
    existing, sums = _existing_series(api, repo_id) if append else (set(), {})
    items = [
        item
        for item in spec["source_files"]
        if not (
            str(item["name"]) in SKIP_NAMES
            or Path(str(item["name"])).suffix in SKIP_SUFFIXES
            or "/" in str(item["name"])
        )
    ]
    # The quality report is small and decides whether this part fits the series:
    # it is handled first, so a mismatch stops the publish before the large files.
    items.sort(key=lambda item: item.get("type") != "quality-report")
    operations: list[Any] = []
    files: list[dict[str, Any]] = []
    for item in items:
        name = str(item["name"])
        local = staging / name
        client.download_file(EXPORT_BUCKET, item["s3_key"], str(local))
        size = local.stat().st_size
        digest = sha256_file(local)
        if item.get("sha256") and item["sha256"] != digest:
            raise RuntimeError(f"Checksum mismatch, publishing stopped: {name}")
        if append and item.get("type") == "quality-report":
            current = _repo_text(api, repo_id, name, existing)
            if current is not None:
                merged = merge_quality(json.loads(current), json.loads(local.read_text("utf-8")))
                local.write_text(json.dumps(merged, indent=2, ensure_ascii=False), "utf-8")
                size, digest = local.stat().st_size, sha256_file(local)
                log(f"  quality report merged: {len(merged['quantizations'])} types in total")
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
    sums.update({f["name"]: f["sha256"] for f in files})
    sums.pop("README.md", None)
    sums.pop(CHECKSUMS_NAME, None)
    body_sums = "".join(f"{digest}  {name}\n" for name, digest in sums.items())
    for name, body in (("README.md", card), (CHECKSUMS_NAME, body_sums)):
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


def _open_as_asked(api: Any, repo_id: str, *, private: bool, gated: bool) -> None:
    """Sets the gate, then the visibility, before any file is uploaded.

    Opening the repository first means its files count against public storage, not
    the account's private storage limit: a series built privately in parts can
    outgrow that limit and could otherwise never be opened by its last part. The gate
    is set before the visibility, so a public, gated repository is never public
    without its gate while files arrive.
    """
    if gated:
        _with_retries(
            "repository gate", lambda: api.update_repo_settings(repo_id=repo_id, gated="auto")
        )
    _with_retries(
        "repository visibility", lambda: api.update_repo_settings(repo_id=repo_id, private=private)
    )


def _private_storage_full(exc: BaseException) -> bool:
    return "storage limit" in str(exc).lower()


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
    append = bool(config.get("append"))
    log(f"Repository: {repo_id} ({'private' if private else 'PUBLIC'})")
    count = len(spec["source_files"])
    log(f"Uploading {count} files + README.md + SHA256SUMS, ~{human_size(total)} in total")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    started = time.time()
    if not append or not _with_retries(
        "repository check", lambda: api.repo_exists(repo_id, repo_type="model")
    ):
        # A new repository starts private; `_open_as_asked` gates it before opening it.
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    gated = bool(config.get("gated")) and not private
    # The repository's visibility follows this publish: `create_repo(exist_ok=True)`
    # leaves an existing repository as it was, so a series built privately in parts
    # would otherwise never open. Whoever downloads a gated repository accepts the
    # terms (the license and restrictions in the model card).
    _open_as_asked(api, repo_id, private=private, gated=gated)
    try:
        commit, files = _stream_publish(
            api,
            spec,
            repo_id=repo_id,
            commit_message=commit_message,
            create_pr=create_pr,
            append=append,
        )
    except Exception as exc:
        if private and _private_storage_full(exc):
            raise RuntimeError(
                "The Hugging Face account's private storage is full. Publish the "
                "repository as public (with the access gate if its license needs one), "
                "or free or extend the account's private storage."
            ) from exc
        raise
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
