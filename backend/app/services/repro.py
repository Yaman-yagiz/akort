"""Reproduction package (Section 6.4).

Information packaged as a single artifact for each TrainingRun:
git commit, pip freeze, resolved config, seed, library versions,
hardware, dataset hashes, duration and VRAM measurements.

The package was rich but gave no VERDICT
----------------------------------------
Measured on a live run: `git.dirty: true` had been recorded and nothing
said "this run cannot be reproduced". `image_ref` was a TAG
(`akort/training-text-classification:1`) - tags move, the same tag can
point to two different images in two runs. And two fields claimed a GPU
at the same time:

    host.gpu_model            : ""             (DECLARATION from settings)
    library_versions.gpu_name : "Apple Metal"  (MEASUREMENT inside the container)

All three problems had the same root: the package collected facts but did
not DRAW a conclusion from them. Someone coming back to a result three
months later and asking "can I reproduce this" had to read the package and
decide on their own.

Now the package has an `environment` block that gives one of three verdicts:
reproducible / best effort / not reproducible. The verdict is JUSTIFIED:
which fact lowered the verdict is written down.
"""

from __future__ import annotations

import json
import platform
import subprocess
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import build_info
from app.core.config import settings
from app.core.logging import get_logger
from app.models.dataset import DatasetVersion
from app.models.model import BaseModelCatalog
from app.models.outputs import Artifact
from app.models.training import TrainingJob, TrainingRun
from app.services import storage

log = get_logger(__name__)


def _git_info() -> dict[str, Any]:
    def _run(args: list[str]) -> str | None:
        try:
            # Fixed git commands that do not come from the user (Section 13.1).
            return (
                subprocess.run(  # noqa: S603
                    args, capture_output=True, text=True, timeout=5, check=False
                ).stdout.strip()
                or None
            )
        except Exception:
            return None

    commit = _run(["git", "rev-parse", "HEAD"])
    if commit is None:
        # No `.git` in the container: the commit is written into the image at build
        # time (core/build_info.py). A worker running on the host reads it from the repo.
        return {**build_info.image_revision(), "branch": None, "source": "image"}
    dirty = _run(["git", "status", "--porcelain"])
    return {
        "commit": commit,
        "dirty": bool(dirty),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "source": "git",
    }


# Reproducibility verdicts.
REPRODUCIBLE = "reproducible"
BEST_EFFORT = "best_effort"
NOT_REPRODUCIBLE = "not_reproducible"


def reconcile_accelerator(*, declared: str | None, versions: dict[str, Any]) -> dict[str, Any]:
    """Reduces the declared and the MEASURED accelerator to a single fact.

    There were two fields and they did not agree. Nowhere was it written which
    one applied - the reader had to guess.

    Rule: MEASUREMENT wins. The declaration is a setting and can be wrong; the
    measurement is the hardware training actually ran on. The declaration is
    not deleted, because the two DIVERGING is information too (for example
    the hardware changed without the setting being updated).
    """
    measured = (versions.get("gpu_name") or "").strip() or None
    declared = (declared or "").strip() or None
    if measured and declared:
        agreement = "match" if measured == declared else "mismatch"
    elif measured:
        agreement = "measured_only"
    elif declared:
        agreement = "declared_only"
    else:
        agreement = "unknown"
    return {
        "declared": declared,
        "measured": measured,
        "kind": versions.get("accelerator"),
        "capability": versions.get("gpu_capability"),
        "cuda": versions.get("cuda"),
        "cudnn": versions.get("cudnn"),
        "agreement": agreement,
        # ONE answer for the reader. If there is a measurement, it is that.
        "effective": measured or declared,
    }


def assess_reproducibility(
    *,
    git: dict[str, Any],
    image: dict[str, Any],
    versions: dict[str, Any],
    dataset: dict[str, Any],
    deterministic: bool,
    is_mock: bool,
    accelerator: dict[str, Any],
) -> dict[str, Any]:
    """Can the run be reproduced: one of three verdicts, with its reasons.

    `blockers` make the verdict `not_reproducible`: without them the run
    cannot be rebuilt. `caveats` lower it to `best_effort`: the run can be
    rebuilt but identical numbers cannot be guaranteed.

    The distinction matters. "Not reproducible" and "may not give identical
    numbers" are not the same thing, and showing both with a single flag
    either worries the user needlessly or leaves them falsely confident.
    """
    blockers: list[str] = []
    caveats: list[str] = []

    if is_mock:
        blockers.append(
            "This is a mock run: no real training happened, and the weights it "
            "produced do not represent a model."
        )
    if not git.get("commit"):
        blockers.append(
            "The git commit could not be determined; it is unknown which state of the "
            "source code ran."
        )
    if git.get("dirty"):
        blockers.append(
            "The working tree was dirty (there were uncommitted changes). The commit "
            "alone does not bring back the code that ran."
        )
    if not dataset.get("content_hash"):
        blockers.append("The dataset has no content hash; the same data cannot be found again.")
    if not versions:
        blockers.append(
            "The container did not report its library versions; it is unknown which "
            "torch/transformers version ran."
        )

    if not image.get("resolved"):
        caveats.append(
            "The image's immutable ID could not be resolved"
            + (f" ({image['reason']})" if image.get("reason") else "")
            + "; only the tag is recorded, and tags can be moved."
        )
    elif not image.get("repo_digest"):
        caveats.append(
            "The image was not pushed to a registry: it has a local ID (image_id) but "
            "cannot be pulled from another machine."
        )
    if image.get("resolved"):
        # The image id pins the image that ran; the tag tells which commit to
        # rebuild the same training code from if the image is deleted.
        if not image.get("revision"):
            caveats.append(
                "The training image has no source commit label "
                f"({build_info.REVISION_LABEL}); if the image is deleted, it is unknown which "
                "code it was built from. Rebuild the images (make build-training)."
            )
        elif image.get("revision_dirty"):
            caveats.append(
                "The training image was built from a dirty working tree; if the image is "
                "deleted, the same code cannot be rebuilt from the commit."
            )
    if not deterministic:
        caveats.append(
            "Deterministic mode was off: the seed is fixed but kernel choices can "
            "change; the numbers may not come out exactly the same."
        )
    if accelerator.get("agreement") == "mismatch":
        caveats.append(
            "The declared hardware and the measured hardware differ "
            f"(declared: {accelerator.get('declared')}, measured: "
            f"{accelerator.get('measured')}); the measurement was used."
        )
    elif accelerator.get("agreement") == "unknown":
        caveats.append(
            "The accelerator could not be determined; it cannot be verified that the run "
            "used the same hardware."
        )
    if not dataset.get("split_hash"):
        caveats.append("Split hash missing; it cannot be verified that the same split was used.")

    if blockers:
        verdict = NOT_REPRODUCIBLE
    elif caveats:
        verdict = BEST_EFFORT
    else:
        verdict = REPRODUCIBLE
    return {
        "verdict": verdict,
        "blockers": blockers,
        "caveats": caveats,
    }


def _host_info() -> dict[str, Any]:
    import psutil

    memory = psutil.virtual_memory()
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": psutil.cpu_count(logical=True),
        "ram_total_mb": int(memory.total / (1024 * 1024)),
        # DECLARATION: comes from settings, may be empty. The measured value is
        # under `environment.accelerator.measured`; `environment.accelerator.effective`
        # tells which one applies.
        "gpu_model_declared": settings.gpu_name or None,
        "gpu_vram_total_mb": settings.gpu_vram_total_mb,
    }


async def build_repro_package(
    session: AsyncSession,
    *,
    run: TrainingRun,
    job: TrainingJob,
    container_versions: dict[str, Any] | None = None,
    pip_freeze: str | None = None,
    image_fingerprint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Computes repro info, writes it to MinIO and stores it in `repro_json`."""
    dataset_version: DatasetVersion | None = None
    if job.dataset_version_id:
        dataset_version = (
            await session.execute(
                select(DatasetVersion).where(DatasetVersion.id == job.dataset_version_id)
            )
        ).scalar_one_or_none()

    base_model: BaseModelCatalog | None = None
    if job.base_model_id:
        base_model = (
            await session.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.id == job.base_model_id)
            )
        ).scalar_one_or_none()

    versions = container_versions or {}
    image_ref = versions.get("image_ref")
    image = dict(image_fingerprint or {"ref": image_ref, "resolved": False, "reason": "sorulmadi"})
    git = _git_info()
    dataset_block = {
        "version_id": str(job.dataset_version_id) if job.dataset_version_id else None,
        "content_hash": dataset_version.content_hash if dataset_version else None,
        "split_hash": dataset_version.split_hash if dataset_version else None,
        "row_count": dataset_version.row_count if dataset_version else None,
    }
    accelerator = reconcile_accelerator(declared=settings.gpu_name, versions=versions)
    deterministic = bool((job.config_json or {}).get("deterministic", False))

    repro: dict[str, Any] = {
        "run_id": str(run.id),
        "job_id": str(job.id),
        "template": {"key": job.template_key, "version": job.template_version},
        "git": git,
        "image_ref": image_ref,
        # The environment identity gathered in ONE place, and the reproducibility verdict.
        "environment": {
            "image": image,
            "accelerator": accelerator,
            "model_ref": versions.get("model_ref"),
            "reproducibility": assess_reproducibility(
                git=git,
                image=image,
                versions=versions,
                dataset=dataset_block,
                deterministic=deterministic,
                is_mock=bool(run.is_mock),
                accelerator=accelerator,
            ),
        },
        "config": job.config_json,
        "seed": run.seed,
        "deterministic": deterministic,
        "library_versions": versions,
        "host": _host_info(),
        "dataset": dataset_block,
        "base_model": {
            "key": base_model.key if base_model else None,
            "hf_id": base_model.hf_id if base_model else None,
            "license": base_model.license if base_model else None,
        },
        "measurements": {
            "duration_seconds": run.duration_seconds,
            "peak_vram_mb": run.peak_vram_mb,
            "peak_host_ram_mb": run.peak_host_ram_mb,
            "avg_gpu_utilization": run.avg_gpu_utilization,
            "total_steps": run.total_steps,
            "final_metrics": run.final_metrics_json,
        },
        "mlflow_run_id": run.mlflow_run_id,
        "is_mock": run.is_mock,
    }

    prefix = f"runs/{run.id}/repro"
    payload = json.dumps(repro, indent=2, ensure_ascii=False, default=str).encode()
    digest = await storage.put_bytes(
        settings.s3_bucket_artifacts,
        f"{prefix}/repro.json",
        payload,
        content_type="application/json",
    )
    if pip_freeze:
        await storage.put_bytes(
            settings.s3_bucket_artifacts,
            f"{prefix}/pip-freeze.txt",
            pip_freeze.encode(),
            content_type="text/plain",
        )
    await storage.put_bytes(
        settings.s3_bucket_artifacts,
        f"{prefix}/config.json",
        json.dumps(job.config_json, indent=2, ensure_ascii=False).encode(),
        content_type="application/json",
    )

    run.repro_json = repro
    existing = (
        await session.execute(
            select(Artifact).where(Artifact.run_id == run.id, Artifact.type == "repro")
        )
    ).scalar_one_or_none()
    if existing is None:
        session.add(
            Artifact(
                run_id=run.id,
                type="repro",
                name="Reproducibility package",
                s3_key=f"{prefix}/repro.json",
                bucket=settings.s3_bucket_artifacts,
                size_bytes=len(payload),
                sha256=digest,
                content_type="application/json",
                metadata_json={"files": ["repro.json", "config.json", "pip-freeze.txt"]},
            )
        )
    await session.flush()
    log.info("repro.package_written", run_id=str(run.id))
    return repro
