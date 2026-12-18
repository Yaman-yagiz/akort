"""Unsloth backend: end to end on an NVIDIA machine, with REAL training.

Requirement: a node with CUDA and the Unsloth images (`make build-training-unsloth`).
If the requirement is not met the module is SKIPPED and the reason is taken from
the preflight's `training_backend` decision (e.g. `unsloth_provider` - macOS host
worker, `unsloth_image_missing` - image not built).

What is checked:

  - the job runs with Unsloth and proves it (versions.json: training_backend,
    unsloth, unsloth_zoo; the job record; badge);
  - the catalog model is not redirected to ANOTHER repo (the adapter's
    `base_model_name_or_path` is the catalog model);
  - the loss falls and stays in the same band as a Hugging Face run of the same
    config (speed and peak memory are written to PERF, never made up);
  - the adapter Unsloth saved is merged by the standard export images;
  - preference (ORPO) and continued training run with Unsloth; ORPO starts from
    the weights of the earlier SFT version (the init_from_weights path);
  - `auto` picks Unsloth on this node.

Run (NVIDIA machine, stack up):
    cd backend && .venv/bin/python -m pytest tests_live/test_live_unsloth.py -q
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

import pytest

from .conftest import Api
from .test_live_training import (
    DEMO,
    QWEN_SMALL,
    follow_job,
    guard_disk,
    make_dataset,
    metric_series,
    read_jsonl,
    robust_get,
    s3_client,
    s3_prefix_objects,
    start_job,
    wait_post_processing,
    wait_version_ready,
)

PERF: dict[str, Any] = {}
PERF_PATH = os.environ.get("AKORT_UNSLOTH_PERF_OUT")
SHARED: dict[str, Any] = {}


def _dump_perf() -> None:
    if PERF_PATH:
        Path(PERF_PATH).write_text(json.dumps(PERF, indent=2, default=str), encoding="utf-8")


def qlora_config(**overrides: Any) -> dict[str, Any]:
    """NVIDIA QLoRA: 4-bit NF4 + paged optimizer; Unsloth's fast path (dropout 0)."""
    config = {
        "training_backend": "unsloth",
        "quantization": "4bit-nf4",
        "optim": "paged_adamw_8bit",
        "max_seq_length": 256,
        "per_device_batch_size": 2,
        "gradient_accumulation_steps": 1,
        "max_steps": 20,
        "learning_rate": 2e-4,
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.0,
        "target_modules_preset": "attention+mlp",
        "gradient_checkpointing": True,
        "eval_every_n_steps": 10,
        "save_every_n_steps": 10,
        "logging_every_n_steps": 1,
        "warmup_ratio": 0.0,
        "seed": 42,
        "retention": {"keep_best_n": 1, "keep_last_n": 1},
    }
    config.update(overrides)
    return config


@pytest.fixture(scope="module")
def project(qa_project: Any) -> dict[str, Any]:
    return qa_project("unsloth")


@pytest.fixture(scope="module")
def model(researcher: Api) -> dict[str, Any]:
    body = researcher.ok(researcher.get("/v1/base-models", params={"limit": 200}))
    for item in body["items"]:
        if item["hf_id"] == QWEN_SMALL:
            return item
    pytest.skip(f"{QWEN_SMALL} not in the catalog")


@pytest.fixture(scope="module")
def datasets(researcher: Api, project: dict[str, Any]) -> dict[str, dict[str, Any]]:
    specs = {
        "sft": ("llm-sft", "instruction", "cyber_sft_instruction.jsonl", 80),
        "pref": ("llm-preference", "preference", "soc_preference.jsonl", 40),
        "raw": ("llm-pretrain", "raw-text", "security_corpus_raw_text.jsonl", 60),
    }
    out: dict[str, dict[str, Any]] = {}
    suffix = uuid.uuid4().hex[:5]
    for key, (task, fmt, filename, rows) in specs.items():
        out[key] = make_dataset(
            researcher,
            project["id"],
            name=f"qa-unsloth-{key}-{suffix}",
            modality="text",
            task_type=task,
            dataset_format=fmt,
            rows=read_jsonl(DEMO / filename, rows),
        )
    for item in out.values():
        item["version"] = wait_version_ready(researcher, item["version_id"])
    return out


@pytest.fixture(scope="module")
def fingerprint(researcher: Api, datasets: dict[str, Any], model: dict[str, Any]) -> str:
    preview = researcher.ok(
        researcher.post(
            "/v1/training/tokenization-preview",
            json={
                "template_key": "llm-sft-lora",
                "config": qlora_config(),
                "dataset_version_id": datasets["sft"]["version_id"],
                "base_model_id": model["id"],
                "sample_count": 2,
            },
        )
    )
    return str(preview["fingerprint"])


@pytest.fixture(scope="module", autouse=True)
def unsloth_ready(
    researcher: Api, project: dict[str, Any], model: dict[str, Any]
) -> dict[str, Any]:
    """Can Unsloth run on this node; if not, skip WITH THE REASON and without creating data.

    The decision does not depend on the dataset (node, image, quantization, architecture);
    without a dataset the preflight says `dataset_required` but still returns the decision.
    """
    result = researcher.ok(
        researcher.post(
            "/v1/training/preflight",
            json={
                "project_id": project["id"],
                "template_key": "llm-sft-lora",
                "config": qlora_config(),
                "base_model_id": model["id"],
            },
        )
    )
    decision = result.get("training_backend") or {}
    if decision.get("backend") != "unsloth":
        codes = decision.get("reasons") or [
            issue["code"] for issue in result["issues"] if issue["severity"] == "error"
        ]
        pytest.skip(f"Unsloth cannot run on this node: {codes}")
    PERF["node"] = result.get("hardware")
    return decision


def _adapter_base(prefix: str) -> str | None:
    client = s3_client()
    for item in s3_prefix_objects(prefix):
        if item["Key"].endswith("adapter_config.json"):
            from app.core.config import settings

            body = client.get_object(Bucket=settings.s3_bucket_artifacts, Key=item["Key"])
            return json.loads(body["Body"].read()).get("base_model_name_or_path")
    return None


def _run(
    researcher: Api,
    *,
    project: dict[str, Any],
    template_key: str,
    config: dict[str, Any],
    dataset_version_id: str,
    base_model_id: str,
    name: str,
    **extra: Any,
) -> dict[str, Any]:
    job = start_job(
        researcher,
        project_id=project["id"],
        name=f"qa-unsloth-{name}-{uuid.uuid4().hex[:4]}",
        template_key=template_key,
        config=config,
        dataset_version_id=dataset_version_id,
        base_model_id=base_model_id,
        **extra,
    )
    final = follow_job(researcher, job["id"], with_sse=False)["job"]
    wait_post_processing(researcher, final)
    return {"created": job, "job": robust_get(researcher, f"/v1/training/jobs/{job['id']}")}


def _preview(
    researcher: Api,
    template_key: str,
    config: dict[str, Any],
    dataset_version_id: str,
    model_id: str,
) -> str:
    """SFT, ORPO and continued training need a preview to queue (tokenization_preview_required)."""
    preview = researcher.ok(
        researcher.post(
            "/v1/training/tokenization-preview",
            json={
                "template_key": template_key,
                "config": config,
                "dataset_version_id": dataset_version_id,
                "base_model_id": model_id,
                "sample_count": 1,
            },
        )
    )
    return str(preview["fingerprint"])


def _loss(researcher: Api, run_id: str) -> list[float]:
    return [point["value"] for point in metric_series(researcher, run_id).get("train/loss", [])]


def _perf(name: str, job: dict[str, Any]) -> None:
    run = job.get("run") or {}
    PERF[name] = {
        "backend": job.get("training_backend"),
        "peak_vram_mb": run.get("peak_vram_mb"),
        "duration_seconds": run.get("duration_seconds"),
        "steps_per_sec": (run.get("throughput_json") or {}).get("steps_per_sec"),
        "final_loss": (run.get("final_metrics_json") or {}).get("train/train_loss"),
    }
    _dump_perf()


# --- SFT (QLoRA) --------------------------------------------------------------------


def test_unsloth_sft_qlora_trains_and_is_evidenced(
    researcher: Api,
    project: dict[str, Any],
    datasets: dict[str, Any],
    model: dict[str, Any],
    fingerprint: str,
) -> None:
    guard_disk(researcher, footprint_mb=400)
    result = _run(
        researcher,
        project=project,
        template_key="llm-sft-lora",
        config=qlora_config(),
        dataset_version_id=datasets["sft"]["version_id"],
        base_model_id=model["id"],
        name="sft",
        tokenization_preview_fingerprint=fingerprint,
        fine_tuned_model_name="qa-unsloth-sft",
    )
    assert result["created"]["training_backend"] == "unsloth"
    job = result["job"]
    assert job["status"] == "completed", job.get("error_message")
    run_id = job["run"]["id"]

    evidence = researcher.ok(researcher.get(f"/v1/runs/{run_id}/evidence"))
    versions = evidence["library_versions"]
    assert versions.get("training_backend") == "unsloth", versions
    assert versions.get("unsloth") and versions.get("unsloth_zoo"), versions
    assert versions.get("accelerator") == "cuda", versions

    losses = _loss(researcher, run_id)
    assert len(losses) >= 10, losses
    assert min(losses[-5:]) < losses[0], losses

    # Unsloth did not redirect to the `unsloth/...-bnb-4bit` repo.
    checkpoints = researcher.ok(researcher.get(f"/v1/runs/{run_id}/checkpoints"))
    assert checkpoints, "no checkpoint"
    assert _adapter_base(checkpoints[0]["s3_prefix"]) == QWEN_SMALL
    _perf("sft_unsloth", job)
    SHARED["sft_job"] = job
    SHARED["sft_losses"] = losses


def test_the_same_config_with_hugging_face_lands_in_the_same_band(
    researcher: Api,
    project: dict[str, Any],
    datasets: dict[str, Any],
    model: dict[str, Any],
    fingerprint: str,
) -> None:
    """Unsloth must not change what training means: same data, same seed, similar loss."""
    unsloth = SHARED.get("sft_job")
    if not unsloth:
        pytest.skip("no Unsloth SFT run")
    guard_disk(researcher, footprint_mb=400)
    hf = _run(
        researcher,
        project=project,
        template_key="llm-sft-lora",
        config=qlora_config(training_backend="hf"),
        dataset_version_id=datasets["sft"]["version_id"],
        base_model_id=model["id"],
        name="sft-hf",
        tokenization_preview_fingerprint=fingerprint,
    )["job"]
    assert hf["status"] == "completed", hf.get("error_message")
    assert hf["training_backend"] == "hf"
    _perf("sft_hf", hf)
    hf_loss = hf["run"]["final_metrics_json"]["train/train_loss"]
    unsloth_loss = unsloth["run"]["final_metrics_json"]["train/train_loss"]
    PERF["loss_ratio_unsloth_over_hf"] = round(unsloth_loss / hf_loss, 4)
    _dump_perf()
    assert abs(unsloth_loss - hf_loss) / hf_loss < 0.25, (unsloth_loss, hf_loss)


def test_the_unsloth_adapter_is_merged_by_the_standard_export(
    researcher: Api, project: dict[str, Any]
) -> None:
    job = SHARED.get("sft_job")
    if not job:
        pytest.skip("no Unsloth SFT run")
    versions = researcher.ok(
        researcher.get(
            "/v1/model-versions",
            params={"project_id": project["id"], "source_run_id": job["run"]["id"]},
        )
    )["items"]
    assert versions, "no SFT version was created"
    SHARED["sft_version_id"] = versions[0]["id"]
    guard_disk(researcher, footprint_mb=1500)
    from .test_live_exports import purge_export, run_export

    export = run_export(researcher, versions[0]["id"], "merged-safetensors")
    try:
        assert export["status"] == "completed", export.get("error_message")
    finally:
        purge_export(export)


# --- Preference and continued training ---------------------------------------------


def test_unsloth_orpo_starts_from_the_sft_version(
    researcher: Api, project: dict[str, Any], datasets: dict[str, Any], model: dict[str, Any]
) -> None:
    version_id = SHARED.get("sft_version_id")
    if not version_id:
        pytest.skip("no SFT version")
    guard_disk(researcher, footprint_mb=300)
    config = qlora_config(method="orpo", max_prompt_length=128, max_steps=10, learning_rate=5e-6)
    job = _run(
        researcher,
        project=project,
        template_key="llm-orpo-lora",
        config=config,
        dataset_version_id=datasets["pref"]["version_id"],
        base_model_id=model["id"],
        name="orpo",
        init_from_model_version_id=version_id,
        tokenization_preview_fingerprint=_preview(
            researcher, "llm-orpo-lora", config, datasets["pref"]["version_id"], model["id"]
        ),
    )["job"]
    assert job["status"] == "completed", job.get("error_message")
    assert job["training_backend"] == "unsloth"
    events = researcher.ok(researcher.get(f"/v1/runs/{job['run']['id']}/events"))
    # A missing patch_peft_model is reported as a warning; there must be none here.
    assert not [
        e for e in events if (e.get("payload_json") or {}).get("code") == "unsloth_lora_not_patched"
    ]
    _perf("orpo_unsloth", job)


def test_unsloth_continued_pretraining(
    researcher: Api, project: dict[str, Any], datasets: dict[str, Any], model: dict[str, Any]
) -> None:
    guard_disk(researcher, footprint_mb=300)
    config = qlora_config(max_steps=10, eval_every_n_steps=5, save_every_n_steps=5)
    job = _run(
        researcher,
        project=project,
        template_key="llm-continued-pretrain",
        config=config,
        dataset_version_id=datasets["raw"]["version_id"],
        base_model_id=model["id"],
        name="cpt",
        tokenization_preview_fingerprint=_preview(
            researcher, "llm-continued-pretrain", config, datasets["raw"]["version_id"], model["id"]
        ),
    )["job"]
    assert job["status"] == "completed", job.get("error_message")
    assert job["training_backend"] == "unsloth"
    _perf("cpt_unsloth", job)


def test_auto_picks_unsloth_on_this_node(
    researcher: Api, project: dict[str, Any], datasets: dict[str, Any], model: dict[str, Any]
) -> None:
    result = researcher.ok(
        researcher.post(
            "/v1/training/preflight",
            json={
                "project_id": project["id"],
                "template_key": "llm-sft-lora",
                "config": qlora_config(training_backend="auto"),
                "dataset_version_id": datasets["sft"]["version_id"],
                "base_model_id": model["id"],
            },
        )
    )
    assert result["training_backend"]["backend"] == "unsloth", result["training_backend"]
    assert result["vram"]["backend"] == "unsloth"
