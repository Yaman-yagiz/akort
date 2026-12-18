"""Training backend choice: Hugging Face or Unsloth.

Unsloth speeds up LoRA/QLoRA on NVIDIA GPUs and runs in a separate image.
The decision is made when the job is created and written to the job record;
the runner image, the evidence and the VRAM calibration read this decision.
`auto` silently falls back to Hugging Face where it cannot run and says why;
if `unsloth` was requested explicitly and cannot run, the job is NOT queued.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from .conftest import requires_docker

SFT = "llm-sft-lora"
SFT_IMAGE = "akort/training-llm-sft-lora:1"
SFT_UNSLOTH = "akort/training-llm-sft-lora-unsloth:1"


def _node(
    backend: str = "cuda", images: list[str] | None = None, capability: str | None = "8.9"
) -> Any:
    meta: dict[str, Any] = {"unsloth_images": [SFT_UNSLOTH] if images is None else images}
    if capability:
        meta["compute_capability"] = capability
    return SimpleNamespace(backend=backend, gpu_model="NVIDIA GeForce RTX 4060", meta_json=meta)


def _decide(
    config: dict[str, Any] | None = None,
    *,
    node: Any = "default",
    family: str | None = "qwen2",
    provider: str = "local-docker",
    template: str = SFT,
) -> Any:
    from app.services import training_backend

    return training_backend.decide(
        template_key=template,
        config={"quantization": "4bit-nf4", "lora_dropout": 0.0, **(config or {})},
        node=_node() if node == "default" else node,
        family=family,
        provider=provider,
    )


# --- Images --------------------------------------------------------------------


def test_the_unsloth_image_sits_next_to_the_template_image() -> None:
    from app.services import training_backend

    assert training_backend.unsloth_image_ref(SFT_IMAGE) == SFT_UNSLOTH
    assert training_backend.image_for(SFT, "unsloth") == SFT_UNSLOTH
    assert training_backend.image_for(SFT, "hf") == SFT_IMAGE
    assert training_backend.image_for(SFT, None) == SFT_IMAGE
    # A template that offers no choice always runs in its own image.
    assert training_backend.image_for("text-classification", "unsloth") == (
        "akort/training-text-classification:1"
    )


def test_unsloth_images_are_allowed_to_run() -> None:
    from app.compute.local_docker import allowed_images
    from app.services import training_backend

    assert training_backend.unsloth_images() == {
        "akort/training-llm-sft-lora-unsloth:1",
        "akort/training-llm-orpo-lora-unsloth:1",
        "akort/training-llm-continued-pretrain-unsloth:1",
    }
    assert training_backend.unsloth_images() <= allowed_images()


# --- Decision ------------------------------------------------------------------


def test_auto_picks_unsloth_when_everything_is_in_place() -> None:
    decision = _decide({"training_backend": "auto"})
    assert decision.backend == "unsloth"
    assert [f.code for f in decision.findings] == ["training_backend_unsloth"]
    assert decision.to_dict() == {"requested": "auto", "backend": "unsloth", "reasons": []}


def test_hf_is_always_hf() -> None:
    decision = _decide({"training_backend": "hf"})
    assert decision.backend == "hf"
    assert decision.findings == []


def test_templates_without_a_choice_are_hf() -> None:
    decision = _decide({"training_backend": "unsloth"}, template="text-classification")
    assert (decision.backend, decision.findings) == ("hf", [])


def test_auto_on_a_host_worker_stays_quiet() -> None:
    """Unsloth is never possible on a macOS host worker; no note on every preflight."""
    decision = _decide({"training_backend": "auto"}, provider="local-process")
    assert decision.backend == "hf"
    assert decision.findings == []
    assert decision.reason_codes == ["unsloth_provider"]


@pytest.mark.parametrize(
    ("config", "node", "family", "code"),
    [
        ({}, _node(images=[]), "qwen2", "unsloth_image_missing"),
        ({}, _node(backend="mps"), "qwen2", "unsloth_requires_cuda"),
        ({}, _node(capability="6.1"), "qwen2", "unsloth_gpu_unsupported"),
        ({}, None, "qwen2", "unsloth_node_unknown"),
        ({"quantization": "8bit"}, _node(), "qwen2", "unsloth_quantization_unsupported"),
        ({}, _node(), "gpt2", "unsloth_model_unsupported"),
    ],
)
def test_auto_falls_back_to_hf_and_says_why(
    config: dict[str, Any], node: Any, family: str, code: str
) -> None:
    decision = _decide({"training_backend": "auto", **config}, node=node, family=family)
    assert decision.backend == "hf"
    codes = [f.code for f in decision.findings]
    assert codes[0] == "training_backend_auto_hf"
    assert code in codes and code in decision.reason_codes
    # With auto the reasons are informational: the job is queued.
    assert {f.severity for f in decision.findings} == {"info"}


def test_explicit_unsloth_that_cannot_run_blocks_the_job() -> None:
    decision = _decide({"training_backend": "unsloth"}, node=_node(images=[]))
    assert decision.backend == "hf"
    blocking = [f for f in decision.findings if f.severity == "error"]
    assert [f.code for f in blocking] == ["unsloth_image_missing"]
    assert blocking[0].detail["make_target"] == "build-training-unsloth"


def test_a_nonzero_dropout_is_flagged_with_a_fix() -> None:
    decision = _decide({"training_backend": "auto", "lora_dropout": 0.05})
    slow = next(f for f in decision.findings if f.code == "unsloth_dropout_slow")
    assert slow.fix == {"lora_dropout": 0.0}
    assert slow.severity == "info"


def test_an_empty_dropout_takes_the_backend_value() -> None:
    from app.services.training_backend import fill_backend_defaults

    # 0 on Unsloth: the fused LoRA kernels only work when dropout is 0.
    assert fill_backend_defaults({"lora_dropout": None}, "unsloth") == {"lora_dropout": 0.0}
    assert fill_backend_defaults({"lora_dropout": None}, "hf") == {"lora_dropout": 0.05}
    # A user-given value does not change; no field is added to a template without it.
    assert fill_backend_defaults({"lora_dropout": 0.1}, "unsloth") == {"lora_dropout": 0.1}
    assert fill_backend_defaults({"lora_dropout": 0.0}, "hf") == {"lora_dropout": 0.0}
    assert fill_backend_defaults({"learning_rate": 1e-4}, "unsloth") == {"learning_rate": 1e-4}


def test_an_empty_dropout_is_not_flagged_as_slow() -> None:
    decision = _decide({"training_backend": "auto", "lora_dropout": None})
    assert decision.backend == "unsloth"
    assert "unsloth_dropout_slow" not in [f.code for f in decision.findings]


def test_the_lora_templates_leave_the_dropout_to_the_backend() -> None:
    from app.templates import get_template

    for key in (SFT, "llm-orpo-lora", "llm-continued-pretrain", "asr-whisper-lora"):
        assert get_template(key).parse_config({}).model_dump()["lora_dropout"] is None


def test_eight_bit_with_explicit_unsloth_is_refused_by_the_schema() -> None:
    from app.core.errors import ValidationError
    from app.templates import get_template

    with pytest.raises(ValidationError):
        get_template(SFT).parse_config(
            {"training_backend": "unsloth", "quantization": "8bit", "optim": "adamw_torch"}
        )
    for key in ("llm-sft-lora", "llm-orpo-lora", "llm-continued-pretrain"):
        assert get_template(key).parse_config({}).training_backend == "auto"


# --- Node capabilities -----------------------------------------------------------


def test_node_capabilities_are_kept_for_the_decision() -> None:
    from app.compute.base import NodeInfo
    from app.models.infra import ComputeNode
    from app.services.nodes import apply_node_info

    node = ComputeNode(hostname="n", meta_json={"other": 1})
    apply_node_info(
        node,
        NodeInfo(
            hostname="n",
            gpu_model="GB10",
            gpu_count=1,
            vram_total_mb=0,
            meta={
                "backend": "cuda",
                "compute_capability": "12.1",
                "unsloth_images": [SFT_UNSLOTH],
                "docker": True,
            },
        ),
    )
    assert node.meta_json == {
        "other": 1,
        "compute_capability": "12.1",
        "unsloth_images": [SFT_UNSLOTH],
    }
    # An empty list is also a report: if the image was deleted, the old list must not stay.
    apply_node_info(
        node,
        NodeInfo(hostname="n", gpu_model="GB10", gpu_count=1, vram_total_mb=0,
                 meta={"unsloth_images": []}),
    )  # fmt: skip
    assert node.meta_json["unsloth_images"] == []


# --- VRAM ---------------------------------------------------------------------


def _estimate(backend: str, peaks: list[dict[str, Any]]) -> Any:
    from app.services.vram import ModelShape, estimate_vram

    return estimate_vram(
        shape=ModelShape(
            param_count=500_000_000,
            hidden_size=896,
            num_layers=24,
            num_attention_heads=14,
            num_key_value_heads=2,
            vocab_size=151_936,
        ),
        quantization="4bit-nf4",
        lora_r=16,
        target_modules=["q_proj", "v_proj"],
        batch_size=1,
        seq_len=512,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        capacity_mb=8000,
        profile={"measured_peaks": peaks},
        backend=backend,
    )


def test_measurements_calibrate_only_their_own_backend() -> None:
    """If an Unsloth measurement shrank the HF estimate, the HF run would OOM."""
    unsloth_peak = {"quantization": "4bit-nf4", "seq": 512, "batch": 1, "peak_mb": 900,
                    "backend": "unsloth"}  # fmt: skip
    legacy_peak = {"quantization": "4bit-nf4", "seq": 512, "batch": 1, "peak_mb": 3000}

    hf = _estimate("hf", [unsloth_peak])
    assert hf.method == "analytic" and hf.backend == "hf"

    unsloth = _estimate("unsloth", [unsloth_peak, legacy_peak])
    assert unsloth.method == "calibrated"
    assert unsloth.calibrated_from["backend"] == "unsloth"
    # Old measurements without a recorded backend are HF.
    assert _estimate("hf", [legacy_peak]).method == "calibrated"
    assert _estimate("unsloth", [legacy_peak]).method == "analytic"
    assert unsloth.to_dict()["backend"] == "unsloth"


# --- Container contract --------------------------------------------------------


def test_the_payload_tells_the_container_which_backend_runs() -> None:
    from app.services.run_preview import build_container_payload

    common = {
        "run_id": "r1",
        "mlflow_run_id": None,
        "template_key": SFT,
        "config": {},
        "dataset_meta": {},
        "base_model_meta": {},
        "total_steps": 1,
        "resume_prefix": None,
    }
    assert build_container_payload(**common)["training_backend"] == "hf"
    assert build_container_payload(**common, training_backend="unsloth")["training_backend"] == (
        "unsloth"
    )


def test_the_runner_starts_the_image_of_the_recorded_backend() -> None:
    from app.models.training import TrainingJob
    from app.workers.runner import _snapshot

    job = TrainingJob(
        project_id=uuid.uuid4(),
        name="j",
        template_key=SFT,
        config_json={},
        training_backend="unsloth",
        is_mock=False,
    )
    snapshot = _snapshot(job)
    assert snapshot["image_ref"] == SFT_UNSLOTH
    assert snapshot["training_backend"] == "unsloth"
    job.training_backend = "hf"
    assert _snapshot(job)["image_ref"] == SFT_IMAGE


# --- API --------------------------------------------------------------------------


async def _base_model_id(key: str) -> str:
    from app.db.session import session_scope
    from app.models.model import BaseModelCatalog
    from sqlalchemy import select

    async with session_scope() as session:
        return str(
            (await session.execute(select(BaseModelCatalog).where(BaseModelCatalog.key == key)))
            .scalar_one()
            .id
        )


def _use(monkeypatch: pytest.MonkeyPatch, node: Any) -> None:
    from app.core.config import settings
    from app.services import nodes, training_jobs

    async def current(_session: Any) -> Any:
        return node

    monkeypatch.setattr(training_jobs, "_current_node", current)
    monkeypatch.setattr(nodes, "current_node", current)
    monkeypatch.setattr(settings, "compute_provider", "local-docker")


@requires_docker
@pytest.mark.integration
async def test_preflight_and_job_record_the_backend(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from .test_api_training import _ready_dataset, preview_fingerprint

    node = _node()
    node.id = uuid.uuid4()
    node.vram_total_mb = 8188
    node.unified_memory = False
    node.accelerator_memory_mb = None
    node.hardware_profile_key = None
    _use(monkeypatch, node)
    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    model_id = await _base_model_id("qwen2.5-0.5b-instruct")
    config = {"max_seq_length": 512, "num_epochs": 1, "lora_dropout": 0.0}
    request = {
        "project_id": project_id,
        "template_key": SFT,
        "config": config,
        "dataset_version_id": version_id,
        "base_model_id": model_id,
    }

    body = (
        await client.post("/api/v1/training/preflight", json=request, headers=researcher_headers)
    ).json()
    assert body["training_backend"] == {"requested": "auto", "backend": "unsloth", "reasons": []}
    assert "training_backend_unsloth" in [issue["code"] for issue in body["issues"]]
    assert body["vram"]["backend"] == "unsloth"

    preview = (
        await client.post(
            "/api/v1/training/run-preview", json={**request}, headers=researcher_headers
        )
    ).json()
    assert preview["container"]["image"] == SFT_UNSLOTH
    assert preview["config_json"]["training_backend"] == "unsloth"

    created = await client.post(
        "/api/v1/training/jobs",
        json={
            **request,
            "name": f"unsloth-{uuid.uuid4().hex[:6]}",
            "tokenization_preview_fingerprint": preview_fingerprint(config, version_id, model_id),
        },
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    assert created.json()["training_backend"] == "unsloth"

    # An empty dropout takes the value of the backend that will run: preflight,
    # the container config and the job record carry the same concrete value.
    auto = {**request, "config": {"max_seq_length": 512, "num_epochs": 1}}
    resolved = (
        await client.post("/api/v1/training/preflight", json=auto, headers=researcher_headers)
    ).json()
    assert resolved["resolved_config"]["lora_dropout"] == 0.0
    assert "unsloth_dropout_slow" not in [issue["code"] for issue in resolved["issues"]]
    auto_preview = (
        await client.post("/api/v1/training/run-preview", json=auto, headers=researcher_headers)
    ).json()
    assert auto_preview["config_json"]["config"]["lora_dropout"] == 0.0
    auto_job = await client.post(
        "/api/v1/training/jobs",
        json={
            **auto,
            "name": f"unsloth-auto-{uuid.uuid4().hex[:6]}",
            "tokenization_preview_fingerprint": preview_fingerprint(
                auto["config"], version_id, model_id
            ),
        },
        headers=researcher_headers,
    )
    assert auto_job.status_code == 201, auto_job.text
    assert auto_job.json()["config_json"]["lora_dropout"] == 0.0
    hf = (
        await client.post(
            "/api/v1/training/preflight",
            json={**auto, "config": {**auto["config"], "training_backend": "hf"}},
            headers=researcher_headers,
        )
    ).json()
    assert hf["resolved_config"]["lora_dropout"] == 0.05
    # A hand-given dropout is kept on Unsloth too (and the slow path note is added).
    explicit = (
        await client.post(
            "/api/v1/training/preflight",
            json={**auto, "config": {**auto["config"], "lora_dropout": 0.1}},
            headers=researcher_headers,
        )
    ).json()
    assert explicit["resolved_config"]["lora_dropout"] == 0.1
    assert "unsloth_dropout_slow" in [issue["code"] for issue in explicit["issues"]]

    # Without the image an explicit request is not queued; auto falls back to HF.
    node.meta_json = {**node.meta_json, "unsloth_images": []}
    refused = (
        await client.post(
            "/api/v1/training/preflight",
            json={**request, "config": {**config, "training_backend": "unsloth"}},
            headers=researcher_headers,
        )
    ).json()
    assert refused["can_queue"] is False
    assert "unsloth_image_missing" in [
        issue["code"] for issue in refused["issues"] if issue["severity"] == "error"
    ]
    fallback = (
        await client.post("/api/v1/training/preflight", json=request, headers=researcher_headers)
    ).json()
    assert fallback["training_backend"]["backend"] == "hf"
    assert fallback["training_backend"]["reasons"] == ["unsloth_image_missing"]
