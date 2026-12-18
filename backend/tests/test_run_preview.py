"""Training container configuration preview.

The only value of the preview is being CORRECT. The user will look at this screen
and say "this is what runs behind the scenes"; if even one field deviates from
the real run, the screen is lying.

That is why the most important test here verifies that the preview is produced
by the same function as the real `config.json`.
"""

from __future__ import annotations

import inspect
from typing import Any

import pytest
from app.services.run_preview import build_container_payload, container_environment


def test_real_runner_uses_the_same_payload_builder() -> None:
    """The runner must not build its own payload by hand.

    If it is built by hand, the preview drifts over time and nobody notices.
    """
    from app.workers import runner

    source = inspect.getsource(runner._prepare_workspace)
    assert "build_container_payload(" in source, (
        "The runner does not use the shared payload builder; the preview may really drift."
    )


def test_payload_shape_is_the_container_contract() -> None:
    payload = build_container_payload(
        run_id="r1",
        mlflow_run_id="m1",
        template_key="llm-sft-lora",
        config={"quantization": "4bit-nf4"},
        dataset_meta={"format": "instruction"},
        base_model_meta={"hf_id": "Qwen/Qwen2.5-1.5B-Instruct"},
        total_steps=240,
        resume_prefix=None,
    )
    # Section 6.1: required fields of the container contract.
    assert set(payload) == {
        "run_id",
        "mlflow_run_id",
        "template",
        "config",
        "dataset",
        "base_model",
        "total_steps",
        "resume_from_checkpoint",
        # The STARTING point of the weights (SFT -> DPO chain).
        # NOT the same field as `resume_from_checkpoint`: there the training
        # state is restored, here only the weights are taken.
        "init_from_weights",
        # Training backend resolved when the job is created (hf | unsloth); the script
        # reads it at process start to load Unsloth before transformers.
        "training_backend",
        # Instruction-retention mix (SFT): its files are under `data/mix/`; None if not chosen.
        "instruction_mix",
        "output_dir",
        "data_dir",
        "artifact_bucket",
        "artifact_prefix",
    }
    assert payload["output_dir"] == "/workspace/output"
    assert payload["data_dir"] == "/workspace/data"
    assert payload["artifact_prefix"] == "runs/r1"
    assert payload["training_backend"] == "hf"
    assert payload["instruction_mix"] is None


def test_environment_never_exposes_secret_values() -> None:
    """Section 0.2: secret values appear in no response."""
    for configured in (True, False):
        entries = container_environment(hf_token_configured=configured)
        for entry in entries:
            if entry["secret"]:
                assert entry["value"] is None, entry["name"]


def test_environment_says_whether_the_token_is_configured() -> None:
    with_token = {e["name"]: e for e in container_environment(hf_token_configured=True)}
    without = {e["name"]: e for e in container_environment(hf_token_configured=False)}
    assert with_token["HF_TOKEN"]["configured"] is True
    assert without["HF_TOKEN"]["configured"] is False
    assert "NOT CONFIGURED" in without["HF_TOKEN"]["note"]
    assert without["HF_TOKEN"]["note_code"] == "hf_token_missing"
    assert with_token["HF_TOKEN"]["note_code"] == "hf_token_configured"


def test_environment_matches_the_credential_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.config import settings
    from app.services.run_preview import SECRET_ENV_NAMES

    monkeypatch.setattr(settings, "s3_credential_mode", "scoped")
    scoped = {e["name"]: e for e in container_environment(hf_token_configured=True)}
    assert scoped["AWS_ACCESS_KEY_ID"]["note_code"] == "s3_scoped"
    assert scoped["AWS_SESSION_TOKEN"]["secret"] is True
    assert "AWS_SESSION_TOKEN" in SECRET_ENV_NAMES

    monkeypatch.setattr(settings, "s3_credential_mode", "root")
    root = {e["name"]: e for e in container_environment(hf_token_configured=True)}
    assert root["AWS_ACCESS_KEY_ID"]["note_code"] == "s3_root"
    assert "AWS_SESSION_TOKEN" not in root


@pytest.mark.parametrize(
    ("allow", "provider", "code"),
    [
        (True, "local-docker", "egress_open"),
        (False, "local-docker", "egress_isolated"),
        (False, "local-process", "egress_not_enforced"),
    ],
)
def test_network_and_offline_env_follow_the_egress_rule(
    monkeypatch: pytest.MonkeyPatch, allow: bool, provider: str, code: str
) -> None:
    """The preview states the rule the provider applies (it used to be a fixed "open")."""
    from app.compute import egress
    from app.core.config import settings
    from app.services.run_preview import network_summary

    monkeypatch.setattr(settings, "allow_training_egress", allow)
    monkeypatch.setattr(settings, "compute_provider", provider)
    summary = network_summary()
    assert summary["code"] == code
    if code == "egress_isolated":
        assert summary["detail"]["network"] == settings.training_isolated_network

    names = {e["name"]: e for e in container_environment(hf_token_configured=True)}
    offline = {name: names[name]["value"] for name in egress.OFFLINE_ENV if name in names}
    # The same as the variables the providers pass to the container.
    assert offline == egress.offline_environment(allow)


# --- API -------------------------------------------------------------------


async def test_preview_returns_the_container_contract(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    response = await client.post(
        "/api/v1/training/run-preview",
        json={
            "project_id": str(seeded["project_id"]),
            "template_key": "llm-sft-lora",
            "config": {"max_seq_length": 512},
        },
        headers=researcher_headers,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["config_json"]["template"] == "llm-sft-lora"
    assert body["container"]["image"].startswith("akort/")
    assert body["container"]["entrypoint"].startswith("python -u /app/")
    assert body["container"]["exit_codes"]["2"] == "OOM"
    assert body["container"]["network"] == body["container"]["network_item"]["message"]
    assert body["notes"]
    assert body["notes"] == [item["message"] for item in body["note_items"]]


async def test_preview_shows_the_resolved_config_not_the_raw_form(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Even if the form sends only one field, the container sees the FULL config."""
    response = await client.post(
        "/api/v1/training/run-preview",
        json={
            "project_id": str(seeded["project_id"]),
            "template_key": "llm-sft-lora",
            "config": {"max_seq_length": 512},
        },
        headers=researcher_headers,
    )
    config = response.json()["config_json"]["config"]
    assert config["max_seq_length"] == 512
    # Unfilled fields come with the template defaults. `auto` does not reach the container:
    # the same decision as preflight (bf16 LoRA candidate before a base model is chosen).
    assert config["quantization"] == "none"
    assert config["optim"] == "paged_adamw_8bit"
    assert config["gradient_checkpointing"] is True
    assert "seed" in config


async def test_preview_rejects_an_invalid_config(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """The preview also goes through schema validation; an invalid config is not shown."""
    response = await client.post(
        "/api/v1/training/run-preview",
        json={
            "project_id": str(seeded["project_id"]),
            "template_key": "llm-sft-lora",
            "config": {"max_seq_length": 2_000_000},
        },
        headers=researcher_headers,
    )
    assert response.status_code == 422


async def test_preview_body_contains_no_secret_values(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    response = await client.post(
        "/api/v1/training/run-preview",
        json={
            "project_id": str(seeded["project_id"]),
            "template_key": "llm-sft-lora",
            "config": {},
        },
        headers=researcher_headers,
    )
    body = response.text.lower()
    for marker in ("secret_key", "password", "minio_root_password"):
        assert marker not in body


async def test_viewer_can_preview(
    client: Any, viewer_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """The preview is read-only; nothing is enqueued."""
    response = await client.post(
        "/api/v1/training/run-preview",
        json={
            "project_id": str(seeded["project_id"]),
            "template_key": "text-classification",
            "config": {},
        },
        headers=viewer_headers,
    )
    assert response.status_code == 200
