"""Egitim konteyneri konfigurasyon onizlemesi.

Onizlemenin tek degeri DOGRU olmasidir. Kullanici bu ekrana bakip
"arkada calisan sey bu" diyecek; gercek calistirmadan bir alan bile
saparsa ekran yalan soyluyor demektir.

Bu yuzden buradaki en onemli test, onizlemenin gercek `config.json` ile
ayni fonksiyondan uretildigini dogrulayan testtir.
"""

from __future__ import annotations

import inspect
from typing import Any

import pytest
from app.services.run_preview import build_container_payload, container_environment


def test_real_runner_uses_the_same_payload_builder() -> None:
    """Runner kendi payload'ini elle kurmamali.

    Elle kurulursa onizleme zamanla sapar ve kimse fark etmez.
    """
    from app.workers import runner

    source = inspect.getsource(runner._prepare_workspace)
    assert (
        "build_container_payload(" in source
    ), "Runner ortak payload ureticisini kullanmiyor; onizleme gercekten sapabilir."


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
    # Bolum 6.1: konteyner sozlesmesinin zorunlu alanlari.
    assert set(payload) == {
        "run_id",
        "mlflow_run_id",
        "template",
        "config",
        "dataset",
        "base_model",
        "total_steps",
        "resume_from_checkpoint",
        # Agirliklarin BASLANGIC noktasi (SFT -> DPO zinciri).
        # `resume_from_checkpoint` ile ayni alan DEGILDIR: orada egitim
        # durumu geri yuklenir, burada yalnizca agirliklar alinir.
        "init_from_weights",
        # Is olusturulurken cozulen egitim arka ucu (hf | unsloth); betik
        # Unsloth'u transformers'tan once yuklemek icin surec basinda okur.
        "training_backend",
        # Talimat koruma karisimi (SFT): dosyalari `data/mix/` altinda; secilmemisse None.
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
    """Bolum 0.2: sir degerleri hicbir yanitta yer almaz."""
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
    assert "TANIMLI DEGIL" in without["HF_TOKEN"]["note"]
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
    """Onizleme saglayicinin uyguladigi kurali soyler (eskiden sabit "acik")."""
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
    # Saglayicilarin konteynere gecirdigi degiskenlerle ayni.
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
    """Form yalnizca bir alan gonderse bile konteyner TAM config gorur."""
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
    # Doldurulmamis alanlar sablonun varsayilanlariyla gelir. `auto` konteynere
    # gitmez: on kontrolle ayni karar (taban model secilmeden aday bf16 LoRA).
    assert config["quantization"] == "none"
    assert config["optim"] == "paged_adamw_8bit"
    assert config["gradient_checkpointing"] is True
    assert "seed" in config


async def test_preview_rejects_an_invalid_config(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """Onizleme de sema dogrulamasindan gecer; gecersiz config gosterilmez."""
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
    """Onizleme salt okunurdur; hicbir sey kuyruga alinmaz."""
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
