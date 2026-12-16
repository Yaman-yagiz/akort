"""LLM LoRA quantization varsayilani `auto`: sigarsa bf16 LoRA, sigmazsa QLoRA.

Canli (2026-10-09, Qwen2.5 1.5B, ayni tarif, altin set ROUGE-L): QLoRA adaptoru
4-bit tabanda 1,000, sunumun kullandigi bf16 tabanda 0,470, vLLM oturumunda
0,408 aldi; bf16 LoRA uc yolda da 1,000. Kullanici karari: varsayilan bf16
LoRA, bellek yetmezse QLoRA. Karar on kontrolde verilir ve is kaydina somut
deger yazilir (`auto` hicbir yere gitmez).
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker
from .test_training_backend import SFT, _base_model_id, _node, _use


def test_the_start_picks_bf16_unless_the_machine_or_model_forbids_it() -> None:
    from app.services import training_defaults as td

    cuda = _node()
    assert td.auto_quantization_start([], cuda) == ("none", None)
    assert td.auto_quantization_start(["4bit-nf4", "8bit", "none"], cuda) == ("none", None)
    # Katalogun `none-bf16` kelimesi de "quantize degil" sayilir.
    assert td.auto_quantization_start(["4bit-nf4", "none-bf16"], cuda) == ("none", None)
    assert td.auto_quantization_start(["4bit-nf4"], cuda) == ("4bit-nf4", "model_requires")
    assert td.auto_quantization_start(["8bit"], cuda) == ("8bit", "model_requires")
    mps = _node(backend="mps")
    assert td.auto_quantization_start(["4bit-nf4", "none"], mps) == ("none", "no_bitsandbytes")


def test_the_finish_falls_back_to_qlora_only_when_bf16_does_not_fit() -> None:
    from app.services import training_defaults as td

    assert td.auto_quantization_finish("green", []) == ("none", "fits")
    # Sinirda (sari) bf16 kalir: OOM'da otomatik yeniden deneme batch'i kucultur.
    assert td.auto_quantization_finish("yellow", []) == ("none", "fits")
    assert td.auto_quantization_finish("red", []) == ("4bit-nf4", "too_large")
    assert td.auto_quantization_finish("red", ["4bit-nf4", "none"]) == ("4bit-nf4", "too_large")
    # 4-bit desteklemeyen modelde baska secenek yok: bf16 (on kontrol VRAM'i reddeder).
    assert td.auto_quantization_finish("red", ["none"]) == ("none", "fits")


def _cuda_node() -> Any:
    node = _node()
    node.id = uuid.uuid4()
    node.vram_total_mb = 8188
    node.unified_memory = False
    node.accelerator_memory_mb = None
    node.hardware_profile_key = None
    return node


async def _preflight(client: Any, headers: dict[str, str], request: dict[str, Any]) -> Any:
    response = await client.post("/api/v1/training/preflight", json=request, headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def _auto_issue(body: dict[str, Any]) -> dict[str, Any]:
    return next(issue for issue in body["issues"] if issue["code"] == "quantization_auto")


@requires_docker
@pytest.mark.integration
async def test_auto_resolves_by_memory_and_the_job_keeps_the_choice(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from .test_api_training import _ready_dataset, preview_fingerprint

    _use(monkeypatch, _cuda_node())
    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    small = await _base_model_id("qwen2.5-0.5b-instruct")
    config = {"max_seq_length": 512, "num_epochs": 1}
    request = {
        "project_id": project_id,
        "template_key": SFT,
        "config": config,
        "dataset_version_id": version_id,
        "base_model_id": small,
    }

    fits = await _preflight(client, researcher_headers, request)
    assert fits["resolved_config"]["quantization"] == "none"
    issue = _auto_issue(fits)
    assert issue["severity"] == "info"
    assert issue["detail"]["variant"] == "fits"
    assert issue["detail"]["estimate_mb"] < issue["detail"]["capacity_mb"]
    assert fits["vram"]["zone"] != "red"

    preview = (
        await client.post("/api/v1/training/run-preview", json=request, headers=researcher_headers)
    ).json()
    assert preview["config_json"]["config"]["quantization"] == "none"

    created = await client.post(
        "/api/v1/training/jobs",
        json={
            **request,
            "name": f"auto-q-{uuid.uuid4().hex[:6]}",
            "tokenization_preview_fingerprint": preview_fingerprint(config, version_id, small),
        },
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    assert created.json()["config_json"]["quantization"] == "none", "is kaydi somut deger tasir"

    # 8B bf16 LoRA 8 GB'a sigmaz: QLoRA secilir ve tahmin 4-bit'le yeniden yapilir.
    large = {**request, "base_model_id": await _base_model_id("qwen3-8b")}
    too_large = await _preflight(client, researcher_headers, large)
    assert too_large["resolved_config"]["quantization"] == "4bit-nf4"
    issue = _auto_issue(too_large)
    assert issue["detail"]["variant"] == "too_large"
    assert issue["detail"]["estimate_mb"] > issue["detail"]["capacity_mb"]
    assert too_large["vram"]["total_mb"] < issue["detail"]["estimate_mb"]

    # Yalnizca quantize yuklenebilen model: tahmine bakmadan 4-bit.
    mistral = {**request, "base_model_id": await _base_model_id("mistral-7b-instruct-v0.3")}
    required = await _preflight(client, researcher_headers, mistral)
    assert required["resolved_config"]["quantization"] == "4bit-nf4"
    assert _auto_issue(required)["detail"]["variant"] == "model_requires"
    assert "quantization_unsupported" not in [issue["code"] for issue in required["issues"]]

    # Acik secim degismez ve otomatik karar notu dusmez.
    explicit = await _preflight(
        client, researcher_headers, {**request, "config": {**config, "quantization": "4bit-nf4"}}
    )
    assert explicit["resolved_config"]["quantization"] == "4bit-nf4"
    assert "quantization_auto" not in [issue["code"] for issue in explicit["issues"]]
