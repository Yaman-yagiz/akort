"""GGUF session engine (llama.cpp, GitHub #4): engine choice, memory, command, launcher.

A local GGUF model is an inference-only model in the catalog and opens only with
llama.cpp. On NVIDIA the engine is an image (`akort/inference-llamacpp:1`), on a Mac the
host's `llama-server`. The memory share comes from a GGUF + KV estimate, not from a
slider as in vLLM.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from .conftest import requires_docker
from .local_model_files import write_gguf

REPO = Path(__file__).resolve().parents[2]


def _serve() -> ModuleType:
    """training/inference/serve.py (with the real common.reporter; sys.modules is not polluted)."""
    from .test_inference_engines import _serve_module

    return _serve_module()


serve = _serve()

XIYAN_GGUF = {
    "weights_format": "gguf",
    "weights_bytes": 1_929_899_712,
    "param_count": 3_085_938_688,
    "num_layers": 36,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "hidden_size": 2048,
    "vocab_size": 151_936,
}


def test_flag_allowlists_match_between_platform_and_container() -> None:
    from app.services import inference

    assert serve.LLAMACPP_FLAGS == inference.LLAMACPP_FLAGS


def test_every_sequence_gets_the_full_context() -> None:
    from app.schemas.inference import SessionConfig
    from app.services.inference import llamacpp_args

    args = llamacpp_args(SessionConfig(max_model_len=4096, max_num_seqs=4))
    assert args[args.index("--ctx-size") + 1] == str(4096 * 4)
    assert args[args.index("--parallel") + 1] == "4"
    assert "--jinja" in args and args[args.index("--n-gpu-layers") + 1] == "999"
    assert all(arg in serve.LLAMACPP_FLAGS for arg in args if arg.startswith("--"))


def test_the_server_command_is_an_argument_list_with_the_gguf(tmp_path: Path) -> None:
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    model = write_gguf(tmp_path / "m.gguf")
    spec = {
        "host": "0.0.0.0",
        "port": 8000,
        "served_model_name": "xiyan",
        "llamacpp_args": ["--ctx-size", "8192", "--jinja"],
        "llama_server_bin": str(binary),
    }

    argv = serve.llamacpp_argv(spec, str(model))

    assert argv[:3] == [str(binary), "--model", str(model)]
    assert argv[argv.index("--alias") + 1] == "xiyan"
    assert argv[-3:] == ["--ctx-size", "8192", "--jinja"]


def test_an_unlisted_flag_or_a_missing_file_does_not_start_the_engine(tmp_path: Path) -> None:
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    model = write_gguf(tmp_path / "m.gguf")
    spec = {"host": "h", "port": 1, "served_model_name": "m", "llama_server_bin": str(binary)}

    with pytest.raises(RuntimeError, match="Izin verilmeyen"):
        serve.llamacpp_argv({**spec, "llamacpp_args": ["--rpc", "evil:1"]}, str(model))
    with pytest.raises(RuntimeError, match="GGUF dosyasi bulunamadi"):
        serve.llamacpp_argv(spec, str(tmp_path / "yok.gguf"))
    with pytest.raises(RuntimeError, match="llama-server bulunamadi"):
        serve.llamacpp_argv({**spec, "llama_server_bin": str(tmp_path / "yok")}, str(model))


def test_the_memory_estimate_counts_the_file_the_kv_cache_and_the_logits() -> None:
    from app.services.inference_capacity import (
        LLAMACPP_RUNTIME_MB,
        LLAMACPP_UBATCH,
        MIB,
        VLLM_ESTIMATE_MARGIN,
        estimate_llamacpp_session,
    )

    estimate = estimate_llamacpp_session(
        XIYAN_GGUF, {"max_model_len": 4096, "max_num_seqs": 8}, total_mb=8188
    )
    assert estimate is not None
    # f16 KV: 2 (K,V) x 36 layers x 2 KV heads x 128 dims x 2 bytes, 32,768 tokens.
    kv_mb = 2 * 36 * 2 * 128 * 2 * 4096 * 8 / MIB
    weights_mb = XIYAN_GGUF["weights_bytes"] / MIB
    runtime_mb = LLAMACPP_RUNTIME_MB + LLAMACPP_UBATCH * 151_936 * 4 / MIB
    assert estimate.weights_mb == round(weights_mb)
    assert estimate.kv_cache_mb == round(kv_mb)
    assert abs(estimate.needed_mb - (weights_mb + kv_mb + runtime_mb) * VLLM_ESTIMATE_MARGIN) <= 1
    assert estimate.context_tokens == 4096 * 8
    # If the file size is unknown, no estimate is made up.
    assert estimate_llamacpp_session({**XIYAN_GGUF, "weights_bytes": None}, {}, total_mb=1) is None


def test_the_host_check_uses_the_gguf_size_not_parameters_times_dtype() -> None:
    from app.services.inference_capacity import estimate_session_mb

    gguf = estimate_session_mb(XIYAN_GGUF, {"max_model_len": 2048, "max_num_seqs": 1})
    bf16 = estimate_session_mb({"param_count": XIYAN_GGUF["param_count"]}, {})
    assert gguf is not None and bf16 is not None
    assert gguf < bf16, "Q4_K_M dosyasi bf16 agirligin cok altinda"


# --- Engine choice (API) ----------------------------------------------------------


async def _node(
    *,
    images: list[str] | None = None,
    llama_server: str | None = None,
    kind: str = "local-docker",
) -> None:
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.infra import ComputeNode, ComputeProviderRecord
    from sqlalchemy import select

    async with session_scope() as session:
        provider = (
            await session.execute(
                select(ComputeProviderRecord).where(ComputeProviderRecord.kind == kind)
            )
        ).scalar_one_or_none()
        if provider is None:
            provider = ComputeProviderRecord(kind=kind, name=kind)
            session.add(provider)
            await session.flush()
        node = (
            await session.execute(
                select(ComputeNode).where(ComputeNode.hostname == "gguf-test-node")
            )
        ).scalar_one_or_none()
        if node is None:
            node = ComputeNode(
                provider_id=provider.id,
                hostname="gguf-test-node",
                backend="cuda",
                unified_memory=False,
                vram_total_mb=8188,
                status="online",
            )
            session.add(node)
        node.provider_id = provider.id
        node.last_heartbeat_at = utcnow()
        node.meta_json = {"inference_images": images or [], "llama_server": llama_server}


@pytest.fixture
async def gguf_node() -> Any:
    yield _node
    from app.db.session import session_scope
    from app.models.infra import ComputeNode
    from sqlalchemy import delete

    async with session_scope() as session:
        await session.execute(delete(ComputeNode).where(ComputeNode.hostname == "gguf-test-node"))


@pytest.fixture
async def gguf_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client: Any, admin_headers: dict[str, str]
) -> dict[str, Any]:
    from app.core.config import settings

    root = tmp_path / "models"
    root.mkdir()
    monkeypatch.setattr(settings, "local_models_dir", str(root))
    monkeypatch.setattr(settings, "ollama_models_dir", "")
    path = write_gguf(
        root / "xiyan-Q4_K_M.gguf",
        context_length=32768,
        embedding_length=2048,
        block_count=36,
        head_count=16,
        head_count_kv=2,
    )
    created = await client.post(
        "/api/v1/base-models/local", json={"path": str(path)}, headers=admin_headers
    )
    assert created.status_code == 201, created.text
    return created.json()


def _stub_enqueue(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.api.v1 import inference as api

    async def fake_enqueue(*args: Any, **kwargs: Any) -> str:
        return "test"

    monkeypatch.setattr(api, "enqueue", fake_enqueue)


async def _stop(session_id: str) -> None:
    from app.db.session import session_scope
    from app.models.inference import InferenceSession

    async with session_scope() as session:
        record = await session.get(InferenceSession, uuid.UUID(session_id))
        if record is not None:
            record.status = "stopped"


@pytest.mark.integration
@requires_docker
async def test_a_gguf_session_opens_with_llama_cpp_and_reserves_what_it_needs(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    gguf_node: Any,
    gguf_model: dict[str, Any],
) -> None:
    from app.core.config import settings

    monkeypatch.setattr(settings, "compute_provider", "local-docker")
    _stub_enqueue(monkeypatch)
    payload = {
        "project_id": str(seeded["project_id"]),
        "name": "gguf deneme",
        "base_model_id": gguf_model["id"],
        "config": {"max_model_len": 2048, "max_num_seqs": 2},
    }

    # If the image is missing, the reason and the fix are given.
    await gguf_node(images=[settings.inference_vllm_image])
    missing = await client.post(
        "/api/v1/inference/sessions", json=payload, headers=researcher_headers
    )
    assert missing.status_code == 422 and missing.json()["code"] == "inference_engine_unavailable"

    await gguf_node(images=[settings.inference_vllm_image, settings.inference_llamacpp_image])
    options = (await client.get("/api/v1/inference/options", headers=researcher_headers)).json()
    assert "llama.cpp" in options["engines"]
    wrong = await client.post(
        "/api/v1/inference/sessions", json={**payload, "engine": "vllm"}, headers=researcher_headers
    )
    assert wrong.status_code == 422 and wrong.json()["code"] == "inference_engine_needs_llamacpp"

    created = await client.post(
        "/api/v1/inference/sessions", json=payload, headers=researcher_headers
    )
    assert created.status_code == 201, created.text
    body = created.json()
    await _stop(body["id"])
    assert body["engine"] == "llama.cpp"
    assert body["source_json"]["engine_decision"]["reason"] == "gguf_weights"
    assert body["source_json"]["base_model_ref"] == gguf_model["local_path"]
    # The share comes from the GGUF + KV need, not the slider (0.5): small file, small share.
    assert 0.05 <= body["memory_fraction"] < 0.5
    assert body["config_json"]["gpu_memory_utilization"] == body["memory_fraction"]


@pytest.mark.integration
@requires_docker
async def test_an_hf_model_cannot_ask_for_llama_cpp(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    gguf_node: Any,
) -> None:
    from app.core.config import settings

    from .test_inference import _base_model_id

    monkeypatch.setattr(settings, "compute_provider", "local-docker")
    _stub_enqueue(monkeypatch)
    await gguf_node(images=[settings.inference_vllm_image, settings.inference_llamacpp_image])
    response = await client.post(
        "/api/v1/inference/sessions",
        json={
            "project_id": str(seeded["project_id"]),
            "name": "hf llama",
            "base_model_id": str(await _base_model_id()),
            "engine": "llama.cpp",
        },
        headers=researcher_headers,
    )
    assert response.status_code == 422 and response.json()["code"] == "inference_engine_needs_gguf"


@pytest.mark.integration
@requires_docker
async def test_on_a_mac_the_host_llama_server_decides(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    gguf_node: Any,
    gguf_model: dict[str, Any],
) -> None:
    from app.core.config import settings

    monkeypatch.setattr(settings, "compute_provider", "local-process")
    _stub_enqueue(monkeypatch)
    payload = {
        "project_id": str(seeded["project_id"]),
        "name": "mac gguf",
        "base_model_id": gguf_model["id"],
    }
    await gguf_node(llama_server=None, kind="local-process")
    missing = await client.post(
        "/api/v1/inference/sessions", json=payload, headers=researcher_headers
    )
    assert missing.status_code == 422 and missing.json()["code"] == "inference_engine_unavailable"

    await gguf_node(llama_server="/opt/homebrew/bin/llama-server", kind="local-process")
    created = await client.post(
        "/api/v1/inference/sessions", json=payload, headers=researcher_headers
    )
    assert created.status_code == 201, created.text
    body = created.json()
    await _stop(body["id"])
    # On a Mac no share is reserved; acceptance is based on the measured free memory.
    assert body["engine"] == "llama.cpp" and body["memory_fraction"] == 0.0


@pytest.mark.integration
@requires_docker
async def test_the_starter_launches_llama_server_with_the_gguf(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.inference import InferenceSession
    from app.schemas.inference import SessionConfig
    from app.workers import inference_runner

    from .test_inference import _ProcessProvider

    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    monkeypatch.setattr(settings, "s3_credential_mode", "root")
    monkeypatch.setattr(settings, "llama_server_bin", "/opt/homebrew/bin/llama-server")
    provider = _ProcessProvider()
    monkeypatch.setattr(inference_runner, "get_provider", lambda: provider)
    monkeypatch.setattr(inference_runner, "HEALTH_POLL_SECONDS", 0.05)
    gguf = str(tmp_path / "xiyan.gguf")
    async with session_scope() as session:
        record = InferenceSession(
            project_id=seeded["project_id"],
            name="gguf",
            source_json={
                "kind": "base_model",
                "label": "XiYan",
                "base_model_ref": gguf,
                **XIYAN_GGUF,
            },
            engine="llama.cpp",
            provider_kind="local-process",
            config_json=SessionConfig(max_model_len=2048, max_num_seqs=2).model_dump(),
            served_model_name="xiyan",
            status="queued",
            ttl_minutes=30,
        )
        session.add(record)
        await session.flush()
        session_id = record.id
    await inference_runner.start_inference_session({}, str(session_id))
    spec = provider.spec
    assert spec is not None
    assert spec.image_ref == settings.inference_llamacpp_image
    assert spec.template_key == "inference-llama.cpp" and spec.gpu_required
    assert spec.config["engine"] == "llama.cpp" and spec.config["vllm_args"] == []
    assert spec.config["base_model_ref"] == gguf and not spec.config["checkpoint_prefix"]
    args = spec.config["llamacpp_args"]
    assert args[args.index("--ctx-size") + 1] == "4096"
    # The host binary is passed only in local-process.
    assert spec.config["llama_server_bin"] == "/opt/homebrew/bin/llama-server"
    await provider.terminate(provider.handle, grace_seconds=0)
    async with session_scope() as session:
        started = await session.get(InferenceSession, session_id)
        assert started is not None
        started.status = "stopped"


def test_the_report_command_reopens_the_same_gguf() -> None:
    from app.models.inference import InferenceSession
    from app.schemas.inference import SessionConfig
    from app.services.inference import serve_command

    record = InferenceSession(
        engine="llama.cpp",
        served_model_name="xiyan",
        source_json={"base_model_ref": "/srv/models/xiyan.gguf"},
        config_json=SessionConfig(max_model_len=2048, max_num_seqs=2).model_dump(),
    )
    command = serve_command(record)
    assert "llama-server --model /srv/models/xiyan.gguf" in command
    assert "--ctx-size 4096" in command and "--alias xiyan" in command
