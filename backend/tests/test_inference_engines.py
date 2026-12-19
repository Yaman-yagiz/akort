"""Inference engine choice: vLLM or TensorRT-LLM (services/inference_engines.py).

`auto` picks the faster engine at the highest concurrency where both were measured
on the same model (same weights); vLLM if there is no measurement. TensorRT-LLM
serves the full model and has no equivalent for vLLM-specific settings: refused on
explicit choice, falls back to vLLM under `auto`. The container side
(training/inference/serve.py) re-checks the same flag list.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from .conftest import requires_docker

REPO = Path(__file__).resolve().parents[2]
SERVE = REPO / "training" / "inference" / "serve.py"


def _serve_module() -> Any:
    sys.path.insert(0, str(REPO / "training"))
    try:
        spec = importlib.util.spec_from_file_location("akort_serve_trt", SERVE)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(REPO / "training"))


def _container_constant(name: str) -> set[str]:
    tree = ast.parse(SERVE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            call = node.value
            assert isinstance(call, ast.Call)
            return set(ast.literal_eval(call.args[0]))
    raise AssertionError(name)


# --- Pure rules ------------------------------------------------------------------------


def test_platform_and_container_agree_on_the_trtllm_flags() -> None:
    from app.services import inference

    assert _container_constant("TRTLLM_FLAGS") == set(inference.TRTLLM_FLAGS)
    assert _container_constant("TRTLLM_OPTION_KEYS") == set(inference.TRTLLM_OPTION_KEYS)


def test_trtllm_is_offered_only_when_its_image_is_present() -> None:
    from app.core.config import settings
    from app.services import inference_engines as engines

    assert engines.present_engines(None) == ["vllm"]
    assert engines.present_engines([settings.inference_vllm_image]) == ["vllm"]
    assert engines.present_engines([settings.inference_trtllm_image]) == ["vllm", "tensorrt-llm"]


def test_vllm_only_settings_are_named() -> None:
    from app.schemas.inference import SessionConfig
    from app.services import inference_engines as engines

    assert engines.unsupported_settings(SessionConfig()) == []
    changed = SessionConfig(attention_backend="flashinfer", enforce_eager=True)
    assert engines.unsupported_settings(changed) == ["attention_backend", "enforce_eager"]
    # Settings with an equivalent (context, parallelism, prefix cache, fp8 KV) are no obstacle.
    mapped = SessionConfig(
        max_model_len=8192, max_num_seqs=4, enable_prefix_caching=False, kv_cache_dtype="fp8"
    )
    assert engines.unsupported_settings(mapped) == []


@pytest.mark.parametrize(
    ("source", "full"),
    [
        ({"kind": "base_model"}, True),
        ({"kind": "model_version", "weights": "merged"}, True),
        ({"kind": "model_version", "weights": "full"}, True),
        ({"kind": "model_version", "weights": "lora"}, False),
        ({"kind": "model_version"}, False),
        ({"kind": "base_model", "pooling_mode": "embed"}, False),
    ],
)
def test_trtllm_serves_only_a_full_model(source: dict[str, Any], full: bool) -> None:
    from app.services import inference_engines as engines

    assert engines.serves_full_model(source) is full


def test_an_engine_that_cannot_load_the_architecture_is_refused_before_the_session() -> None:
    """vLLM 0.28 has no Qwen4; the session used to start and fail while loading the model."""
    from app.core.errors import ValidationError
    from app.services import inference_engines as engines

    with pytest.raises(ValidationError) as qwen4:
        engines.assert_engine_loads("vllm", {"kind": "base_model", "family": "qwen4_moe"})
    assert qwen4.value.code == "inference_engine_architecture"
    assert qwen4.value.detail == {"engine": "vllm", "family": "qwen4_moe", "engines": []}
    assert "GGUF" in qwen4.value.message and "local model" in qwen4.value.message

    # Gemma 4 and Muse Glimmer load on vLLM; TensorRT-LLM was not run with them.
    for family in ("gemma4", "gemma4_unified", "muse_glimmer"):
        engines.assert_engine_loads("vllm", {"family": family})
        with pytest.raises(ValidationError) as trt:
            engines.assert_engine_loads("tensorrt-llm", {"family": family})
        assert "choose vLLM" in trt.value.message

    # Families outside the table keep loading on both engines, as before.
    for source in ({"family": "qwen2"}, {"family": "gemma3"}, {"kind": "model_version"}):
        engines.assert_engine_loads("vllm", source)
        engines.assert_engine_loads("tensorrt-llm", source)


def test_the_engine_table_was_checked_against_the_pinned_vllm() -> None:
    """`FAMILY_GENERATION_ENGINES` was read from vLLM v0.28.0's model registry.

    When the vLLM image moves, check the table against the new registry (Qwen4 arrives
    in a later vLLM) and update this pin with it.
    """
    makefile = (REPO / "Makefile").read_text(encoding="utf-8")
    assert "VLLM_BASE_IMAGE ?= vllm/vllm-openai:v0.28.0" in makefile


def test_the_faster_engine_wins_at_the_highest_common_level() -> None:
    from app.services import inference_engines as engines

    measured = {"vllm": {1: 77.0, 4: 274.0, 8: 493.0}, "tensorrt-llm": {1: 80.0, 4: 258.0}}
    # At 8 only vLLM was measured; the highest common level is 4: vLLM is faster.
    assert engines.compare(measured) == ("vllm", 4)
    measured["tensorrt-llm"][8] = 520.0
    assert engines.compare(measured) == ("tensorrt-llm", 8)
    # A noise-sized gap (live: 0.5B, 8 requests, 1,355 vs 1,335) stays with vLLM.
    assert engines.compare({"vllm": {8: 1334.5}, "tensorrt-llm": {8: 1355.0}}) == ("vllm", 8)
    assert engines.compare({"vllm": {8: 493.0}}) == ("vllm", None)
    assert engines.compare({}) == ("vllm", None)


def test_failed_levels_do_not_count_as_measurements() -> None:
    from app.services import inference_engines as engines

    results = {
        "levels": [
            {"concurrency": 1, "succeeded": 16, "output_tok_s_total": 70.0},
            {"concurrency": 8, "succeeded": 0, "output_tok_s_total": 0.0},
            {"concurrency": "bozuk"},
        ]
    }
    assert engines._level_throughput(results) == {1: 70.0}


def test_the_kv_cache_fits_the_share_left_after_weights() -> None:
    from app.services import inference_engines as engines
    from app.services.inference_capacity import VllmEstimate

    # Qwen2.5-1.5B bf16, 4096 tokens: weights 2,938, KV 112, workspace 1,163 MB.
    estimate = VllmEstimate(
        weights_mb=2938,
        kv_cache_mb=112,
        runtime_mb=1163,
        needed_mb=4724,
        total_mb=7884,
        context_tokens=4096,
    )
    tokens = engines.kv_cache_tokens(estimate, 0.6)
    assert tokens is not None
    budget = 0.6 * 7884 / 1.1 - 2938 - 1163
    assert tokens == int(budget / (112 / 4096))
    # If the share does not cover the weights no cap is set (admission refuses anyway).
    assert engines.kv_cache_tokens(estimate, 0.3) is None


def test_unified_memory_vllm_gets_its_kv_cache_in_bytes() -> None:
    from app.services import inference_engines as engines
    from app.services.inference_capacity import VllmEstimate

    # GB10, Qwen2.5-0.5B, share 0.4: KV is what is left of the share after weights and workspace.
    estimate = VllmEstimate(
        weights_mb=942,
        kv_cache_mb=48,
        runtime_mb=764,
        needed_mb=1930,
        total_mb=124_542,
        context_tokens=4096,
    )
    budget = engines.kv_cache_budget_mb(estimate, 0.4)
    assert budget == pytest.approx(0.4 * 124_542 / 1.1 - 942 - 764)
    assert engines.kv_cache_budget_mb(estimate, 0.001) is None


def test_unified_memory_sessions_hold_only_what_they_need() -> None:
    """Live (2026-10-14, Spark): a 0.5B session reserved KV as large as the share (~48 GB)."""
    from app.schemas.inference import SessionConfig
    from app.services import inference_engines as engines
    from app.services.inference_capacity import VllmEstimate

    # GB10, Qwen2.5-0.5B, 4096 context: 12 KB of KV per token (48 MB / 4096).
    estimate = VllmEstimate(
        weights_mb=942,
        kv_cache_mb=48,
        runtime_mb=764,
        needed_mb=1930,
        total_mb=124_542,
        context_tokens=4096,
    )
    config = SessionConfig(max_model_len=4096, max_num_seqs=8)
    kv_mb, reserved = engines.unified_memory_plan(estimate, 0.4, config, explicit=False)
    assert kv_mb == 48 / 4096 * 8 * 4096 * engines.UNIFIED_KV_HEADROOM  # 768 MB
    assert reserved == 0.05, "only the needed share is reserved"
    # A hand-set share is kept; KV fills that share.
    full, kept = engines.unified_memory_plan(estimate, 0.4, config, explicit=True)
    assert kept == 0.4 and full == engines.kv_cache_budget_mb(estimate, 0.4)
    # If the need exceeds the share, up to the share.
    long = SessionConfig(max_model_len=131_072, max_num_seqs=64)
    capped, share = engines.unified_memory_plan(estimate, 0.2, long, explicit=False)
    assert capped == engines.kv_cache_budget_mb(estimate, 0.2) and share == 0.2


def test_the_container_sizes_the_kv_from_the_model_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """For a model without an architecture in the catalog (NVFP4), KV from its config.json."""
    serve = _serve_module()
    import common.memory_guard as guard

    monkeypatch.setattr(guard, "read_meminfo", lambda: {"MemTotal": 124_542})
    model = tmp_path / "model"
    model.mkdir()
    # Hybrid: only 1 of 4 layers is full attention; 2 KV heads, 256 dims.
    config = {
        "text_config": {
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
        }
    }
    (model / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (model / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 20 * 2**30}}), encoding="utf-8"
    )
    argv = [
        "--model",
        str(model),
        "--max-num-seqs",
        "4",
        "--max-model-len",
        "32768",
        "--gpu-memory-utilization",
        "0.4",
        "--kv-cache-dtype",
        "auto",
    ]
    per_token = 2 * 1 * 2 * 256 * 2
    assert serve.local_kv_bytes({}, argv) == int(per_token * 4 * 32768 * serve.KV_HEADROOM)
    fp8 = [*argv[:-1], "fp8"]
    assert serve.local_kv_bytes({}, fp8) == int(per_token / 2 * 4 * 32768 * serve.KV_HEADROOM)
    # If the share does not cover the weights no KV is given (vLLM reports it itself).
    small = [*argv]
    small[small.index("--gpu-memory-utilization") + 1] = "0.1"
    assert serve.local_kv_bytes({}, small) is None
    assert serve.local_kv_bytes({}, ["--model", str(tmp_path / "yok")]) is None


def test_the_container_hands_vllm_a_fixed_kv_cache_on_unified_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live (2026-10-14, Spark): vLLM failed to start when free memory grew during profiling."""
    serve = _serve_module()
    argv = ["python", "-m", "vllm", "--gpu-memory-utilization", "0.4", "--max-model-len", "4096"]
    spec = {"kv_cache_bytes": 40 * 2**30}
    monkeypatch.delenv("MTP_UNIFIED_MEMORY", raising=False)
    assert serve.unified_kv_args(spec, argv) == argv, "on a discrete GPU vLLM measures"
    monkeypatch.setenv("MTP_UNIFIED_MEMORY", "1")
    assert serve.unified_kv_args({}, argv) == argv, "left untouched when the KV is unknown"
    import common.memory_guard as guard

    monkeypatch.setattr(guard, "read_meminfo", lambda: {"MemTotal": 124_542, "MemFree": 27_850})
    out = serve.unified_kv_args(spec, argv)
    assert out[-2:] == ["--kv-cache-memory-bytes", str(40 * 2**30)]
    startup = float(out[out.index("--gpu-memory-utilization") + 1])
    assert startup < 0.4 and startup * 124_542 <= 27_850


def test_trtllm_flags_and_options_follow_the_typed_config() -> None:
    from app.schemas.inference import SessionConfig
    from app.services import inference

    config = SessionConfig(
        max_model_len=4096,
        max_num_seqs=8,
        reasoning_parser="deepseek_r1",
        kv_cache_dtype="fp8",
        dtype="bfloat16",
        enable_prefix_caching=False,
    )
    args = inference.trtllm_args(config)
    assert args[args.index("--max_seq_len") + 1] == "4096"
    assert args[args.index("--max_batch_size") + 1] == "8"
    # If no tokens per step are given, the context length (the benchmark setting).
    assert args[args.index("--max_num_tokens") + 1] == "4096"
    assert "--enable_chunked_prefill" in args
    assert args[args.index("--reasoning_parser") + 1] == "deepseek-r1"
    options = inference.trtllm_options(config, kv_cache_max_tokens=60_000)
    assert options == {
        "kv_cache_config": {
            "enable_block_reuse": False,
            "max_tokens": 60_000,
            "free_gpu_memory_fraction": 0.9,
            "dtype": "fp8",
        },
        "dtype": "bfloat16",
    }
    # Without an estimate, KV is the share's fraction of free memory.
    fallback = inference.trtllm_options(SessionConfig(), kv_cache_max_tokens=None)
    assert fallback["kv_cache_config"]["free_gpu_memory_fraction"] == 0.4
    assert "max_tokens" not in fallback["kv_cache_config"]


def test_the_report_writes_a_trtllm_command_for_a_trtllm_session() -> None:
    import shlex

    from app.models.inference import InferenceSession
    from app.services import inference

    record = InferenceSession(
        name="trt",
        source_json={
            "kind": "model_version",
            "weights": "merged",
            "merged_prefix": "exports/v/vllm-ready/e/merged",
            "engine_decision": {"engine": "tensorrt-llm", "kv_cache_max_tokens": 50_000},
        },
        engine="tensorrt-llm",
        config_json={},
        served_model_name="soc-v3",
    )
    lines = inference.serve_command(record).splitlines()
    argv = shlex.split(lines[-1])
    assert argv[:3] == ["trtllm-serve", "serve", "./merged"]
    assert argv[argv.index("--backend") + 1] == "pytorch"
    assert argv[-2:] == ["--extra_llm_api_options", "extra-llm-api.yaml"]
    options = json.loads(lines[1].lstrip("# ").strip())
    assert options["kv_cache_config"]["max_tokens"] == 50_000
    assert any("exports/v/vllm-ready/e/merged" in line for line in lines[:-1])


# --- Container ---------------------------------------------------------------------------


def test_the_container_builds_the_trtllm_command_and_refuses_unknown_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve = _serve_module()
    monkeypatch.setattr(serve, "WORKSPACE", tmp_path)
    spec = {
        "host": "0.0.0.0",
        "port": 8000,
        "trtllm_args": ["--max_seq_len", "4096", "--max_batch_size", "8"],
        "trtllm_options": {"kv_cache_config": {"max_tokens": 1000}},
    }
    argv = serve.trtllm_argv(spec, "/workspace/model/merged", None)
    assert argv[1:3] == ["serve", "/workspace/model/merged"]
    assert argv[argv.index("--backend") + 1] == "pytorch"
    options_path = Path(argv[argv.index("--extra_llm_api_options") + 1])
    assert json.loads(options_path.read_text()) == {"kv_cache_config": {"max_tokens": 1000}}

    with pytest.raises(RuntimeError, match="flag not allowed"):
        serve.trtllm_argv({**spec, "trtllm_args": ["--tp_size", "2"]}, "m", None)
    with pytest.raises(RuntimeError, match="setting not allowed"):
        serve.trtllm_argv({**spec, "trtllm_options": {"lora_config": {}}}, "m", None)
    with pytest.raises(RuntimeError, match="LoRA"):
        serve.trtllm_argv(spec, "m", tmp_path)


def test_the_container_converts_a_transformers_5_tokenizer_config(tmp_path: Path) -> None:
    """transformers 4.57 in TensorRT-LLM 1.2.1 cannot read a list-valued `extra_special_tokens`."""
    serve = _serve_module()
    config = {
        "tokenizer_class": "Qwen2Tokenizer",
        "eos_token": "<|im_end|>",
        "extra_special_tokens": ["<|im_start|>", "<|im_end|>"],
        "additional_special_tokens": ["<|im_end|>"],
    }
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    assert serve.tokenizer_compat(tmp_path) is True
    converted = json.loads((tmp_path / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert "extra_special_tokens" not in converted
    assert converted["additional_special_tokens"] == ["<|im_end|>", "<|im_start|>"]
    assert converted["eos_token"] == "<|im_end|>"
    # Left untouched if already in 4.x form or if the file is missing.
    assert serve.tokenizer_compat(tmp_path) is False
    assert serve.tokenizer_compat(tmp_path / "yok") is False


def test_only_inference_sessions_mount_the_kernel_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.compute import local_docker
    from app.core.config import settings

    def spec(template: str) -> Any:
        return SimpleNamespace(template_key=template, image_ref="akort/inference-vllm:1")

    labels = {local_docker.ENGINE_CACHE_LABEL: "/cache/engine"}
    mounts = local_docker._engine_cache_mounts(spec("inference-tensorrt-llm"), labels)
    assert [(m["Target"], m["Source"]) for m in mounts] == [
        ("/cache/engine", settings.inference_engine_cache_volume)
    ]
    # A vLLM session also keeps its compile cache on a persistent volume (live: 0.5B 135 s).
    assert len(local_docker._engine_cache_mounts(spec("inference-vllm"), labels)) == 1
    assert local_docker._engine_cache_mounts(spec("inference-pooling"), labels) == []
    assert local_docker._engine_cache_mounts(spec("llm-sft-lora"), labels) == []
    # An old image that lacks the directory (live, Arch 2026-10-15: PermissionError):
    # the volume is not mounted, the session opens without a cache.
    assert local_docker._engine_cache_mounts(spec("inference-vllm"), {}) == []
    assert local_docker._engine_cache_mounts(spec("inference-vllm"), None) == []
    # An image built as DaVinci carries the old label and keeps its cache.
    legacy = {"org.davinci.engine-cache": "/cache/engine"}
    assert len(local_docker._engine_cache_mounts(spec("inference-vllm"), legacy)) == 1
    assert local_docker.ENGINE_CACHE_ENV["VLLM_CACHE_ROOT"].startswith("/cache/engine")
    # If the driver cache stays on tmpfs, graph capture compiles ~60 s on every start.
    assert local_docker.ENGINE_CACHE_ENV["CUDA_CACHE_PATH"].startswith("/cache/engine")
    assert int(local_docker.ENGINE_CACHE_ENV["CUDA_CACHE_MAXSIZE"]) >= 2**30
    monkeypatch.setattr(settings, "inference_engine_cache_volume", "")
    assert local_docker._engine_cache_mounts(spec("inference-tensorrt-llm"), labels) == []


def test_the_trtllm_image_is_allowed_to_run() -> None:
    from app.compute import local_docker
    from app.core.config import settings

    assert settings.inference_trtllm_image in local_docker.allowed_images()


# --- With database: choice and session ---------------------------------------------------


async def _offer_trtllm(present: bool) -> None:
    """A single `local-docker` node with a heartbeat; with or without the TensorRT-LLM image."""
    from app.core.config import settings
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.infra import ComputeNode, ComputeProviderRecord
    from sqlalchemy import select

    images = [settings.inference_vllm_image]
    if present:
        images.append(settings.inference_trtllm_image)
    async with session_scope() as session:
        provider = (
            await session.execute(
                select(ComputeProviderRecord).where(ComputeProviderRecord.kind == "local-docker")
            )
        ).scalar_one_or_none()
        if provider is None:
            provider = ComputeProviderRecord(kind="local-docker", name="local-docker")
            session.add(provider)
            await session.flush()
        node = (
            await session.execute(
                select(ComputeNode).where(ComputeNode.hostname == "trt-test-node")
            )
        ).scalar_one_or_none()
        if node is None:
            node = ComputeNode(
                provider_id=provider.id,
                hostname="trt-test-node",
                backend="cuda",
                unified_memory=False,
                vram_total_mb=8188,
                status="online",
            )
            session.add(node)
        node.last_heartbeat_at = utcnow()
        node.meta_json = {**(node.meta_json or {}), "inference_images": images}


async def _drop_test_node() -> None:
    from app.db.session import session_scope
    from app.models.infra import ComputeNode
    from sqlalchemy import delete

    async with session_scope() as session:
        await session.execute(delete(ComputeNode).where(ComputeNode.hostname == "trt-test-node"))


@pytest.fixture
async def offer_trtllm() -> Any:
    """Sets the images the node reports; the node is deleted after the test (so other tests
    do not see a `local-docker` node)."""
    yield _offer_trtllm
    await _drop_test_node()


async def _choose(requested: str, source: dict[str, Any], **ids: Any) -> Any:
    from app.db.session import session_scope
    from app.schemas.inference import SessionConfig
    from app.services import inference_engines as engines

    config = ids.pop("config", None) or SessionConfig()
    async with session_scope() as session:
        return await engines.choose(
            session,
            requested=requested,
            source=source,
            config=config,
            base_model_id=ids.get("base_model_id"),
            model_version_id=ids.get("model_version_id"),
        )


async def _measured_session(
    project_id: Any, base_model_id: Any, engine: str, levels: dict[int, float]
) -> None:
    from app.db.session import session_scope
    from app.models.inference import InferenceBenchmark, InferenceSession

    async with session_scope() as session:
        record = InferenceSession(
            project_id=project_id,
            name=f"olcum-{engine}",
            base_model_id=base_model_id,
            source_json={"kind": "base_model", "label": "Qwen"},
            engine=engine,
            provider_kind="local-docker",
            config_json={},
            served_model_name="qwen",
            status="stopped",
            ttl_minutes=30,
        )
        session.add(record)
        await session.flush()
        session.add(
            InferenceBenchmark(
                project_id=project_id,
                session_id=record.id,
                status="completed",
                results_json={
                    "levels": [
                        {"concurrency": c, "succeeded": 16, "output_tok_s_total": rate}
                        for c, rate in levels.items()
                    ]
                },
            )
        )


@pytest.mark.integration
@requires_docker
async def test_the_engine_choice_follows_the_image_weights_settings_and_measurements(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, offer_trtllm: Any
) -> None:
    from app.core.config import settings
    from app.core.errors import ValidationError
    from app.schemas.inference import SessionConfig

    from .test_inference import _base_model_id

    monkeypatch.setattr(settings, "compute_provider", "local-docker")
    base_id = await _base_model_id()
    base = {"kind": "base_model", "label": "Qwen"}
    lora = {"kind": "model_version", "weights": "lora"}

    await offer_trtllm(False)
    decision = await _choose("auto", base, base_model_id=base_id)
    assert (decision.engine, decision.reason) == ("vllm", "only_engine")
    with pytest.raises(ValidationError) as missing:
        await _choose("tensorrt-llm", base, base_model_id=base_id)
    assert missing.value.code == "inference_engine_unavailable"

    await offer_trtllm(True)
    assert (await _choose("auto", lora, model_version_id=uuid.uuid4())).reason == "adapter_weights"
    with pytest.raises(ValidationError) as adapter:
        await _choose("tensorrt-llm", lora, model_version_id=uuid.uuid4())
    assert adapter.value.code == "inference_engine_needs_full_model"
    eager = SessionConfig(enforce_eager=True)
    assert (await _choose("auto", base, base_model_id=base_id, config=eager)).reason == (
        "vllm_settings"
    )
    with pytest.raises(ValidationError) as setting:
        await _choose("tensorrt-llm", base, base_model_id=base_id, config=eager)
    assert setting.value.code == "inference_engine_setting_unsupported"
    assert setting.value.detail == {"fields": ["enforce_eager"]}

    # No measurement: vLLM. Also vLLM if only one engine was measured.
    assert (await _choose("auto", base, base_model_id=base_id)).reason == "not_measured"
    await _measured_session(seeded["project_id"], base_id, "vllm", {1: 77.0, 8: 493.0})
    only_vllm = await _choose("auto", base, base_model_id=base_id)
    assert only_vllm.reason == "not_measured"
    assert only_vllm.measured == {"vllm": {"concurrency": 8, "tok_s": 493.0}}

    # Both engines measured: the faster one at the highest common level.
    await _measured_session(seeded["project_id"], base_id, "tensorrt-llm", {1: 72.0, 8: 464.0})
    slower = await _choose("auto", base, base_model_id=base_id)
    assert (slower.engine, slower.reason, slower.compared_at) == ("vllm", "measured", 8)
    assert slower.measured == {
        "vllm": {"concurrency": 8, "tok_s": 493.0},
        "tensorrt-llm": {"concurrency": 8, "tok_s": 464.0},
    }
    await _measured_session(seeded["project_id"], base_id, "tensorrt-llm", {8: 540.0})
    faster = await _choose("auto", base, base_model_id=base_id)
    assert (faster.engine, faster.reason) == ("tensorrt-llm", "measured")
    # An explicit choice ignores measurements.
    assert (await _choose("vllm", base, base_model_id=base_id)).engine == "vllm"


async def _stop_active_sessions() -> None:
    """Sessions left open by other tests must not fill the unified memory cap (50%)."""
    from app.db.session import session_scope
    from app.models.inference import InferenceSession
    from app.services import inference
    from sqlalchemy import update

    async with session_scope() as session:
        await session.execute(
            update(InferenceSession)
            .where(InferenceSession.status.in_(inference.ACTIVE))
            .values(status="stopped")
        )


async def _close_session(session_id: str) -> None:
    """A queued session holds its share; keep it out of later tests' memory accounting."""
    from app.db.session import session_scope
    from app.models.inference import InferenceSession

    async with session_scope() as session:
        record = await session.get(InferenceSession, uuid.UUID(session_id))
        if record is not None:
            record.status = "stopped"


@pytest.mark.integration
@requires_docker
async def test_a_trtllm_session_records_its_decision_and_kv_budget(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    offer_trtllm: Any,
) -> None:
    from app.api.v1 import inference as api
    from app.core.config import settings

    from .test_inference import _base_model_id

    monkeypatch.setattr(settings, "compute_provider", "local-docker")

    async def fake_enqueue(*args: Any, **kwargs: Any) -> str:
        return "test"

    monkeypatch.setattr(api, "enqueue", fake_enqueue)
    await offer_trtllm(True)
    options = await client.get("/api/v1/inference/options", headers=researcher_headers)
    assert options.json()["engines"] == ["vllm", "tensorrt-llm"]
    payload = {
        "project_id": str(seeded["project_id"]),
        "name": "trt deneme",
        "base_model_id": str(await _base_model_id()),
        "engine": "tensorrt-llm",
    }
    created = await client.post(
        "/api/v1/inference/sessions", json=payload, headers=researcher_headers
    )
    assert created.status_code == 201, created.text
    body = created.json()
    await _close_session(body["id"])
    assert body["engine"] == "tensorrt-llm"
    decision = body["source_json"]["engine_decision"]
    assert (decision["requested"], decision["reason"]) == ("tensorrt-llm", "requested")
    assert body["memory_fraction"] > 0
    # The share is held as in vLLM; if an estimate could be built, the KV token cap is written.
    if "kv_cache_max_tokens" in decision:
        assert decision["kv_cache_max_tokens"] > 0
    # On a Mac (local-process) there is no engine choice.
    monkeypatch.setattr(settings, "compute_provider", "local-process")
    mac = await client.post("/api/v1/inference/sessions", json=payload, headers=researcher_headers)
    assert mac.status_code == 422 and mac.json()["code"] == "inference_engine_unavailable"


async def _inference_only_base_model(family: str, **fields: Any) -> uuid.UUID:
    """A catalog row like an imported vision-language model of the new generation."""
    from app.db.session import session_scope
    from app.models.model import BaseModelCatalog
    from sqlalchemy import select

    async with session_scope() as session:
        source = (
            await session.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.key == "qwen2.5-0.5b-instruct")
            )
        ).scalar_one()
        skipped = {"id", "key", "display_name", "hf_id", "local_path", "created_at", "updated_at"}
        values = {
            column.key: getattr(source, column.key)
            for column in BaseModelCatalog.__table__.columns
            if column.key not in skipped
        }
        suffix = uuid.uuid4().hex[:8]
        row = BaseModelCatalog(
            **{**values, "family": family, "task_types": ["inference"], **fields},
            key=f"{family}-{suffix}",
            display_name=f"{family} {suffix}",
            hf_id=f"akort-test/{family}-{suffix}",
        )
        session.add(row)
        await session.flush()
        return row.id


@pytest.mark.integration
@requires_docker
async def test_a_session_the_engine_cannot_load_is_refused_with_the_gguf_route(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    offer_trtllm: Any,
) -> None:
    from app.api.v1 import inference as api
    from app.core.config import settings

    monkeypatch.setattr(settings, "compute_provider", "local-docker")
    queued: list[str] = []

    async def fake_enqueue(*args: Any, **kwargs: Any) -> str:
        queued.append("session")
        return "test"

    monkeypatch.setattr(api, "enqueue", fake_enqueue)
    await offer_trtllm(False)
    payload = {
        "project_id": str(seeded["project_id"]),
        "name": "qwen4",
        "base_model_id": str(await _inference_only_base_model("qwen4_moe")),
    }
    refused = await client.post(
        "/api/v1/inference/sessions", json=payload, headers=researcher_headers
    )
    assert refused.status_code == 422, refused.text
    assert refused.json()["code"] == "inference_engine_architecture"
    assert queued == []

    # Gemma 4 opens on vLLM like any other inference-only model.
    gemma4 = {**payload, "base_model_id": str(await _inference_only_base_model("gemma4"))}
    created = await client.post(
        "/api/v1/inference/sessions", json=gemma4, headers=researcher_headers
    )
    assert created.status_code == 201, created.text
    await _close_session(created.json()["id"])
    assert created.json()["engine"] == "vllm"
    assert created.json()["source_json"]["family"] == "gemma4"

    # Full weights are estimated even when the model is inference-only. Live (RTX 4060
    # 8 GB) Gemma 4 E2B's 10 GB of BF16 weights were admitted and vLLM ran out of memory.
    e2b = {
        "param_count": 5_123_178_051,
        "hidden_size": 1536,
        "num_layers": 35,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "vocab_size": 262144,
    }
    too_large = await client.post(
        "/api/v1/inference/sessions",
        json={**payload, "base_model_id": str(await _inference_only_base_model("gemma4", **e2b))},
        headers=researcher_headers,
    )
    assert too_large.status_code == 422, too_large.text
    assert too_large.json()["code"] == "inference_model_too_large"
    # Pre-quantized weights are not parameters x dtype; they are not estimated.
    quantized = await client.post(
        "/api/v1/inference/sessions",
        json={
            **payload,
            "base_model_id": str(
                await _inference_only_base_model("gemma4", **e2b, weights_quantization="modelopt")
            ),
        },
        headers=researcher_headers,
    )
    assert quantized.status_code == 201, quantized.text
    await _close_session(quantized.json()["id"])


@pytest.mark.integration
@requires_docker
async def test_the_starter_launches_trtllm_with_its_image_flags_and_options(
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
    provider = _ProcessProvider()
    monkeypatch.setattr(inference_runner, "get_provider", lambda: provider)
    monkeypatch.setattr(inference_runner, "HEALTH_POLL_SECONDS", 0.05)
    async with session_scope() as session:
        record = InferenceSession(
            project_id=seeded["project_id"],
            name="trt",
            source_json={
                "kind": "model_version",
                "label": "soc v3",
                "base_model_ref": "Qwen/Qwen2.5-1.5B-Instruct",
                "checkpoint_prefix": "runs/r/checkpoints/step-9",
                "weights": "merged",
                "merged_prefix": "exports/v/vllm-ready/e/merged",
                "merged_bucket": settings.s3_bucket_exports,
                "engine_decision": {"engine": "tensorrt-llm", "kv_cache_max_tokens": 40_000},
            },
            engine="tensorrt-llm",
            provider_kind="local-process",
            config_json=SessionConfig(max_model_len=2048).model_dump(),
            served_model_name="soc-v3",
            status="queued",
            ttl_minutes=30,
        )
        session.add(record)
        await session.flush()
        session_id = record.id
    await inference_runner.start_inference_session({}, str(session_id))
    spec = provider.spec
    assert spec is not None
    assert spec.image_ref == settings.inference_trtllm_image
    assert spec.template_key == "inference-tensorrt-llm" and spec.gpu_required
    assert spec.config["engine"] == "tensorrt-llm" and spec.config["vllm_args"] == []
    args = spec.config["trtllm_args"]
    assert args[args.index("--max_seq_len") + 1] == "2048"
    assert spec.config["trtllm_options"]["kv_cache_config"]["max_tokens"] == 40_000
    assert spec.config["checkpoint_prefix"] == "exports/v/vllm-ready/e/merged"
    await provider.terminate(provider.handle, grace_seconds=0)
    async with session_scope() as session:
        started = await session.get(InferenceSession, session_id)
        assert started is not None
        started.status = "stopped"


@pytest.mark.integration
@requires_docker
async def test_a_unified_memory_vllm_session_records_its_kv_bytes(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    offer_trtllm: Any,
) -> None:
    from app.api.v1 import inference as api
    from app.core.config import settings
    from app.services import inference

    from .test_inference import _base_model_id

    monkeypatch.setattr(settings, "compute_provider", "local-docker")

    async def unified(_session: Any) -> bool:
        return True

    async def fake_enqueue(*args: Any, **kwargs: Any) -> str:
        return "test"

    monkeypatch.setattr(inference, "unified_memory", unified)
    monkeypatch.setattr(api, "enqueue", fake_enqueue)
    await offer_trtllm(False)
    await _stop_active_sessions()
    created = await client.post(
        "/api/v1/inference/sessions",
        json={
            "project_id": str(seeded["project_id"]),
            "name": "spark vllm",
            "base_model_id": str(await _base_model_id()),
        },
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    body = created.json()
    await _close_session(body["id"])
    assert body["engine"] == "vllm"
    decision = body["source_json"]["engine_decision"]
    if "kv_cache_bytes" not in decision:
        pytest.skip("the catalog has no architecture for this model; no estimate possible")
    assert decision["kv_cache_bytes"] > 0
    # On unified memory a session holds its need, not the preset's share (0.4).
    assert body["memory_fraction"] < 0.4
    assert body["config_json"]["gpu_memory_utilization"] == body["memory_fraction"]


def test_the_export_check_sizes_its_kv_cache_from_the_model_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    sys.path.insert(0, str(REPO / "training"))
    try:
        spec = importlib.util.spec_from_file_location(
            "akort_vllm_export", REPO / "training" / "export" / "vllm_export.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(REPO / "training"))
    # Qwen2.5-1.5B: 28 layers, 2 KV heads, 128 dims.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": 28,
                "num_attention_heads": 12,
                "num_key_value_heads": 2,
                "hidden_size": 1536,
            }
        ),
        encoding="utf-8",
    )
    per_token = 2 * 28 * 2 * 128 * 2
    assert module.unified_kv_bytes(str(tmp_path), 2048) == per_token * 2048 * 2 + 256 * 2**20
    assert module.unified_kv_bytes(str(tmp_path / "yok"), 2048) is None
