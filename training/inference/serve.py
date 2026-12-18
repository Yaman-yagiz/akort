"""Engine of the inference session: opens the model in an OpenAI-compatible server.

The platform writes `config.json` (backend/app/workers/inference_runner.py):
  engine              "vllm" | "tensorrt-llm" (NVIDIA) | "transformers" (Mac, MPS / CPU)
                      | "llama.cpp" (GGUF; image on NVIDIA, host llama-server on Mac)
  served_model_name   the clients' `model` field
  base_model_ref      base model repo or path
  checkpoint_prefix   weights of the registry version (S3), else empty;
                      when serving from a merged export, its directory
  weights_bucket      bucket of the weights (checkpoint: artifacts, export: exports)
  host / port         address to listen on (container network or 127.0.0.1)
  vllm_args           vLLM flags the platform built from the allowlist
  trtllm_args         TensorRT-LLM: `trtllm-serve` flags (allowlist)
  trtllm_options      TensorRT-LLM: LLM API settings (KV cache, dtype); YAML
  llamacpp_args       llama.cpp: `llama-server` flags (allowlist)
  llama_server_bin    llama.cpp, on the host: path to the binary (empty: PATH)
  kv_cache_bytes      vLLM, unified memory: KV cache size (bytes); when given,
                      vLLM does not profile memory (see unified_kv_args)

Flags are checked AGAIN here: a flag not on the list does not start the
engine. The command runs without a shell, as an argument list.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, "/app")

from common.reporter import WORKSPACE, download_prefix, load_config

# Same list as backend/app/services/inference.VLLM_FLAGS
# (tests/test_inference.py checks they are equal).
VLLM_FLAGS = frozenset(
    {
        "--max-model-len",
        "--gpu-memory-utilization",
        "--max-num-seqs",
        "--max-num-batched-tokens",
        "--dtype",
        "--kv-cache-dtype",
        "--enable-prefix-caching",
        "--no-enable-prefix-caching",
        "--enable-chunked-prefill",
        "--async-scheduling",
        "--enforce-eager",
        "--language-model-only",
        "--trust-remote-code",
        "--attention-backend",
        "--moe-backend",
        "--speculative-config",
        "--load-format",
        "--reasoning-parser",
        "--tool-call-parser",
        "--enable-auto-tool-choice",
        "--kv-cache-memory-bytes",
    }
)
# Same as backend/app/services/inference.TRTLLM_FLAGS and TRTLLM_OPTION_KEYS
# (tests/test_inference_engines.py checks they are equal).
TRTLLM_FLAGS = frozenset(
    {
        "--max_seq_len",
        "--max_batch_size",
        "--max_num_tokens",
        "--trust_remote_code",
        "--reasoning_parser",
        "--enable_chunked_prefill",
    }
)
TRTLLM_OPTION_KEYS = frozenset({"kv_cache_config", "dtype"})
# Same as backend/app/services/inference.LLAMACPP_FLAGS (tests/test_llamacpp_engine.py checks).
LLAMACPP_FLAGS = frozenset(
    {
        "--ctx-size",
        "--parallel",
        "--n-gpu-layers",
        "--jinja",
        "--cache-type-k",
        "--cache-type-v",
        "--reasoning-format",
        "--batch-size",
        "--ubatch-size",
    }
)
# LoRA rank values vLLM accepts.
LORA_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)


def log(message: str) -> None:
    print(f"[serve] {message}", flush=True)


def resolve_weights(spec: dict[str, Any]) -> tuple[str, Path | None, Path | None]:
    """(base model reference, adapter directory, full model directory).

    If the requested weights do not download, the base model is NOT served
    SILENTLY: the session would have measured a different model.
    """
    base = spec.get("base_model_ref")
    prefix = spec.get("checkpoint_prefix")
    if not prefix:
        if not base:
            raise RuntimeError("No model reference (base_model_ref).")
        return str(base), None, None
    target = WORKSPACE / "model"
    count = download_prefix(str(prefix), target, bucket=spec.get("weights_bucket") or None)
    if not count or not any(target.rglob("*")):
        raise RuntimeError(
            f"Could not download the checkpoint: {prefix}. Did not fall back to the base model."
        )
    log(f"Checkpoint downloaded: {count} files ({prefix}).")
    adapters = sorted(target.rglob("adapter_config.json"))
    if adapters:
        if not base:
            raise RuntimeError("No base model reference for the LoRA adapter.")
        return str(base), adapters[0].parent, None
    configs = sorted(target.rglob("config.json"))
    if configs:
        return str(configs[0].parent), None, configs[0].parent
    raise RuntimeError(
        "The checkpoint has neither an adapter nor a full model: "
        f"{sorted(p.name for p in target.rglob('*'))[:10]}"
    )


def lora_rank(adapter_dir: Path) -> int:
    """The adapter's rank, rounded up to the nearest value vLLM accepts."""
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    rank = int(config.get("r") or 16)
    return next((value for value in LORA_RANKS if value >= rank), LORA_RANKS[-1])


def vllm_argv(spec: dict[str, Any], model: str, adapter_dir: Path | None) -> list[str]:
    extra = [str(arg) for arg in spec.get("vllm_args") or []]
    unknown = [arg for arg in extra if arg.startswith("--") and arg not in VLLM_FLAGS]
    if unknown:
        raise RuntimeError(f"vLLM flag not allowed: {unknown}")
    served = str(spec["served_model_name"])
    argv = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--host",
        str(spec["host"]),
        "--port",
        str(spec["port"]),
        "--tensor-parallel-size",
        "1",
    ]
    if adapter_dir is not None:
        # The client's `model` name selects the adapter; the base model is served
        # under a separate name.
        argv += [
            "--served-model-name",
            f"{served}-base",
            "--enable-lora",
            "--lora-modules",
            f"{served}={adapter_dir}",
            "--max-lora-rank",
            str(lora_rank(adapter_dir)),
        ]
    else:
        argv += ["--served-model-name", served]
    return argv + extra


def llamacpp_argv(spec: dict[str, Any], model: str) -> list[str]:
    """`llama-server` command: GGUF file, address, the client's `model` name + allowlist.

    In a container the binary is inside the image (`LLAMA_SERVER_BIN`); on Mac
    (local-process) it is the host install (`brew install llama.cpp`) or the
    path the platform reports.
    """
    extra = [str(arg) for arg in spec.get("llamacpp_args") or []]
    unknown = [arg for arg in extra if arg.startswith("--") and arg not in LLAMACPP_FLAGS]
    if unknown:
        raise RuntimeError(f"llama.cpp flag not allowed: {unknown}")
    binary = (
        str(spec.get("llama_server_bin") or "")
        or os.environ.get("LLAMA_SERVER_BIN", "")
        or shutil.which("llama-server")
        or ""
    )
    if not binary or not Path(binary).is_file():
        raise RuntimeError(
            "llama-server not found. On NVIDIA build the image (make build-inference-llamacpp); "
            "on a Mac, brew install llama.cpp or set LLAMA_SERVER_BIN in .env."
        )
    if not Path(model).is_file():
        raise RuntimeError(f"GGUF file not found: {model}")
    return [
        binary,
        "--model",
        model,
        "--host",
        str(spec["host"]),
        "--port",
        str(spec["port"]),
        "--alias",
        str(spec["served_model_name"]),
        *extra,
    ]


def tokenizer_compat(model_dir: Path) -> bool:
    """Convert the tokenizer config written by transformers 5 to a form 4.x can read.

    TensorRT-LLM 1.2.1 ships with transformers 4.57. transformers 5 writes
    `extra_special_tokens` as a list; 4.57 expects a dict and cannot open the
    tokenizer at all (`'list' object has no attribute 'keys'`). The list is
    moved to the 4.x equivalent `additional_special_tokens`; token ids do
    not change (live check: Qwen2.5, same ids in both versions).
    """
    path = model_dir / "tokenizer_config.json"
    if not path.exists():
        return False
    config = json.loads(path.read_text(encoding="utf-8"))
    extra = config.get("extra_special_tokens")
    if not isinstance(extra, list):
        return False
    config.pop("extra_special_tokens")
    existing = config.get("additional_special_tokens") or []
    config["additional_special_tokens"] = list(dict.fromkeys([*existing, *extra]))
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    return True


def trtllm_argv(spec: dict[str, Any], model: str, adapter_dir: Path | None) -> list[str]:
    """`trtllm-serve` command; LLM API settings come from a YAML file in the work dir."""
    if adapter_dir is not None:
        raise RuntimeError(
            "TensorRT-LLM does not serve a LoRA adapter; a merged model or full weights "
            "are required."
        )
    extra = [str(arg) for arg in spec.get("trtllm_args") or []]
    unknown = [arg for arg in extra if arg.startswith("--") and arg not in TRTLLM_FLAGS]
    if unknown:
        raise RuntimeError(f"TensorRT-LLM flag not allowed: {unknown}")
    options = dict(spec.get("trtllm_options") or {})
    unknown_keys = sorted(set(options) - TRTLLM_OPTION_KEYS)
    if unknown_keys:
        raise RuntimeError(f"TensorRT-LLM setting not allowed: {unknown_keys}")
    options_path = WORKSPACE / "trtllm-options.yaml"
    # JSON is valid YAML; no separate YAML library is needed.
    options_path.write_text(json.dumps(options, indent=2), encoding="utf-8")
    serve_bin = shutil.which("trtllm-serve") or "trtllm-serve"
    return [
        serve_bin,
        "serve",
        model,
        "--host",
        str(spec["host"]),
        "--port",
        str(spec["port"]),
        "--backend",
        "pytorch",
        *extra,
        "--extra_llm_api_options",
        str(options_path),
    ]


# On unified memory KV is sized to the need: concurrent sequences x context,
# doubled for the prefix cache (backend/app/services/inference_engines.UNIFIED_KV_HEADROOM).
KV_HEADROOM = 2.0
# What the engine holds besides weights and KV (CUDA context, graphs, compilation).
RUNTIME_RESERVE_BYTES = 2 * 2**30


def _argv_value(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv[:-1] else None


def _model_file(model: str, name: str) -> dict[str, Any] | None:
    """A small JSON file of the model: from the local directory or the Hub (cached)."""
    path = Path(model) / name
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        if Path(model).exists():
            return None
        from huggingface_hub import hf_hub_download

        return json.loads(Path(hf_hub_download(model, name)).read_text(encoding="utf-8"))
    except Exception as exc:  # file missing or Hub unreachable: memory is profiled
        log(f"Could not read {name} ({type(exc).__name__}); KV not given in bytes.")
        return None


def local_kv_bytes(spec: dict[str, Any], argv: list[str]) -> int | None:
    """KV bytes from the model's files when the platform could not give them (no
    architecture in the catalog).

    KV per token is `2 x full-attention layers x KV heads x head dim x element`;
    in hybrid (linear-attention) models only full-attention layers count.
    The need is `max_num_seqs x max_model_len x 2`; it is capped by what is left
    of the share after weights and the runtime reserve. If it cannot be
    computed, None: vLLM profiles.
    """
    model = _argv_value(argv, "--model")
    seqs = _argv_value(argv, "--max-num-seqs")
    context = _argv_value(argv, "--max-model-len")
    share = _argv_value(argv, "--gpu-memory-utilization")
    if not (model and seqs and context and share):
        return None
    config = _model_file(model, "config.json")
    if not config:
        return None
    text = config.get("text_config") or config
    layers = int(text.get("num_hidden_layers") or 0)
    layer_types = text.get("layer_types") or []
    if layer_types:
        layers = sum(1 for kind in layer_types if "full" in str(kind) or kind == "attention")
    heads = int(text.get("num_attention_heads") or 0)
    kv_heads = int(text.get("num_key_value_heads") or heads)
    hidden = int(text.get("hidden_size") or 0)
    head_dim = int(text.get("head_dim") or (hidden // heads if heads else 0))
    if not (layers and kv_heads and head_dim):
        return None
    element = 1 if (_argv_value(argv, "--kv-cache-dtype") or "auto").startswith("fp8") else 2
    per_token = 2 * layers * kv_heads * head_dim * element
    need = int(per_token * int(seqs) * int(context) * KV_HEADROOM)
    index = _model_file(model, "model.safetensors.index.json") or {}
    weights = int((index.get("metadata") or {}).get("total_size") or 0)
    from common.memory_guard import read_meminfo

    total = (read_meminfo().get("MemTotal") or 0) * 2**20
    # If the weight size is unknown (single-file model) the cap is the share alone.
    cap = int(float(share) * total) - weights - RUNTIME_RESERVE_BYTES
    if cap <= 0:
        return None
    kv = min(need, cap)
    log(
        f"KV from the model's files: {per_token} bytes/token, need {need / 2**30:.1f} GiB, "
        f"left of the share {cap / 2**30:.1f} GiB -> {kv / 2**30:.1f} GiB."
    )
    return kv


def unified_kv_args(spec: dict[str, Any], argv: list[str]) -> list[str]:
    """On unified memory (DGX Spark) pass the KV size to vLLM in bytes.

    vLLM sizes KV by profiling free memory and stops if free memory grows
    during profiling ("Error in memory profiling"). On unified memory the
    page cache and other containers shutting down can raise free memory at
    any time. Live (2026-10-14, Spark): free memory rose from 109.09 to
    110.89 GiB during profiling and the session did not open. If the KV size
    was computed from the platform's share, no profiling happens; the
    startup check ratio is lowered to the current free memory
    (`memory_guard.unified_startup_utilization`).
    """
    if str(os.environ.get("MTP_UNIFIED_MEMORY") or "") != "1":
        return argv
    kv_bytes = spec.get("kv_cache_bytes") or local_kv_bytes(spec, argv)
    if not kv_bytes:
        return argv
    from common.memory_guard import unified_startup_utilization

    out = list(argv)
    if "--gpu-memory-utilization" in out:
        index = out.index("--gpu-memory-utilization") + 1
        requested = float(out[index])
        startup = unified_startup_utilization(requested)
        out[index] = f"{startup:g}"
        log(
            f"Unified memory: KV fixed at {int(kv_bytes) / 2**30:.1f} GiB; startup check "
            f"fraction {requested:g} -> {startup:g} (current free memory)."
        )
    return [*out, "--kv-cache-memory-bytes", str(int(kv_bytes))]


def main() -> int:
    spec = load_config()
    engine = spec.get("engine")
    base, adapter_dir, full_dir = resolve_weights(spec)
    if engine == "vllm":
        model = str(full_dir) if full_dir is not None else base
        argv = unified_kv_args(spec, vllm_argv(spec, model, adapter_dir))
        log("Starting vLLM: " + " ".join(argv[2:]))
        os.execv(argv[0], argv)  # noqa: S606 - fixed interpreter, argument list
    if engine == "tensorrt-llm":
        model = str(full_dir) if full_dir is not None else base
        if full_dir is not None and tokenizer_compat(full_dir):
            log(
                "Converted the tokenizer setting to the transformers 4.x format "
                "(extra_special_tokens)."
            )
        argv = trtllm_argv(spec, model, adapter_dir)
        log("Starting TensorRT-LLM: " + " ".join(argv[1:]))
        os.execv(argv[0], argv)  # noqa: S606 - fixed binary, argument list
    if engine == "llama.cpp":
        if adapter_dir is not None or full_dir is not None:
            raise RuntimeError("llama.cpp serves only the GGUF file in the catalog.")
        argv = llamacpp_argv(spec, base)
        log("Starting llama.cpp: " + " ".join(argv[1:]))
        os.execv(argv[0], argv)  # noqa: S606 - fixed binary, argument list
    if engine == "transformers":
        from inference.hf_server import serve

        serve(spec, base_ref=base, adapter_dir=adapter_dir, full_dir=full_dir)
        return 0
    raise RuntimeError(f"Unknown engine: {engine!r}")


if __name__ == "__main__":
    sys.exit(main())
