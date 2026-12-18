"""vllm-ready export: merged HF format + loadability check.

If the check fails, the export becomes `failed` (Section 9.1).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, "/app")

from common.memory_guard import unified_startup_utilization, vllm_gpu_memory_utilization

from export.common import log, tool_versions, write_result
from export.merge_export import export_merged


def unified_kv_bytes(model_path: str, max_model_len: int) -> int | None:
    """KV cache of the check (bytes): two sequences x `max_model_len` tokens, from the config.

    On unified memory vLLM's memory profiling is unreliable (the file cache
    changes free memory during profiling); when KV is given in bytes no
    profiling is done (training/inference/serve.py, `unified_kv_args`). If the
    config cannot be read, None: vLLM profiles as before.
    """
    try:
        config = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    config = config.get("text_config") or config
    layers = config.get("num_hidden_layers")
    heads = config.get("num_attention_heads")
    hidden = config.get("hidden_size")
    kv_heads = config.get("num_key_value_heads") or heads
    head_dim = config.get("head_dim") or (hidden // heads if hidden and heads else None)
    if not (layers and kv_heads and head_dim):
        return None
    per_token = 2 * int(layers) * int(kv_heads) * int(head_dim) * 2
    return per_token * int(max_model_len) * 2 + 256 * 1024 * 1024


def verify_with_vllm(model_path: str, max_model_len: int) -> dict[str, Any]:
    """Dry-run load with vLLM and a single-prompt generation."""
    from vllm import LLM, SamplingParams

    started = time.time()
    # On unified memory (DGX Spark) the ratio is computed from the current free
    # memory (BUG-DEPLOY-12; see common/memory_guard.py).
    utilization, basis = vllm_gpu_memory_utilization()
    extra: dict[str, Any] = {}
    if os.environ.get("MTP_UNIFIED_MEMORY") == "1":
        kv_bytes = unified_kv_bytes(model_path, max_model_len)
        if kv_bytes is not None:
            extra["kv_cache_memory_bytes"] = kv_bytes
            utilization = unified_startup_utilization(utilization)
            basis = f"{basis}, KV {kv_bytes // 2**20} MB sabit"
    log(f"vLLM gpu_memory_utilization={utilization} ({basis})")
    engine = LLM(
        model=model_path,
        max_model_len=max_model_len,
        gpu_memory_utilization=utilization,
        enforce_eager=True,
        dtype="bfloat16",
        **extra,
    )
    outputs = engine.generate(
        ["Merhaba, kisa bir test cumlesi yaz."],
        SamplingParams(max_tokens=16, temperature=0.0),
    )
    text = outputs[0].outputs[0].text if outputs else ""
    return {
        "loaded": True,
        "load_seconds": round(time.time() - started, 2),
        "sample_output": text[:200],
        "max_model_len": max_model_len,
        "gpu_memory_utilization": utilization,
        "gpu_memory_utilization_basis": basis,
    }


def run(spec: dict[str, Any]) -> None:
    from common.reporter import OUTPUT_DIR

    artifacts = export_merged({**spec, "target": "merged-safetensors"})
    merged_dir = OUTPUT_DIR / "merged"

    config = spec.get("config") or {}
    verification: dict[str, Any] = {"loaded": False}
    if config.get("verify_load", True):
        log("vLLM ile yuklenebilirlik dogrulamasi baslatiliyor.")
        verification = verify_with_vllm(str(merged_dir), int(config.get("max_model_len", 2048)))
        log(f"Dogrulama sonucu: {verification}")

    for artifact in artifacts:
        artifact["type"] = "merged-model"
        artifact["vllm_verification"] = verification

    write_result(artifacts, tool_versions({"vllm_verification": verification}), spec)
