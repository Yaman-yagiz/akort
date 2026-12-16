"""adapter-only ve merged-safetensors export'lari (Bolum 9.1)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, "/app")

from common.device import dtype_kwarg
from common.reporter import OUTPUT_DIR

from export.common import (
    fetch_checkpoint,
    is_deliverable,
    log,
    tool_versions,
    upload_artifact_dir,
    write_license_files,
    write_result,
)


def export_adapter_only(spec: dict[str, Any]) -> list[dict[str, Any]]:
    adapter_dir = fetch_checkpoint(spec, OUTPUT_DIR / "checkpoint")
    staging = OUTPUT_DIR / "adapter-only"
    staging.mkdir(parents=True, exist_ok=True)
    for path in adapter_dir.iterdir():
        # Optimizer/scheduler durumu ve platform metadata'si disarida kalir:
        # bu bir dagitim paketi, egitim devam noktasi degil.
        if path.is_file() and is_deliverable(path.name):
            shutil.copy2(path, staging / path.name)
    if not (staging / "adapter_config.json").exists():
        raise RuntimeError("Checkpoint'te adapter_config.json yok; bu bir LoRA run'i degil.")
    write_license_files(staging, spec)
    return [upload_artifact_dir(staging, spec, "adapter", "adapter")]


def export_merged(spec: dict[str, Any]) -> list[dict[str, Any]]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_model = spec["base_model"]
    base_ref = base_model.get("local_path") or base_model.get("hf_id")
    adapter_dir = fetch_checkpoint(spec, OUTPUT_DIR / "checkpoint")
    dtype = (
        torch.bfloat16
        if (spec.get("config") or {}).get("dtype", "bfloat16") == "bfloat16"
        else torch.float16
    )

    log(f"Taban model yukleniyor: {base_ref}")
    model = AutoModelForCausalLM.from_pretrained(
        base_ref, **dtype_kwarg(dtype), device_map="auto", token=_hf_token()
    )
    log("Adapter birlestiriliyor (merge_and_unload).")
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model = model.merge_and_unload()

    staging = OUTPUT_DIR / "merged"
    staging.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(staging), safe_serialization=True)
    # Agirliklar diskte; bellekteki kopya artik gereksiz. `vllm-ready` ayni
    # surecte vLLM ile ikinci bir kopya yukler: birakilmazsa iki kopya ayni
    # GPU'da durur (canli 2026-10-13, RTX 4060: 1,5B'nin 3,3 GB'i tutulurken
    # vLLM lm_head'i ayiramadi, CUDA OOM).
    del model
    release_accelerator_memory(torch)

    tokenizer = AutoTokenizer.from_pretrained(base_ref, token=_hf_token())
    tokenizer.save_pretrained(str(staging))

    # generation_config.json eksiksiz olmali (Bolum 9.1).
    if not (staging / "generation_config.json").exists():
        from transformers import GenerationConfig

        GenerationConfig.from_pretrained(base_ref, token=_hf_token()).save_pretrained(str(staging))
    _assert_complete(staging)
    write_license_files(staging, spec)
    return [upload_artifact_dir(staging, spec, "merged", "merged-model")]


def release_accelerator_memory(torch: Any) -> None:
    """Serbest kalan modeli toplar ve CUDA onbellegini isletim sistemine geri verir.

    PyTorch serbest kalan bellegi kendi onbelleginde tutar; baska bir surec
    (vLLM motoru) onu goremez. transformers modeli tek buyuk bir onbellek
    blogunda yukler; birlestirmedeki matris carpimlarinin cuBLAS calisma alani
    (~8 MB) da o blogun icinden ayrilir ve blok bos sayilmaz. Canli (RTX 4060,
    Qwen2.5-1.5B): yalnizca `empty_cache` ile 2.944 MB ayrilmis kaldi, calisma
    alanlari temizlenince 0. CUDA hic baslatilmadiysa ikisi de bir sey yapmaz.
    """
    import gc

    gc.collect()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        clear_workspaces = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if clear_workspaces is not None:
            clear_workspaces()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        reserved = torch.cuda.memory_reserved() // (1024 * 1024)
        log(f"Birlestirilmis modelin GPU bellegi birakildi (kalan ayrilmis: {reserved} MB).")


def _assert_complete(path: Path) -> None:
    required = ["config.json", "generation_config.json"]
    missing = [name for name in required if not (path / name).exists()]
    if not any(path.glob("*.safetensors")):
        missing.append("*.safetensors")
    if not any(path.glob("tokenizer*")):
        missing.append("tokenizer*")
    if missing:
        raise RuntimeError(f"Birlestirilmis cikti eksik: {', '.join(missing)}")


def _hf_token() -> str | None:
    import os

    return os.environ.get("HF_TOKEN") or None


def run(spec: dict[str, Any]) -> None:
    target = spec["target"]
    if target == "adapter-only":
        artifacts = export_adapter_only(spec)
    elif target == "merged-safetensors":
        artifacts = export_merged(spec)
    else:
        raise RuntimeError(f"Bu image '{target}' hedefini desteklemiyor.")
    write_result(artifacts, tool_versions(), spec)
