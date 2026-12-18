"""Base model catalog (Section 8.4).

Verification records in the catalog carry the ORIGIN of a MEASUREMENT:
`verified_gpu_model` says on WHICH hardware that measurement was made.
The platform has no fixed target card; this field is not a target but a
piece of history.

The claim "verified on this GPU" is NOT STORED in the record; it is
COMPUTED at read time: the record's origin is compared with the machine's
current accelerator (see `api/v1/base_models.py`). That way a user on
another machine does not mistake someone else's measurement for their own
guarantee - selling unmeasured confidence is in the same class as a made-up metric.

`vram_profile_json` is the input of the estimation model (Section 8.2); when a run
completes, the measured peak VRAM is written back here.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.models.model import BaseModelCatalog

log = get_logger(__name__)

# The hardware on which the catalog's measurements WERE MADE. Not a target or a
# default, but a record of origin: on another machine these records are not
# presented as "verified on your GPU".
#
# The verified configurations were measured on this card (8 GB, Arch) on 2026-10-07
# with real training through the platform: 10 steps; in text models the samples
# fill `max_seq_length`; the value is the peak memory the run held on the card
# (NVML), minus the desktop's share. The values written here since the first
# release were NOT measurements (at that time the platform had not run on any
# NVIDIA card) and went into calibration; alembic 0029 deletes them from
# installations. For language models the two backends were measured separately:
# Hugging Face and Unsloth (`auto` picks Unsloth if its image exists). The gated
# Llama repos could not be downloaded on this installation, so they were not
# measured and show as unverified. Calibration measurements (`measured_peaks`) are
# not in the seed; they come only from the installation's own runs.
CATALOG_MEASUREMENT_GPU = "NVIDIA GeForce RTX 4060"

# Tasks of causal language models. The HF importer (`hf_import`) gives models of the
# same family these three tasks; the seed used to say only SFT, and when the UI
# filtered by task the smallest (0.5B) model did not show up in the list for ORPO /
# continued training.
CAUSAL_LM_TASKS = ["llm-sft", "llm-preference", "llm-pretrain"]


def _profile(
    *,
    bytes_per_param: dict[str, float] | None = None,
    measured: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "bytes_per_param": bytes_per_param or {"4bit-nf4": 0.55, "8bit": 1.05, "none": 2.0},
        "measured_peaks": measured or [],
        "overhead_mb": 800,
        "safety_factor": 1.15,
    }


CATALOG: list[dict[str, Any]] = [
    {
        "key": "qwen2.5-0.5b-instruct",
        "display_name": "Qwen2.5 0.5B Instruct",
        "hf_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "family": "qwen2",
        "modality": "text",
        "task_types": list(CAUSAL_LM_TASKS),
        "param_count": 494_000_000,
        "context_length": 32768,
        "hidden_size": 896,
        "num_layers": 24,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "vocab_size": 151936,
        "tie_word_embeddings": True,
        "license": "Apache-2.0",
        "license_url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct",
        "supported_quantizations": ["4bit-nf4", "8bit", "none"],
        "verified_gpu_model": CATALOG_MEASUREMENT_GPU,
        "verified_configs_json": [
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 1024,
                "batch_size": 1,
                "peak_vram_mb": 3910,
                "note": "Hugging Face, full length",
            },
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 2048,
                "batch_size": 1,
                "peak_vram_mb": 6068,
                "note": "Hugging Face, full length",
            },
            {
                "quantization": "none",
                "max_seq_length": 1024,
                "batch_size": 1,
                "peak_vram_mb": 3704,
                "note": "Hugging Face, full length, 16-bit LoRA",
            },
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 1024,
                "batch_size": 1,
                "peak_vram_mb": 1716,
                "note": "Unsloth, full length",
            },
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 2048,
                "batch_size": 1,
                "peak_vram_mb": 2896,
                "note": "Unsloth, full length",
            },
            {
                "quantization": "none",
                "max_seq_length": 1024,
                "batch_size": 1,
                "peak_vram_mb": 2220,
                "note": "Unsloth, full length, 16-bit LoRA",
            },
        ],
        "vram_profile_json": _profile(),
        "notes": "Ideal starter model for a fast experiment loop.",
    },
    {
        "key": "qwen2.5-1.5b-instruct",
        "display_name": "Qwen2.5 1.5B Instruct",
        "hf_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "family": "qwen2",
        "modality": "text",
        "task_types": list(CAUSAL_LM_TASKS),
        "param_count": 1_540_000_000,
        "context_length": 32768,
        "hidden_size": 1536,
        "num_layers": 28,
        "num_attention_heads": 12,
        "num_key_value_heads": 2,
        "vocab_size": 151936,
        "tie_word_embeddings": True,
        "license": "Apache-2.0",
        "license_url": "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct",
        "supported_quantizations": ["4bit-nf4", "8bit", "none"],
        "verified_gpu_model": CATALOG_MEASUREMENT_GPU,
        "verified_configs_json": [
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 1024,
                "batch_size": 1,
                "peak_vram_mb": 5248,
                "note": "Hugging Face, full length",
            },
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 1024,
                "batch_size": 1,
                "peak_vram_mb": 2876,
                "note": "Unsloth, full length",
            },
        ],
        "vram_profile_json": _profile(),
        "notes": "Default recommended model for QLoRA SFT.",
    },
    {
        "key": "llama-3.2-1b-instruct",
        "display_name": "Llama 3.2 1B Instruct",
        "hf_id": "meta-llama/Llama-3.2-1B-Instruct",
        "family": "llama",
        "modality": "text",
        "task_types": list(CAUSAL_LM_TASKS),
        "param_count": 1_240_000_000,
        "context_length": 131072,
        "hidden_size": 2048,
        "num_layers": 16,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "vocab_size": 128256,
        "tie_word_embeddings": True,
        "license": "Llama 3.2 Community License",
        "license_url": "https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct",
        "requires_hf_token": True,
        "supported_quantizations": ["4bit-nf4", "8bit", "none"],
        "verified_gpu_model": None,
        "verified_configs_json": [],
        "vram_profile_json": _profile(),
        "notes": "Gated repo on HF: needs access approval and HF_TOKEN.",
    },
    {
        "key": "llama-3.2-3b-instruct",
        "display_name": "Llama 3.2 3B Instruct",
        "hf_id": "meta-llama/Llama-3.2-3B-Instruct",
        "family": "llama",
        "modality": "text",
        "task_types": list(CAUSAL_LM_TASKS),
        "param_count": 3_210_000_000,
        "context_length": 131072,
        "hidden_size": 3072,
        "num_layers": 28,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "vocab_size": 128256,
        "tie_word_embeddings": True,
        "license": "Llama 3.2 Community License",
        "license_url": "https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct",
        "requires_hf_token": True,
        "supported_quantizations": ["4bit-nf4", "8bit"],
        "verified_gpu_model": None,
        "verified_configs_json": [],
        "vram_profile_json": _profile(),
        "notes": "On 8 GB with 4-bit, in the comfortable-to-medium zone.",
    },
    {
        "key": "mistral-7b-instruct-v0.3",
        "display_name": "Mistral 7B Instruct v0.3",
        "hf_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "family": "mistral",
        "modality": "text",
        "task_types": list(CAUSAL_LM_TASKS),
        "param_count": 7_250_000_000,
        "context_length": 32768,
        "hidden_size": 4096,
        "num_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "vocab_size": 32768,
        "tie_word_embeddings": False,
        "license": "Apache-2.0",
        "license_url": "https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3",
        "supported_quantizations": ["4bit-nf4"],
        "verified_gpu_model": CATALOG_MEASUREMENT_GPU,
        "verified_configs_json": [
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 512,
                "batch_size": 1,
                "peak_vram_mb": 6414,
                "note": "Hugging Face, full length",
            },
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 512,
                "batch_size": 1,
                "peak_vram_mb": 5484,
                "note": "Unsloth, full length",
            },
        ],
        "vram_profile_json": _profile(),
        "notes": "Runs at the limit on 8 GB; 16-bit LoRA DOES NOT RUN.",
    },
    # 2026-10-08: accessible 1B-8B models measured on the RTX 4060 capacity ladder
    # (docs/hardware/nvidia-linux.tr.md 5.9). Some of the Unsloth rows were measured
    # with the old image that built a logits tensor during evaluation (upper bound).
    {
        "key": "gemma-3-1b-it",
        "display_name": "Gemma 3 1B IT",
        "hf_id": "google/gemma-3-1b-it",
        "family": "gemma3_text",
        "modality": "text",
        "task_types": list(CAUSAL_LM_TASKS),
        "param_count": 999_885_952,
        "context_length": 32768,
        "hidden_size": 1152,
        "num_layers": 26,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "vocab_size": 262144,
        "tie_word_embeddings": True,
        "license": "Gemma Terms of Use",
        "license_url": "https://huggingface.co/google/gemma-3-1b-it",
        "requires_hf_token": True,
        "supported_quantizations": ["4bit-nf4", "8bit", "none"],
        "verified_gpu_model": CATALOG_MEASUREMENT_GPU,
        "verified_configs_json": [
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 1024,
                "batch_size": 1,
                "peak_vram_mb": 6522,
                "note": "Hugging Face, full length",
            },
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 1024,
                "batch_size": 1,
                "peak_vram_mb": 3222,
                "note": "Unsloth, full length, old image (evaluation logits included)",
            },
        ],
        "vram_profile_json": _profile(),
        "notes": (
            "Gated repo on HF: needs access approval and HF_TOKEN. 262k vocabulary: on "
            "the HF path it stays at 1,024 tokens."
        ),
    },
    {
        "key": "qwen3-1.7b",
        "display_name": "Qwen3 1.7B",
        "hf_id": "Qwen/Qwen3-1.7B",
        "family": "qwen3",
        "tokenizer_info_json": {"reasoning_parser": "qwen3"},
        "modality": "text",
        "task_types": list(CAUSAL_LM_TASKS),
        "param_count": 2_031_739_904,
        "context_length": 40960,
        "hidden_size": 2048,
        "num_layers": 28,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "vocab_size": 151936,
        "tie_word_embeddings": True,
        "license": "Apache-2.0",
        "license_url": "https://huggingface.co/Qwen/Qwen3-1.7B",
        "supported_quantizations": ["4bit-nf4", "8bit", "none"],
        "verified_gpu_model": CATALOG_MEASUREMENT_GPU,
        "verified_configs_json": [
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 1024,
                "batch_size": 1,
                "peak_vram_mb": 5634,
                "note": "Hugging Face, full length",
            },
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 1024,
                "batch_size": 1,
                "peak_vram_mb": 2681,
                "note": "Unsloth, full length, lora_dropout 0.05",
            },
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 8192,
                "batch_size": 1,
                "peak_vram_mb": 3491,
                "note": "Unsloth, full length, lora_dropout 0.05",
            },
        ],
        "vram_profile_json": _profile(),
        "notes": (
            "Long context on an 8 GB card with Unsloth; 1,024 tokens on the HF path. "
            "With long context the limit is host RAM."
        ),
    },
    {
        "key": "qwen2.5-3b-instruct",
        "display_name": "Qwen2.5 3B Instruct",
        "hf_id": "Qwen/Qwen2.5-3B-Instruct",
        "family": "qwen2",
        "modality": "text",
        "task_types": list(CAUSAL_LM_TASKS),
        "param_count": 3_085_938_688,
        "context_length": 32768,
        "hidden_size": 2048,
        "num_layers": 36,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "vocab_size": 151936,
        "tie_word_embeddings": True,
        "license": "Qwen Research License",
        "license_url": "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct",
        "supported_quantizations": ["4bit-nf4", "8bit", "none"],
        "verified_gpu_model": CATALOG_MEASUREMENT_GPU,
        "verified_configs_json": [
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 1024,
                "batch_size": 1,
                "peak_vram_mb": 6862,
                "note": "Hugging Face, full length",
            },
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 1024,
                "batch_size": 1,
                "peak_vram_mb": 3924,
                "note": "Unsloth, full length, old image (evaluation logits included)",
            },
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 2048,
                "batch_size": 1,
                "peak_vram_mb": 4866,
                "note": "Unsloth, full length, old image (evaluation logits included)",
            },
        ],
        "vram_profile_json": _profile(),
        "notes": (
            "Qwen Research license: non-commercial use. 1,024 tokens on the HF path; "
            "longer with Unsloth."
        ),
    },
    {
        "key": "phi-3.5-mini-instruct",
        "display_name": "Phi-3.5 mini Instruct",
        "hf_id": "microsoft/Phi-3.5-mini-instruct",
        "family": "phi3",
        "modality": "text",
        "task_types": list(CAUSAL_LM_TASKS),
        "param_count": 3_821_079_552,
        "context_length": 131072,
        "hidden_size": 3072,
        "num_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "vocab_size": 32064,
        "tie_word_embeddings": False,
        "license": "MIT",
        "license_url": "https://huggingface.co/microsoft/Phi-3.5-mini-instruct",
        "supported_quantizations": ["4bit-nf4", "8bit", "none"],
        "verified_gpu_model": CATALOG_MEASUREMENT_GPU,
        "verified_configs_json": [
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 1024,
                "batch_size": 1,
                "peak_vram_mb": 4462,
                "note": "Hugging Face, full length",
            },
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 4096,
                "batch_size": 1,
                "peak_vram_mb": 7528,
                "note": "Hugging Face, full length",
            },
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 1024,
                "batch_size": 1,
                "peak_vram_mb": 3492,
                "note": "Unsloth, full length, old image (evaluation logits included)",
            },
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 4096,
                "batch_size": 1,
                "peak_vram_mb": 3916,
                "note": "Unsloth, full length, old image (evaluation logits included)",
            },
        ],
        "vram_profile_json": _profile(),
        "notes": "32k vocabulary: 4,096 tokens fit on the HF path.",
    },
    {
        "key": "qwen3-4b-instruct-2507",
        "display_name": "Qwen3 4B Instruct 2507",
        "hf_id": "Qwen/Qwen3-4B-Instruct-2507",
        "family": "qwen3",
        "tokenizer_info_json": {},
        "modality": "text",
        "task_types": list(CAUSAL_LM_TASKS),
        "param_count": 4_022_468_096,
        "context_length": 262144,
        "hidden_size": 2560,
        "num_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "vocab_size": 151936,
        "tie_word_embeddings": True,
        "license": "Apache-2.0",
        "license_url": "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507",
        "supported_quantizations": ["4bit-nf4", "8bit", "none"],
        "verified_gpu_model": CATALOG_MEASUREMENT_GPU,
        "verified_configs_json": [
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 1024,
                "batch_size": 1,
                "peak_vram_mb": 4818,
                "note": "Unsloth, full length, old image (evaluation logits included)",
            },
        ],
        "vram_profile_json": _profile(),
        "notes": "On an 8 GB card with Unsloth; the preflight check rejects the HF path.",
    },
    {
        "key": "qwen3-8b",
        "display_name": "Qwen3 8B",
        "hf_id": "Qwen/Qwen3-8B",
        "family": "qwen3",
        "tokenizer_info_json": {"reasoning_parser": "qwen3"},
        "modality": "text",
        "task_types": list(CAUSAL_LM_TASKS),
        "param_count": 8_190_735_360,
        "context_length": 40960,
        "hidden_size": 4096,
        "num_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "vocab_size": 151936,
        "tie_word_embeddings": False,
        "license": "Apache-2.0",
        "license_url": "https://huggingface.co/Qwen/Qwen3-8B",
        "supported_quantizations": ["4bit-nf4", "8bit", "none"],
        "verified_gpu_model": None,
        "verified_configs_json": [],
        "vram_profile_json": _profile(),
        "notes": (
            "Does not fit on an 8 GB card (not even 4-bit at 512 tokens; the separate "
            "embedding and output matrices are ~1.2 GB). A 16 GB or larger card."
        ),
    },
    {
        "key": "bert-base-turkish-cased",
        "display_name": "BERTurk Base (cased)",
        "hf_id": "dbmdz/bert-base-turkish-cased",
        "family": "bert",
        "modality": "text",
        "task_types": ["text-classification"],
        "param_count": 110_000_000,
        "context_length": 512,
        "hidden_size": 768,
        "num_layers": 12,
        "num_attention_heads": 12,
        "vocab_size": 32000,
        "license": "MIT",
        "license_url": "https://huggingface.co/dbmdz/bert-base-turkish-cased",
        "supported_quantizations": ["none"],
        "verified_gpu_model": CATALOG_MEASUREMENT_GPU,
        "verified_configs_json": [
            {
                "quantization": "none",
                "max_seq_length": 256,
                "batch_size": 16,
                "peak_vram_mb": 3796,
                "note": "Full length",
            },
        ],
        "vram_profile_json": _profile(
            bytes_per_param={"none": 2.0, "8bit": 1.05, "4bit-nf4": 0.55},
        ),
        "notes": "Default for Turkish text classification.",
    },
    {
        "key": "deberta-v3-base",
        "display_name": "DeBERTa v3 Base",
        "hf_id": "microsoft/deberta-v3-base",
        "family": "deberta",
        "modality": "text",
        "task_types": ["text-classification"],
        "param_count": 184_000_000,
        "context_length": 512,
        "hidden_size": 768,
        "num_layers": 12,
        "num_attention_heads": 12,
        "vocab_size": 128100,
        "license": "MIT",
        "license_url": "https://huggingface.co/microsoft/deberta-v3-base",
        "supported_quantizations": ["none"],
        "verified_gpu_model": CATALOG_MEASUREMENT_GPU,
        "verified_configs_json": [
            {
                "quantization": "none",
                "max_seq_length": 256,
                "batch_size": 8,
                "peak_vram_mb": 5880,
                "note": "Full length; batch 16 held 95% of the card",
            },
        ],
        "vram_profile_json": _profile(
            bytes_per_param={"none": 2.0, "8bit": 1.05, "4bit-nf4": 0.55},
        ),
    },
    {
        "key": "multilingual-e5-small",
        "display_name": "Multilingual E5 Small",
        "hf_id": "intfloat/multilingual-e5-small",
        "family": "e5",
        "modality": "text",
        "task_types": ["embedding"],
        "param_count": 118_000_000,
        "context_length": 512,
        "hidden_size": 384,
        "num_layers": 12,
        "num_attention_heads": 12,
        "vocab_size": 250037,
        "license": "MIT",
        "license_url": "https://huggingface.co/intfloat/multilingual-e5-small",
        "supported_quantizations": ["none"],
        "verified_gpu_model": CATALOG_MEASUREMENT_GPU,
        "verified_configs_json": [
            {
                "quantization": "none",
                "max_seq_length": 256,
                "batch_size": 16,
                "peak_vram_mb": 5056,
                "note": "Full length; anchor, positive, negative",
            },
        ],
        "vram_profile_json": _profile(
            bytes_per_param={"none": 2.0, "8bit": 1.05, "4bit-nf4": 0.55},
        ),
    },
    {
        "key": "whisper-small",
        "display_name": "Whisper Small",
        "hf_id": "openai/whisper-small",
        "family": "whisper",
        "modality": "audio",
        "task_types": ["asr"],
        "param_count": 244_000_000,
        "context_length": 448,
        "hidden_size": 768,
        "num_layers": 12,
        "num_attention_heads": 12,
        "num_key_value_heads": 12,
        "vocab_size": 51865,
        "license": "Apache-2.0",
        "license_url": "https://huggingface.co/openai/whisper-small",
        "supported_quantizations": ["none", "8bit", "4bit-nf4"],
        "verified_gpu_model": CATALOG_MEASUREMENT_GPU,
        "verified_configs_json": [
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 448,
                "batch_size": 1,
                "peak_vram_mb": 950,
                "note": "Demo recordings 3-4 s, short labels",
            },
            {
                "quantization": "none",
                "max_seq_length": 448,
                "batch_size": 4,
                "peak_vram_mb": 1408,
                "note": "Demo recordings 3-4 s, short labels",
            },
        ],
        "vram_profile_json": _profile(
            bytes_per_param={"none": 2.0, "8bit": 1.05, "4bit-nf4": 0.55},
        ),
        "notes": "Default for Turkish ASR LoRA.",
    },
    {
        "key": "whisper-large-v3",
        "display_name": "Whisper Large v3",
        "hf_id": "openai/whisper-large-v3",
        "family": "whisper",
        "modality": "audio",
        "task_types": ["asr"],
        "param_count": 1_550_000_000,
        "context_length": 448,
        "hidden_size": 1280,
        "num_layers": 32,
        "num_attention_heads": 20,
        "num_key_value_heads": 20,
        "vocab_size": 51866,
        "license": "Apache-2.0",
        "license_url": "https://huggingface.co/openai/whisper-large-v3",
        "supported_quantizations": ["4bit-nf4"],
        "verified_gpu_model": CATALOG_MEASUREMENT_GPU,
        "verified_configs_json": [
            {
                "quantization": "4bit-nf4",
                "max_seq_length": 448,
                "batch_size": 1,
                "peak_vram_mb": 2446,
                "note": "Demo recordings 3-4 s, short labels",
            },
        ],
        "vram_profile_json": _profile(),
        "notes": "At the limit on 8 GB. Try whisper-small first.",
    },
    {
        "key": "vit-base-patch16-224",
        "display_name": "ViT Base (patch16, 224px)",
        "hf_id": "google/vit-base-patch16-224-in21k",
        "family": "vit",
        "modality": "image",
        "task_types": ["image-classification"],
        "param_count": 86_600_000,
        "context_length": 197,
        "hidden_size": 768,
        "num_layers": 12,
        "num_attention_heads": 12,
        "license": "Apache-2.0",
        "license_url": "https://huggingface.co/google/vit-base-patch16-224-in21k",
        "supported_quantizations": ["none-bf16", "none-fp16"],
        "verified_gpu_model": CATALOG_MEASUREMENT_GPU,
        "verified_configs_json": [
            {
                "quantization": "none-bf16",
                "max_seq_length": 197,
                "batch_size": 32,
                "peak_vram_mb": 4172,
                "note": "224 pixels",
            },
            {
                "quantization": "none-bf16",
                "max_seq_length": 197,
                "batch_size": 16,
                "peak_vram_mb": 2994,
                "note": "224 pixels",
            },
        ],
        "vram_profile_json": _profile(
            bytes_per_param={"none-bf16": 2.0, "none-fp16": 2.0, "none": 2.0}
        ),
        "notes": "Default for image classification.",
    },
    {
        "key": "siglip-base-patch16-224",
        "display_name": "SigLIP Base (patch16, 224px)",
        "hf_id": "google/siglip-base-patch16-224",
        "family": "siglip",
        "modality": "image",
        "task_types": ["image-classification"],
        # Image classification loads only the vision tower
        # (SiglipForImageClassification: 92.9 million, measured). 203 million is the
        # count including the text tower; it inflated the memory estimate 2x.
        "param_count": 93_000_000,
        "context_length": 196,
        "hidden_size": 768,
        "num_layers": 12,
        "num_attention_heads": 12,
        "license": "Apache-2.0",
        "license_url": "https://huggingface.co/google/siglip-base-patch16-224",
        "supported_quantizations": ["none-bf16", "none-fp16"],
        "verified_gpu_model": CATALOG_MEASUREMENT_GPU,
        "verified_configs_json": [
            {
                "quantization": "none-bf16",
                "max_seq_length": 196,
                "batch_size": 16,
                "peak_vram_mb": 3034,
                "note": "224 pixels",
            },
        ],
        "vram_profile_json": _profile(
            bytes_per_param={"none-bf16": 2.0, "none-fp16": 2.0, "none": 2.0}
        ),
        "notes": "Stronger vision-language pretraining than ViT; good at classification.",
    },
    {
        "key": "convnext-tiny-224",
        "display_name": "ConvNeXt Tiny (224px)",
        "hf_id": "facebook/convnext-tiny-224",
        "family": "convnext",
        "modality": "image",
        "task_types": ["image-classification"],
        "param_count": 28_600_000,
        "context_length": 0,
        "hidden_size": 768,
        "num_layers": 12,
        "num_attention_heads": 1,
        "license": "Apache-2.0",
        "license_url": "https://huggingface.co/facebook/convnext-tiny-224",
        "supported_quantizations": ["none-bf16", "none-fp16"],
        "verified_gpu_model": CATALOG_MEASUREMENT_GPU,
        "verified_configs_json": [
            {
                "quantization": "none-bf16",
                "max_seq_length": 0,
                "batch_size": 64,
                "peak_vram_mb": 4950,
                "note": "224 pixels",
            },
        ],
        "vram_profile_json": _profile(
            bytes_per_param={"none-bf16": 2.0, "none-fp16": 2.0, "none": 2.0}
        ),
        "notes": "Convolutional architecture; more stable than ViT on small datasets.",
    },
    {
        "key": "bert-base-turkish-ner",
        "display_name": "BERTurk Base (for NER)",
        "hf_id": "dbmdz/bert-base-turkish-cased",
        "family": "bert",
        "modality": "text",
        "task_types": ["token-classification", "reranking"],
        "param_count": 110_000_000,
        "context_length": 512,
        "hidden_size": 768,
        "num_layers": 12,
        "num_attention_heads": 12,
        "vocab_size": 32000,
        "license": "MIT",
        "license_url": "https://huggingface.co/dbmdz/bert-base-turkish-cased",
        "supported_quantizations": ["none-bf16", "none-fp16"],
        "verified_gpu_model": CATALOG_MEASUREMENT_GPU,
        "verified_configs_json": [
            {
                "quantization": "none-bf16",
                "max_seq_length": 256,
                "batch_size": 16,
                "peak_vram_mb": 3812,
                "note": "Full length",
            },
        ],
        "vram_profile_json": _profile(
            bytes_per_param={"none-bf16": 2.0, "none-fp16": 2.0, "none": 2.0}
        ),
        "notes": "For Turkish NER and reranking.",
    },
    {
        "key": "wav2vec2-base",
        "display_name": "Wav2Vec2 Base",
        "hf_id": "facebook/wav2vec2-base",
        "family": "wav2vec2",
        "modality": "audio",
        "task_types": ["audio-classification"],
        "param_count": 95_000_000,
        "context_length": 0,
        "hidden_size": 768,
        "num_layers": 12,
        "num_attention_heads": 12,
        "license": "Apache-2.0",
        "license_url": "https://huggingface.co/facebook/wav2vec2-base",
        "supported_quantizations": ["none"],
        "verified_gpu_model": CATALOG_MEASUREMENT_GPU,
        "verified_configs_json": [
            {
                "quantization": "none",
                "max_seq_length": 0,
                "batch_size": 4,
                "peak_vram_mb": 3632,
                "note": "Demo recordings 3-4 s; more with 10 s recordings",
            },
        ],
        "vram_profile_json": _profile(
            bytes_per_param={"none": 2.0, "8bit": 1.05, "4bit-nf4": 0.55}
        ),
    },
    # --- Models of the DGX Spark rollout guide -----------------------------
    # Multilingual RAG stack: embedding (bge-m3) and reranking (bge-reranker-v2-m3).
    # NOT MEASURED in this catalog: VRAM is estimated only from the parameter count
    # (`verified_gpu_model` empty); the first measured run updates the profile.
    {
        "key": "bge-m3",
        "display_name": "BGE-M3 (multilingual embedding)",
        "hf_id": "BAAI/bge-m3",
        "family": "xlm-roberta",
        "modality": "text",
        "task_types": ["embedding"],
        "param_count": 568_000_000,
        "context_length": 8192,
        "hidden_size": 1024,
        "num_layers": 24,
        "num_attention_heads": 16,
        "vocab_size": 250002,
        "license": "MIT",
        "license_url": "https://huggingface.co/BAAI/bge-m3",
        "supported_quantizations": ["none"],
        "verified_gpu_model": None,
        "verified_configs_json": [],
        "vram_profile_json": _profile(bytes_per_param={"none": 2.0}),
        "notes": (
            "Embedding model for multilingual RAG corpora (DGX Spark guide). Turkish and "
            "English. Not measured in this catalog."
        ),
    },
    {
        "key": "bge-reranker-v2-m3",
        "display_name": "BGE Reranker v2 M3",
        "hf_id": "BAAI/bge-reranker-v2-m3",
        "family": "xlm-roberta",
        "modality": "text",
        "task_types": ["reranking"],
        "param_count": 568_000_000,
        "context_length": 8192,
        "hidden_size": 1024,
        "num_layers": 24,
        "num_attention_heads": 16,
        "vocab_size": 250002,
        "license": "Apache-2.0",
        "license_url": "https://huggingface.co/BAAI/bge-reranker-v2-m3",
        "supported_quantizations": ["none"],
        "verified_gpu_model": None,
        "verified_configs_json": [],
        "vram_profile_json": _profile(bytes_per_param={"none": 2.0}),
        "notes": (
            "Reranker for multilingual RAG (DGX Spark guide). To fine-tune it on your own "
            "domain texts, use the cross-encoder-rerank template. Not measured in this catalog."
        ),
    },
    # Inference only: NVFP4-quantized MoE. Cannot be trained on this stack (NVFP4 weights
    # are not trained with LoRA; the architecture needs a newer transformers). In sessions
    # it is served with vLLM: preset `spark-qwen36-nvfp4` (guide, Phase 8).
    {
        "key": "qwen3.6-35b-a3b-nvfp4",
        "display_name": "Qwen3.6 35B-A3B NVFP4 (inference only)",
        "hf_id": "nvidia/Qwen3.6-35B-A3B-NVFP4",
        "family": "qwen3.6-moe",
        "tokenizer_info_json": {"reasoning_parser": "qwen3"},
        "modality": "text",
        "task_types": ["inference"],
        "param_count": 35_000_000_000,
        "context_length": 262144,
        "license": "Apache-2.0",
        "license_url": "https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4",
        # No training quantization: this model is not trained (inference only).
        "supported_quantizations": [],
        "verified_gpu_model": None,
        "verified_configs_json": [],
        "vram_profile_json": _profile(bytes_per_param={"nvfp4": 0.6}),
        "notes": (
            "MoE (35B total / 3B active), text + image. NVFP4 weights ~21 GB. Needs vLLM >= "
            "0.28 and Blackwell (DGX Spark GB10); does not start on a Mac. Served in an "
            "inference session with the 'spark-qwen36-nvfp4' preset."
        ),
    },
]


def _catalog_row(entry: dict[str, Any]) -> dict[str, Any]:
    """Turns a seed record into a table row.

    Despite its name, the `is_verified_on_this_gpu` column does not say "on this machine";
    it only says there is a measurement RECORD, and it is meaningful together with the
    record's origin (`verified_gpu_model`). The seed used to write this flag as `True`
    by hand on every record; on an Apple Silicon machine, when the API returned it as
    is, an RTX 4060 measurement read as "verified on this GPU". The flag is now DERIVED
    from the origin; the "on this machine?" question is computed at read time in
    `api/v1/base_models.py`.
    """
    return {**entry, "is_verified_on_this_gpu": bool(entry.get("verified_gpu_model"))}


async def seed_base_models(session: AsyncSession) -> None:
    for raw_entry in CATALOG:
        entry = _catalog_row(raw_entry)
        row = (
            await session.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.key == entry["key"])
            )
        ).scalar_one_or_none()
        if row is None:
            session.add(BaseModelCatalog(**entry))
            log.info("seed.base_model_created", key=entry["key"])
        else:
            # The measured VRAM profile is updated from runs; the seed does not overwrite it.
            for field, value in entry.items():
                if field in {"key", "vram_profile_json"}:
                    continue
                setattr(row, field, value)
    await session.flush()
