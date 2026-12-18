"""Device and dtype selection - one shared rule for CUDA, Apple MPS and plain CPU.

Why a separate module: training scripts load the model with `torch_dtype`,
but real mixed precision (autocast + GradScaler) is only enabled on CUDA
(`TrainingArguments(bf16=... and torch.cuda.is_available())`). If these two
are written independently, outside CUDA the weights stay in half precision
and the optimizer updates them without an fp32 master copy:

  - fp16 on CPU: most of torch's CPU kernels do not support fp16, and
    training fails with `RuntimeError`.
  - bf16 on MPS: it runs, but without autocast gradient accumulation uses
    an 8-bit mantissa; with small learning rates updates are swallowed.

So outside CUDA the model is loaded in fp32. On the CUDA path behaviour
does not change: bf16/fp16 + single-GPU placement.
"""

from __future__ import annotations

from typing import Any

import torch


def has_cuda() -> bool:
    return torch.cuda.is_available()


def has_mps() -> bool:
    return bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()


def accelerator() -> str:
    """Accelerator the training runs on: cuda | mps | cpu."""
    if has_cuda():
        return "cuda"
    if has_mps():
        return "mps"
    return "cpu"


def device_map() -> dict[str, int] | None:
    """The `from_pretrained(device_map=...)` value.

    On CUDA it pins the model to a single GPU. On MPS/CPU it returns None;
    the Trainer does the placement (accelerate picks MPS itself).
    """
    return {"": 0} if has_cuda() else None


def model_dtype(config: dict[str, Any], *, half: torch.dtype | None = None) -> torch.dtype:
    """The dtype to load the model in.

    Outside CUDA always fp32 (reason in the module docstring). On CUDA
    bfloat16 if `config["bf16"]` is true, else `half` (default fp16).
    """
    if not has_cuda():
        return torch.float32
    if bool(config.get("bf16", True)):
        return torch.bfloat16
    return half or torch.float16


def describe() -> str:
    """One-line device summary for the logs."""
    kind = accelerator()
    if kind == "cuda":
        return f"cuda: {torch.cuda.get_device_name(0)}"
    if kind == "mps":
        return "mps: Apple Metal (birlesik bellek)"
    return f"cpu: {torch.get_num_threads()} is parcacigi"


def dtype_kwarg(dtype: torch.dtype) -> dict[str, Any]:
    """Build the correct dtype keyword for `from_pretrained`.

    Up to transformers 4.56 the key is `torch_dtype`, after that `dtype`.
    On the old version `dtype=` raises TypeError; on the new version
    `torch_dtype=` works but prints a deprecation warning on every model
    load, which clutters the training logs. Chosen by the installed version.
    """
    import transformers

    parts = transformers.__version__.split(".")
    major = int(parts[0]) if parts[0].isdigit() else 0
    minor = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    key = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    return {key: dtype}


def full_precision_kwarg() -> dict[str, Any]:
    """fp32 loading for models whose weights are all trained (full fine-tuning).

    In transformers 5 the `from_pretrained` default is `dtype="auto"`: weights
    load in whatever type they were stored in. microsoft/deberta-v3-base is
    stored in fp16; when the master copy stays fp16, AdamW's second moment and
    eps (1e-8) round to zero in fp16, and 0/0 makes the gradient norm NaN (live,
    2026-10-09: NaN at step 5 with bf16 both on and off). Mixed precision
    comes from the Trainer's autocast; the master copy must always be fp32.
    """
    return dtype_kwarg(torch.float32)


def attn_kwarg() -> dict[str, str]:
    """`from_pretrained` argument for the attention implementation.

    On MPS PyTorch's `scaled_dot_product_attention` kernel does not support
    DROPOUT:

        NotImplementedError: scaled_dot_product_attention for MPS does not
        support dropout

    Models with attention dropout above zero (wav2vec2, Whisper) fail at the
    first training step. The `eager` implementation does the same math with
    explicit operations; it runs on MPS and is slower than CUDA.

    So it is changed only on MPS. On the CUDA and CPU paths an empty dict is
    returned and transformers picks its own default (SDPA).
    """
    return {"attn_implementation": "eager"} if has_mps() else {}
