"""Training backend (container side): Hugging Face or Unsloth.

The platform chooses it (`backend/app/services/training_backend.py`) and writes
it to the top level of config.json as `training_backend`. Unsloth must be
imported BEFORE transformers / peft / trl; otherwise some of its patches are
not applied. So the choice is read at process start by
`common/backend_bootstrap.py`, and Unsloth is loaded there.

What stays the SAME in both backends: the tokenizer (AutoTokenizer; same as
the platform's tokenization preview), data processing and the label mask,
Trainer, PlatformCallback, checkpoint/early stopping/sampling and the saved
adapter format (PEFT). Only loading the base model and setting up the LoRA
layers differ.

Two things are FORCED on Unsloth:

  - `use_exact_model_name=True`: by default Unsloth redirects the model name
    to its own pre-quantized repo (`unsloth/...-bnb-4bit`). That would
    download a DIFFERENT repo from the catalog model: the offline cache
    breaks, the model provenance and license record are wrong, and the
    adapter's `base_model_name_or_path` field points to another repo.
  - `fix_tokenizer=False`: the tokenizer is the platform's; Unsloth's
    tokenizer fix must not touch the model (the embedding size must not change).

With an Unsloth version that does not know these two parameters, training does
NOT START; it stops with a clear error instead of silently training another model.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

HF = "hf"
UNSLOTH = "unsloth"

# `all-linear` is a PEFT keyword; Unsloth wants an explicit list. These are the
# linear projections in the decoder architectures Unsloth supports
# (excluding lm_head - PEFT's `all-linear` definition leaves it out too).
ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# REQUIRED parameters of Unsloth's `from_pretrained` (see the module docstring).
REQUIRED_LOAD_PARAMETERS = frozenset(
    {"model_name", "max_seq_length", "load_in_4bit", "use_exact_model_name"}
)
REQUIRED_LORA_PARAMETERS = frozenset(
    {"r", "target_modules", "lora_alpha", "lora_dropout", "use_gradient_checkpointing"}
)

_state: dict[str, Any] = {"backend": HF, "module": None, "error": None}


def configured_backend(config_path: Path) -> str:
    """The backend in config.json; `hf` if unreadable or unknown."""
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return HF
    value = str((payload or {}).get("training_backend") or HF)
    return value if value in {HF, UNSLOTH} else HF


def bootstrap(config_path: Path | None = None) -> str:
    """At process start: read the backend; if Unsloth, load it BEFORE transformers.

    A load error is not raised here (there is no Reporter yet); the script
    reports it as a clear error via `require_unsloth()`.
    """
    if config_path is None:
        workspace = Path(os.environ.get("WORKSPACE", "/workspace"))
        config_path = workspace / "config.json"
    backend = configured_backend(config_path)
    _state.update(backend=backend, module=None, error=None)
    if backend == UNSLOTH:
        try:
            _state["module"] = importlib.import_module("unsloth")
        except Exception as exc:  # no GPU, no package, version mismatch...
            _state["error"] = f"{type(exc).__name__}: {exc}"[:500]
    return backend


def active() -> str:
    return str(_state["backend"])


def lora_dropout(config: dict[str, Any]) -> float:
    """LoRA dropout: if empty (None), set by backend, same rule as the platform pre-check.

    The pre-check fills the value (`services/training_backend.fill_backend_defaults`);
    a config that skipped it (smoke test, manual run) crashed with
    `float(None)`. 0 on Unsloth (fused LoRA kernels), 0.05 on Hugging Face.
    """
    value = config.get("lora_dropout")
    if value is None:
        return 0.0 if active() == UNSLOTH else 0.05
    return float(value)


def require_unsloth() -> Any:
    """The loaded `unsloth` module; if missing, an error with the reason."""
    module = _state["module"]
    if module is None:
        reason = _state["error"] or "preloading did not run (backend_bootstrap was not imported)"
        raise RuntimeError(
            "This job was planned to run with Unsloth, but Unsloth could not be loaded: "
            f"{reason}. Unsloth exists only in the `-unsloth` images for NVIDIA GPUs "
            "(make build-training-unsloth)."
        )
    return module


def version() -> str | None:
    module = _state["module"]
    return getattr(module, "__version__", None) if module is not None else None


def loss_only_eval(trainer_cls: Any) -> Any:
    """Trainer class that computes only the loss during evaluation.

    The platform reads only `eval_loss` from evaluation (no `compute_metrics`);
    in that case the HF Trainer calls with `prediction_loss_only=True`.
    Unsloth, however, patches `Trainer.prediction_step` and sets
    `UNSLOTH_RETURN_LOGITS=1` during evaluation: the fused loss path turns off
    and the full logit tensor is built. On Arch (RTX 4060, Qwen3-1.7B) a training
    step at 4,096 tokens took 2.35 GB while `trainer.evaluate()` rose to 5.17 GB
    (~0.9 MB per token, 152k vocab x 6 bytes); with long context the limit was
    evaluation, not training. Here the loss is computed directly; on Unsloth no
    logits are built, and the HF path behaves the same. A call that wants
    logits (metrics) takes the old path.
    """

    class LossOnlyEval(trainer_cls):  # type: ignore[misc,valid-type]
        def prediction_step(  # type: ignore[no-untyped-def]
            self, model, inputs, prediction_loss_only, ignore_keys=None
        ):
            if not prediction_loss_only or "labels" not in inputs:
                return super().prediction_step(
                    model, inputs, prediction_loss_only, ignore_keys=ignore_keys
                )
            import torch

            inputs = self._prepare_inputs(inputs)
            with torch.no_grad(), self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            return (loss.mean().detach(), None, None)

    LossOnlyEval.__name__ = f"LossOnlyEval{trainer_cls.__name__}"
    return LossOnlyEval


def trainer_gradient_checkpointing(config: dict[str, Any]) -> bool:
    """The `TrainingArguments(gradient_checkpointing=...)` value.

    Unsloth turns on its own gradient checkpointing during LoRA setup
    (`use_gradient_checkpointing="unsloth"`); if the Trainer's is also on, two
    mechanisms wrap the same layers.
    """
    if active() == UNSLOTH:
        return False
    return bool(config.get("gradient_checkpointing", True))


def _kwargs_for(function: Any, wanted: dict[str, Any], required: frozenset[str]) -> dict[str, Any]:
    """Parameters the function EXPLICITLY accepts; error if a required one is missing.

    Unknown keys are not passed to a function that takes `**kwargs`: Unsloth
    forwards them to transformers, where they are meaningless or wrong.
    """
    parameters = inspect.signature(function).parameters
    missing = sorted(name for name in required if name not in parameters)
    if missing:
        raise RuntimeError(
            f"The installed Unsloth version ({version() or 'unknown'}) does not recognize "
            f"these parameters: {', '.join(missing)}. Rebuild the image with the pins in "
            "the repository (make build-training-unsloth)."
        )
    return {name: value for name, value in wanted.items() if name in parameters}


def load_lora_model(
    spec: dict[str, Any],
    config: dict[str, Any],
    reporter: Any,
    *,
    model_ref: str,
    max_seq_length: int,
    target_modules: list[str] | str,
    dtype: Any,
    device_map: Any,
    build_peft_model: Any,
    modules_to_save: list[str] | None = None,
) -> Any:
    """Loads the base model with Unsloth and sets up the LoRA layers.

    `build_peft_model` (common/peft_init.py) handles starting from an earlier
    version's adapter (`init_from_weights`) with the same rule as the HF path;
    only HOW the adapter is SET UP is handed to Unsloth here.
    """
    fast = require_unsloth().FastLanguageModel
    quantization = str(config.get("quantization") or "none")
    if quantization not in {"4bit-nf4", "none"}:
        raise RuntimeError(
            f"The Unsloth path does not support '{quantization}' quantization; the platform "
            "should not have sent this job to Unsloth."
        )
    load_kwargs = _kwargs_for(
        fast.from_pretrained,
        {
            "model_name": model_ref,
            "max_seq_length": max_seq_length,
            "dtype": dtype,
            "load_in_4bit": quantization == "4bit-nf4",
            "load_in_8bit": False,
            "full_finetuning": False,
            "token": os.environ.get("HF_TOKEN") or None,
            "device_map": device_map,
            "trust_remote_code": False,
            "use_exact_model_name": True,
            "fix_tokenizer": False,
            "fast_inference": False,
        },
        REQUIRED_LOAD_PARAMETERS,
    )
    model, _tokenizer = fast.from_pretrained(**load_kwargs)
    model.config.use_cache = False

    gradient_checkpointing = bool(config.get("gradient_checkpointing", True))
    checkpointing: str | bool = "unsloth" if gradient_checkpointing else False
    modules = list(ALL_LINEAR) if target_modules == "all-linear" else list(target_modules)
    lora_kwargs = _kwargs_for(
        fast.get_peft_model,
        {
            "r": int(config.get("lora_r", 16)),
            "target_modules": modules,
            "lora_alpha": int(config.get("lora_alpha", 32)),
            "lora_dropout": lora_dropout(config),
            "bias": "none",
            "use_gradient_checkpointing": checkpointing,
            "random_state": int(config.get("seed", 42)),
            "max_seq_length": max_seq_length,
            "modules_to_save": (
                modules_to_save
                if modules_to_save is not None
                else list(config.get("modules_to_save") or []) or None
            ),
            "use_rslora": False,
            "loftq_config": None,
        },
        REQUIRED_LORA_PARAMETERS,
    )
    model = build_peft_model(
        model,
        spec,
        reporter,
        lora_config=None,
        get_peft_model=lambda base, _config: fast.get_peft_model(base, **lora_kwargs),
    )
    if spec.get("init_from_weights"):
        # The earlier adapter was loaded with PEFT; Unsloth's fast LoRA path is
        # applied to it afterwards. If that fails, training runs correctly but
        # slowly: this is reported as a warning so it shows in the evidence.
        patch = getattr(fast, "patch_peft_model", None)
        if patch is None:
            reporter.warning(
                "unsloth_lora_not_patched",
                {"reason": "no patch_peft_model", "unsloth": version()},
            )
        else:
            model = patch(model, use_gradient_checkpointing=checkpointing)
    reporter.log(
        f"Training backend: Unsloth {version() or '?'} (FastLanguageModel; "
        f"quantization={quantization}, gradient_checkpointing={checkpointing!r}, "
        f"target modules={','.join(modules)})"
    )
    return model


def patch_preference_trainers() -> None:
    """Unsloth patch for the TRL preference trainers (DPO/ORPO/KTO)."""
    if active() != UNSLOTH:
        return
    patch = getattr(require_unsloth(), "PatchDPOTrainer", None)
    if patch is not None:
        patch()


def _checkpointing_mode(model: Any) -> Any:
    """The gradient checkpointing mode on the layers ("unsloth", True or False)."""
    modules = model.modules() if hasattr(model, "modules") else []
    return next(
        (v for v in (getattr(m, "gradient_checkpointing", False) for m in modules) if v), False
    )


@contextlib.contextmanager
def generation(model: Any) -> Iterator[None]:
    """Generation mid-training: the Unsloth model must first switch to inference mode.

    On return the gradient checkpointing mode from setup is restored. If
    `for_training` is called with its default (True), the layers of a model set
    up with checkpointing OFF get `gradient_checkpointing=True` but
    `_gradient_checkpointing_func` was never defined: the next step fails with
    AttributeError (Arch, RTX 4060: Qwen2.5-0.5B SFT, with sample_every_n_steps).
    Unsloth's own generate wrapper keeps the mode the same way.
    """
    if active() != UNSLOTH:
        yield
        return
    fast = require_unsloth().FastLanguageModel
    mode = _checkpointing_mode(model)
    fast.for_inference(model)
    try:
        yield
    finally:
        fast.for_training(model, use_gradient_checkpointing=mode)
