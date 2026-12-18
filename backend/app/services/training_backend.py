"""Training backend: Hugging Face (Transformers + PEFT) or Unsloth.

Unsloth speeds up LoRA/QLoRA training on NVIDIA GPUs with its own Triton
kernels and reduces memory. The platform contract does NOT CHANGE:

  - tokenizer, data processing and label masking are the same code in both
    backends (the tokenization preview also holds for an Unsloth run);
  - Trainer, events, checkpoints, early stopping and sampling are the same;
  - the saved adapter is in standard PEFT format: evaluation, merging,
    GGUF and vLLM export work unchanged.

Only loading the base model and building the LoRA layers change
(`training/common/training_backend.py`). Unsloth comes in a separate image
(`<template image>-unsloth`); dependency versions are the SAME as in the HF
image (peft, trl, transformers, datasets from shared pins).

The choice is made when the job is CREATED and written to the job record
(`TrainingJob.training_backend`): the runner reads from there which image to
start, and the evidence which backend ran. `auto` picks Unsloth on an NVIDIA
node if the image is ready and the configuration fits, otherwise Hugging Face,
and gives the reason; if `unsloth` was requested explicitly and cannot run,
the job is NOT queued.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Final, Literal

from app.core.config import settings

Backend = Literal["hf", "unsloth"]
HF: Final = "hf"
UNSLOTH: Final = "unsloth"
AUTO: Final = "auto"

# Templates Unsloth speeds up: causal LM training with LoRA/QLoRA.
UNSLOTH_TEMPLATES = frozenset({"llm-sft-lora", "llm-orpo-lora", "llm-continued-pretrain"})

# Unsloth speeds up 4-bit (bitsandbytes NF4) and 16-bit LoRA. The 8-bit path
# runs with HF on the platform; running the same job with different quantization
# semantics in the two backends would create a difference that cannot be proven.
UNSLOTH_QUANTIZATIONS = frozenset({"4bit-nf4", "none"})

# Architectures that have an accelerated Unsloth path (HF `model_type`; `family`
# in the catalog). On an architecture not in the list Unsloth either does not
# work or does not speed up; saying "ran with Unsloth" would be misleading.
UNSLOTH_FAMILIES = frozenset(
    {"llama", "mistral", "qwen2", "qwen3", "gemma", "gemma2", "gemma3_text", "phi3", "cohere"}
)

# Unsloth supports NVIDIA GPUs from 2018 onwards (Volta, sm_70+).
UNSLOTH_MIN_COMPUTE_CAPABILITY = (7, 0)

# Ready Unsloth images reported by the node (`ComputeNode.meta_json`).
NODE_META_IMAGES = "unsloth_images"

# Value of a field left empty, per backend. `lora_dropout` > 0 turns off
# Unsloth's fused LoRA kernels: on an RTX 4060 GPU memory per token grew ~3x
# (Qwen3-1.7B 16K: 3.0 GB with dropout 0, 5.2 GB with 0.05). The Hugging Face
# path has no such cost; PEFT's common 0.05 is kept.
BACKEND_DEFAULTS: Final[dict[str, dict[str, Any]]] = {
    "lora_dropout": {HF: 0.05, UNSLOTH: 0.0},
}


def unsloth_image_ref(image_ref: str) -> str:
    """`akort/training-llm-sft-lora:1` -> `akort/training-llm-sft-lora-unsloth:1`."""
    name, _, tag = image_ref.partition(":")
    return f"{name}-unsloth:{tag}" if tag else f"{name}-unsloth"


def unsloth_images() -> set[str]:
    from app.templates import get_template

    return {unsloth_image_ref(get_template(key).image_ref) for key in UNSLOTH_TEMPLATES}


def image_for(template_key: str, backend: str | None) -> str:
    """Image the job will run in. The runner and the reproducibility record use the same rule."""
    from app.templates import get_template

    image = get_template(template_key).image_ref
    if backend == UNSLOTH and template_key in UNSLOTH_TEMPLATES:
        return unsloth_image_ref(image)
    return image


def offers_choice(template_key: str) -> bool:
    return template_key in UNSLOTH_TEMPLATES


def fill_backend_defaults(config: dict[str, Any], backend: str) -> dict[str, Any]:
    """Fills fields left empty (None) with the value of the backend the job runs on.

    Called AFTER the decision; the config going to the job record and the
    container carries the concrete value. A value the user gave does NOT
    CHANGE. Modifies in place and returns the same dict.
    """
    for name, values in BACKEND_DEFAULTS.items():
        if name in config and config[name] is None:
            config[name] = values.get(backend, values[HF])
    return config


@dataclasses.dataclass(slots=True)
class Finding:
    """Reason shown in preflight. `code` is the key of the UI text."""

    code: str
    severity: Literal["error", "warning", "info"]
    message: str
    field: str | None = "training_backend"
    detail: dict[str, Any] = dataclasses.field(default_factory=dict)
    fix: dict[str, Any] | None = None


@dataclasses.dataclass(slots=True)
class Decision:
    requested: str
    backend: Backend
    findings: list[Finding]
    # Reasons Unsloth was not chosen (even if they are not shown as findings).
    reason_codes: list[str] = dataclasses.field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"requested": self.requested, "backend": self.backend, "reasons": self.reason_codes}


def _compute_capability(node: Any) -> tuple[int, int] | None:
    raw = str((getattr(node, "meta_json", None) or {}).get("compute_capability") or "")
    major, _, minor = raw.partition(".")
    if not major.isdigit():
        return None
    return int(major), int(minor) if minor.isdigit() else 0


def _unavailable(
    *,
    template_key: str,
    config: dict[str, Any],
    node: Any | None,
    family: str | None,
    provider: str,
) -> list[Finding]:
    """Reasons Unsloth CANNOT RUN for this job (empty: it can run)."""
    reasons: list[Finding] = []
    if provider != "local-docker":
        reasons.append(
            Finding(
                code="unsloth_provider",
                severity="error",
                message=(
                    f"Unsloth runs only on the container provider (local-docker); this "
                    f"installation uses '{provider}'."
                ),
                detail={"provider": provider},
            )
        )
        return reasons
    if node is None:
        reasons.append(
            Finding(
                code="unsloth_node_unknown",
                severity="error",
                message=(
                    "The worker node has not reported yet, so the NVIDIA GPU and the Unsloth "
                    "image cannot be verified. Make sure the worker is running."
                ),
            )
        )
        return reasons
    if str(getattr(node, "backend", "") or "") != "cuda":
        reasons.append(
            Finding(
                code="unsloth_requires_cuda",
                severity="error",
                message=(
                    f"Unsloth needs an NVIDIA GPU (CUDA); this node has the "
                    f"'{node.backend}' backend."
                ),
                detail={"backend": str(node.backend)},
            )
        )
        return reasons
    capability = _compute_capability(node)
    if capability is not None and capability < UNSLOTH_MIN_COMPUTE_CAPABILITY:
        reasons.append(
            Finding(
                code="unsloth_gpu_unsupported",
                severity="error",
                message=(
                    f"Unsloth supports sm_70 and newer GPUs; this GPU is "
                    f"sm_{capability[0]}{capability[1]}."
                ),
                detail={"compute_capability": f"{capability[0]}.{capability[1]}"},
            )
        )
    image = image_for(template_key, UNSLOTH)
    available = set((getattr(node, "meta_json", None) or {}).get(NODE_META_IMAGES) or [])
    if image not in available:
        reasons.append(
            Finding(
                code="unsloth_image_missing",
                severity="error",
                message=(
                    f"The Unsloth image is not on this node: {image}. Build it with: "
                    "make build-training-unsloth"
                ),
                detail={"image": image, "make_target": "build-training-unsloth"},
            )
        )
    quantization = str(config.get("quantization") or "")
    if quantization not in UNSLOTH_QUANTIZATIONS:
        reasons.append(
            Finding(
                code="unsloth_quantization_unsupported",
                severity="error",
                message=(
                    f"The Unsloth path does not support '{quantization}' quantization; "
                    "choose 4bit-nf4 (QLoRA) or none (16-bit LoRA)."
                ),
                field="quantization",
                detail={"quantization": quantization, "supported": sorted(UNSLOTH_QUANTIZATIONS)},
                fix={"quantization": "4bit-nf4"},
            )
        )
    if family and family not in UNSLOTH_FAMILIES:
        reasons.append(
            Finding(
                code="unsloth_model_unsupported",
                severity="error",
                message=(
                    f"The '{family}' architecture is not one Unsloth accelerates; "
                    "it trains with the Hugging Face backend."
                ),
                field="base_model_id",
                detail={"family": family, "supported": sorted(UNSLOTH_FAMILIES)},
            )
        )
    return reasons


def decide(
    *,
    template_key: str,
    config: dict[str, Any],
    node: Any | None,
    family: str | None,
    provider: str | None = None,
) -> Decision:
    """Which backend the job will run with, and why.

    `auto`: Unsloth if it can run, otherwise Hugging Face (reasons as
    information). `unsloth`: if it cannot run, the reasons become ERRORS; the
    job is not queued. `hf`: always Hugging Face.
    """
    if not offers_choice(template_key):
        return Decision(requested=HF, backend=HF, findings=[])
    requested = str(config.get("training_backend") or AUTO)
    if requested == HF:
        return Decision(requested=requested, backend=HF, findings=[])

    reasons = _unavailable(
        template_key=template_key,
        config=config,
        node=node,
        family=family,
        provider=provider or settings.compute_provider,
    )
    if requested == UNSLOTH:
        findings = list(reasons) if reasons else _selected_notes(config)
        return Decision(
            requested=requested,
            backend=HF if reasons else UNSLOTH,
            findings=findings,
            reason_codes=[reason.code for reason in reasons],
        )

    # auto
    if reasons:
        codes = [reason.code for reason in reasons]
        if codes == ["unsloth_provider"]:
            # Unsloth is not possible at all in this setup (e.g. macOS host worker);
            # a note on every preflight would be noise. The reason stays in the decision.
            return Decision(requested=requested, backend=HF, findings=[], reason_codes=codes)
        summary = Finding(
            code="training_backend_auto_hf",
            severity="info",
            message=(
                "Training will run with Hugging Face (Transformers + PEFT); Unsloth cannot "
                "be used for this job."
            ),
            detail={"reason_count": len(codes)},
        )
        # Each reason on its own line: the UI writes each one with its own text.
        details = [dataclasses.replace(reason, severity="info") for reason in reasons]
        return Decision(
            requested=requested, backend=HF, findings=[summary, *details], reason_codes=codes
        )
    return Decision(requested=requested, backend=UNSLOTH, findings=_selected_notes(config))


def _selected_notes(config: dict[str, Any]) -> list[Finding]:
    notes = [
        Finding(
            code="training_backend_unsloth",
            severity="info",
            message=(
                "Training will run with Unsloth. VRAM and host RAM are estimated with "
                "Unsloth's own formula; Unsloth measurements calibrate the estimate."
            ),
        )
    ]
    # Empty dropout becomes 0 with Unsloth (BACKEND_DEFAULTS).
    dropout = float(config.get("lora_dropout") or 0.0)
    if dropout > 0:
        notes.append(
            Finding(
                code="unsloth_dropout_slow",
                severity="info",
                message=(
                    f"lora_dropout={dropout}: Unsloth's fast LoRA path is used only when "
                    "dropout is 0; the LoRA layers run slower."
                ),
                field="lora_dropout",
                detail={"lora_dropout": dropout},
                fix={"lora_dropout": 0.0},
            )
        )
    return notes
