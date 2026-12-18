"""Hardware-appropriate training defaults and preflight fixes (R6).

The single source for two problems:

1. *What should the default be?* The template schema defaults are written for
   CUDA (4-bit NF4 + paged optimizer = QLoRA). On a node without bitsandbytes
   (Apple Silicon, CPU) these defaults fail preflight on the FIRST attempt.
   Here the defaults are adjusted to the node's capability and the reason is
   carried in the response.
2. *Which config patch fixes this problem?* The preflight message knew the fix
   as text ("choose quantization='none' and optim='adamw_torch'"), but the UI
   could not apply it. Patches are produced here in STRUCTURED form.

The user's explicit choice is NOT changed silently: a patch is only suggested,
applying it is the user's click. If the node is unknown no default is changed
(a job is not rejected on a guess, and settings are not changed on a guess).
"""

from __future__ import annotations

import copy
from typing import Any

from app.services import nodes

# Replacements used on a node without bitsandbytes. "none" + AdamW with fp32
# state: bf16 LoRA. The adapter is still trained in bf16/fp16.
UNQUANTIZED = "none"
PORTABLE_OPTIMIZER = "adamw_torch"

# Order of preference: if bitsandbytes is available, the memory-friendly one comes first.
_QUANTIZATION_PREFERENCE = ("4bit-nf4", "8bit", UNQUANTIZED)

# Default of the LLM templates (`LlmQuantizationConfig`): the preflight check resolves it.
AUTO_QUANTIZATION = "auto"
QLORA = "4bit-nf4"
# Reason for `auto` (the `variant` of the `quantization_auto` finding).
AUTO_FITS = "fits"
AUTO_TOO_LARGE = "too_large"
AUTO_MODEL_REQUIRES = "model_requires"
AUTO_NO_BITSANDBYTES = "no_bitsandbytes"


def auto_quantization_start(supported: list[str], node: Any | None) -> tuple[str, str | None]:
    """The part of `auto` known BEFORE the memory estimate: (candidate, definite reason).

    If the reason is None, the candidate is bf16 LoRA and the VRAM estimate makes
    the decision (`auto_quantization_finish`). Both candidates (none, 4bit-nf4)
    run on Unsloth; the backend decision does not depend on the candidate.
    """
    if not nodes.supports_bitsandbytes(node):
        return UNQUANTIZED, AUTO_NO_BITSANDBYTES
    if supported and not quantization_allowed(UNQUANTIZED, supported):
        for option in _QUANTIZATION_PREFERENCE:
            if quantization_allowed(option, supported):
                return option, AUTO_MODEL_REQUIRES
    return UNQUANTIZED, None


def auto_quantization_finish(zone: str, supported: list[str]) -> tuple[str, str]:
    """Final choice by the zone of the bf16 LoRA estimate: bf16 if it fits, otherwise QLoRA.

    The yellow zone (fits but at the limit) stays bf16: quality has the same
    precision as the served model; on OOM the automatic retry shrinks the batch.
    """
    if zone == "red" and (not supported or quantization_allowed(QLORA, supported)):
        return QLORA, AUTO_TOO_LARGE
    return UNQUANTIZED, AUTO_FITS


def auto_quantization_message(
    reason: str, quantization: str, *, model_name: str, estimate_mb: int | None, capacity_mb: int
) -> str:
    """Sentence of the `quantization_auto` finding (UI translates via the code)."""
    if reason == AUTO_FITS:
        return (
            f"Automatic choice: bf16 LoRA. The model fits in bf16 (estimate {estimate_mb} MB / "
            f"{capacity_mb} MB), so it trains at the precision it is served with."
        )
    if reason == AUTO_TOO_LARGE:
        return (
            f"Automatic choice: QLoRA (4-bit NF4). bf16 LoRA does not fit on this card (estimate "
            f"{estimate_mb} MB / {capacity_mb} MB). The adapter is attached to a bf16 base "
            "when served; the evaluation measures at served precision."
        )
    if reason == AUTO_MODEL_REQUIRES:
        return f"Automatic choice: {quantization}; '{model_name}' can only be loaded quantized."
    return (
        "Automatic choice: LoRA without quantization; bitsandbytes needs CUDA, which this "
        "machine does not have (the model loads in fp32)."
    )


def is_unquantized(value: str) -> bool:
    """`none`, `none-bf16`, `none-fp16`, `none-fp32` -> "no quantization"."""
    return value == UNQUANTIZED or value.startswith("none-")


def quantization_allowed(quantization: str, supported: list[str]) -> bool:
    """Treats the two vocabularies in the catalog (`none` / `none-bf16`) as equivalent."""
    if quantization in supported:
        return True
    if is_unquantized(quantization):
        return any(is_unquantized(value) for value in supported)
    return False


def _field_default(config_model: Any, name: str) -> Any:
    field = getattr(config_model, "model_fields", {}).get(name)
    if field is None:
        return None
    return field.default


def enum_options(config_model: Any, name: str) -> list[str]:
    """Options of a Literal field (read from the JSON schema)."""
    schema = config_model.model_json_schema()
    prop = (schema.get("properties") or {}).get(name) or {}
    options = prop.get("enum")
    if isinstance(options, list):
        return [str(option) for option in options]
    return []


def hardware_defaults(spec: Any, node: Any | None) -> dict[str, Any]:
    """The part of the template defaults that must change on this node.

    Returns: `{}` (no change / node unknown) or
    `{"overrides": {...}, "backend": ..., "gpu_model": ..., "message": ...}`.
    """
    if node is None or nodes.supports_bitsandbytes(node):
        return {}
    config_model = spec.config_model
    overrides: dict[str, Any] = {}
    quantization = _field_default(config_model, "quantization")
    # `auto` goes here too: on a node without bitsandbytes it resolves to bf16
    # anyway; let the form show that directly instead of "Otomatik" (automatic).
    if (
        quantization is not None
        and (
            str(quantization) in nodes.BITSANDBYTES_QUANTIZATIONS
            or quantization == AUTO_QUANTIZATION
        )
        and UNQUANTIZED in enum_options(config_model, "quantization")
    ):
        overrides["quantization"] = UNQUANTIZED
    optimizer = _field_default(config_model, "optim")
    if (
        optimizer is not None
        and nodes.needs_bitsandbytes({"optim": optimizer})
        and PORTABLE_OPTIMIZER in enum_options(config_model, "optim")
    ):
        overrides["optim"] = PORTABLE_OPTIMIZER
    if not overrides:
        return {}
    backend = str(getattr(node, "backend", "") or "")
    gpu_model = getattr(node, "gpu_model", None)
    return {
        "overrides": overrides,
        "backend": backend,
        "gpu_model": gpu_model,
        "message": (
            f"This machine has the '{backend}' backend"
            + (f" ({gpu_model})" if gpu_model else "")
            + "; bitsandbytes needs CUDA. LoRA without quantization (fp32) was chosen as the "
            "default instead of 4-bit/8-bit quantization and a paged optimizer."
        ),
    }


def fill_hardware_defaults(
    spec: Any, raw_config: dict[str, Any], node: Any | None
) -> dict[str, Any]:
    """Fills the fields the client did NOT SEND with node-appropriate defaults.

    `/templates` shows defaults adjusted for this machine; but an API client
    coming with an incomplete config (for example the "Kodu al" output) got the
    schema default (4-bit NF4) and failed preflight on a node without
    bitsandbytes. The same request must not see two different defaults.
    A field that was sent - an explicit choice - is NOT CHANGED.
    """
    overrides = hardware_defaults(spec, node).get("overrides") or {}
    missing = {key: value for key, value in overrides.items() if key not in raw_config}
    if not missing:
        return raw_config
    return {**missing, **raw_config}


def apply_schema_defaults(schema: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Patches the `default` values of a schema copy; the input is not changed."""
    if not overrides:
        return schema
    patched = copy.deepcopy(schema)
    properties = patched.get("properties") or {}
    for key, value in overrides.items():
        if key in properties:
            properties[key]["default"] = value
    return patched


# --- Preflight fixes ------------------------------------------------------


def bitsandbytes_fix(
    fields: list[str], supported_quantizations: list[str]
) -> dict[str, Any] | None:
    """Moves fields that need bitsandbytes to their portable equivalents.

    If the model only supports 4-bit/8-bit (e.g. a 7B cataloged only with NF4),
    there is NO fix by changing the config: a smaller model must be chosen. In
    that case no patch is produced; a wrong "Uygula" (apply) button would lead
    the user to a second error.
    """
    fix: dict[str, Any] = {}
    if "quantization" in fields:
        if supported_quantizations and not any(
            is_unquantized(value) for value in supported_quantizations
        ):
            return None
        fix["quantization"] = UNQUANTIZED
    if "optim" in fields:
        fix["optim"] = PORTABLE_OPTIMIZER
    return fix or None


def quantization_fix(
    *,
    template_options: list[str],
    supported: list[str],
    node: Any | None,
    config: dict[str, Any],
) -> dict[str, Any] | None:
    """The first quantization supported by the model AND working on this node."""
    bnb_ok = nodes.supports_bitsandbytes(node)
    for candidate in _QUANTIZATION_PREFERENCE:
        if candidate not in template_options:
            continue
        if not quantization_allowed(candidate, supported):
            continue
        if not bnb_ok and candidate in nodes.BITSANDBYTES_QUANTIZATIONS:
            continue
        fix: dict[str, Any] = {"quantization": candidate}
        # When switching to a portable quantization the paged optimizer is dropped
        # too; otherwise the patch would cause a second error.
        if not bnb_ok and nodes.needs_bitsandbytes({"optim": config.get("optim")}):
            fix["optim"] = PORTABLE_OPTIMIZER
        return fix
    return None


def usable_suggestions(
    suggestions: list[dict[str, Any]],
    *,
    config_fields: set[str],
    node: Any | None,
    supported_quantizations: list[str],
) -> list[dict[str, Any]]:
    """VRAM suggestions that are APPLICABLE to this template and this node.

    The suggestion engine does not know the hardware: on Apple Silicon, applying
    the "switch to 4-bit NF4" suggestion makes preflight fail with a bitsandbytes
    error; a value written to a field the template does not have (e.g. `optim`
    in the classification template) makes the config invalid. Informational
    suggestions (no field, e.g. "choose a smaller model") are kept.
    """
    bnb_ok = nodes.supports_bitsandbytes(node)
    kept: list[dict[str, Any]] = []
    for suggestion in suggestions:
        field = suggestion.get("field")
        value = suggestion.get("value")
        if field and value is not None:
            if field not in config_fields:
                continue
            if not bnb_ok and nodes.needs_bitsandbytes({str(field): value}):
                continue
            if (
                field == "quantization"
                and supported_quantizations
                and not quantization_allowed(str(value), supported_quantizations)
            ):
                continue
        kept.append(suggestion)
    return kept


def suggestion_fix(
    suggestions: list[dict[str, Any]],
    config: dict[str, Any],
    config_fields: set[str],
) -> dict[str, Any] | None:
    """Turns the first applicable suggestion into a config patch.

    `reduce_batch` cannot be expressed with a single field: if accumulation does
    not grow by the same ratio when the batch drops to 1, the effective batch
    (and so the learning dynamics) silently changes.
    """
    for suggestion in suggestions:
        field = suggestion.get("field")
        value = suggestion.get("value")
        if not field or value is None or field not in config_fields:
            continue
        if suggestion.get("code") == "reduce_batch":
            batch = int(config.get("per_device_batch_size") or 1)
            fix: dict[str, Any] = {"per_device_batch_size": 1}
            if "gradient_accumulation_steps" in config_fields:
                accumulation = int(config.get("gradient_accumulation_steps") or 1)
                fix["gradient_accumulation_steps"] = min(64, accumulation * batch)
            return fix
        return {str(field): value}
    return None
