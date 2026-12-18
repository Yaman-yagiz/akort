"""Training template registry (allowlist).

Users CANNOT WRITE new templates; they only fill in the validated parameters of
the templates here (Section 7 / 13.1). No string from the API is executed as a
command: `image_ref` and `entrypoint` come only from this file.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError

from app.core.errors import NotFoundError, ValidationError
from app.models.enums import DatasetFormat, Modality, TaskType


@dataclass(frozen=True, slots=True)
class TemplateSpec:
    key: str
    name: str
    description: str
    modality: Modality
    task_type: TaskType
    config_model: type[BaseModel]
    image_ref: str
    entrypoint: str
    version: str = "1"
    accepted_formats: tuple[DatasetFormat, ...] = ()
    requires_base_model: bool = True
    requires_gpu: bool = True
    # Whether a tokenization/label-mask preview is required before training (Section 7.3b)
    requires_tokenization_preview: bool = False
    supports_resume: bool = True
    supports_generation_samples: bool = False
    # Is the training output a LoRA adapter or a full model? The `adapter-only` and
    # `merged-safetensors` exports REQUIRE an adapter. This information used to
    # exist nowhere: an adapter export was queued for the output of a template
    # that produces a full model and failed in the container with
    # "adapter_config.json missing".
    produces_adapter: bool = False
    # Is the produced model a CAUSAL LM? `merged-safetensors`, `gguf`,
    # `ollama-modelfile` and `vllm-ready` load the output with
    # `AutoModelForCausalLM`; this path does not work for a classification or ASR model.
    # `produces_adapter` alone is not enough: the ASR template produces an adapter
    # but is not a causal LM.
    produces_causal_lm: bool = False
    tags: tuple[str, ...] = field(default=())

    @property
    def supports_init_from(self) -> bool:
        """Whether it can start from the weights of an earlier model version.

        The rule is in ONE place: both the `POST /training/jobs` validation and
        the UI's visibility decision read it from here. Writing the same
        condition in two places has caused drift many times in this project.

        Today only causal LM templates that produce an adapter: a LoRA adapter
        sits on top of a specific architecture and cannot be carried between a
        classification head and preference optimization.
        """
        return self.produces_adapter and self.produces_causal_lm

    def config_schema(self) -> dict[str, Any]:
        return self.config_model.model_json_schema()

    def parse_config(self, raw: dict[str, Any]) -> BaseModel:
        """Run the config through type and RANGE validation (Section 13.1).

        `fields`: which field is invalid and why (field, Pydantic error type,
        limit). It used to return only raw text; the training form swallowed the
        error and the user was left with a disabled "Queue" button without
        seeing the reason.
        """
        try:
            return self.config_model.model_validate(raw)
        except PydanticValidationError as exc:
            raise ValidationError(
                "The template configuration is invalid.",
                code="template_config_invalid",
                detail={
                    "template": self.key,
                    "errors": str(exc),
                    "fields": config_error_fields(exc),
                },
            ) from exc
        except Exception as exc:
            raise ValidationError(
                "The template configuration is invalid.",
                code="template_config_invalid",
                detail={"template": self.key, "errors": str(exc), "fields": []},
            ) from exc


# Limit details the UI localizes (e.g. `le`: at most).
_ERROR_CONTEXT_KEYS = ("ge", "gt", "le", "lt", "expected", "min_length", "max_length")


def config_error_fields(exc: PydanticValidationError) -> list[dict[str, Any]]:
    """Safe summary of Pydantic errors for the UI: field, type and limit."""
    fields: list[dict[str, Any]] = []
    for error in exc.errors():
        context = error.get("ctx") or {}
        fields.append(
            {
                "field": ".".join(str(part) for part in error.get("loc", ())),
                "type": str(error.get("type", "")),
                "context": {
                    key: str(context[key]) for key in _ERROR_CONTEXT_KEYS if key in context
                },
            }
        )
    return fields


_REGISTRY: dict[str, TemplateSpec] = {}


def register(spec: TemplateSpec) -> TemplateSpec:
    if spec.key in _REGISTRY:
        raise RuntimeError(f"Template key is already registered: {spec.key}")
    _REGISTRY[spec.key] = spec
    return spec


def get_template(key: str) -> TemplateSpec:
    spec = _REGISTRY.get(key)
    if spec is None:
        raise NotFoundError(
            f"Unknown training template: {key}",
            code="unknown_template",
            detail={"available": sorted(_REGISTRY)},
        )
    return spec


def all_templates() -> list[TemplateSpec]:
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]


def templates_for_modality(modality: Modality) -> Iterable[TemplateSpec]:
    return (t for t in all_templates() if t.modality == modality)


def load_registry() -> None:
    """Fill the registry by importing all template modules."""
    from app.templates import (  # noqa: F401
        asr,
        audio_classification,
        cross_encoder_rerank,
        embedding,
        evaluation_only,
        llm_continued_pretrain,
        llm_orpo_lora,
        llm_sft_lora,
        tabular_classification,
        text_classification,
        token_classification,
        vision_classification,
    )
