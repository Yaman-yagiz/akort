"""Egitim sablonu registry'si."""

from app.templates.base import (
    TemplateSpec,
    all_templates,
    get_template,
    load_registry,
    templates_for_modality,
)

load_registry()

__all__ = [
    "TemplateSpec",
    "all_templates",
    "get_template",
    "load_registry",
    "templates_for_modality",
]
