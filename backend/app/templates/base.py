"""Egitim sablonu kayit defteri (allowlist).

Kullanici yeni sablon YAZAMAZ; yalnizca buradaki sablonlarin dogrulanmis
parametrelerini doldurur (Bolum 7 / 13.1). API'den gelen hicbir dize komut
olarak yurutulmez: `image_ref` ve `entrypoint` yalnizca bu dosyadan gelir.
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
    # Egitim oncesi tokenizasyon/label-mask onizlemesi zorunlu mu (Bolum 7.3b)
    requires_tokenization_preview: bool = False
    supports_resume: bool = True
    supports_generation_samples: bool = False
    # Egitim ciktisi bir LoRA adapter'i mi, tam model mi? `adapter-only` ve
    # `merged-safetensors` export'lari adapter GEREKTIRIR. Eskiden bu bilgi
    # hicbir yerde yoktu: tam model ureten bir sablonun ciktisi icin
    # adapter export'u kuyruga aliniyor ve konteynerde
    # "adapter_config.json yok" ile dusuyordu.
    produces_adapter: bool = False
    # Uretilen model bir CAUSAL LM mi? `merged-safetensors`, `gguf`,
    # `ollama-modelfile` ve `vllm-ready` ciktiyi `AutoModelForCausalLM` ile
    # yukler; siniflandirma veya ASR modelinde bu yol calismaz.
    # `produces_adapter` tek basina yetmez: ASR sablonu adapter uretir ama
    # causal LM degildir.
    produces_causal_lm: bool = False
    tags: tuple[str, ...] = field(default=())

    @property
    def supports_init_from(self) -> bool:
        """Onceki bir model versiyonunun agirliklarindan baslatilabilir mi.

        Kural TEK yerde: hem `POST /training/jobs` dogrulamasi hem de
        arayuzun gorunurluk karari buradan okur. Ayni kosulu iki yerde
        yazmak, bu projede defalarca ayrisma uretti.

        Bugun yalnizca adaptor ureten causal LM sablonlari: LoRA
        adaptoru belirli bir mimarinin uzerine oturur ve siniflandirma
        basligi ile tercih optimizasyonu arasinda tasinamaz.
        """
        return self.produces_adapter and self.produces_causal_lm

    def config_schema(self) -> dict[str, Any]:
        return self.config_model.model_json_schema()

    def parse_config(self, raw: dict[str, Any]) -> BaseModel:
        """Config'i tip ve ARALIK dogrulamasindan gecirir (Bolum 13.1).

        `fields`: hangi alanin neden gecersiz oldugu (alan, Pydantic hata
        tipi, sinir). Eskiden yalnizca ham metin donuyordu; egitim formu
        hatayi yutuyor, kullanici nedenini gormeden kapali bir "Kuyruga al"
        dugmesiyle kaliyordu.
        """
        try:
            return self.config_model.model_validate(raw)
        except PydanticValidationError as exc:
            raise ValidationError(
                "Sablon konfigurasyonu gecersiz.",
                code="template_config_invalid",
                detail={
                    "template": self.key,
                    "errors": str(exc),
                    "fields": config_error_fields(exc),
                },
            ) from exc
        except Exception as exc:
            raise ValidationError(
                "Sablon konfigurasyonu gecersiz.",
                code="template_config_invalid",
                detail={"template": self.key, "errors": str(exc), "fields": []},
            ) from exc


# Arayuzun yerellestirdigi sinir bilgileri (or. `le`: en fazla).
_ERROR_CONTEXT_KEYS = ("ge", "gt", "le", "lt", "expected", "min_length", "max_length")


def config_error_fields(exc: PydanticValidationError) -> list[dict[str, Any]]:
    """Pydantic hatalarindan arayuze guvenli ozet: alan, tip ve sinir."""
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
        raise RuntimeError(f"Sablon anahtari zaten kayitli: {spec.key}")
    _REGISTRY[spec.key] = spec
    return spec


def get_template(key: str) -> TemplateSpec:
    spec = _REGISTRY.get(key)
    if spec is None:
        raise NotFoundError(
            f"Bilinmeyen egitim sablonu: {key}",
            code="unknown_template",
            detail={"available": sorted(_REGISTRY)},
        )
    return spec


def all_templates() -> list[TemplateSpec]:
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]


def templates_for_modality(modality: Modality) -> Iterable[TemplateSpec]:
    return (t for t in all_templates() if t.modality == modality)


def load_registry() -> None:
    """Tum sablon modullerini ice aktararak registry'yi doldurur."""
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
