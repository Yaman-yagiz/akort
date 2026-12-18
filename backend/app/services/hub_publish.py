"""Rules for publishing to the Hugging Face Hub.

Publishing is an irreversible EXPOSURE operation: even if the repo is deleted, the
weights may already have been downloaded, cached and indexed. So it has stricter
gates than the other export targets, and this module gathers those gates in one
place.

There is NO network access here; the upload runs in a separate container
(`akort/export-hf-hub:1`). This module only answers "can it be published" and
validates the configuration.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

# Hub repo name: user/organization + repo name. Both can contain letters, digits,
# hyphens, underscores and dots; limited to 96 characters.
_SEGMENT = r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}"
REPO_ID_PATTERN = re.compile(rf"^{_SEGMENT}/{_SEGMENT}$")

# What gets uploaded. All of them are artifacts the platform already produces;
# the container does not compute anything new, it only uploads.
PublishSource = Literal["adapter", "merged", "gguf"]
PUBLISH_SOURCES: tuple[PublishSource, ...] = ("adapter", "merged", "gguf")


@dataclass(slots=True)
class PublishBlocker:
    code: str
    message: str
    severity: Literal["error", "warning"] = "error"
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "severity": self.severity,
            "detail": self.detail,
        }


@dataclass(slots=True)
class PublishReadiness:
    """Result of the publish gate."""

    can_publish: bool
    blockers: list[PublishBlocker] = field(default_factory=list)
    available_sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "can_publish": self.can_publish,
            "blockers": [blocker.to_dict() for blocker in self.blockers],
            "available_sources": self.available_sources,
        }


class PublishConfigError(ValueError):
    """Invalid publish setting. `code` is the key of the UI text (`errors.<code>`);
    the ASCII Turkish message is a fallback for API clients."""

    def __init__(self, message: str, *, code: str, detail: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.detail = detail or {}


def validate_repo_id(repo_id: str) -> str:
    """Validates the `user/repo` format."""
    value = (repo_id or "").strip().strip("/")
    if not value:
        raise PublishConfigError("Depo kimligi bos olamaz.", code="hub_repo_id_empty")
    if "/" not in value:
        raise PublishConfigError(
            "Depo kimligi 'kullanici-adi/depo-adi' bicimindedir "
            "(ornek: 'benim-hesabim/soc-asistani').",
            code="hub_repo_id_format",
        )
    if value.count("/") > 1:
        raise PublishConfigError(
            "Depo kimliginde yalnizca bir '/' olabilir.", code="hub_repo_id_slashes"
        )
    if not REPO_ID_PATTERN.match(value):
        raise PublishConfigError(
            "Depo kimligi yalnizca harf, rakam, '-', '_' ve '.' icerebilir "
            "ve harf veya rakamla baslamalidir.",
            code="hub_repo_id_chars",
        )
    return value


def evaluate_readiness(
    *,
    is_mock: bool,
    status: str,
    base_license: str | None,
    has_checkpoint: bool,
    token_configured: bool,
    completed_export_targets: set[str],
    dossier_gaps: list[str],
    produces_adapter: bool | None = None,
) -> PublishReadiness:
    """Can this version be published to the Hub?

    The rules are stricter than for the other export targets; each one prevents an
    irreversible mistake.

    `produces_adapter`: whether the template that produced the version produces a
    LoRA adapter (None = unknown). If False, the 'adapter' source is NOT OFFERED: a
    full model checkpoint has no adapter_config.json and publishing fails in the
    container.
    """
    blockers: list[PublishBlocker] = []

    if is_mock:
        blockers.append(
            PublishBlocker(
                code="mock_version_not_allowed",
                message=(
                    "DEMO (mock) versiyonlar yayinlanamaz. Agirliklar gercek bir "
                    "egitimden gelmiyor."
                ),
            )
        )

    if not has_checkpoint:
        blockers.append(
            PublishBlocker(
                code="no_source_checkpoint",
                message="Bu versiyonun kaynak checkpoint'i yok; yuklenecek agirlik yok.",
            )
        )

    if not token_configured:
        blockers.append(
            PublishBlocker(
                code="hf_publish_token_missing",
                message=(
                    "Hugging Face yayin token'i tanimli degil. Ayarlar > Kimlik bilgileri > "
                    "Yayin token'i alanina yazma (write) yetkili bir token girin. Indirme "
                    "token'i yayin icin kullanilmaz."
                ),
            )
        )

    if not base_license:
        # Publishing a model with an unknown license can mean distributing weights
        # others have no right to use.
        blockers.append(
            PublishBlocker(
                code="base_license_unknown",
                message=(
                    "Taban modelin lisansi bilinmiyor. Turetilmis agirliklari "
                    "dagitmadan once lisansi dogrulayin."
                ),
            )
        )

    if dossier_gaps:
        # Publishing cannot be undone. The evidence gate, which can be passed with a
        # justification at promotion, CANNOT BE PASSED here: once the weights are
        # out, completing the dossier no longer means anything.
        blockers.append(
            PublishBlocker(
                code="dossier_incomplete",
                message=(
                    "Uyum dosyasi eksik: "
                    + ", ".join(dossier_gaps)
                    + ". Yayinlamadan once eksik maddeleri tamamlayin."
                ),
                detail={"missing_items": list(dossier_gaps)},
            )
        )

    if status not in {"validated", "promoted"}:
        # A warning, not a blocker: uploading a draft version to a private repo is
        # a legitimate use.
        blockers.append(
            PublishBlocker(
                code="version_not_validated",
                severity="warning",
                message=(
                    f"Versiyon durumu '{status}'. Dogrulanmamis bir modeli herkese "
                    "acik yayinlamak beklenmedik sonuclar dogurabilir."
                ),
                # The UI builds the sentence from the code in its own language; the
                # status is here.
                detail={"status": status},
            )
        )

    available = [] if produces_adapter is False else ["adapter"]
    if "merged-safetensors" in completed_export_targets:
        available.append("merged")
    if "gguf" in completed_export_targets:
        available.append("gguf")
    if not available:
        blockers.append(
            PublishBlocker(
                code="no_publishable_source",
                message=(
                    "Bu versiyon tam model ureten bir sablondan geliyor; Hub'a yayin su an "
                    "LoRA adapter'i ya da tamamlanmis bir birlestirme/GGUF export'u icin "
                    "desteklenir. Model dosyalarini Dosyalar sekmesinden ya da 'Paketli "
                    "arsiv (zip)' export'uyla indirebilirsiniz."
                ),
            )
        )

    return PublishReadiness(
        can_publish=not any(blocker.severity == "error" for blocker in blockers),
        blockers=blockers,
        available_sources=available,
    )


def resolve_config(config: dict[str, Any], *, available_sources: list[str]) -> dict[str, Any]:
    """Validates the publish configuration and fills in the defaults."""
    resolved = dict(config)

    resolved["repo_id"] = validate_repo_id(str(resolved.get("repo_id", "")))

    source = str(resolved.get("source") or "adapter")
    if source not in PUBLISH_SOURCES:
        raise PublishConfigError(
            f"Gecersiz kaynak: {source}. Secenekler: {', '.join(PUBLISH_SOURCES)}",
            code="hub_source_invalid",
            detail={"source": source, "options": list(PUBLISH_SOURCES)},
        )
    if source not in available_sources:
        raise PublishConfigError(
            f"'{source}' bu versiyon icin hazir degil. Once ilgili export'u calistirin. "
            f"Su an hazir olanlar: {', '.join(available_sources)}",
            code="hub_source_not_ready",
            detail={"source": source, "available": list(available_sources)},
        )
    resolved["source"] = source

    # The default is a PRIVATE repo. Accidentally publishing publicly is the one
    # mistake that cannot be undone; so it must be asked for explicitly.
    resolved["private"] = bool(resolved.get("private", True))
    resolved["create_pr"] = bool(resolved.get("create_pr", False))

    message = str(resolved.get("commit_message") or "").strip()
    resolved["commit_message"] = message[:200] or "Upload from Akort"

    # The model card is always uploaded: the license and restrictions must go with
    # the repo.
    resolved["include_model_card"] = True
    return resolved
