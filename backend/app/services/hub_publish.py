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
    the message is a fallback for API clients."""

    def __init__(self, message: str, *, code: str, detail: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.detail = detail or {}


def validate_repo_id(repo_id: str) -> str:
    """Validates the `user/repo` format."""
    value = (repo_id or "").strip().strip("/")
    if not value:
        raise PublishConfigError("The repository ID cannot be empty.", code="hub_repo_id_empty")
    if "/" not in value:
        raise PublishConfigError(
            "The repository ID has the form 'user-name/repo-name' "
            "(for example 'my-account/soc-assistant').",
            code="hub_repo_id_format",
        )
    if value.count("/") > 1:
        raise PublishConfigError(
            "The repository ID can contain only one '/'.", code="hub_repo_id_slashes"
        )
    if not REPO_ID_PATTERN.match(value):
        raise PublishConfigError(
            "The repository ID may contain only letters, digits, '-', '_' and '.' and "
            "must start with a letter or digit.",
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
                    "DEMO (mock) versions cannot be published. The weights do not come "
                    "from a real training run."
                ),
            )
        )

    if not has_checkpoint:
        blockers.append(
            PublishBlocker(
                code="no_source_checkpoint",
                message="This version has no source checkpoint; there are no weights to upload.",
            )
        )

    if not token_configured:
        blockers.append(
            PublishBlocker(
                code="hf_publish_token_missing",
                message=(
                    "No Hugging Face publish token is configured. Enter a token with write "
                    "permission under Settings > Credentials > Publish token; the download "
                    "token is not used for publishing."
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
                    "The base model's license is unknown. Verify the license before "
                    "distributing derived weights."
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
                    "The compliance dossier is incomplete: "
                    + ", ".join(dossier_gaps)
                    + ". Complete the missing items before publishing."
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
                    f"The version status is '{status}'. Publishing an unvalidated model "
                    "publicly can have unexpected consequences."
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
                    "This version comes from a template that produces a full model; Hub "
                    "publishing currently supports a LoRA adapter or a completed merge/GGUF "
                    "export. You can download the model files from the Files tab or with the "
                    "'Packaged archive (zip)' export."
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
            f"Invalid source: {source}. Options: {', '.join(PUBLISH_SOURCES)}",
            code="hub_source_invalid",
            detail={"source": source, "options": list(PUBLISH_SOURCES)},
        )
    if source not in available_sources:
        raise PublishConfigError(
            f"'{source}' is not ready for this version. Run the corresponding export first. "
            f"Ready now: {', '.join(available_sources)}",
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
