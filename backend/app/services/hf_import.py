"""Fetching metadata from the Hugging Face Hub for the base model catalog.

Why it exists: the capacity calculator and the preflight check must know the
model's ARCHITECTURE (`hidden_size`, `num_layers`, KV head count, `vocab_size`).
Keeping only a repo name in the catalog is not enough; without those fields no
VRAM estimate can be produced. All of them are in the repo's `config.json` and
can be read WITHOUT DOWNLOADING THE WEIGHTS (a few KB).

Security boundaries:
  - The repo id is data, NOT A COMMAND. The training scripts use it only in the
    `from_pretrained(...)` call and run with `trust_remote_code=False`; so a repo
    from HF CANNOT RUN CODE.
  - `model_type` is validated against an allowlist: an architecture the
    platform's templates cannot train never enters the catalog.
  - The only file fetched is `config.json`. Neither weights nor scripts are
    downloaded.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from typing import Any, NoReturn

from app.core.errors import AppError, ConflictError, NotFoundError, ValidationError
from app.core.logging import get_logger
from app.models.enums import Modality, TaskType

log = get_logger(__name__)

# `namespace/name` or a single-part official repo name.
REPO_ID_PATTERN = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}(/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?$"
)

# HF `model_type` -> (modality, tasks the platform can train this architecture for).
#
# The list is limited to the architectures the TEMPLATES really support. An
# architecture not added here cannot enter the catalog: "added but training
# fails" is a half-delivered feature.
ARCHITECTURE_SUPPORT: dict[str, tuple[Modality, tuple[TaskType, ...]]] = {
    # --- Causal LM (SFT / preference / continued pre-training) ---
    **dict.fromkeys(
        (
            "llama",
            "mistral",
            "qwen2",
            "qwen3",
            "gemma",
            "gemma2",
            "gemma3_text",
            "phi3",
            "phi",
            "stablelm",
            "starcoder2",
            "gpt_neox",
            "gpt2",
            "falcon",
            "olmo2",
            "cohere",
        ),
        (Modality.TEXT, (TaskType.LLM_SFT, TaskType.LLM_PREFERENCE, TaskType.LLM_PRETRAIN)),
    ),
    # --- Encoder (classification / NER / reranking / embedding) ---
    **dict.fromkeys(
        (
            "bert",
            "roberta",
            "xlm-roberta",
            "distilbert",
            "electra",
            "deberta-v2",
            "deberta",
            "mpnet",
            "camembert",
            "modernbert",
        ),
        (
            Modality.TEXT,
            (
                TaskType.TEXT_CLASSIFICATION,
                TaskType.TOKEN_CLASSIFICATION,
                TaskType.RERANKING,
                TaskType.EMBEDDING,
            ),
        ),
    ),
    # --- Vision ---
    **dict.fromkeys(
        ("vit", "convnext", "convnextv2", "swin", "siglip", "deit", "dinov2"),
        (Modality.IMAGE, (TaskType.IMAGE_CLASSIFICATION,)),
    ),
    # --- Audio ---
    "whisper": (Modality.AUDIO, (TaskType.ASR,)),
    **dict.fromkeys(
        ("wav2vec2", "hubert", "wavlm", "ast"), (Modality.AUDIO, (TaskType.AUDIO_CLASSIFICATION,))
    ),
}

# These field names differ from architecture to architecture; the first one found is used.
_HIDDEN_KEYS = ("hidden_size", "d_model", "n_embd", "hidden_dim")
_LAYER_KEYS = ("num_hidden_layers", "num_layers", "n_layer", "encoder_layers")
_HEAD_KEYS = ("num_attention_heads", "n_head", "encoder_attention_heads")
_KV_HEAD_KEYS = ("num_key_value_heads", "num_kv_heads")
_CONTEXT_KEYS = (
    "max_position_embeddings",
    "n_positions",
    "max_source_positions",
    "seq_length",
)


def _first_int(config: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        value = config.get(key)
        if isinstance(value, int) and value > 0:
            return value
    # Some models (for example whisper) keep the fields in a nested dict.
    for nested_key in ("text_config", "encoder", "decoder"):
        nested = config.get(nested_key)
        if isinstance(nested, dict):
            found = _first_int(nested, keys)
            if found is not None:
                return found
    return None


def validate_repo_id(value: str) -> str:
    candidate = value.strip()
    if not REPO_ID_PATTERN.match(candidate):
        raise ValidationError(
            "Invalid repo id. Expected format: 'user/model-name'.",
            code="invalid_repo_id",
        )
    return candidate


def slug_from_repo(repo_id: str) -> str:
    """`Qwen/Qwen2.5-0.5B-Instruct` -> `qwen2.5-0.5b-instruct`."""
    name = repo_id.split("/")[-1].lower()
    return re.sub(r"[^a-z0-9._-]+", "-", name).strip("-")[:160]


# `QuantizationConfig` exists only in the templates of these tasks. The encoder
# (classification, NER, embedding, reranking), vision and audio classification
# templates do NOT TAKE quantization; offering them 4-bit would show an option
# that cannot be selected in the training form.
QUANTIZABLE_TASKS = frozenset(
    {TaskType.LLM_SFT, TaskType.LLM_PREFERENCE, TaskType.LLM_PRETRAIN, TaskType.ASR}
)

# Vision templates choose precision as a dtype instead of quantization.
VISION_PRECISIONS = ["none-bf16", "none-fp16"]


def _quantizations_for(modality: Modality, task_types: tuple[TaskType, ...]) -> list[str]:
    if any(task in QUANTIZABLE_TASKS for task in task_types):
        return ["4bit-nf4", "8bit", "none"]
    if modality is Modality.IMAGE:
        return list(VISION_PRECISIONS)
    return ["none"]


# These architectures can be trained but our VRAM calculation would be WRONG for
# them: they use state-space/linear attention instead of attention, so the KV
# cache formula does not apply. They are not added to the catalog.
NON_ATTENTION_TYPES = frozenset({"mamba", "mamba2", "falcon_mamba", "rwkv", "recurrent_gemma"})


def _installed_transformers_version() -> str:
    import transformers

    return str(transformers.__version__)


def _auto_mapping_support(model_type: str) -> tuple[Modality, tuple[TaskType, ...]] | None:
    """Derives support from transformers ITSELF.

    A hand-maintained list inevitably falls behind: the library knows 91 causal
    architectures, the list had 20 of them. This function looks at the installed
    version's auto-mappings, so the list and reality cannot drift apart.
    """
    from transformers.models.auto.modeling_auto import (
        MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
        MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES,
    )

    if model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
        return (
            Modality.TEXT,
            (TaskType.LLM_SFT, TaskType.LLM_PREFERENCE, TaskType.LLM_PRETRAIN),
        )
    if model_type in MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES:
        return (
            Modality.TEXT,
            (
                TaskType.TEXT_CLASSIFICATION,
                TaskType.TOKEN_CLASSIFICATION,
                TaskType.RERANKING,
                TaskType.EMBEDDING,
            ),
        )
    return None


def _has_vision_tower(config: dict[str, Any]) -> bool:
    return bool(config.get("vision_config")) or config.get("image_token_id") is not None


def _version_tuple(value: str) -> tuple[int, ...]:
    parts: list[int] = []
    for chunk in value.split(".")[:3]:
        digits = "".join(character for character in chunk if character.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def _raise_unknown(model_type: str, config: dict[str, Any]) -> NoReturn:
    """The architecture is unknown. Tells the reason apart and SAYS it.

    Most of the time the reason is a version difference: the repo was written with
    a newer transformers. Saying "not supported" left the user alone with the
    question "why".
    """
    required = str(config.get("transformers_version") or "").strip()
    installed = _installed_transformers_version()
    if required and _version_tuple(required) > _version_tuple(installed):
        raise ConflictError(
            f"The '{model_type}' architecture was written with transformers {required}; "
            f"the platform uses {installed}, which does not know this architecture. "
            "Try an older release of the same family.",
            code="transformers_too_old",
            detail={"required": required, "installed": installed},
        )
    raise ConflictError(
        f"The '{model_type or 'unknown'}' architecture cannot be trained with the "
        "platform's templates; it was left out of the catalog.",
        code="unsupported_architecture",
        detail={"installed_transformers": installed},
    )


def resolve_support(
    model_type: str, config: dict[str, Any]
) -> tuple[Modality, tuple[TaskType, ...]]:
    """Resolves the architecture to modality + tasks; if it cannot, it says WHY.

    A single "not supported" message did not help the user. Three different
    cases are reported separately: a vision-language model, an architecture newer
    than the installed transformers, and a truly unknown architecture.
    """
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

    # The curated list only sharpens the TASK/MODALITY mapping; it does NOT GRANT
    # support. If the installed transformers does not know the architecture, the
    # model must not enter the catalog: `qwen3` had been added to the list by hand
    # but 4.47.1 does not know it, so it would enter the catalog and fail at
    # training time. This is the gate.
    curated = ARCHITECTURE_SUPPORT.get(model_type)
    if model_type not in CONFIG_MAPPING_NAMES:
        if _has_vision_tower(config):
            raise ConflictError(
                f"'{model_type}' is a vision-language model. The platform's text templates "
                "only work with text datasets and cannot train the vision tower; it was "
                "left out of the catalog.",
                code="multimodal_unsupported",
            )
        _raise_unknown(model_type, config)

    if curated is not None:
        return curated

    if _has_vision_tower(config):
        raise ConflictError(
            f"'{model_type}' is a vision-language model. The platform's text templates "
            "only work with text datasets and cannot train the vision tower; it was "
            "left out of the catalog.",
            code="multimodal_unsupported",
        )

    if model_type in NON_ATTENTION_TYPES:
        raise ConflictError(
            f"'{model_type}' uses state-space/linear attention instead of classic "
            "attention. The VRAM calculator relies on the KV cache formula and gives "
            "wrong results for this architecture; it was left out of the catalog.",
            code="non_attention_architecture",
        )

    support = _auto_mapping_support(model_type)
    if support is not None:
        return support

    _raise_unknown(model_type, config)


# If `tie_word_embeddings` is not set in the config, the transformers architecture
# default applies (Gemma's config.json does not write the field at all).
_TIE_DEFAULTS = {
    "gemma": True,
    "gemma2": True,
    "gemma3": True,
    "gemma3_text": True,
    "llama": False,
    "mistral": False,
    "mixtral": False,
    "qwen2": False,
    "qwen3": False,
    "phi3": False,
}


def _tie_word_embeddings(config: dict[str, Any]) -> bool | None:
    """Whether the embedding and output layers are shared; None if unknown.

    First the config (or `text_config` in a multimodal model), then the known
    architecture's default. No guess for an unknown architecture: the memory
    estimate counts the output layer separately (stays on the high side).
    """
    text_config = config.get("text_config")
    sources = [config, text_config] if isinstance(text_config, dict) else [config]
    for source in sources:
        value = source.get("tie_word_embeddings")
        if isinstance(value, bool):
            return value
    for source in reversed(sources):
        default = _TIE_DEFAULTS.get(str(source.get("model_type") or ""))
        if default is not None:
            return default
    return None


# Key in the catalog's `tokenizer_info_json`: if the chat template supports thinking
# mode, the session's default reasoning parser (services/inference).
REASONING_PARSER_KEY = "reasoning_parser"


def reasoning_parser_for_template(template: str | None) -> str | None:
    """The vLLM parser if the chat template produces a thinking block (`<think>`); else None.

    The family name is not enough: Qwen3-8B's template writes a thinking block,
    Qwen3-4B-Instruct-2507's in the same family does not. The parser counts the whole
    untagged answer as reasoning (Spark, 2026-10-14: the answer was empty on
    Instruct-2507); so it is suggested only for models whose template has the tag.
    """
    if not template or "<think>" not in template:
        return None
    return "deepseek_r1" if "<｜Assistant｜>" in template else "qwen3"


# A catalog row that can be served and converted, but no training template offers it
# (the same pseudo task as a local GGUF model, services/local_models).
INFERENCE_ONLY_TASK = "inference"
VISION_LANGUAGE_NOTE = (
    "Vision-language model. The catalog keeps its language model: it can be served and "
    "converted to GGUF (text only); the training templates do not offer it, because they "
    "cannot train the vision tower."
)

# Language models of vision-language models that no training template supports yet,
# but that the pinned llama.cpp (LLAMA_CPP_REF in training/export/Dockerfile.gguf and
# training/inference/Dockerfile.llamacpp) converts to GGUF and runs: Gemma 4
# (`gemma4`, and `gemma4_unified` for the 12B), Qwen4 (`qwen4_moe`) and Muse Glimmer
# (`muse_glimmer`). Their vision-language models enter the catalog inference-only, like
# Gemma 3 27B. Which session engine can load each one is decided in
# services/inference_engines (`FAMILY_GENERATION_ENGINES`).
INFERENCE_ONLY_LANGUAGE_MODELS = frozenset(
    {"gemma4_text", "gemma4_unified_text", "qwen4_moe_text", "muse_glimmer_text"}
)


def _language_model_is_known(config: dict[str, Any]) -> bool:
    """Is the language model of a vision-language model a text LLM the platform knows?

    Known means: a training template supports it, or llama.cpp converts and runs it
    (`INFERENCE_ONLY_LANGUAGE_MODELS`).
    """
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        return False
    text_type = str(text_config.get("model_type") or "").lower()
    if text_type in INFERENCE_ONLY_LANGUAGE_MODELS:
        return True
    support = ARCHITECTURE_SUPPORT.get(text_type)
    return support is not None and support[0] is Modality.TEXT and TaskType.LLM_SFT in support[1]


def weights_quantization_of(config: dict[str, Any]) -> str | None:
    """The quantization of pre-quantized weights (`quantization_config`); None for full weights.

    Such weights are not `parameters x dtype` in memory, so a session's memory
    estimate leaves them out (services/inference, `_vllm_estimate`).
    """
    quant = config.get("quantization_config")
    if isinstance(quant, dict):
        method = quant.get("quant_method")
        return str(method)[:40] if method else "quantized"
    return None


def build_catalog_fields(
    repo_id: str,
    config: dict[str, Any],
    info: dict[str, Any],
    *,
    chat_template: str | None = None,
) -> dict[str, Any]:
    """Turns `config.json` + repo info into a catalog row.

    A vision-language model whose language model is a known text LLM (Gemma 3 27B,
    for example: `gemma3` with a `gemma3_text` language model) enters the catalog
    inference-only. llama.cpp converts its language model to GGUF and an inference
    server can answer text prompts; training would need the vision tower, which the
    templates cannot train, so they do not offer it.
    """
    model_type = str(config.get("model_type") or "").lower()
    notes: str | None = None
    try:
        modality, task_types = resolve_support(model_type, config)
        tasks = [str(task) for task in task_types]
    except ConflictError as exc:
        if exc.code != "multimodal_unsupported" or not _language_model_is_known(config):
            raise
        modality, task_types, tasks = Modality.TEXT, (), [INFERENCE_ONLY_TASK]
        notes = VISION_LANGUAGE_NOTE

    heads = _first_int(config, _HEAD_KEYS)
    # Without GQA the KV head count equals the attention head count; the KV cache
    # calculation gives the correct result with this assumption.
    kv_heads = _first_int(config, _KV_HEAD_KEYS) or heads

    return {
        "key": slug_from_repo(repo_id),
        "display_name": repo_id.split("/")[-1],
        "hf_id": repo_id,
        "family": model_type,
        "modality": str(modality),
        "task_types": tasks,
        "param_count": int(info.get("param_count") or 0),
        "context_length": _first_int(config, _CONTEXT_KEYS) or 0,
        "hidden_size": _first_int(config, _HIDDEN_KEYS),
        "num_layers": _first_int(config, _LAYER_KEYS),
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "vocab_size": _first_int(config, ("vocab_size",)),
        "tie_word_embeddings": _tie_word_embeddings(config),
        "license": info.get("license"),
        "license_url": f"https://huggingface.co/{repo_id}",
        # A private repo needs a token too; the token is given to the job only with
        # this flag (P8, services/hf_access).
        "requires_hf_token": bool(info.get("gated")) or bool(info.get("private")),
        "supported_quantizations": _quantizations_for(modality, task_types),
        # Not measured on this machine: verification becomes true only after a real
        # run, otherwise the user would be sold unmeasured confidence.
        "is_verified_on_this_gpu": False,
        "verified_configs_json": [],
        "tokenizer_info_json": (
            {REASONING_PARSER_KEY: parser}
            if (parser := reasoning_parser_for_template(chat_template))
            else {}
        ),
        "vram_profile_json": {},
        "weights_quantization": weights_quantization_of(config),
        "notes": notes,
    }


# No VRAM estimate can be produced without these fields. If they are missing the
# user sees it BEFORE ADDING TO THE CATALOG, instead of saying "the calculator
# does not work" later.
VRAM_REQUIRED_FIELDS = ("hidden_size", "num_layers", "num_attention_heads", "vocab_size")


def missing_vram_fields(fields: dict[str, Any]) -> list[str]:
    return [name for name in VRAM_REQUIRED_FIELDS if not fields.get(name)]


def _gated_error(repo_id: str, token: str | None) -> ConflictError:
    """Message for a gated repo, split by REASON.

    Two different cases end in the same error and have different fixes:
    if there is no token at all, one must be entered; if there is a token,
    access MUST BE REQUESTED from the repo owner (repos like Llama need approval).
    """
    link = f"https://huggingface.co/{repo_id}"
    if not token:
        return ConflictError(
            f"'{repo_id}' is a gated repository and no Hugging Face token is set. "
            "Enter a token with read access under Settings > Credentials.",
            code="gated_repo",
            detail={"repo_id": repo_id, "url": link, "reason": "token_missing"},
        )
    return ConflictError(
        f"'{repo_id}' is a gated repository and the configured token cannot access "
        f"it. Access depends on the repository owner's approval: request it at {link}. "
        "Try again once access is granted.",
        code="gated_repo_access_denied",
        detail={"repo_id": repo_id, "url": link, "reason": "not_authorized"},
    )


# The result of access to a gated repo is kept for a short time: the training form
# preflight is called often; it does not go to the Hub every time. A result where
# the Hub could not be reached is kept shorter.
_ACCESS_TTL_SECONDS = 600.0
_UNKNOWN_TTL_SECONDS = 60.0
_access_cache: dict[tuple[str, str], tuple[float, bool | None]] = {}


def _probe_access(repo_id: str, token: str) -> bool | None:
    """HEAD request for `config.json` (no download). None: the Hub could not be reached."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from huggingface_hub.utils import GatedRepoError

    try:
        get_hf_file_metadata(hf_hub_url(repo_id, "config.json"), token=token, timeout=10)
    except GatedRepoError:
        return False
    except Exception:  # network/Hub error: no decision can be made, not blocked
        return None
    return True


async def gated_access_error(repo_id: str, token: str | None) -> ConflictError | None:
    """The reason if this token cannot access the gated repo; None if it can.

    Found in a live test: with a gated model without access permission (Llama 3.2)
    the session and training entered the queue and failed during the download; the
    user only saw "closed before the engine was ready". Now it is said before
    starting. If the Hub cannot be reached (closed network, outage) it is not
    blocked: the model may be in the cache; the decision is left to download time.
    """
    if not token:
        return _gated_error(repo_id, None)
    key = (repo_id, hashlib.sha256(token.encode("utf-8")).hexdigest()[:16])
    now = time.monotonic()
    cached = _access_cache.get(key)
    if cached is not None:
        checked_at, allowed = cached
        ttl = _UNKNOWN_TTL_SECONDS if allowed is None else _ACCESS_TTL_SECONDS
        if now - checked_at < ttl:
            return _gated_error(repo_id, token) if allowed is False else None
    allowed = await asyncio.to_thread(_probe_access, repo_id, token)
    _access_cache[key] = (now, allowed)
    return _gated_error(repo_id, token) if allowed is False else None


# Transient network drops in requests to the Hub (Wi-Fi, the Hub closing the
# connection, 5xx). They used to be uncaught: the lookup returned "Beklenmeyen bir
# hata" (500) (Arch, 2026-10-07: `RemoteDisconnected`). When the network drops during
# a download, huggingface_hub raises `LocalEntryNotFoundError`; since it is a subclass
# of `EntryNotFoundError`, it was wrongly reported as "no config.json in the repo".
# It is retried once; if that fails, a clear 502.
HUB_ATTEMPTS = 2
HUB_RETRY_DELAY_SECONDS = 1.0


def _is_transient_hub_error(exc: BaseException) -> bool:
    import requests
    from huggingface_hub.utils import HfHubHTTPError, LocalEntryNotFoundError, httpx

    # `httpx` is the module huggingface_hub itself uses: httpx2 since 2.0, whose errors
    # are not `httpx` errors. requests errors (0.x) are still recognised since they can
    # come from other libraries.
    network = (
        LocalEntryNotFoundError,
        httpx.TimeoutException,
        httpx.NetworkError,
        httpx.RemoteProtocolError,
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
    )
    if isinstance(exc, network):
        return True
    if isinstance(exc, HfHubHTTPError):
        status = getattr(getattr(exc, "response", None), "status_code", None)
        return isinstance(status, int) and status >= 500
    return False


def _hub_call(repo_id: str, call: Any) -> Any:
    """Hub call; retries once on a transient network error."""
    for attempt in range(HUB_ATTEMPTS):
        try:
            return call()
        except Exception as exc:
            if not _is_transient_hub_error(exc):
                raise
            if attempt + 1 < HUB_ATTEMPTS:
                time.sleep(HUB_RETRY_DELAY_SECONDS)
                continue
            raise AppError(
                "Hugging Face could not be reached; check the network connection and try again.",
                code="hub_unreachable",
                status_code=502,
                detail={"repo_id": repo_id, "error": type(exc).__name__},
            ) from exc
    raise AssertionError("unreachable")  # pragma: no cover


async def fetch_model_metadata(repo_id: str, token: str | None) -> dict[str, Any]:
    """Fetches `config.json` and repo info from HF. No weights are downloaded."""
    repo_id = validate_repo_id(repo_id)

    def _fetch() -> tuple[dict[str, Any], dict[str, Any]]:
        from huggingface_hub import HfApi, hf_hub_download
        from huggingface_hub.utils import (
            EntryNotFoundError,
            GatedRepoError,
            RepositoryNotFoundError,
        )

        api = HfApi(token=token)
        try:
            model_info = _hub_call(repo_id, lambda: api.model_info(repo_id, files_metadata=False))
        except GatedRepoError as exc:
            raise _gated_error(repo_id, token) from exc
        except RepositoryNotFoundError as exc:
            raise NotFoundError(f"'{repo_id}' was not found on Hugging Face.") from exc

        try:
            config_path = _hub_call(
                repo_id, lambda: hf_hub_download(repo_id, "config.json", token=token)
            )
        except EntryNotFoundError as exc:
            raise ConflictError(
                "The repo has no `config.json`; the architecture cannot be read, so the VRAM "
                "calculation is not possible.",
                code="config_missing",
            ) from exc
        except GatedRepoError as exc:
            # On a gated repo `model_info` SUCCEEDS (the metadata is public) but a
            # file download returns 403. The same error was caught in the upper
            # call but not here: the user saw "Beklenmeyen bir hata olustu"
            # (an unexpected error occurred).
            raise _gated_error(repo_id, token) from exc
        except RepositoryNotFoundError as exc:
            raise NotFoundError(f"'{repo_id}' was not found on Hugging Face.") from exc

        with open(config_path, encoding="utf-8") as handle:
            config = json.load(handle)
        info_extra = {"chat_template": _chat_template(repo_id, token, hf_hub_download)}

        safetensors = getattr(model_info, "safetensors", None)
        card = getattr(model_info, "card_data", None)
        return config, {
            "param_count": getattr(safetensors, "total", None) if safetensors else None,
            "license": (getattr(card, "license", None) if card else None),
            "gated": bool(getattr(model_info, "gated", False)),
            "private": bool(getattr(model_info, "private", False)),
            "downloads": getattr(model_info, "downloads", None),
            "last_modified": str(getattr(model_info, "last_modified", "") or ""),
            "tags": list(getattr(model_info, "tags", []) or [])[:20],
        } | info_extra

    config, info = await asyncio.to_thread(_fetch)
    log.info("hf_import.fetched", repo_id=repo_id, model_type=config.get("model_type"))
    template = info.pop("chat_template", None)
    return build_catalog_fields(repo_id, config, info, chat_template=template) | {"hub": info}


def _chat_template(repo_id: str, token: str | None, download: Any) -> str | None:
    """The repo's chat template (`chat_template.jinja` or `tokenizer_config.json`).

    Read only for the reasoning parser hint; if it cannot be read no hint is given
    and adding to the catalog does not stop.
    """
    for filename in ("chat_template.jinja", "tokenizer_config.json"):
        try:
            path = download(repo_id, filename, token=token)
        except Exception as exc:  # no file or no access: next candidate
            log.info(
                "hf_import.chat_template_missing",
                repo_id=repo_id,
                file=filename,
                error=str(exc)[:200],
            )
            continue
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        if filename.endswith(".jinja"):
            return text
        try:
            template = json.loads(text).get("chat_template")
        except ValueError:
            return None
        if isinstance(template, list):  # named templates
            template = next(
                (t.get("template") for t in template if t.get("name") == "default"), None
            )
        return template if isinstance(template, str) else None
    return None
