"""Extracting metadata from Hugging Face for the base model catalog.

This module DOES NOT DOWNLOAD WEIGHTS; it only reads `config.json`. The tests make
no network calls: they work with config samples taken from real repositories.
"""

from __future__ import annotations

import pytest
from app.core.errors import AppError, ConflictError, ValidationError
from app.services.hf_import import (
    build_catalog_fields,
    missing_vram_fields,
    slug_from_repo,
    validate_repo_id,
)

# From Qwen/Qwen2.5-1.5B-Instruct config.json (shortened).
QWEN = {
    "model_type": "qwen2",
    "hidden_size": 1536,
    "num_hidden_layers": 28,
    "num_attention_heads": 12,
    "num_key_value_heads": 2,
    "vocab_size": 151936,
    "max_position_embeddings": 32768,
}
# dbmdz/bert-base-turkish-128k-cased
BERT = {
    "model_type": "bert",
    "hidden_size": 768,
    "num_hidden_layers": 12,
    "num_attention_heads": 12,
    "vocab_size": 128000,
    "max_position_embeddings": 512,
}
# openai/whisper-tiny - fields come at the top level as d_model/encoder_layers
WHISPER = {
    "model_type": "whisper",
    "d_model": 384,
    "encoder_layers": 4,
    "encoder_attention_heads": 6,
    "vocab_size": 51865,
    "max_source_positions": 1500,
}
INFO = {"param_count": 1_543_714_304, "license": "apache-2.0", "gated": False}


def test_repo_id_must_look_like_a_repo() -> None:
    assert validate_repo_id(" Qwen/Qwen2.5-1.5B-Instruct ") == "Qwen/Qwen2.5-1.5B-Instruct"
    for bad in ("../../etc/passwd", "a//b", "has space/x", "", "x/" + "y" * 200):
        with pytest.raises(ValidationError):
            validate_repo_id(bad)


def test_slug_is_stable_and_filesystem_safe() -> None:
    assert slug_from_repo("Qwen/Qwen2.5-0.5B-Instruct") == "qwen2.5-0.5b-instruct"
    assert slug_from_repo("meta-llama/Llama-3.2-1B") == "llama-3.2-1b"


def test_grouped_query_attention_is_preserved() -> None:
    """The KV head count feeds the KV cache estimate; if lost, the estimate inflates."""
    fields = build_catalog_fields("Qwen/Qwen2.5-1.5B-Instruct", QWEN, INFO)
    assert fields["num_attention_heads"] == 12
    assert fields["num_key_value_heads"] == 2


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({**QWEN, "tie_word_embeddings": True}, True),
        ({"model_type": "qwen3", "tie_word_embeddings": False}, False),
        # Multimodal model: the field is in the text config.
        ({"model_type": "gemma3", "text_config": {"tie_word_embeddings": False}}, False),
        # Gemma never writes the field; transformers' architecture default is True.
        ({"model_type": "gemma3_text", "vocab_size": 262144}, True),
        ({"model_type": "gemma3", "text_config": {"model_type": "gemma3_text"}}, True),
        # Llama's default is False (Llama 3.2 writes the field explicitly as True).
        ({"model_type": "llama"}, False),
        (BERT, None),
    ],
    ids=[
        "explicit",
        "explicit-false",
        "text-config",
        "gemma-default",
        "gemma-multimodal",
        "llama-default",
        "unknown",
    ],
)
def test_the_embedding_tie_is_read_from_the_config(
    config: dict[str, object], expected: bool | None
) -> None:
    """The Unsloth estimate counts the output layer separately if untied (Qwen3-8B: 1.2 GB)."""
    fields = build_catalog_fields("x/y", config, INFO)
    assert fields["tie_word_embeddings"] is expected


def test_models_without_gqa_fall_back_to_attention_heads() -> None:
    """Without GQA the KV head count equals the attention head count."""
    fields = build_catalog_fields("dbmdz/bert-base-turkish-128k-cased", BERT, INFO)
    assert fields["num_key_value_heads"] == fields["num_attention_heads"] == 12


def test_alternative_field_names_are_resolved() -> None:
    """Whisper uses `d_model`/`encoder_layers`; it has no `hidden_size`."""
    fields = build_catalog_fields("openai/whisper-tiny", WHISPER, INFO)
    assert fields["hidden_size"] == 384
    assert fields["num_layers"] == 4
    assert fields["context_length"] == 1500
    assert missing_vram_fields(fields) == []


def test_unsupported_architecture_is_refused() -> None:
    """An architecture the templates cannot train NEVER enters the catalog.

    Adding it and then failing in training is a half-delivered feature.
    """
    with pytest.raises(ConflictError) as info:
        build_catalog_fields("some/exotic", {"model_type": "hicboyleseyyok"}, INFO)
    assert info.value.code == "unsupported_architecture"


def test_quantization_follows_the_template_not_the_modality() -> None:
    """Encoder templates take NO `QuantizationConfig`.

    Offering 4-bit to them would show an option that cannot be selected in the
    training form.
    """
    llm = build_catalog_fields("Qwen/Qwen2.5-1.5B-Instruct", QWEN, INFO)
    encoder = build_catalog_fields("dbmdz/bert-base-turkish-128k-cased", BERT, INFO)
    asr = build_catalog_fields("openai/whisper-tiny", WHISPER, INFO)

    assert "4bit-nf4" in llm["supported_quantizations"]
    assert encoder["supported_quantizations"] == ["none"]
    assert "4bit-nf4" in asr["supported_quantizations"], "the ASR template accepts quantization"


def test_task_types_match_what_the_templates_accept() -> None:
    from app.templates import all_templates

    known = {str(spec.task_type) for spec in all_templates()}
    for config in (QWEN, BERT, WHISPER):
        fields = build_catalog_fields("x/y", config, INFO)
        assert set(fields["task_types"]) <= known, fields["task_types"]


def test_gated_repositories_are_flagged() -> None:
    fields = build_catalog_fields("google/gemma-2-2b-it", QWEN, {**INFO, "gated": True})
    assert fields["requires_hf_token"] is True


def test_imported_models_are_not_marked_verified() -> None:
    """Verification is granted only after a real run on this machine."""
    fields = build_catalog_fields("Qwen/Qwen2.5-1.5B-Instruct", QWEN, INFO)
    assert fields["is_verified_on_this_gpu"] is False
    assert fields["verified_configs_json"] == []


def test_missing_architecture_fields_are_reported() -> None:
    fields = build_catalog_fields("x/y", {"model_type": "llama"}, INFO)
    assert set(missing_vram_fields(fields)) == {
        "hidden_size",
        "num_layers",
        "num_attention_heads",
        "vocab_size",
    }


# --- Architecture resolution -----------------------------------------------


def _code(model_type: str, config: dict) -> str:
    from app.services.hf_import import resolve_support

    try:
        resolve_support(model_type, config)
    except AppError as exc:
        return exc.code
    return "ok"


def test_vision_language_models_are_refused_with_the_real_reason() -> None:
    """Vision-language models such as Qwen3.5 cannot be trained with text templates.

    Real complaint: the message "'qwen3_5' mimarisi platformun sablonlariyla egitilemiyor"
    did not say WHY. The model is actually a VLM: it carries `vision_config`,
    `image_token_id` and `Qwen3_5ForConditionalGeneration`.
    """
    code = _code(
        "qwen3_5",
        {
            "model_type": "qwen3_5",
            "vision_config": {"depth": 12},
            "image_token_id": 1,
            "transformers_version": "4.57.0.dev0",
        },
    )
    assert code == "multimodal_unsupported"


def test_newer_architectures_report_the_version_gap() -> None:
    """A version gap is reported as a VERSION GAP, not as "desteklenmiyor" (unsupported).

    The model type is not chosen by the installed version: if a real name is used,
    the test goes stale when the library is upgraded. Here an unknown type and a
    future version number are given.
    """
    import transformers

    future = f"{int(transformers.__version__.split('.')[0]) + 1}.0.0"
    code = _code(
        "gelecekteki_mimari", {"model_type": "gelecekteki_mimari", "transformers_version": future}
    )
    assert code == "transformers_too_old"


def test_the_curated_list_cannot_grant_support_the_library_lacks() -> None:
    """A hand-added architecture MUST NOT enter the catalog if the library lacks it.

    `qwen3` had been added to the curated list by hand; the installed transformers
    does not recognise it, so had it entered the catalog it would fail at training time.
    """
    from app.services.hf_import import ARCHITECTURE_SUPPORT
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

    for model_type in ARCHITECTURE_SUPPORT:
        if model_type in CONFIG_MAPPING_NAMES:
            continue
        assert _code(model_type, {"model_type": model_type}) != "ok", (
            f"{model_type} is not in the library but shows as supported"
        )


def test_support_follows_the_installed_library_not_a_hand_list() -> None:
    """A hand-maintained list inevitably falls behind.

    The library recognises 91 causal architectures; the list had 20. An architecture
    NOT on the list but known to the library is now accepted.
    """
    from app.services.hf_import import ARCHITECTURE_SUPPORT

    assert "mixtral" not in ARCHITECTURE_SUPPORT
    assert _code("mixtral", {"model_type": "mixtral"}) == "ok"


def test_state_space_models_are_refused_because_the_vram_math_breaks() -> None:
    assert _code("mamba", {"model_type": "mamba"}) == "non_attention_architecture"


def test_curated_vision_models_keep_their_task_mapping() -> None:
    """siglip also has a `vision_config`, but for us it is an image classifier."""
    from app.services.hf_import import resolve_support

    modality, tasks = resolve_support("siglip", {"model_type": "siglip", "vision_config": {}})
    assert str(modality) == "image"
    assert str(tasks[0]) == "image-classification"


def test_gated_repo_without_token_asks_for_one() -> None:
    """Without a token, the fix is to enter a token."""
    from app.services.hf_import import _gated_error

    error = _gated_error("meta-llama/Llama-3.2-1B-Instruct", None)
    assert error.code == "gated_repo"
    assert error.detail["reason"] == "token_missing"
    assert "Credentials" in error.message


def test_gated_repo_with_token_asks_for_access() -> None:
    """WITH a token, the fix is not a token but REQUESTING ACCESS from the repo owner.

    Real complaint: inspecting `meta-llama/Llama-3.2-1B-Instruct` returned
    `internal_error`. The cause: `GatedRepoError` was caught in the `model_info`
    call but NOT CAUGHT in the `hf_hub_download` call - in a gated repository the
    metadata is public, so the first call passed and the file download returned 403.
    """
    from app.services.hf_import import _gated_error

    error = _gated_error("meta-llama/Llama-3.2-1B-Instruct", "hf_xxx")
    assert error.code == "gated_repo_access_denied"
    assert error.detail["reason"] == "not_authorized"
    assert "huggingface.co/meta-llama/Llama-3.2-1B-Instruct" in error.message


def test_both_hub_calls_handle_gated_repos() -> None:
    """The same error must be handled in both calls.

    The check exists on one path but not on its sibling - a class of bug that has
    come up many times in this project. The test pins that `GatedRepoError` is in
    both `except` blocks.
    """
    import inspect

    from app.services import hf_import

    source = inspect.getsource(hf_import.fetch_model_metadata)
    assert source.count("except GatedRepoError") == 2, (
        "GatedRepoError must be caught in both the `model_info` and `hf_hub_download` calls"
    )


# --- transient network error -------------------------------------------------


def _transient_errors() -> list[Exception]:
    import requests
    from huggingface_hub.utils import httpx

    return [
        # huggingface_hub 2.x (httpx2)
        httpx.RemoteProtocolError("Server disconnected without sending a response."),
        httpx.ConnectError("[Errno 101] Network is unreachable"),
        httpx.ReadTimeout("The read operation timed out"),
        # huggingface_hub 0.x (requests)
        requests.exceptions.ConnectionError("RemoteDisconnected"),
    ]


@pytest.mark.parametrize("error", _transient_errors(), ids=lambda e: type(e).__name__)
def test_a_transient_hub_error_is_retried_once(error: Exception) -> None:
    """Arch (2026-10-07): when the Hub closed the connection, inspection returned 500."""
    from app.services import hf_import

    calls: list[int] = []

    def flaky() -> str:
        calls.append(1)
        if len(calls) == 1:
            raise error
        return "tamam"

    original = hf_import.HUB_RETRY_DELAY_SECONDS
    hf_import.HUB_RETRY_DELAY_SECONDS = 0
    try:
        assert hf_import._hub_call("Qwen/Qwen3-1.7B", flaky) == "tamam"
    finally:
        hf_import.HUB_RETRY_DELAY_SECONDS = original
    assert len(calls) == 2


def test_a_lasting_network_error_is_reported_as_hub_unreachable_not_missing_config() -> None:
    """When the network drops during download, `LocalEntryNotFoundError` arrives; it is a
    subclass of `EntryNotFoundError` and was mistaken for "no config.json"."""
    from app.core.errors import AppError
    from app.services import hf_import
    from huggingface_hub.utils import LocalEntryNotFoundError

    def offline() -> None:
        raise LocalEntryNotFoundError("no connection")

    original = hf_import.HUB_RETRY_DELAY_SECONDS
    hf_import.HUB_RETRY_DELAY_SECONDS = 0
    try:
        with pytest.raises(AppError) as caught:
            hf_import._hub_call("Qwen/Qwen3-1.7B", offline)
    finally:
        hf_import.HUB_RETRY_DELAY_SECONDS = original
    assert caught.value.code == "hub_unreachable"
    assert caught.value.status_code == 502


def test_a_gated_or_missing_repo_is_not_retried() -> None:
    from app.services import hf_import
    from huggingface_hub.utils import GatedRepoError, httpx

    calls: list[int] = []
    response = httpx.Response(403, request=httpx.Request("GET", "https://huggingface.co/api"))

    def gated() -> None:
        calls.append(1)
        raise GatedRepoError("gated", response=response)

    with pytest.raises(GatedRepoError):
        hf_import._hub_call("meta-llama/Llama-3.2-1B-Instruct", gated)
    assert calls == [1]


# Spark, 2026-10-14: from the real template texts (Qwen3-8B, Qwen3-4B-Instruct-2507).
QWEN3_HYBRID_TEMPLATE = (
    "{%- if '</think>' in content %}{%- set reasoning_content = content.split('</think>')[0] %}"
    "{%- endif %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is false %}"
    "{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}"
)
QWEN3_INSTRUCT_TEMPLATE = (
    "{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' + message.content }}"
    "{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
)


def test_the_reasoning_parser_hint_comes_from_the_chat_template_not_the_family() -> None:
    from app.services.hf_import import REASONING_PARSER_KEY, reasoning_parser_for_template

    assert reasoning_parser_for_template(QWEN3_HYBRID_TEMPLATE) == "qwen3"
    # Same family, no thinking block: the parser would count the whole answer as thinking.
    assert reasoning_parser_for_template(QWEN3_INSTRUCT_TEMPLATE) is None
    assert reasoning_parser_for_template(None) is None
    assert reasoning_parser_for_template("{{- '<｜Assistant｜><think>\\n' }}") == "deepseek_r1"
    hybrid = build_catalog_fields("Qwen/Qwen3-8B", QWEN, INFO, chat_template=QWEN3_HYBRID_TEMPLATE)
    plain = build_catalog_fields("x/y", QWEN, INFO, chat_template=QWEN3_INSTRUCT_TEMPLATE)
    assert hybrid["tokenizer_info_json"] == {REASONING_PARSER_KEY: "qwen3"}
    assert plain["tokenizer_info_json"] == {}


def test_a_vision_language_model_with_a_known_llm_is_kept_inference_only() -> None:
    """BİLGE 27B translate is Gemma 3 27B (`gemma3` with a `gemma3_text` language model).

    llama.cpp converts its language model to GGUF and an inference server answers text
    prompts, so it enters the catalog; no training template offers it, because the
    templates cannot train the vision tower.
    """
    from app.services.hf_import import build_catalog_fields

    config = {
        "architectures": ["Gemma3ForConditionalGeneration"],
        "model_type": "gemma3",
        "text_config": {
            "model_type": "gemma3_text",
            "hidden_size": 5376,
            "num_hidden_layers": 62,
            "num_attention_heads": 32,
            "num_key_value_heads": 16,
        },
        "vision_config": {"model_type": "siglip_vision_model", "hidden_size": 1152},
    }
    fields = build_catalog_fields(
        "BILGEM-AI/Bilge-gemma3-27b-translate",
        config,
        {"param_count": 27_432_406_640, "license": "gemma", "gated": True},
    )
    assert fields["modality"] == "text"
    assert fields["task_types"] == ["inference"]
    assert fields["hidden_size"] == 5376 and fields["num_layers"] == 62
    assert fields["supported_quantizations"] == ["none"]
    assert "Vision-language model" in str(fields["notes"])
    assert fields["requires_hf_token"] is True

    # A vision-language model whose language model the platform does not know stays out.
    unknown = {**config, "text_config": {"model_type": "something_new"}}
    with pytest.raises(AppError) as exc:
        build_catalog_fields("x/y", unknown, {"param_count": 1})
    assert exc.value.code == "multimodal_unsupported"


# The `config.json` of the new generation (December 2026), shortened to the fields the
# catalog reads. All four are vision-language models; the shape of the language model
# is in `text_config`.
NEW_GENERATION = {
    "google/gemma-4-E4B-it": (
        {
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "image_token_id": 258880,
            "tie_word_embeddings": True,
            "transformers_version": "5.5.0.dev0",
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 2560,
                "num_hidden_layers": 42,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "vocab_size": 262144,
                "max_position_embeddings": 131072,
            },
            "vision_config": {"model_type": "gemma4_vision"},
            "audio_config": {"model_type": "gemma4_audio"},
        },
        7_996_156_490,
        (2560, 42, 8, 2, 131072, True),
    ),
    "google/gemma-4-12B-it": (
        {
            "architectures": ["Gemma4UnifiedForConditionalGeneration"],
            "model_type": "gemma4_unified",
            "tie_word_embeddings": True,
            "transformers_version": "5.10.0.dev0",
            "text_config": {
                "model_type": "gemma4_unified_text",
                "hidden_size": 3840,
                "num_hidden_layers": 48,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "vocab_size": 262144,
                "max_position_embeddings": 262144,
            },
            "vision_config": {"model_type": "gemma4_unified_vision"},
        },
        11_959_730_224,
        (3840, 48, 16, 8, 262144, True),
    ),
    "Qwen/Qwen4-35B-A3B": (
        {
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "image_token_id": 248056,
            "tie_word_embeddings": False,
            "transformers_version": "5.26.0.dev0",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "vocab_size": 248320,
                "max_position_embeddings": 1048576,
            },
            "vision_config": {"model_type": "qwen4_moe_vision"},
        },
        56_823_261_843,
        (2048, 40, 16, 2, 1048576, False),
    ),
    "meta-models/Muse-Glimmer-1.5-30B": (
        {
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "image_token_id": 202042,
            "transformers_version": "5.15.0.dev0",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": 6656,
                "num_hidden_layers": 52,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "vocab_size": 202048,
                "max_position_embeddings": 1048576,
                "tie_word_embeddings": False,
            },
            "vision_config": {"model_type": "muse_glimmer_vision"},
        },
        29_776_626_688,
        (6656, 52, 32, 2, 1048576, False),
    ),
}


@pytest.mark.parametrize("repo_id", sorted(NEW_GENERATION))
def test_the_new_generation_enters_the_catalog_inference_only(repo_id: str) -> None:
    """Gemma 4, Qwen4 and Muse Glimmer 1.5 used to be refused as vision-language models.

    The pinned llama.cpp converts their language models to GGUF and runs them, so they
    enter the catalog like Gemma 3 27B: inference-only, with the language model's shape.
    Qwen4 (`qwen4_moe`) is newer than the installed transformers; it still enters,
    because nothing in the platform loads it with transformers.
    """
    config, params, shape = NEW_GENERATION[repo_id]
    fields = build_catalog_fields(
        repo_id, config, {"param_count": params, "license": "apache-2.0", "gated": False}
    )
    hidden, layers, heads, kv_heads, context, tied = shape
    assert fields["family"] == config["model_type"]
    assert fields["modality"] == "text"
    assert fields["task_types"] == ["inference"]
    assert fields["supported_quantizations"] == ["none"]
    assert "Vision-language model" in str(fields["notes"])
    assert (fields["hidden_size"], fields["num_layers"]) == (hidden, layers)
    assert (fields["num_attention_heads"], fields["num_key_value_heads"]) == (heads, kv_heads)
    assert fields["context_length"] == context
    assert fields["vocab_size"] == config["text_config"]["vocab_size"]
    assert fields["tie_word_embeddings"] is tied
    assert fields["param_count"] == params
    assert missing_vram_fields(fields) == []


def test_pre_quantized_weights_are_recorded() -> None:
    """An FP8 or NVFP4 checkpoint is not parameters x dtype in memory; the catalog says so."""
    config, params, _shape = NEW_GENERATION["google/gemma-4-E4B-it"]
    full = build_catalog_fields("google/gemma-4-E4B-it", config, {"param_count": params})
    assert full["weights_quantization"] is None
    fp8 = {**config, "quantization_config": {"quant_method": "fp8"}}
    assert (
        build_catalog_fields("x/gemma-4-fp8", fp8, {"param_count": params})["weights_quantization"]
        == "fp8"
    )
