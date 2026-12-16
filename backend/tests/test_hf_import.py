"""Hugging Face'ten taban model katalogu icin metadata cikarma.

Bu modul AGIRLIK INDIRMEZ; yalnizca `config.json` okur. Testler ag
cagrisi yapmaz: gercek repolardan alinmis config ornekleriyle calisir.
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

# Qwen/Qwen2.5-1.5B-Instruct config.json'undan (kisaltilmis).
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
# openai/whisper-tiny - alanlar ust seviyede d_model/encoder_layers olarak gelir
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
    """KV kafa sayisi KV cache hesabinin girdisi; kaybolursa tahmin sisirir."""
    fields = build_catalog_fields("Qwen/Qwen2.5-1.5B-Instruct", QWEN, INFO)
    assert fields["num_attention_heads"] == 12
    assert fields["num_key_value_heads"] == 2


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({**QWEN, "tie_word_embeddings": True}, True),
        ({"model_type": "qwen3", "tie_word_embeddings": False}, False),
        # Cok kipli model: alan metin config'inde.
        ({"model_type": "gemma3", "text_config": {"tie_word_embeddings": False}}, False),
        # Gemma alani hic yazmaz; transformers'in mimari varsayilani True.
        ({"model_type": "gemma3_text", "vocab_size": 262144}, True),
        ({"model_type": "gemma3", "text_config": {"model_type": "gemma3_text"}}, True),
        # Llama'nin varsayilani False (Llama 3.2 alani acikca True yazar).
        ({"model_type": "llama"}, False),
        (BERT, None),
    ],
    ids=[
        "acik",
        "acik-false",
        "metin-config",
        "gemma-varsayilan",
        "gemma-cok-kipli",
        "llama-varsayilan",
        "bilinmiyor",
    ],
)
def test_the_embedding_tie_is_read_from_the_config(
    config: dict[str, object], expected: bool | None
) -> None:
    """Unsloth tahmini cikis katmanini paylasilmiyorsa ayri sayar (Qwen3-8B: 1,2 GB)."""
    fields = build_catalog_fields("x/y", config, INFO)
    assert fields["tie_word_embeddings"] is expected


def test_models_without_gqa_fall_back_to_attention_heads() -> None:
    """GQA yoksa KV kafa sayisi dikkat kafasi sayisina esittir."""
    fields = build_catalog_fields("dbmdz/bert-base-turkish-128k-cased", BERT, INFO)
    assert fields["num_key_value_heads"] == fields["num_attention_heads"] == 12


def test_alternative_field_names_are_resolved() -> None:
    """Whisper `d_model`/`encoder_layers` kullanir; `hidden_size` yoktur."""
    fields = build_catalog_fields("openai/whisper-tiny", WHISPER, INFO)
    assert fields["hidden_size"] == 384
    assert fields["num_layers"] == 4
    assert fields["context_length"] == 1500
    assert missing_vram_fields(fields) == []


def test_unsupported_architecture_is_refused() -> None:
    """Sablonlarin egitemeyecegi mimari kataloga HIC girmez.

    Eklenip sonra egitimde dusmesi, yarim teslim edilmis bir ozelliktir.
    """
    with pytest.raises(ConflictError) as info:
        build_catalog_fields("some/exotic", {"model_type": "hicboyleseyyok"}, INFO)
    assert info.value.code == "unsupported_architecture"


def test_quantization_follows_the_template_not_the_modality() -> None:
    """Encoder sablonlari `QuantizationConfig` ALMAZ.

    Onlara 4-bit sunmak, egitim formunda secilemeyen bir secenek
    gostermek olurdu.
    """
    llm = build_catalog_fields("Qwen/Qwen2.5-1.5B-Instruct", QWEN, INFO)
    encoder = build_catalog_fields("dbmdz/bert-base-turkish-128k-cased", BERT, INFO)
    asr = build_catalog_fields("openai/whisper-tiny", WHISPER, INFO)

    assert "4bit-nf4" in llm["supported_quantizations"]
    assert encoder["supported_quantizations"] == ["none"]
    assert "4bit-nf4" in asr["supported_quantizations"], "ASR sablonu quantization alir"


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
    """Dogrulama yalnizca bu makinede gercek bir kosudan sonra verilir."""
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


# --- Mimari cozumleme ------------------------------------------------------


def _code(model_type: str, config: dict) -> str:
    from app.services.hf_import import resolve_support

    try:
        resolve_support(model_type, config)
    except AppError as exc:
        return exc.code
    return "ok"


def test_vision_language_models_are_refused_with_the_real_reason() -> None:
    """Qwen3.5 gibi gorsel-dil modelleri metin sablonlariyla egitilemez.

    Gercek sikayet: "'qwen3_5' mimarisi platformun sablonlariyla egitilemiyor"
    mesaji NEDENINI soylemiyordu. Model aslinda bir VLM: `vision_config`,
    `image_token_id` ve `Qwen3_5ForConditionalGeneration` tasiyor.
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
    """Surum farki "desteklenmiyor" degil, SURUM FARKI olarak raporlanir.

    Model tipi kurulu surume gore secilmez: gercek bir ad kullanilirsa
    kutuphane yukseltildiginde test bayatlar. Burada bilinmeyen bir tip ve
    ileri bir surum numarasi verilir.
    """
    import transformers

    future = f"{int(transformers.__version__.split('.')[0]) + 1}.0.0"
    code = _code(
        "gelecekteki_mimari", {"model_type": "gelecekteki_mimari", "transformers_version": future}
    )
    assert code == "transformers_too_old"


def test_the_curated_list_cannot_grant_support_the_library_lacks() -> None:
    """Elle eklenen bir mimari kutuphanede yoksa kataloga GIRMEMELI.

    `qwen3` curated listeye elle eklenmisti; kurulu transformers onu
    tanimiyor, yani kataloga girseydi egitim aninda duserdi.
    """
    from app.services.hf_import import ARCHITECTURE_SUPPORT
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

    for model_type in ARCHITECTURE_SUPPORT:
        if model_type in CONFIG_MAPPING_NAMES:
            continue
        assert (
            _code(model_type, {"model_type": model_type}) != "ok"
        ), f"{model_type} kutuphanede yok ama destekleniyor gorunuyor"


def test_support_follows_the_installed_library_not_a_hand_list() -> None:
    """Elle tutulan liste kacinilmaz olarak geride kalir.

    Kutuphane 91 causal mimari taniyor; listede 20 tanesi vardi. Listede
    OLMAYAN ama kutuphanenin bildigi bir mimari artik kabul edilir.
    """
    from app.services.hf_import import ARCHITECTURE_SUPPORT

    assert "mixtral" not in ARCHITECTURE_SUPPORT
    assert _code("mixtral", {"model_type": "mixtral"}) == "ok"


def test_state_space_models_are_refused_because_the_vram_math_breaks() -> None:
    assert _code("mamba", {"model_type": "mamba"}) == "non_attention_architecture"


def test_curated_vision_models_keep_their_task_mapping() -> None:
    """siglip'in de `vision_config`'i var ama bizim icin goruntu siniflandirici."""
    from app.services.hf_import import resolve_support

    modality, tasks = resolve_support("siglip", {"model_type": "siglip", "vision_config": {}})
    assert str(modality) == "image"
    assert str(tasks[0]) == "image-classification"


def test_gated_repo_without_token_asks_for_one() -> None:
    """Token yoksa cozum token girmektir."""
    from app.services.hf_import import _gated_error

    error = _gated_error("meta-llama/Llama-3.2-1B-Instruct", None)
    assert error.code == "gated_repo"
    assert error.detail["reason"] == "token_missing"
    assert "Kimlik bilgileri" in error.message


def test_gated_repo_with_token_asks_for_access() -> None:
    """Token VARSA cozum token degil, depo sahibinden ERISIM ISTEMEKTIR.

    Gercek sikayet: `meta-llama/Llama-3.2-1B-Instruct` incelenmek
    istendiginde `internal_error` donuyordu. Sebep, `GatedRepoError`in
    `model_info` cagrisinda yakalanip `hf_hub_download` cagrisinda
    YAKALANMAMASIYDI - kisitli depoda ust veri herkese acik oldugu icin
    ilk cagri geciyor, dosya indirme 403 donuyordu.
    """
    from app.services.hf_import import _gated_error

    error = _gated_error("meta-llama/Llama-3.2-1B-Instruct", "hf_xxx")
    assert error.code == "gated_repo_access_denied"
    assert error.detail["reason"] == "not_authorized"
    assert "huggingface.co/meta-llama/Llama-3.2-1B-Instruct" in error.message


def test_both_hub_calls_handle_gated_repos() -> None:
    """Ayni hata iki cagrida da ele alinmali.

    Kontrol bir yolda var, kardesinde yok - bu projede defalarca cikan
    hata sinifi. Test, `GatedRepoError`in her iki `except` blogunda da
    bulundugunu sabitler.
    """
    import inspect

    from app.services import hf_import

    source = inspect.getsource(hf_import.fetch_model_metadata)
    assert source.count("except GatedRepoError") == 2, (
        "GatedRepoError hem `model_info` hem `hf_hub_download` cagrisinda " "yakalanmali"
    )


# --- gecici ag hatasi --------------------------------------------------------


def _transient_errors() -> list[Exception]:
    import httpx
    import requests

    return [
        # huggingface_hub 1.x (httpx)
        httpx.RemoteProtocolError("Server disconnected without sending a response."),
        httpx.ConnectError("[Errno 101] Network is unreachable"),
        httpx.ReadTimeout("The read operation timed out"),
        # huggingface_hub 0.x (requests)
        requests.exceptions.ConnectionError("RemoteDisconnected"),
    ]


@pytest.mark.parametrize("error", _transient_errors(), ids=lambda e: type(e).__name__)
def test_a_transient_hub_error_is_retried_once(error: Exception) -> None:
    """Arch (2026-10-07): Hub baglantiyi kapatinca inceleme 500 donuyordu."""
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
    """Indirmede ag kopunca `LocalEntryNotFoundError` gelir; o
    `EntryNotFoundError`un alt sinifidir ve "config.json yok" sanilirdi."""
    from app.core.errors import AppError
    from app.services import hf_import
    from huggingface_hub.utils import LocalEntryNotFoundError

    def offline() -> None:
        raise LocalEntryNotFoundError("baglanti yok")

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
    import httpx
    from app.services import hf_import
    from huggingface_hub.utils import GatedRepoError

    calls: list[int] = []
    response = httpx.Response(403, request=httpx.Request("GET", "https://huggingface.co/api"))

    def gated() -> None:
        calls.append(1)
        raise GatedRepoError("kapali", response=response)

    with pytest.raises(GatedRepoError):
        hf_import._hub_call("meta-llama/Llama-3.2-1B-Instruct", gated)
    assert calls == [1]


# Spark, 2026-10-14: sablonlarin gercek metinlerinden (Qwen3-8B, Qwen3-4B-Instruct-2507).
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
    # Ayni aile, dusunme blogu yok: ayristirici cevabin tamamini dusunce sayardi.
    assert reasoning_parser_for_template(QWEN3_INSTRUCT_TEMPLATE) is None
    assert reasoning_parser_for_template(None) is None
    assert reasoning_parser_for_template("{{- '<｜Assistant｜><think>\\n' }}") == "deepseek_r1"
    hybrid = build_catalog_fields("Qwen/Qwen3-8B", QWEN, INFO, chat_template=QWEN3_HYBRID_TEMPLATE)
    plain = build_catalog_fields("x/y", QWEN, INFO, chat_template=QWEN3_INSTRUCT_TEMPLATE)
    assert hybrid["tokenizer_info_json"] == {REASONING_PARSER_KEY: "qwen3"}
    assert plain["tokenizer_info_json"] == {}
