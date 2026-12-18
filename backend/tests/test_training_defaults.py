"""Hardware-appropriate defaults, preflight fixes, duration estimate, format detection.

Pure function tests: no database and no Docker needed.

Real complaints (UX research R6, R7, R20, R23):
- On Apple Silicon the new training form opened with the default `4bit-nf4`
  and failed preflight on the first try; the message described the fix but
  there was no "Uygula".
- VRAM suggestions did not know the hardware: on MPS they said "switch to 4-bit NF4".
- There was no duration estimate; making up an unmeasured number is against the principle too.
- The user had to choose the dataset format without looking at the file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from app.services import training_defaults
from app.services.dataset_format_detect import detect, format_catalog
from app.services.duration_estimate import RunSample, summarize
from app.templates import all_templates, get_template


class StubNode:
    def __init__(self, backend: str, gpu_model: str | None = None) -> None:
        self.backend = backend
        self.gpu_model = gpu_model


MPS = StubNode("mps", "Apple M5 Pro")
CUDA = StubNode("cuda", "NVIDIA Test GPU")


# --- Defaults by hardware ------------------------------------------------


def test_llm_defaults_are_portable_where_bitsandbytes_is_absent() -> None:
    spec = get_template("llm-sft-lora")
    defaults = training_defaults.hardware_defaults(spec, MPS)

    assert defaults["overrides"] == {"quantization": "none", "optim": "adamw_torch"}
    assert defaults["backend"] == "mps"
    assert "bitsandbytes" in defaults["message"]


@pytest.mark.parametrize("node", [CUDA, None], ids=["cuda", "bilinmiyor"])
def test_defaults_are_untouched_on_cuda_or_unknown_node(node: Any) -> None:
    """If the node is unknown, settings are NOT CHANGED based on a guess."""
    spec = get_template("llm-sft-lora")
    assert training_defaults.hardware_defaults(spec, node) == {}


def test_templates_without_bitsandbytes_fields_need_no_override() -> None:
    assert training_defaults.hardware_defaults(get_template("text-classification"), MPS) == {}


def test_every_mps_default_passes_the_bitsandbytes_gate() -> None:
    """No template opens on MPS with a default that needs bitsandbytes."""
    from app.services import nodes

    for spec in all_templates():
        overrides = training_defaults.hardware_defaults(spec, MPS).get("overrides") or {}
        schema = training_defaults.apply_schema_defaults(spec.config_schema(), overrides)
        defaults = {
            key: prop.get("default") for key, prop in (schema.get("properties") or {}).items()
        }
        assert nodes.needs_bitsandbytes(defaults) == [], spec.key


def test_schema_patch_does_not_mutate_the_source() -> None:
    schema = get_template("llm-sft-lora").config_schema()
    patched = training_defaults.apply_schema_defaults(schema, {"quantization": "none"})
    assert patched["properties"]["quantization"]["default"] == "none"
    assert schema["properties"]["quantization"]["default"] == "auto"


# --- Preflight fixes -----------------------------------------------------


def test_bitsandbytes_fix_switches_both_fields() -> None:
    fix = training_defaults.bitsandbytes_fix(["quantization", "optim"], ["4bit-nf4", "none"])
    assert fix == {"quantization": "none", "optim": "adamw_torch"}


def test_no_fix_when_the_model_only_ships_quantized() -> None:
    """7B is catalogued only with NF4: changing the config is not a fix."""
    assert training_defaults.bitsandbytes_fix(["quantization"], ["4bit-nf4"]) is None


def test_optimizer_only_fix() -> None:
    assert training_defaults.bitsandbytes_fix(["optim"], ["none"]) == {"optim": "adamw_torch"}


def test_quantization_fix_respects_model_and_hardware() -> None:
    options = ["4bit-nf4", "8bit", "none"]
    # CUDA: the model supports only NF4.
    assert training_defaults.quantization_fix(
        template_options=options, supported=["4bit-nf4"], node=CUDA, config={}
    ) == {"quantization": "4bit-nf4"}
    # MPS: the catalogue's `none-bf16` repertoire equals `none`; the paged optimizer is dropped too.
    assert training_defaults.quantization_fix(
        template_options=options,
        supported=["none-bf16"],
        node=MPS,
        config={"optim": "paged_adamw_8bit"},
    ) == {"quantization": "none", "optim": "adamw_torch"}
    # No fix if no option works on MPS.
    assert (
        training_defaults.quantization_fix(
            template_options=options, supported=["4bit-nf4"], node=MPS, config={}
        )
        is None
    )


def test_vram_suggestions_are_filtered_for_the_node_and_template() -> None:
    suggestions = [
        {"code": "use_4bit", "field": "quantization", "value": "4bit-nf4", "message": "."},
        {"code": "use_paged_optimizer", "field": "optim", "value": "paged_adamw_8bit"},
        {"code": "reduce_batch", "field": "per_device_batch_size", "value": 1},
        {"code": "smaller_model", "field": "base_model", "value": None},
    ]
    fields = {"quantization", "optim", "per_device_batch_size", "gradient_accumulation_steps"}
    kept = training_defaults.usable_suggestions(
        suggestions, config_fields=fields, node=MPS, supported_quantizations=["none"]
    )
    assert [s["code"] for s in kept] == ["reduce_batch", "smaller_model"]

    # A suggestion that sets a field the template lacks is dropped too (invalid config).
    kept = training_defaults.usable_suggestions(
        suggestions[:1],
        config_fields={"per_device_batch_size"},
        node=CUDA,
        supported_quantizations=[],
    )
    assert kept == []


def test_reduce_batch_fix_keeps_the_effective_batch() -> None:
    fix = training_defaults.suggestion_fix(
        [{"code": "reduce_batch", "field": "per_device_batch_size", "value": 1}],
        {"per_device_batch_size": 4, "gradient_accumulation_steps": 8},
        {"per_device_batch_size", "gradient_accumulation_steps"},
    )
    assert fix == {"per_device_batch_size": 1, "gradient_accumulation_steps": 32}


def test_informational_suggestion_is_not_a_fix() -> None:
    assert (
        training_defaults.suggestion_fix(
            [{"code": "smaller_model", "field": "base_model", "value": None}], {}, set()
        )
        is None
    )


# --- Duration estimate ---------------------------------------------------


CONFIG = {
    "max_seq_length": 512,
    "per_device_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "quantization": "none",
    "gradient_checkpointing": True,
}


def test_no_history_means_no_number() -> None:
    """An unmeasured duration is not made up."""
    result = summarize([], total_steps=100, config=CONFIG)
    assert result == {"measured": False, "reason": "no_history", "n": 0}


def test_measured_runs_with_the_same_config() -> None:
    samples = [
        RunSample(2.0, dict(CONFIG), duration_seconds=70, total_steps=100),
        RunSample(1.0, dict(CONFIG), duration_seconds=120, total_steps=100),
        RunSample(4.0, dict(CONFIG), duration_seconds=45, total_steps=100),
    ]
    result = summarize(samples, total_steps=200, config=CONFIG)

    assert result["measured"] is True
    assert result["n"] == 3
    assert result["config_matched"] is True
    assert result["steps_per_second"] == 2.0
    # Measured setup overhead: 70-50, 120-100, 45-25 -> median 20 s.
    assert result["overhead_seconds"] == 20
    assert result["seconds_p50"] == 100 + 20
    assert result["seconds_low"] == 50 + 20
    assert result["seconds_high"] == 200 + 20


def test_other_configs_are_scaled_and_flagged() -> None:
    """A run measured with a different batch is scaled, and this response says so."""
    other = {**CONFIG, "gradient_accumulation_steps": 4}
    result = summarize([RunSample(2.0, other, None, None)], total_steps=100, config=CONFIG)
    assert result["config_matched"] is False
    # Effective batch 4 -> 8: the step rate halves.
    assert result["steps_per_second"] == 1.0
    assert result["seconds_p50"] == 100


# --- Format detection ----------------------------------------------------


DEMO = Path(__file__).resolve().parents[2] / "scripts" / "demo_data"


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("cyber_logs_classification.jsonl", "text-classification"),
        ("cyber_sft_instruction.jsonl", "instruction"),
        ("soc_triage_messages.jsonl", "messages"),
        ("incident_response_sharegpt.jsonl", "sharegpt"),
        ("soc_preference.jsonl", "preference"),
        ("security_corpus_raw_text.jsonl", "raw-text"),
        ("security_ner.jsonl", "token-classification"),
        ("security_kb_rerank.jsonl", "rerank-pair"),
        ("cyber_embedding_triplets.jsonl", "embedding-triplet"),
        ("security_asr_manifest.jsonl", "asr-manifest"),
        ("security_alert_audio.jsonl", "audio-classification"),
        ("ui_screenshots.jsonl", "image-classification"),
        ("network_flows_tabular.jsonl", "tabular"),
    ],
)
def test_every_demo_file_is_detected(filename: str, expected: str) -> None:
    path = DEMO / filename
    if not path.exists():
        pytest.skip("demo verisi yok")
    lines = path.read_text(encoding="utf-8").splitlines()[:50]
    result = detect("\n".join(lines))

    assert result["detected"] == expected
    top = result["candidates"][0]
    # The same validation pipeline: what is valid in the preview is valid on upload.
    assert top["valid_rows"] == top["checked_rows"] == len(lines)
    assert top["templates"], "formati kabul eden bir sablon gosterilmeli"
    assert 0 < len(result["preview"]) <= 5


def test_specific_signature_beats_generic_one() -> None:
    """{text,label} also fits raw text and table; classification wins."""
    result = detect('{"text": "merhaba dunya", "label": "a"}\n{"text": "iyi gunler", "label": "b"}')
    formats = [c["format"] for c in result["candidates"]]
    assert formats[0] == "text-classification"
    assert {"raw-text", "tabular"} <= set(formats)


def test_undecidable_input_is_not_forced_into_a_format() -> None:
    result = detect('{"foo": 1}\n{"bar": 2}\nnot json')
    assert result["detected"] is None
    assert result["candidates"] == []
    assert result["parse_errors"][0]["code"] == "invalid_json"


def test_format_catalog_covers_every_accepted_format() -> None:
    accepted = {str(f) for spec in all_templates() for f in spec.accepted_formats}
    catalog = {item["format"]: item for item in format_catalog({"instruction"})}
    assert accepted <= set(catalog)
    assert catalog["instruction"]["sample_available"] is True
    assert catalog["messages"]["sample_available"] is False
    assert catalog["tabular"]["modality"] == "tabular"
    assert catalog["instruction"]["task_type"] == "llm-sft"
