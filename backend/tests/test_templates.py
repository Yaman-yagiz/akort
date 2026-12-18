"""Template registry and configuration validation tests (Section 7 / 13.1)."""

from __future__ import annotations

import pytest
from app.core.errors import NotFoundError, ValidationError
from app.templates import all_templates, get_template
from app.templates.common_config import LoraConfig, resolve_target_modules


def test_v1_templates_are_registered() -> None:
    keys = {spec.key for spec in all_templates()}
    assert {
        "text-classification",
        "llm-sft-lora",
        "embedding-finetune",
        "evaluation-only",
        "asr-whisper-lora",
        "audio-classification",
    } <= keys


def test_unknown_template_raises() -> None:
    with pytest.raises(NotFoundError):
        get_template("keyfi-sablon")


def test_llm_sft_defaults_follow_8gb_rules() -> None:
    """Section 2.2: quantization `auto` (bf16 LoRA if it fits, else QLoRA; set by preflight)."""
    config = get_template("llm-sft-lora").parse_config({})
    dumped = config.model_dump()
    assert dumped["quantization"] == "auto"
    assert dumped["bnb_4bit_compute_dtype"] == "bfloat16"
    assert dumped["bnb_4bit_use_double_quant"] is True
    assert dumped["gradient_checkpointing"] is True
    assert dumped["optim"] == "paged_adamw_8bit"
    assert dumped["per_device_batch_size"] == 1
    assert dumped["gradient_accumulation_steps"] > 1
    assert dumped["bf16"] is True


def test_config_range_validation_rejects_out_of_bounds() -> None:
    spec = get_template("llm-sft-lora")
    # The schema limit guards the schema, not the model's context (GitHub #3): above 1,048,576.
    with pytest.raises(ValidationError):
        spec.parse_config({"max_seq_length": 2_000_000})
    with pytest.raises(ValidationError):
        spec.parse_config({"max_seq_length": 64})
    with pytest.raises(ValidationError):
        spec.parse_config({"learning_rate": 0.5})
    with pytest.raises(ValidationError):
        spec.parse_config({"lora_r": 512})


def test_config_rejects_unknown_fields() -> None:
    """The user cannot inject arbitrary fields."""
    with pytest.raises(ValidationError):
        get_template("llm-sft-lora").parse_config({"__proto__": "x", "shell": "rm -rf /"})


def test_custom_chat_template_requires_body() -> None:
    with pytest.raises(ValidationError):
        get_template("llm-sft-lora").parse_config({"chat_template_source": "custom"})


def test_packing_conflicts_with_completion_only_masking() -> None:
    with pytest.raises(ValidationError):
        get_template("llm-sft-lora").parse_config(
            {"packing": True, "train_on_completions_only": True}
        )


def test_lora_alpha_must_not_be_below_r() -> None:
    with pytest.raises(ValueError):
        LoraConfig(lora_r=64, lora_alpha=16)


def test_target_module_presets() -> None:
    assert resolve_target_modules(LoraConfig(target_modules_preset="attention")) == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ]
    assert "gate_proj" in resolve_target_modules(LoraConfig(target_modules_preset="attention+mlp"))
    assert resolve_target_modules(
        LoraConfig(target_modules_preset="custom", target_modules=["x_proj"])
    ) == ["x_proj"]


def test_image_refs_are_versioned_and_not_user_supplied() -> None:
    for spec in all_templates():
        assert spec.image_ref.startswith("akort/")
        assert ":" in spec.image_ref
        assert spec.entrypoint.startswith("python -u /app/")


def test_llm_template_requires_tokenization_preview() -> None:
    assert get_template("llm-sft-lora").requires_tokenization_preview is True
    assert get_template("text-classification").requires_tokenization_preview is False


def test_config_schema_exposes_ranges() -> None:
    schema = get_template("llm-sft-lora").config_schema()
    properties = schema["properties"]
    assert properties["max_seq_length"]["minimum"] == 128
    assert properties["max_seq_length"]["maximum"] == 1_048_576


# --- Phase 9 templates -----------------------------------------------------


def test_phase9_templates_are_registered() -> None:
    keys = {spec.key for spec in all_templates()}
    assert {
        "llm-orpo-lora",
        "llm-continued-pretrain",
        "token-classification",
        "cross-encoder-rerank",
        "vision-classification",
        "tabular-classification",
    } <= keys
    assert len(keys) == 12


def test_every_template_accepts_at_least_one_format() -> None:
    for spec in all_templates():
        if spec.key == "evaluation-only":
            continue
        assert spec.accepted_formats, f"{spec.key} hicbir veri formati kabul etmiyor"


def test_orpo_defaults_avoid_a_second_model_in_vram() -> None:
    """A reference model cannot be held in 8 GB; this is the ORPO default."""
    config = get_template("llm-orpo-lora").parse_config({}).model_dump()
    assert config["method"] == "orpo"
    assert config["quantization"] == "auto"
    assert config["per_device_batch_size"] == 1


def test_fields_removed_by_trl_1_are_dropped_from_old_configs() -> None:
    """Configs of old jobs carry `reference_free` and `max_prompt_length`;
    their copies must pass validation and the fields must not end up in the result."""
    config = (
        get_template("llm-orpo-lora")
        .parse_config({"method": "dpo", "reference_free": True, "max_prompt_length": 512})
        .model_dump()
    )
    assert config["method"] == "dpo"
    assert "reference_free" not in config and "max_prompt_length" not in config


def test_dpo_uses_a_reference_model() -> None:
    config = get_template("llm-orpo-lora").parse_config(
        {"method": "dpo", "precompute_ref_log_probs": True}
    )
    assert config.model_dump()["method"] == "dpo"


def test_continued_pretrain_packs_by_default() -> None:
    """CPT has no label mask; packing is safe and efficient."""
    config = get_template("llm-continued-pretrain").parse_config({}).model_dump()
    assert config["packing"] is True
    assert config["append_eos"] is True
    assert config["train_embeddings"] is False
    assert config["quantization"] == "auto"


def test_token_classification_masks_subtokens_by_default() -> None:
    config = get_template("token-classification").parse_config({}).model_dump()
    assert config["label_all_subtokens"] is False
    assert config["label_scheme"] == "BIO"
    assert config["ignore_outside_in_metrics"] is True


def test_rerank_limits_negatives_per_query() -> None:
    config = get_template("cross-encoder-rerank").parse_config({}).model_dump()
    assert config["negatives_per_query"] >= 1
    assert config["eval_k_values"] == [1, 5, 10]
    assert config["max_seq_length"] >= 256  # query + document must fit together


def test_vision_defaults_fit_the_reference_gpu() -> None:
    config = get_template("vision-classification").parse_config({}).model_dump()
    assert config["image_size"] == 224
    assert config["augmentation"] == "light"
    assert config["dataloader_workers"] >= 1


def test_tabular_template_does_not_require_a_gpu_or_base_model() -> None:
    spec = get_template("tabular-classification")
    assert spec.requires_gpu is False
    assert spec.requires_base_model is False
    assert spec.supports_resume is False


def test_tabular_defaults_target_imbalanced_data() -> None:
    """On cybersecurity/health data ROC-AUC is optimistic; PR-AUC is not."""
    config = get_template("tabular-classification").parse_config({}).model_dump()
    assert config["class_weighting"] == "balanced"
    assert config["metric_for_best_model"] == "pr_auc"
    assert config["compute_feature_importance"] is True


def test_logistic_regression_rejects_native_handling() -> None:
    """scikit-learn algorithms cannot do "native" handling - in EITHER field.

    This test used to check only `categorical_encoding` and in its second half
    accepted the `missing_strategy` default ("native") as valid. In the
    end-to-end test that configuration was actually run and it failed:

      ValueError: Input X contains NaN. LogisticRegression does not
      accept missing values encoded as NaN natively.

    So the test was validating the incomplete rule. Both fields make the same
    promise ("let the algorithm handle it") and only LightGBM and XGBoost can
    keep it in both.
    """
    for field in ("categorical_encoding", "missing_strategy"):
        with pytest.raises(ValidationError):
            get_template("tabular-classification").parse_config(
                {"algorithm": "logistic_regression", field: "native"}
            )

    # Valid when both fields are chosen explicitly. NOT by leaving them at the
    # default: the missing-value strategy is a modelling decision (median vs
    # zero changes the result) and is not silently chosen for the user.
    get_template("tabular-classification").parse_config(
        {
            "algorithm": "logistic_regression",
            "categorical_encoding": "one_hot",
            "missing_strategy": "median",
        }
    )


def test_unknown_config_keys_are_refused_everywhere() -> None:
    """extra='forbid': no hyperparameter is silently ignored."""
    for key in (
        "llm-orpo-lora",
        "llm-continued-pretrain",
        "token-classification",
        "cross-encoder-rerank",
        "vision-classification",
        "tabular-classification",
    ):
        with pytest.raises(ValidationError):
            get_template(key).parse_config({"uydurma_parametre": 1})


def test_the_no_op_dataset_chat_template_option_is_gone() -> None:
    """The `dataset` option gave the same result as `base_model` in training (a dataset
    cannot carry its own template). Removed from the form; old jobs' values stay readable."""
    spec = get_template("llm-sft-lora")
    options = spec.config_model.model_json_schema()["properties"]["chat_template_source"]["enum"]
    assert options == ["base_model", "custom"]
    assert spec.parse_config({"chat_template_source": "dataset"}).chat_template_source == (
        "base_model"
    )
