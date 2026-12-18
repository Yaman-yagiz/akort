"""Preference optimization: every offered method either runs or is rejected WITH A REASON.

`llm-orpo-lora` offers three methods in the menu: orpo, dpo, kto.

KTO used to fail for two reasons:

  1. The `per_device_batch_size` default is 1; since KTO's KL term is computed
     against the other examples in the batch, TRL rejects this
     ("Actual (not effective) batch size must be > 1"). This rule stays.
  2. `KTOTrainer._get_train_sampler(self)` in trl==0.13.0 was incompatible with
     transformers 4.57.6. Moved to trl 0.24.0, then to 1.13.0 (the same
     dependency set as transformers 5, Unsloth 2026.10).

TRL 1.x removed `reference_free` (reference-free DPO) and `max_prompt_length`;
the template drops these fields from old configs, and preflight says so.
"""

from __future__ import annotations

import pytest
from app.services.training_jobs import removed_field_issue
from app.templates.llm_orpo_lora import (
    KTO_BATCH_REASON,
    KTO_MIN_BATCH_SIZE,
    REMOVED_FIELDS,
    LlmOrpoLoraConfig,
)

BASE = {
    "quantization": "none",
    "optim": "adamw_torch",
    "max_seq_length": 384,
}


def test_orpo_is_accepted() -> None:
    config = LlmOrpoLoraConfig(method="orpo", **BASE)
    assert config.method == "orpo"


def test_dpo_is_accepted() -> None:
    config = LlmOrpoLoraConfig(method="dpo", **BASE)
    assert config.method == "dpo"


def test_kto_is_accepted_with_a_real_batch() -> None:
    config = LlmOrpoLoraConfig(method="kto", per_device_batch_size=KTO_MIN_BATCH_SIZE, **BASE)
    assert config.method == "kto"


def test_kto_with_a_single_example_batch_is_refused_with_the_reason() -> None:
    """KTO is meaningless with the default batch (1); the user must read why."""
    with pytest.raises(ValueError) as error:
        LlmOrpoLoraConfig(method="kto", per_device_batch_size=1, **BASE)
    assert "KL" in str(error.value)
    assert str(KTO_MIN_BATCH_SIZE) in KTO_BATCH_REASON


def test_the_preference_library_is_the_one_that_runs_kto() -> None:
    """KTO could not run on trl==0.13.0; this test warns if the pin goes back down."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "training"
    for name in ("requirements-preference.txt", "requirements-host-mac.txt"):
        pins = (root / name).read_text(encoding="utf-8")
        assert "trl==1.13.0" in pins, name


def test_the_script_uses_the_trl_1_locations_and_names() -> None:
    """ORPO moved to trl.experimental; removed fields must not reach the trainer."""
    from pathlib import Path

    script = (
        Path(__file__).resolve().parents[2] / "training" / "llm_orpo_lora" / "train.py"
    ).read_text(encoding="utf-8")
    assert "from trl.experimental.orpo import ORPOConfig, ORPOTrainer" in script
    for field in REMOVED_FIELDS:
        assert f'"{field}":' not in script and f"{field}=" not in script, field


def test_old_dpo_configs_are_told_that_dpo_now_uses_a_reference() -> None:
    """The old default was reference-free DPO; it must not silently run with a reference."""
    issue = removed_field_issue("llm-orpo-lora", {"method": "dpo", "reference_free": True})
    assert issue is not None
    assert issue.severity == "warning"
    assert issue.code == "preference_fields_removed"
    assert "ORPO" in issue.message

    quiet = removed_field_issue("llm-orpo-lora", {"method": "orpo", "max_prompt_length": 256})
    assert quiet is not None and quiet.severity == "info"
    assert quiet.detail["fields"] == ["max_prompt_length"]

    assert removed_field_issue("llm-orpo-lora", {"method": "dpo"}) is None
    assert removed_field_issue("llm-sft-lora", {"reference_free": True}) is None


def test_every_offered_method_is_covered_by_a_test() -> None:
    """If a new method is added to the menu, this test sees it."""
    field = LlmOrpoLoraConfig.model_fields["method"]
    assert set(field.annotation.__args__) == {"orpo", "dpo", "kto"}  # type: ignore[union-attr]
