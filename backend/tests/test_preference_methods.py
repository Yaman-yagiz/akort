"""Tercih optimizasyonu: sunulan her yontem ya kosar ya NEDENIYLE reddedilir.

`llm-orpo-lora` menude uc yontem sunar: orpo, dpo, kto.

KTO eskiden iki nedenle dusuyordu:

  1. `per_device_batch_size` varsayilani 1; KTO'nun KL terimi batch
     icindeki diger orneklere gore hesaplandigi icin TRL bunu reddeder
     ("Actual (not effective) batch size must be > 1"). Bu kural durur.
  2. trl==0.13.0'daki `KTOTrainer._get_train_sampler(self)` transformers
     4.57.6 ile uyumsuzdu. trl 0.24.0'a, ardindan 1.13.0'a (transformers 5,
     Unsloth 2026.10 ile ayni bagimlilik seti) gecildi.

TRL 1.x `reference_free` (referanssiz DPO) ve `max_prompt_length`'i kaldirdi;
sablon bu alanlari eski config'lerden atar, on kontrol bunu soyler.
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
    """Varsayilan batch (1) ile KTO anlamsiz; kullanici nedenini okumali."""
    with pytest.raises(ValueError) as error:
        LlmOrpoLoraConfig(method="kto", per_device_batch_size=1, **BASE)
    assert "KL" in str(error.value)
    assert str(KTO_MIN_BATCH_SIZE) in KTO_BATCH_REASON


def test_the_preference_library_is_the_one_that_runs_kto() -> None:
    """KTO trl==0.13.0'da kosamiyordu; sabit geri inerse bu test uyarir."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "training"
    for name in ("requirements-preference.txt", "requirements-host-mac.txt"):
        pins = (root / name).read_text(encoding="utf-8")
        assert "trl==1.13.0" in pins, name


def test_the_script_uses_the_trl_1_locations_and_names() -> None:
    """ORPO trl.experimental'a tasindi; kalkan alanlar egiticiye gitmemeli."""
    from pathlib import Path

    script = (
        Path(__file__).resolve().parents[2] / "training" / "llm_orpo_lora" / "train.py"
    ).read_text(encoding="utf-8")
    assert "from trl.experimental.orpo import ORPOConfig, ORPOTrainer" in script
    for field in REMOVED_FIELDS:
        assert f'"{field}":' not in script and f"{field}=" not in script, field


def test_old_dpo_configs_are_told_that_dpo_now_uses_a_reference() -> None:
    """Eski varsayilan referanssiz DPO'ydu; sessizce referansli kosmamali."""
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
    """Menuye yeni bir yontem eklenirse bu test onu goruyor."""
    field = LlmOrpoLoraConfig.model_fields["method"]
    assert set(field.annotation.__args__) == {"orpo", "dpo", "kto"}  # type: ignore[union-attr]
