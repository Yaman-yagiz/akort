"""Run settings of the evaluation script: one contract (the `evaluation-only` schema).

The schema used to be unused in the script and its defaults (batch 1, 1024
tokens) differed from the script's own defaults (8, 256).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from app.core.errors import ValidationError
from app.services.evaluation import RUN_SETTING_FIELDS, run_settings

SCRIPT = Path(__file__).resolve().parents[2] / "training" / "evaluation" / "evaluate.py"


def test_the_defaults_match_the_evaluation_script() -> None:
    """The defaults equal the script's: comparison with old measurements does not break."""
    source = SCRIPT.read_text(encoding="utf-8")
    script_defaults = {
        key: int(value)
        for key, value in re.findall(r'config\.get\("(\w+)", (\d+)\)', source)
        if key in RUN_SETTING_FIELDS
    }
    assert script_defaults == {
        "generation_max_new_tokens": 128,
        "per_device_batch_size": 8,
        "max_seq_length": 256,
        "seed": 42,
    }
    defaults = run_settings({})
    for key, value in script_defaults.items():
        assert defaults[key] == value, key


def test_given_values_are_kept_and_the_rest_is_explicit() -> None:
    settings = run_settings({"per_device_batch_size": 4, "positive_label": "saldiri"})
    assert settings["per_device_batch_size"] == 4
    assert settings["max_seq_length"] == 256
    assert set(settings) == set(RUN_SETTING_FIELDS)


@pytest.mark.parametrize(
    "config",
    [{"per_device_batch_size": 0}, {"max_seq_length": 8}, {"max_samples": -1}, {"seed": "x"}],
)
def test_an_invalid_run_setting_is_named(config: dict[str, object]) -> None:
    with pytest.raises(ValidationError) as error:
        run_settings(config)
    assert error.value.code == "metric_config_invalid"
    assert error.value.detail["field"] == next(iter(config))
