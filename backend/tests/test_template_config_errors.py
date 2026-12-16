"""Gecersiz sablon yapilandirmasi: hangi alan, neden (arayuz bunu yazar).

Eskiden yalnizca ham Pydantic metni donuyordu; egitim formu hatayi yutuyor,
kullanici nedenini gormeden kapali bir "Kuyruga al" dugmesiyle kaliyordu.
"""

from __future__ import annotations

import pytest
from app.core.errors import ValidationError
from app.templates import get_template


def test_invalid_fields_are_listed_with_their_bound() -> None:
    spec = get_template("llm-sft-lora")
    with pytest.raises(ValidationError) as caught:
        spec.parse_config({"learning_rate": 5, "lora_r": "x"})
    assert caught.value.code == "template_config_invalid"
    fields = {item["field"]: item for item in caught.value.detail["fields"]}
    assert fields["learning_rate"]["type"] == "less_than_equal"
    assert float(fields["learning_rate"]["context"]["le"]) > 0
    assert fields["lora_r"]["type"] == "int_parsing"


def test_the_summary_never_echoes_the_submitted_value() -> None:
    spec = get_template("llm-sft-lora")
    with pytest.raises(ValidationError) as caught:
        spec.parse_config({"learning_rate": "gizli-deger-123"})
    for item in caught.value.detail["fields"]:
        assert "gizli-deger-123" not in str(item)
