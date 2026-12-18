"""Every template has a translated name in the UI (tr and en).

The server name is English ("Text Classification"); the UI shows the name
from the `trainingForm.templateNames.<key>` translation. If a new template's
translation were forgotten, the Turkish UI would show the English server name.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from app.templates import all_templates

FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "src" / "i18n"


def _names(language: str) -> dict[str, str]:
    source = (FRONTEND / f"{language}.ts").read_text(encoding="utf-8")
    block = re.search(r"\n    templateNames: \{\n(.*?)\n    \},", source, re.S)
    assert block is not None, f"{language}.ts: templateNames is missing"
    return dict(re.findall(r"^\s+'([a-z0-9-]+)': '([^']+)',$", block.group(1), re.M))


@pytest.mark.parametrize("language", ["tr", "en"])
def test_every_template_has_a_translated_name(language: str) -> None:
    names = _names(language)
    missing = sorted(spec.key for spec in all_templates() if spec.key not in names)
    assert not missing, f"{language}: template names without a translation: {missing}"
    if language == "tr":
        assert names["text-classification"] == "Metin Sınıflandırma"
