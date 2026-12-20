"""Other GGUF files compared with a base-model GGUF series (services/exports).

They are measured against the series' reference on the same evaluation text, so the
option needs the evaluation text, a base model and network access; every file is
looked up on the Hub before the job starts.
"""

from __future__ import annotations

from typing import Any

import pytest
from app.core.errors import ValidationError

EVALUATION = {"dataset_version_id": "00000000-0000-0000-0000-000000000001", "chunks": 20}


def _resolve(config: dict[str, Any], *, from_base: bool = True) -> dict[str, Any]:
    from app.models.enums import ExportTarget
    from app.services.exports import _resolve_config

    return _resolve_config(ExportTarget.GGUF, config, from_base=from_base)


def test_comparisons_are_checked_and_normalized() -> None:
    resolved = _resolve(
        {
            "evaluation": EVALUATION,
            "compare": [
                {"repo_id": " unsloth/gemma-4-12B-it-GGUF ", "file": "gemma-4-12B-it-Q4_K_M.gguf"},
                {"repo_id": "unsloth/gemma-4-12B-it-GGUF", "file": "gemma-4-12B-it-Q4_K_M.gguf"},
                {
                    "repo_id": "unsloth/Qwen4-35B-A3B-GGUF",
                    "file": "UD-Q4_K_M/x-00001-of-00002.gguf",
                },
            ],
        }
    )
    assert resolved["compare"] == [
        {"repo_id": "unsloth/gemma-4-12B-it-GGUF", "file": "gemma-4-12B-it-Q4_K_M.gguf"},
        {"repo_id": "unsloth/Qwen4-35B-A3B-GGUF", "file": "UD-Q4_K_M/x-00001-of-00002.gguf"},
    ]
    assert "compare" not in _resolve({"compare": []})


@pytest.mark.parametrize(
    ("config", "from_base", "code"),
    [
        (
            {"compare": [{"repo_id": "a/b", "file": "m.gguf"}]},
            True,
            "gguf_compare_needs_evaluation",
        ),
        (
            {"evaluation": EVALUATION, "compare": [{"repo_id": "a/b", "file": "m.gguf"}]},
            False,
            "gguf_compare_needs_base_model",
        ),
        (
            {"evaluation": EVALUATION, "compare": [{"repo_id": "a/b", "file": "../m.gguf"}]},
            True,
            "gguf_compare_invalid",
        ),
        (
            {
                "evaluation": EVALUATION,
                "compare": [{"repo_id": "a/b", "file": "model.safetensors"}],
            },
            True,
            "gguf_compare_invalid",
        ),
        (
            {
                "evaluation": EVALUATION,
                "compare": [{"repo_id": "a/b", "file": f"m{i}.gguf"} for i in range(5)],
            },
            True,
            "gguf_compare_invalid",
        ),
        (
            {"evaluation": EVALUATION, "compare": [{"repo_id": "../etc", "file": "m.gguf"}]},
            True,
            "invalid_repo_id",
        ),
    ],
)
def test_comparisons_that_cannot_run_are_refused(
    config: dict[str, Any], from_base: bool, code: str
) -> None:
    with pytest.raises(ValidationError) as refused:
        _resolve(config, from_base=from_base)
    assert refused.value.code == code


async def test_every_file_is_looked_up_on_the_hub_before_the_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import settings
    from app.services import credentials, exports

    sizes = {("unsloth/gemma-4-12B-it-GGUF", "gemma-4-12B-it-Q4_K_M.gguf"): 7_300_000_000}
    monkeypatch.setattr(
        exports, "_hub_file_size", lambda repo, path, token: sizes.get((repo, path))
    )

    async def token() -> str:
        return "hf_test"

    monkeypatch.setattr(credentials, "get_hf_token", token)
    monkeypatch.setattr(settings, "allow_training_egress", True)
    found = {
        "compare": [
            {"repo_id": "unsloth/gemma-4-12B-it-GGUF", "file": "gemma-4-12B-it-Q4_K_M.gguf"}
        ]
    }
    await exports.assert_comparison_files(found)
    assert found["compare"][0]["size_bytes"] == 7_300_000_000

    missing = {"compare": [{"repo_id": "unsloth/gemma-4-12B-it-GGUF", "file": "typo.gguf"}]}
    with pytest.raises(ValidationError) as not_found:
        await exports.assert_comparison_files(missing)
    assert not_found.value.code == "gguf_compare_file_not_found"

    monkeypatch.setattr(settings, "allow_training_egress", False)
    with pytest.raises(ValidationError) as offline:
        await exports.assert_comparison_files(found)
    assert offline.value.code == "gguf_compare_needs_egress"
    await exports.assert_comparison_files({})
