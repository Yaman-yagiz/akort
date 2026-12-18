"""Embedding container (training/rag_index/embed.py): prefix policy and truncation measurement.

The container runs in a separate image; the pure functions here are loaded
directly from the file and tested (no model download).

  - BUG-rag-7: the e5 family needs a "passage: " / "query: " prefix; embed.py
    embedded text without a prefix and measured e5 worse than it is.
  - Missing feature: chunks longer than the model's `max_seq_length` were
    SILENTLY truncated (MiniLM 128 tokens: 79% of 4000-char chunks).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

TRAINING = Path(__file__).resolve().parents[2] / "training"


@pytest.fixture(scope="module")
def embed() -> ModuleType:
    # `common.reporter` is embed.py's own dependency; training/ is added to the path.
    sys.path.insert(0, str(TRAINING))
    try:
        spec = importlib.util.spec_from_file_location(
            "rag_index_embed", TRAINING / "rag_index" / "embed.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(TRAINING))


@pytest.mark.parametrize(
    "model_ref",
    [
        "intfloat/multilingual-e5-small",
        "intfloat/multilingual-e5-base",
        "intfloat/multilingual-e5-large",
        "intfloat/e5-base-v2",
        "intfloat/e5-small",
        "/models/intfloat--multilingual-e5-small",  # local path in the catalog
    ],
)
def test_e5_models_get_the_e5_policy(embed: ModuleType, model_ref: str) -> None:
    assert embed.resolve_prefix_policy(model_ref) == "e5"


@pytest.mark.parametrize(
    "model_ref",
    [
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "sentence-transformers/all-MiniLM-L6-v2",
        "BAAI/bge-m3",
        "fkuyumcu/turkish-embedding-v3",
        # Instruct variants need a separate task-defined format; it is not made up.
        "intfloat/multilingual-e5-large-instruct",
        "intfloat/e5-mistral-7b-instruct",
        # If "e5" is part of a word, it is not the e5 family.
        "someone/free5-encoder",
        "model-version:2b94a715-0000-0000-0000-000000000000",
    ],
)
def test_other_models_stay_unprefixed(embed: ModuleType, model_ref: str) -> None:
    assert embed.resolve_prefix_policy(model_ref) == "none"


def test_prefixes_depend_on_the_text_role(embed: ModuleType) -> None:
    assert embed.prefix_for("e5", "passage") == "passage: "
    assert embed.prefix_for("e5", "query") == "query: "
    assert embed.prefix_for("none", "passage") == ""
    assert embed.prefix_for("none", "query") == ""


def test_unknown_policy_or_role_is_an_error_not_a_silent_default(embed: ModuleType) -> None:
    with pytest.raises(ValueError):
        embed.prefix_for("bge", "query")
    with pytest.raises(ValueError):
        embed.prefix_for("e5", "document")


class _FakeTokenizer:
    """One token per word + [CLS]/[SEP]."""

    def __call__(self, texts: list[str], **kwargs: Any) -> dict[str, list[list[int]]]:
        assert kwargs.get("truncation") is False, "counting must happen BEFORE truncation"
        assert kwargs.get("add_special_tokens") is True
        return {"input_ids": [[0] * (len(text.split()) + 2) for text in texts]}


def test_tokens_are_counted_without_truncation(embed: ModuleType) -> None:
    counts = embed.count_tokens(_FakeTokenizer(), ["bir iki uc", "tek", "x " * 300])
    assert counts == [5, 3, 302]


def test_truncation_stats_count_texts_over_the_model_limit(embed: ModuleType) -> None:
    stats = embed.truncation_stats([100, 128, 129, 256, 512], 128)
    assert stats["max_seq_length"] == 128
    assert stats["text_count"] == 5
    assert stats["truncated_count"] == 3  # 129, 256, 512
    assert stats["truncated_ratio"] == 0.6
    assert stats["token_count_max"] == 512
    # Seen ratio: 1, 1, 128/129, 0.5, 0.25 -> mean
    expected = (1 + 1 + 128 / 129 + 0.5 + 0.25) / 5
    assert stats["seen_fraction_mean"] == pytest.approx(expected, abs=1e-4)


def test_unknown_limit_is_reported_as_unmeasured_not_as_zero(embed: ModuleType) -> None:
    """Truncation that cannot be measured is not written as 0: 'no truncation' would be made up."""
    stats = embed.truncation_stats([10, 20], None)
    assert stats["truncated_count"] is None
    assert stats["truncated_ratio"] is None
    assert stats["max_seq_length"] is None


def test_a_hub_reference_that_resolves_to_a_local_directory_is_refused(
    embed: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If an `org/name` or single-part ID exists in the working directory,
    SentenceTransformer loads it as a DIRECTORY; the API checks the format but
    cannot see the file system. The decision is made in the process that loads."""
    (tmp_path / "volumes" / "workspaces").mkdir(parents=True)
    (tmp_path / "yerel-dizin").mkdir()
    monkeypatch.chdir(tmp_path)
    for ref in ("volumes/workspaces", "yerel-dizin", "/etc", "~"):
        with pytest.raises(ValueError):
            embed.assert_hub_reference(ref, "hub")
    # A real hub ID (not present locally) and a catalog path pass.
    embed.assert_hub_reference("intfloat/multilingual-e5-small", "hub")
    embed.assert_hub_reference(str(tmp_path / "yerel-dizin"), "catalog")


def test_model_version_reference_must_stay_inside_the_workspace(
    embed: ModuleType, tmp_path: Path
) -> None:
    """BUG-rag-8: the fine-tuned version's weights are downloaded to the workspace
    and the script gets a RELATIVE directory name. Only an existing directory inside
    the workspace is loaded; an absolute path or escaping with `..` is rejected."""
    workspace = tmp_path / "ws"
    (workspace / "model").mkdir(parents=True)
    (tmp_path / "baska-proje").mkdir()

    resolved = embed.resolve_model_reference("model", "model-version", workspace=workspace)
    assert resolved == str((workspace / "model").resolve())

    for ref in ("../baska-proje", str(tmp_path / "baska-proje"), "yok"):
        with pytest.raises(ValueError):
            embed.resolve_model_reference(ref, "model-version", workspace=workspace)
    # A hub source follows the old rule: the reference is returned as is.
    assert (
        embed.resolve_model_reference("intfloat/multilingual-e5-small", "hub", workspace=workspace)
        == "intfloat/multilingual-e5-small"
    )


def test_fine_tuned_e5_keeps_its_prefix_policy(embed: ModuleType) -> None:
    """The downloaded directory name ('model') does not tell the model family; the policy
    is derived from the base model's name. An e5-based fine-tune still gets the 'e5' prefix."""
    assert embed.resolve_prefix_policy("model") == "none"
    assert embed.resolve_prefix_policy("intfloat/multilingual-e5-small") == "e5"
