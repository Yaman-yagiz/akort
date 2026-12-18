"""The tokenization / label-mask preview catches a wrong setup.

Real complaint: an IMDB (`text-classification`) dataset was chosen with the
LLM SFT template and the preview looked "successful" - but ALL 500 rows were
the same 31 tokens and the message contents were EMPTY. The template looks
for `instruction`/`output` fields, while IMDB has `text`/`label`.

The warnings did not catch this: a chat template produces structural tokens
even without content (role headers, `<|im_end|>`), so `loss_tokens > 0`
and the "no loss tokens at all" check stays silent.
"""

from __future__ import annotations

from typing import Any

import pytest
from app.services.tokenization import build_messages, data_text, lengths_are_uniform

# IMDB row: `text`/`label`. The SFT template expects `instruction`/`output`.
IMDB_ROW = {"text": "This movie was surprisingly good.", "label": "1"}
SFT_ROW = {"instruction": "Bu yorum olumlu mu?", "output": "Evet, olumlu."}


def test_mismatched_fields_render_empty_messages() -> None:
    """The ROOT of the problem: when field names do not match, the content is empty."""
    messages = build_messages(IMDB_ROW, "instruction", None)

    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert all(m["content"] == "" for m in messages)
    assert data_text(messages) == ""


def test_correct_fields_produce_content() -> None:
    messages = build_messages(SFT_ROW, "instruction", None)

    assert data_text(messages) == "Bu yorum olumlu mu? Evet, olumlu."
    assert messages[0]["content"] == "Bu yorum olumlu mu?"
    assert messages[1]["content"] == "Evet, olumlu."


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "user", "content": ""}, {"role": "assistant", "content": ""}],
        [{"role": "user", "content": "   "}],
        [{"role": "user", "content": "\n\t"}],
        [],
    ],
)
def test_whitespace_only_content_counts_as_empty(messages: list[dict[str, str]]) -> None:
    assert data_text(messages) == ""


def test_system_prompt_alone_is_not_content() -> None:
    """The system prompt is constant; it does NOT SHOW that text came from the data row."""
    messages = build_messages(IMDB_ROW, "instruction", "Sen bir siniflandiricisin.")

    assert messages[0] == {"role": "system", "content": "Sen bir siniflandiricisin."}
    assert data_text(messages) == ""


def test_uniform_lengths_are_flagged() -> None:
    """The signature in the complaint: all 500 rows are 31 tokens."""
    assert lengths_are_uniform([31] * 500) is True


def test_varying_lengths_are_not_flagged() -> None:
    assert lengths_are_uniform([31, 44, 102, 58, 77, 31]) is False


def test_tiny_samples_are_not_flagged() -> None:
    """The same length in three samples can be a coincidence; the warning must not become noise."""
    assert lengths_are_uniform([31, 31, 31]) is False


async def test_preview_refuses_a_dataset_the_template_cannot_use(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """The preview rejects an incompatible format instead of rendering it SILENTLY.

    The preflight check already caught this, but the preview runs BEFORE it
    and is the first screen the user sees. Without the rejection the user saw
    a "successful" preview made of empty rows, approved it and only hit the
    wall when queueing.
    """
    import json
    import uuid

    from app.services.dataset_pipeline import process_version

    project_id = str(seeded["project_id"])
    created = await client.post(
        "/api/v1/datasets",
        json={
            "project_id": project_id,
            "name": f"siniflandirma-{uuid.uuid4().hex[:6]}",
            "modality": "text",
            "task_type": "text-classification",
            "dataset_format": "text-classification",
            "classification": "internal",
        },
        headers=researcher_headers,
    )
    version_id = created.json()["latest_version"]["id"]
    rows = [{"text": f"yorum {i}", "label": "pozitif" if i % 2 else "negatif"} for i in range(20)]
    content = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
    await client.post(
        f"/api/v1/dataset-versions/{version_id}/files",
        files={"file": ("d.jsonl", content.encode(), "application/x-ndjson")},
        data={"role": "raw"},
        headers=researcher_headers,
    )
    result = await process_version(uuid.UUID(version_id))
    assert result["status"] == "ready", result

    response = await client.post(
        "/api/v1/training/tokenization-preview",
        json={
            "project_id": project_id,
            "template_key": "llm-sft-lora",
            "config": {},
            "dataset_version_id": version_id,
            "base_model_id": str(seeded["base_model_id"]),
            "sample_count": 3,
        },
        headers=researcher_headers,
    )

    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "format_mismatch"
    # The message MUST SAY which formats are accepted.
    assert "instruction" in body["message"]


# --- Non-chat formats ------------------------------------------------------
#
# Real complaint: requesting a preview with `llm-continued-pretrain` made the
# API return 500. `build_messages` did not recognise raw-text, returned an
# empty list and `apply_chat_template([])` raised IndexError. The same bug
# applied to `preference` (llm-orpo-lora). Since a job cannot be queued
# without an approved preview, neither template was usable end to end.


class StubTokenizer:
    """One token per character. Enough to measure the BOUNDARIES of the mask."""

    eos_token = "<eos>"
    eos_token_id = 0

    def __call__(self, text: str, **_: Any) -> dict[str, list[int]]:
        return {"input_ids": [ord(ch) for ch in text]}


class ChatStubTokenizer(StubTokenizer):
    """Character tokenizer with a chat template: it also produces role headers."""

    chat_template = "stub"

    def apply_chat_template(
        self, messages: list[dict[str, str]], *, add_generation_prompt: bool = False, **_: Any
    ) -> str:
        text = "".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in messages)
        return text + ("<|assistant|>" if add_generation_prompt else "")


def test_a_mismatched_row_is_empty_even_with_a_system_prompt() -> None:
    """The system prompt goes into training but does not show that text came from the row.

    The empty check used to count the system prompt too: with a prompt set, a
    dataset with mismatched fields got no `empty_content` warning.
    """
    from app.services.tokenization import render_row

    sample = render_row(
        ChatStubTokenizer(),
        IMDB_ROW,
        dataset_format="instruction",
        system_prompt="Sen bir siniflandiricisin.",
        train_on_completions_only=True,
        custom_template=None,
        append_eos=False,
    )

    assert sample.text.startswith("<|system|>Sen bir siniflandiricisin.<|end|>")
    assert sample.content == ""


def test_an_empty_preference_row_is_empty_under_a_chat_template() -> None:
    """A templated prompt carries role headers; an empty row still counts as empty."""
    from app.services.tokenization import render_row

    sample = render_row(
        ChatStubTokenizer(),
        {"prompt": "", "chosen": "", "rejected": ""},
        dataset_format="preference",
        system_prompt="Kisa cevap ver.",
        train_on_completions_only=True,
        custom_template=None,
        append_eos=False,
    )

    assert sample.text.startswith("<|system|>Kisa cevap ver.<|end|><|user|>")
    assert sample.content == ""


def test_raw_text_puts_every_token_in_loss() -> None:
    """In CPT the collator uses `mlm=False`: there is no masking, all tokens are in the loss."""
    from app.services.tokenization import render_row

    sample = render_row(
        StubTokenizer(),
        {"text": "abc"},
        dataset_format="raw-text",
        system_prompt=None,
        train_on_completions_only=True,  # must be INVALID for raw-text
        custom_template=None,
        append_eos=False,
    )

    assert sample.text == "abc"
    assert sample.mask == [True, True, True]
    assert sample.messages == []


def test_raw_text_appends_eos_when_asked() -> None:
    """`append_eos` must behave the same as in the training script."""
    from app.services.tokenization import render_row

    kwargs: dict[str, Any] = {
        "dataset_format": "raw-text",
        "system_prompt": None,
        "train_on_completions_only": False,
        "custom_template": None,
    }
    with_eos = render_row(StubTokenizer(), {"text": "ab"}, append_eos=True, **kwargs)
    without = render_row(StubTokenizer(), {"text": "ab"}, append_eos=False, **kwargs)

    assert with_eos.text == "ab<eos>"
    assert without.text == "ab"
    assert len(with_eos.token_ids) > len(without.token_ids)
    # The appended eos is also in the loss.
    assert all(with_eos.mask)


def test_preference_masks_the_prompt_and_scores_the_completion() -> None:
    """ORPO: loss only over the completion; the prompt is ALWAYS masked."""
    from app.services.tokenization import render_row

    sample = render_row(
        StubTokenizer(),
        {"prompt": "abc", "chosen": "de", "rejected": "xyz"},
        dataset_format="preference",
        system_prompt=None,
        # Even if the user turns this off, the prompt must stay masked: in
        # preference optimisation this setting is not the user's choice.
        train_on_completions_only=False,
        custom_template=None,
        append_eos=True,
    )

    assert sample.text == "abcde"
    assert sample.mask == [False, False, False, True, True]


def test_preference_prefixes_the_system_text_like_the_trainer() -> None:
    """`training/llm_orpo_lora/train.py` adds the system text with two line breaks."""
    from app.services.tokenization import render_row

    sample = render_row(
        StubTokenizer(),
        {"prompt": "soru", "chosen": "cevap", "rejected": "kotu"},
        dataset_format="preference",
        system_prompt="Sen bir SOC analistisin.",
        train_on_completions_only=True,
        custom_template=None,
        append_eos=True,
    )

    assert sample.text.startswith("Sen bir SOC analistisin.\n\nsoru")
    # The system text is part of the prompt, so it is masked.
    assert sample.mask[0] is False


def test_preference_reports_the_rejected_side() -> None:
    """The side that is not shown must not silently disappear."""
    from app.services.tokenization import render_row

    sample = render_row(
        StubTokenizer(),
        {"prompt": "a", "chosen": "b", "rejected": "cccc"},
        dataset_format="preference",
        system_prompt=None,
        train_on_completions_only=True,
        custom_template=None,
        append_eos=True,
    )

    codes = {w["code"] for w in sample.warnings}
    assert "preference_pair_preview" in codes
    warning = next(w for w in sample.warnings if w["code"] == "preference_pair_preview")
    assert "4 tokens" in warning["message"]
    # The UI builds the warning in its own language with this number.
    assert warning["detail"] == {"rejected_tokens": 4}


def test_missing_rejected_is_flagged() -> None:
    from app.services.tokenization import render_row

    sample = render_row(
        StubTokenizer(),
        {"prompt": "a", "chosen": "b", "rejected": ""},
        dataset_format="preference",
        system_prompt=None,
        train_on_completions_only=True,
        custom_template=None,
        append_eos=True,
    )

    assert "missing_rejected" in {w["code"] for w in sample.warnings}


def test_unclassified_format_is_refused_with_a_reason() -> None:
    """Rejected WITH A REASON instead of a silent empty output."""
    from app.core.errors import ValidationError
    from app.services.tokenization import render_row

    with pytest.raises(ValidationError) as exc:
        render_row(
            StubTokenizer(),
            {"text": "x", "label": "1"},
            dataset_format="text-classification",
            system_prompt=None,
            train_on_completions_only=True,
            custom_template=None,
            append_eos=True,
        )

    assert exc.value.code == "preview_format_unsupported"


def test_tokenizer_download_lands_in_the_shared_hub_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """A tokenizer the API downloads lands under `HF_HOME/hub`, where job containers look.

    It used to pass `cache_dir=HF_HOME`: the files landed under `HF_HOME/models--...`
    and neither `model_cached` (the egress gate) nor the job containers could see
    them (Arch, 2026-12-15).
    """
    import transformers
    from app.compute.egress import hf_cache_model_dir
    from app.core.config import settings
    from app.services import tokenization

    seen: dict[str, Any] = {}

    def fake_from_pretrained(model_ref: str, **kwargs: Any) -> object:
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(settings, "hf_home", str(tmp_path))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake_from_pretrained)
    tokenization._load_tokenizer.cache_clear()
    try:
        tokenization._load_tokenizer("Qwen/Qwen2.5-0.5B-Instruct")
    finally:
        tokenization._load_tokenizer.cache_clear()

    assert seen["cache_dir"] == str(
        hf_cache_model_dir(tmp_path, "Qwen/Qwen2.5-0.5B-Instruct").parent
    )
