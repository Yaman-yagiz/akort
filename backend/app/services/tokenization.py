"""Tokenization and label-mask preview (Section 7.3b).

Before training starts, for samples from the selected dataset:
  - the raw text of the applied chat template,
  - the tokenized input (token ids + decoded pieces),
  - which tokens count toward the loss (label mask).

A job is NOT queued until this preview is approved. This single screen
prevents most of the mistakes made most often in SFT.
"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.core.errors import ValidationError
from app.core.logging import get_logger
from app.services.credentials import get_hf_token

log = get_logger(__name__)

MAX_PREVIEW_TOKENS = 2048

# Every dataset format that can REACH the preview must be classified here.
# The classification reflects how that format is REALLY processed in the
# training script:
#
#   chat       -> rendered with tokenizer.apply_chat_template
#   plain      -> raw text; there is NO chat template, all tokens count toward the loss
#   completion -> prompt + completion are concatenated as is; the prompt is masked
#
# If a template accepts a new format with `requires_tokenization_preview=True`
# and it is not added here, `assert_previewable` rejects it WITH THE REASON.
# Previously such a format silently produced an empty message list and
# `apply_chat_template([])` returned 500 with an IndexError.
CHAT_FORMATS = frozenset({"instruction", "messages", "sharegpt"})
PLAIN_FORMATS = frozenset({"raw-text"})
COMPLETION_FORMATS = frozenset({"preference"})
PREVIEWABLE_FORMATS = CHAT_FORMATS | PLAIN_FORMATS | COMPLETION_FORMATS


def assert_previewable(dataset_format: str) -> None:
    """Can a preview be produced for this format? If not, it gives the REASON."""
    if dataset_format not in PREVIEWABLE_FORMATS:
        raise ValidationError(
            (
                f"No tokenization preview is defined for the '{dataset_format}' "
                "format. The preview has to show how the training script "
                "processes the data; output produced for an undefined format "
                "would be misleading."
            ),
            code="preview_format_unsupported",
            detail={
                "dataset_format": dataset_format,
                "supported": sorted(PREVIEWABLE_FORMATS),
            },
        )


@dataclass(slots=True)
class TokenView:
    index: int
    id: int
    text: str
    in_loss: bool
    is_special: bool = False


@dataclass(slots=True)
class SamplePreview:
    source_index: int
    rendered_text: str
    token_count: int
    loss_token_count: int
    truncated: bool
    tokens: list[TokenView] = field(default_factory=list)
    messages: list[dict[str, str]] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_index": self.source_index,
            "rendered_text": self.rendered_text,
            "token_count": self.token_count,
            "loss_token_count": self.loss_token_count,
            "loss_ratio": round(self.loss_token_count / max(1, self.token_count), 4),
            "truncated": self.truncated,
            "messages": self.messages,
            "warnings": self.warnings,
            "tokens": [
                {
                    "index": t.index,
                    "id": t.id,
                    "text": t.text,
                    "in_loss": t.in_loss,
                    "is_special": t.is_special,
                }
                for t in self.tokens
            ],
        }


@dataclass(slots=True)
class TokenizationPreview:
    base_model: str
    chat_template_source: str
    pad_token: str | None
    eos_token: str | None
    bos_token: str | None
    padding_side: str
    vocab_size: int
    max_seq_length: int
    train_on_completions_only: bool
    samples: list[SamplePreview] = field(default_factory=list)
    length_stats: dict[str, Any] = field(default_factory=dict)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    # Fingerprint that binds the preview the user approved.
    fingerprint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_model": self.base_model,
            "chat_template_source": self.chat_template_source,
            "pad_token": self.pad_token,
            "eos_token": self.eos_token,
            "bos_token": self.bos_token,
            "padding_side": self.padding_side,
            "vocab_size": self.vocab_size,
            "max_seq_length": self.max_seq_length,
            "train_on_completions_only": self.train_on_completions_only,
            "samples": [s.to_dict() for s in self.samples],
            "length_stats": self.length_stats,
            "warnings": self.warnings,
            "fingerprint": self.fingerprint,
        }


@lru_cache(maxsize=8)
def _load_tokenizer(model_ref: str, token: str | None = None, revision: str = "main") -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        model_ref,
        revision=revision,
        token=token or None,
        # HF_HOME/hub: where the job containers and the egress gate look.
        cache_dir=str(Path(settings.hf_home) / "hub"),
        trust_remote_code=False,
    )


async def load_tokenizer(model_ref: str) -> Any:
    # The token may have been entered in the UI; it is part of the cache key,
    # so gated repos are retried when the token changes.
    token = await get_hf_token()
    try:
        return await asyncio.to_thread(_load_tokenizer, model_ref, token)
    except Exception as exc:
        raise ValidationError(
            (
                f"The tokenizer could not be loaded: {model_ref}. The model may be in a gated "
                "repository, or no Hugging Face token may be set "
                "(Settings > Credentials)."
            ),
            code="tokenizer_load_failed",
            detail={"model": model_ref, "error": str(exc)[:400]},
        ) from exc


def data_text(messages: list[dict[str, str]]) -> str:
    """Text in the messages that comes FROM THE DATA ROW; the empty-content check uses it.

    The chat template produces structural tokens even without content (role
    headers, `<|im_end|>`). So the "are there loss tokens" check does NOT
    CATCH empty content; the content itself must be checked. The system
    prompt is not counted: it is fixed and does not show that text came from
    the row. It used to be counted; with a system prompt set, a dataset with
    mismatched fields got no `empty_content` warning.
    """
    return " ".join(
        (message.get("content") or "").strip()
        for message in messages
        if message.get("role") != "system"
    ).strip()


def lengths_are_uniform(lengths: list[int], *, minimum_samples: int = 6) -> bool:
    """Do all samples have the same token count?

    Not expected in natural text; it usually shows that the content never
    arrived and only the template skeleton was counted.
    """
    return len(lengths) >= minimum_samples and min(lengths) == max(lengths)


def build_messages(
    row: dict[str, Any], dataset_format: str, system_prompt: str | None
) -> list[dict[str, str]]:
    """Turns a data row into chat messages (Section 6.3)."""
    messages: list[dict[str, str]] = []
    if dataset_format == "instruction":
        # The row's own `system` field comes first (same rule as the training script).
        system = str(row.get("system") or "").strip() or system_prompt
        if system:
            messages.append({"role": "system", "content": system})
        user_content = str(row.get("instruction", "")).strip()
        extra = row.get("input")
        if extra:
            user_content = f"{user_content}\n\n{str(extra).strip()}"
        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": str(row.get("output", "")).strip()})
        return messages

    raw = row.get("messages") or row.get("conversations") or []
    for item in raw:
        if "role" in item:
            messages.append({"role": str(item["role"]), "content": str(item.get("content", ""))})
        else:
            mapping = {
                "human": "user",
                "gpt": "assistant",
                "system": "system",
                "tool": "tool",
                "function": "tool",
            }
            messages.append(
                {
                    "role": mapping.get(str(item.get("from")), "user"),
                    "content": str(item.get("value", "")),
                }
            )
    if system_prompt and not any(m["role"] == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": system_prompt})
    return messages


def _render(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool = False,
    custom_template: str | None = None,
) -> str:
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if custom_template:
        kwargs["chat_template"] = custom_template
    rendered = tokenizer.apply_chat_template(messages, **kwargs)
    return rendered if isinstance(rendered, str) else str(rendered)


def _encode(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def compute_label_mask(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    train_on_completions_only: bool,
    custom_template: str | None,
) -> tuple[list[int], list[bool], str]:
    """Returns (token_ids, loss_mask, rendered_text).

    In multi-turn conversations the tokens of EVERY assistant turn count
    toward the loss; user/system turns are masked.
    """

    full_text = _render(tokenizer, messages, custom_template=custom_template)
    full_ids = _encode(tokenizer, full_text)

    if not train_on_completions_only:
        return full_ids, [True] * len(full_ids), full_text

    mask = [False] * len(full_ids)
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prefix_text = _render(
            tokenizer,
            messages[:index],
            add_generation_prompt=True,
            custom_template=custom_template,
        )
        upto_text = _render(tokenizer, messages[: index + 1], custom_template=custom_template)
        start = len(_encode(tokenizer, prefix_text))
        end = len(_encode(tokenizer, upto_text))
        for position in range(start, min(end, len(mask))):
            mask[position] = True
    return full_ids, mask, full_text


@dataclass(slots=True)
class RenderedSample:
    """A data row as it goes into training.

    `text` is the text actually tokenized, `mask` tells whether each token
    counts toward the loss. For non-chat formats `messages` is empty; the UI
    already shows `rendered_text` and the token mask.
    """

    text: str
    token_ids: list[int]
    mask: list[bool]
    messages: list[dict[str, str]]
    content: str
    warnings: list[dict[str, Any]] = field(default_factory=list)


def _render_plain(tokenizer: Any, row: dict[str, Any], *, append_eos: bool) -> RenderedSample:
    """raw-text: continued pretraining (CPT).

    Exactly the same as `training/llm_continued_pretrain/train.py`: the `text`
    field is read, eos is appended if `append_eos`, and it is tokenized with
    `add_special_tokens=False`. The script's collator (`CausalLmCollator`)
    builds labels from the attention mask: ALL tokens, including the appended
    EOS, count toward the loss; only padding is masked. (Previously
    `DataCollatorForLanguageModeling` also masked EOS when pad = eos - S7.)
    """
    content = str(row.get("text", "") or "")
    text = content
    eos = getattr(tokenizer, "eos_token", None)
    if append_eos and eos:
        text = f"{text}{eos}"
    token_ids = _encode(tokenizer, text)
    return RenderedSample(
        text=text,
        token_ids=token_ids,
        mask=[True] * len(token_ids),
        messages=[],
        content=content,
    )


def _render_completion(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    system_prompt: str | None,
    custom_template: str | None = None,
) -> RenderedSample:
    """preference: preference optimization (ORPO/DPO/KTO).

    Exactly the same rule as `training/llm_orpo_lora/train.py`:

      - If the tokenizer (or a custom) chat template EXISTS, rows are passed
        as messages and TRL produces the prompt with
        `add_generation_prompt=True` and the completion as the part of the
        "prompt + response" render after the prompt
        (`trl.data_utils.apply_chat_template`).
      - If there is NO template, prompt and completion are plain text; the
        system text is prepended to the prompt with two newlines.

    Training used to always use plain text and the preview showed the same;
    the sampler, however, used the chat template (S5).

    The sequence shown is (prompt + chosen); the rejected response is
    tokenized separately with the same prompt mask and its token count is
    reported as a warning.
    """
    raw_prompt = str(row.get("prompt", "") or "").strip()
    system = row.get("system") or system_prompt
    raw_chosen = str(row.get("chosen", "") or "").strip()
    raw_rejected = str(row.get("rejected", "") or "").strip()
    template = custom_template or getattr(tokenizer, "chat_template", None)
    if template:
        kwargs: dict[str, Any] = {"tokenize": False}
        if custom_template:
            kwargs["chat_template"] = custom_template
        messages = [{"role": "system", "content": str(system)}] if system else []
        messages.append({"role": "user", "content": raw_prompt})
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, **kwargs)
        chosen_full = tokenizer.apply_chat_template(
            [*messages, {"role": "assistant", "content": raw_chosen}], **kwargs
        )
        rejected_full = tokenizer.apply_chat_template(
            [*messages, {"role": "assistant", "content": raw_rejected}], **kwargs
        )
        chosen = chosen_full[len(prompt) :]
        rejected = rejected_full[len(prompt) :]
    else:
        prompt = raw_prompt
        if system:
            prompt = f"{str(system).strip()}\n\n{prompt}"
        chosen = raw_chosen
        rejected = raw_rejected

    prompt_ids = _encode(tokenizer, prompt)
    chosen_ids = _encode(tokenizer, chosen)
    token_ids = [*prompt_ids, *chosen_ids]
    # The prompt is ALWAYS masked: in preference optimization the loss is
    # computed only over the completion; this is not the user's choice.
    mask = [False] * len(prompt_ids) + [True] * len(chosen_ids)

    rejected_tokens = len(_encode(tokenizer, rejected))
    warnings: list[dict[str, Any]] = [
        {
            "code": "preference_pair_preview",
            "message": (
                "Shown sequence: prompt + chosen answer. The rejected answer "
                f"({rejected_tokens} tokens) is tokenized separately with the same "
                "prompt mask. The prompt is always masked."
            ),
            # The UI builds the warning in its own language; without the number the
            # English UI showed the server's Turkish text.
            "detail": {"rejected_tokens": rejected_tokens},
        }
    ]
    if not rejected:
        warnings.append(
            {
                "code": "missing_rejected",
                "message": (
                    "The 'rejected' field of this row is empty; the preference pair is incomplete."
                ),
            }
        )

    return RenderedSample(
        text=f"{prompt}{chosen}",
        token_ids=token_ids,
        mask=mask,
        messages=[],
        # The empty check looks at the data: a templated prompt carries role headers
        # and does not look empty even if the row is empty; the system text does not
        # come from the row either.
        content=f"{raw_prompt} {raw_chosen}".strip(),
        warnings=warnings,
    )


def render_row(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    dataset_format: str,
    system_prompt: str | None,
    train_on_completions_only: bool,
    custom_template: str | None,
    append_eos: bool,
) -> RenderedSample:
    """Renders a row the way its format is processed in the training script."""
    assert_previewable(dataset_format)

    if dataset_format in PLAIN_FORMATS:
        return _render_plain(tokenizer, row, append_eos=append_eos)

    if dataset_format in COMPLETION_FORMATS:
        return _render_completion(
            tokenizer, row, system_prompt=system_prompt, custom_template=custom_template
        )

    messages = build_messages(row, dataset_format, system_prompt)
    token_ids, mask, text = compute_label_mask(
        tokenizer,
        messages,
        train_on_completions_only=train_on_completions_only,
        custom_template=custom_template,
    )
    content = data_text(messages)
    return RenderedSample(
        text=text,
        token_ids=token_ids,
        mask=mask,
        messages=messages,
        content=content,
    )


def _fingerprint(payload: dict[str, Any]) -> str:
    import json

    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# Configuration fields that determine the preview output. Approval is valid if
# the preview was produced with these fields (and the dataset version + base
# model). `max_seq_length` is left out ON PURPOSE: it only changes the cut-off
# point (the render and label mask stay the same) and sweeps try exactly this
# field; requiring a separate preview for each value would make sweeps impossible.
PREVIEW_BINDING_FIELDS = (
    "dataset_format",
    "chat_template_source",
    "custom_chat_template",
    "system_prompt",
    "train_on_completions_only",
    "pad_token",
    "eos_token",
    "padding_side",
    "append_eos",
    "packing",
)


def preview_binding(
    *,
    template_key: str,
    dataset_version_id: Any,
    base_model_id: Any,
    config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "template": template_key,
        "dataset_version_id": str(dataset_version_id) if dataset_version_id else None,
        "base_model_id": str(base_model_id) if base_model_id else None,
        "config": {name: config.get(name) for name in PREVIEW_BINDING_FIELDS if name in config},
    }


def preview_fingerprint(
    *,
    template_key: str,
    dataset_version_id: Any,
    base_model_id: Any,
    config: dict[str, Any],
) -> str:
    """Identity of the preview approval that the SERVER can verify.

    The fingerprint used to be returned only to the client; `POST /training/jobs`
    accepted any string ("bogus") as approval - the "preview required" rule
    existed only in the UI (BUG-5).

    The fingerprint is a digest of the inputs that determine the preview
    (template, dataset version, base model, render settings), signed with the
    server secret. No state is kept: when the job is created it is recomputed
    from the same inputs and compared. A client that does not know the secret
    cannot produce it; an approval obtained for another dataset or setting
    does not pass.
    """
    import hmac
    import json

    from app.core.config import settings

    canonical = json.dumps(
        preview_binding(
            template_key=template_key,
            dataset_version_id=dataset_version_id,
            base_model_id=base_model_id,
            config=config,
        ),
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    from app.core.crypto import hkdf

    # Subkey separate from the session signature; preview approval is short-lived,
    # and when the key changes the user approves the preview again.
    key = hkdf(
        settings.secret_key.get_secret_value().encode("utf-8"), b"mtp.tokenization-preview.v1"
    )
    return hmac.new(key, f"tokenization-preview:{canonical}".encode(), "sha256").hexdigest()


def assert_preview_fingerprint(
    fingerprint: str,
    *,
    template_key: str,
    dataset_version_id: Any,
    base_model_id: Any,
    config: dict[str, Any],
) -> None:
    """Whether the fingerprint comes from a preview really produced for this job."""
    import hmac

    from app.core.errors import PreconditionError

    expected = preview_fingerprint(
        template_key=template_key,
        dataset_version_id=dataset_version_id,
        base_model_id=base_model_id,
        config=config,
    )
    if not hmac.compare_digest(expected, (fingerprint or "").strip()):
        raise PreconditionError(
            (
                "The tokenization preview approval is not valid for this job: either "
                "the preview was never run, or the dataset, base model or chat "
                "template/format settings changed after it. "
                "Run the preview again and approve it."
            ),
            code="tokenization_preview_invalid",
            detail={"bound_fields": list(PREVIEW_BINDING_FIELDS)},
        )


async def build_preview(
    *,
    model_ref: str,
    rows: list[dict[str, Any]],
    dataset_format: str,
    max_seq_length: int,
    chat_template_source: str,
    custom_chat_template: str | None,
    system_prompt: str | None,
    train_on_completions_only: bool,
    pad_token: str | None,
    eos_token: str | None,
    padding_side: str,
    sample_count: int = 3,
    all_rows_for_stats: list[dict[str, Any]] | None = None,
    append_eos: bool = True,
    packing: bool = False,
) -> TokenizationPreview:
    # If the format is not classified we stop HERE: every step below has to
    # know how the format is rendered.
    assert_previewable(dataset_format)
    tokenizer = await load_tokenizer(model_ref)
    is_chat = dataset_format in CHAT_FORMATS

    template_override: str | None = None
    if chat_template_source == "custom":
        template_override = custom_chat_template

    warnings: list[dict[str, Any]] = []
    # A chat template is needed ONLY for chat formats. Continued pretraining
    # (raw-text) and preference optimization (preference) never use a template;
    # this check would needlessly reject a valid base model there.
    if is_chat and getattr(tokenizer, "chat_template", None) is None and not template_override:
        raise ValidationError(
            (
                "The selected base model has no chat template. "
                "Choose chat_template_source='custom' and enter a template."
            ),
            code="missing_chat_template",
            detail={"model": model_ref},
        )

    effective_pad = pad_token or tokenizer.pad_token or tokenizer.eos_token
    effective_eos = eos_token or tokenizer.eos_token
    if tokenizer.pad_token is None and not pad_token:
        warnings.append(
            {
                "code": "pad_token_defaulted",
                "message": (
                    f"The tokenizer has no pad_token; eos_token ('{effective_eos}') "
                    "will be used for padding."
                ),
            }
        )

    samples: list[SamplePreview] = []
    for position, row in enumerate(rows[:sample_count]):
        sample = render_row(
            tokenizer,
            row,
            dataset_format=dataset_format,
            system_prompt=system_prompt,
            train_on_completions_only=train_on_completions_only,
            custom_template=template_override,
            append_eos=append_eos,
        )
        messages, token_ids, mask, rendered = (
            sample.messages,
            sample.token_ids,
            sample.mask,
            sample.text,
        )
        truncated = len(token_ids) > max_seq_length
        visible = token_ids[: min(len(token_ids), MAX_PREVIEW_TOKENS)]
        special_ids = set(tokenizer.all_special_ids or [])
        tokens = [
            TokenView(
                index=i,
                id=int(token_id),
                text=tokenizer.decode([token_id], skip_special_tokens=False),
                in_loss=bool(mask[i]) and i < max_seq_length,
                is_special=int(token_id) in special_ids,
            )
            for i, token_id in enumerate(visible)
        ]
        sample_warnings: list[dict[str, Any]] = list(sample.warnings)
        # Message content is empty: there are rows but the expected fields were not
        # found. In this case the template still produces structural tokens (role
        # headers, `<|im_end|>`), so `loss_tokens > 0` and the "no loss at all"
        # check does NOT CATCH this error. The output looks valid, but the model
        # learns nothing except memorizing an empty answer.
        # For non-chat formats `messages` is empty; the emptiness check looks at
        # the rendered content itself.
        if not sample.content.strip():
            sample_warnings.append(
                {
                    "code": "empty_content",
                    "message": (
                        "No text could be extracted from this row; the message content is empty. "
                        "The dataset's field names may not match the selected format."
                    ),
                }
            )
        loss_tokens = sum(1 for i, flag in enumerate(mask) if flag and i < max_seq_length)
        if loss_tokens == 0:
            sample_warnings.append(
                {
                    "code": "no_loss_tokens",
                    "message": (
                        "No token of this sample enters the loss. "
                        "max_seq_length may be too short or the template may not match."
                    ),
                }
            )
        if truncated:
            sample_warnings.append(
                {
                    "code": "sample_truncated",
                    "message": (
                        f"The sample is {len(token_ids)} tokens; everything after max_seq_length "
                        f"({max_seq_length}) will be cut."
                    ),
                }
            )
        samples.append(
            SamplePreview(
                source_index=position,
                rendered_text=rendered,
                token_count=len(token_ids),
                loss_token_count=loss_tokens,
                truncated=truncated,
                tokens=tokens,
                messages=messages,
                warnings=sample_warnings,
            )
        )

    # Length distribution over the whole dataset (Section 6.3).
    stats_rows = all_rows_for_stats if all_rows_for_stats is not None else rows
    lengths: list[int] = []
    # Rows whose answer is ENTIRELY cut off at `max_seq_length`: no token is left in
    # the loss (0/0 = NaN). The training script drops them; if they are the majority it stops.
    no_loss = 0
    for row in stats_rows[:2000]:
        rendered_row = render_row(
            tokenizer,
            row,
            dataset_format=dataset_format,
            system_prompt=system_prompt,
            train_on_completions_only=train_on_completions_only,
            custom_template=template_override,
            append_eos=append_eos,
        )
        lengths.append(len(rendered_row.token_ids))
        if train_on_completions_only and is_chat and not any(rendered_row.mask[:max_seq_length]):
            no_loss += 1

    over_limit = sum(1 for n in lengths if n > max_seq_length)
    ordered = sorted(lengths)

    def _pct(p: int) -> int:
        if not ordered:
            return 0
        index = min(len(ordered) - 1, max(0, int(p / 100 * len(ordered)) - 1))
        return ordered[index]

    length_stats: dict[str, Any] = {
        "sampled_rows": len(lengths),
        "min": min(lengths) if lengths else 0,
        "max": max(lengths) if lengths else 0,
        "mean": round(sum(lengths) / len(lengths), 1) if lengths else 0,
        "p50": _pct(50),
        "p90": _pct(90),
        "p95": _pct(95),
        "p99": _pct(99),
        "over_max_seq_length_count": over_limit,
        "over_max_seq_length_ratio": round(over_limit / max(1, len(lengths)), 4),
        "no_loss_count": no_loss,
        "no_loss_ratio": round(no_loss / max(1, len(lengths)), 4),
        "histogram": _token_histogram(lengths),
    }
    if no_loss:
        warnings.append(
            {
                "code": "completions_truncated",
                "message": (
                    f"In {no_loss} of the {len(lengths)} rows examined the answer is cut off "
                    f"entirely at the max_seq_length ({max_seq_length}) limit; these "
                    "rows are dropped from training. Training does not start if the "
                    "share exceeds 50%."
                ),
                "detail": {
                    "rows": no_loss,
                    "sampled": len(lengths),
                    "ratio": round(no_loss / max(1, len(lengths)), 4),
                    "max_seq_length": max_seq_length,
                },
            }
        )
    if dataset_format in PLAIN_FORMATS:
        warnings.append(
            {
                "code": "all_tokens_in_loss",
                "message": (
                    "Continued pre-training has no chat template: ALL tokens "
                    "enter the loss and no masking is applied."
                ),
            }
        )
        if packing:
            warnings.append(
                {
                    "code": "packing_enabled",
                    "message": (
                        f"`packing` is on: during training, documents are joined and split into "
                        f"{max_seq_length}-token blocks. The lengths below are "
                        "PER DOCUMENT, not per block, so the truncation "
                        "warnings may not apply."
                    ),
                }
            )

    empty_samples = sum(
        1
        for sample in samples
        if any(warning["code"] == "empty_content" for warning in sample.warnings)
    )
    if empty_samples:
        warnings.append(
            {
                "code": "empty_content_samples",
                "message": (
                    f"{empty_samples} of the {len(samples)} shown samples have no text. "
                    "The dataset format may not match the fields the template expects."
                ),
            }
        )
    # All samples having the same token count is not expected in natural text;
    # it usually shows that the content never arrived and only the template
    # skeleton was counted.
    if lengths_are_uniform(lengths):
        warnings.append(
            {
                "code": "uniform_token_length",
                "message": (
                    f"Every sample has the same length ({length_stats['min']} tokens). "
                    "Natural text does not look like this; the content may not be coming through."
                ),
            }
        )
    if length_stats["over_max_seq_length_ratio"] > 0.1:
        warnings.append(
            {
                "code": "many_truncated_samples",
                "message": (
                    f"{length_stats['over_max_seq_length_ratio'] * 100:.1f}% of the samples exceed "
                    f"max_seq_length ({max_seq_length}) and will be truncated."
                ),
            }
        )

    preview = TokenizationPreview(
        base_model=model_ref,
        chat_template_source=chat_template_source,
        pad_token=effective_pad,
        eos_token=effective_eos,
        bos_token=getattr(tokenizer, "bos_token", None),
        padding_side=padding_side,
        vocab_size=int(getattr(tokenizer, "vocab_size", 0) or 0),
        max_seq_length=max_seq_length,
        train_on_completions_only=train_on_completions_only,
        samples=samples,
        length_stats=length_stats,
        warnings=warnings,
    )
    preview.fingerprint = _fingerprint(
        {
            "model": model_ref,
            "format": dataset_format,
            "template": chat_template_source,
            "custom": custom_chat_template,
            "system": system_prompt,
            "completions_only": train_on_completions_only,
            "max_seq": max_seq_length,
            "samples": [s.rendered_text for s in samples],
        }
    )
    return preview


def _token_histogram(lengths: list[int], bins: int = 14) -> list[dict[str, Any]]:
    if not lengths:
        return []
    low, high = min(lengths), max(lengths)
    if low == high:
        return [{"from": low, "to": high, "count": len(lengths)}]
    width = (high - low) / bins
    counts = [0] * bins
    for value in lengths:
        counts[min(bins - 1, int((value - low) / width))] += 1
    return [
        {
            "from": int(low + i * width),
            "to": int(low + (i + 1) * width),
            "count": counts[i],
        }
        for i in range(bins)
    ]
