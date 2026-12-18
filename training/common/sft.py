"""SFT example: chat template, label mask and filtering of unlearnable examples.

Does not depend on torch; the training script (`llm_sft_lora/train.py`) uses it
inside a `torch.utils.data.Dataset`, backend tests probe it directly.

Unlearnable example: with `train_on_completions_only` on, the prompt fills
`max_seq_length` and no token of the answer is left. That example's loss is
0/0 = NaN; with batch 1 a single such example makes the gradient NaN and
permanently corrupts the LoRA weights. Live: in the legal dataset the prompt
carried long statute text, 81% of examples had no answer left; the loss was NaN
from the first steps and showed as 0.0 in the UI. These examples are now NEVER
added to the dataset.
"""

from __future__ import annotations

import random
from typing import Any

from common.data import build_messages

IGNORE_INDEX = -100
# The mix row's own format (may differ from the domain data: messages).
MIX_FORMAT_KEY = "__mix_format__"
# A training split above this ratio of unlearnable examples is not trained: in
# practice no data is left to learn, it is a config error (e.g. a too-long prompt).
MAX_UNLEARNABLE_RATIO = 0.5


def _render(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    generation: bool,
    chat_template: str | None,
) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": generation}
    if chat_template:
        kwargs["chat_template"] = chat_template
    return str(tokenizer.apply_chat_template(messages, **kwargs))


def _encode(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def encode_example(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    dataset_format: str,
    max_seq_length: int,
    system_prompt: str | None,
    train_on_completions_only: bool,
    chat_template: str | None,
) -> dict[str, list[int]]:
    """input_ids / attention_mask / labels; anything past `max_seq_length` is cut."""
    messages = build_messages(row, dataset_format, system_prompt)
    full_ids = _encode(
        tokenizer, _render(tokenizer, messages, generation=False, chat_template=chat_template)
    )
    if train_on_completions_only:
        labels = [IGNORE_INDEX] * len(full_ids)
        for position, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            prefix = _render(
                tokenizer, messages[:position], generation=True, chat_template=chat_template
            )
            upto = _render(
                tokenizer, messages[: position + 1], generation=False, chat_template=chat_template
            )
            prefix_len = len(_encode(tokenizer, prefix))
            upto_len = len(_encode(tokenizer, upto))
            for i in range(prefix_len, min(upto_len, len(labels))):
                labels[i] = full_ids[i]
    else:
        labels = list(full_ids)
    input_ids = full_ids[:max_seq_length]
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels[:max_seq_length],
    }


def is_learnable(example: dict[str, list[int]]) -> bool:
    """Whether at least one token enters the loss."""
    return any(label != IGNORE_INDEX for label in example["labels"])


def unlearnable_message(name: str, dropped: int, total: int, max_seq_length: int) -> str:
    return (
        f"In {dropped}/{total} {name} examples the prompt fills the max_seq_length "
        f"({max_seq_length}) limit and no answer token is left; these examples were removed."
    )


def unlearnable_failure(dropped: int, total: int, max_seq_length: int) -> str | None:
    """Error text that stops training when most of the training split is unlearnable."""
    if not total or dropped / total <= MAX_UNLEARNABLE_RATIO:
        return None
    return (
        f"In {dropped}/{total} training examples the answer is cut off entirely at the "
        f"max_seq_length ({max_seq_length}) limit; no token is left to learn from these "
        "examples. Increase max_seq_length or remove the field that lengthens the prompt "
        "(e.g. input) from the dataset."
    )


# --- Instruction guard mix ---------------------------------------------------------


def mix_count(domain_rows: int, ratio: float, available: int) -> int:
    """How many general examples: enough for a `ratio` general share (capped by available)."""
    if domain_rows <= 0 or ratio <= 0 or available <= 0:
        return 0
    wanted = round(domain_rows * ratio / (1 - ratio))
    return max(0, min(wanted, available))


def mix_rows(
    domain: list[dict[str, Any]],
    general: list[dict[str, Any]],
    *,
    ratio: float,
    seed: int,
    general_format: str,
) -> tuple[list[dict[str, Any]], int]:
    """Mix general instruction examples into the domain data; (mixed set, added count).

    Why: a model trained for many epochs on a single pattern (Turkish legal
    question -> Turkish answer) lost instruction following (catastrophic forgetting).
    Sampling and shuffling use a fixed seed: same input, same set.
    """
    count = mix_count(len(domain), ratio, len(general))
    if count == 0:
        return list(domain), 0
    rng = random.Random(seed)
    picked = [{**row, MIX_FORMAT_KEY: general_format} for row in rng.sample(general, count)]
    combined = [*domain, *picked]
    rng.shuffle(combined)
    return combined, count


def row_options(row: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
    """Encoding options for a row: a mix row uses its own format and system prompt.

    The template's system prompt is for the domain data; writing it over a
    general example would lose the diversity being taught (different system prompts).
    """
    mixed_format = row.get(MIX_FORMAT_KEY)
    if not mixed_format:
        return options
    return {**options, "dataset_format": str(mixed_format), "system_prompt": None}
