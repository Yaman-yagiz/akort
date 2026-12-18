"""Evaluation container (`evaluation-only` template).

Produces PREDICTIONS only; scoring happens in the backend. Output:
`predictions.jsonl` (one example per line) -> MinIO.

Row schema (fields depend on the task type):
  {"id", "text"?, "y_true", "y_pred", "y_score"?, "loss"?, "duration"?,
   "processing_seconds"?, "relevance"?, <subgroup fields>}
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, "/app")

from common.data import build_messages, load_dataset_rows
from common.device import full_precision_kwarg
from common.reporter import (
    EXIT_CANCELLED,
    EXIT_ERROR,
    EXIT_SUCCESS,
    OUTPUT_DIR,
    Reporter,
    ReporterConfig,
    download_prefix,
    load_config,
    set_seed,
    upload_file,
    write_versions,
)


class EvaluationCancelled(RuntimeError):
    """The platform stopped the container (SIGTERM): remaining examples are not produced."""


def stop_if_cancelled(reporter: Reporter) -> None:
    """Before every example: stop measuring if a cancellation arrived.

    The container caught SIGTERM (`CancellationToken`) but the loops did not
    check the flag; a cancelled measurement ran to the end and exited with 0
    (live, 2026-10-09). For a model stuck in a loop, this meant holding the GPU
    until the stop grace period (`JOB_CONTAINER_STOP_GRACE_SECONDS`) ran out
    and SIGKILL arrived.
    """
    if reporter.should_stop():
        raise EvaluationCancelled(
            "Evaluation cancelled; the remaining examples were not generated."
        )


def resolve_weights(spec: dict[str, Any], reporter: Reporter, *, subdir: str) -> Path | None:
    """Download and validate the WEIGHTS to evaluate.

    This function keeps a single promise: **if the requested weights are
    missing, nothing else is measured SILENTLY.**

    The three task types used to behave in three different ways:
      - classification: `adapter_dir.exists() else spec["base_model"]`
        (if the checkpoint did not download it silently measured the BASE MODEL),
      - ASR: `spec.get("base_model") or str(adapter_dir)`
        (it ALWAYS preferred the base model),
      - LLM: if no adapter was found it silently kept the base model.

    The result really happened: training said `eval/accuracy 0.5366` while
    evaluation said `accuracy 0.0` and every prediction came out `LABEL_1` -
    i.e. an untrained head had been measured. The user thinks their training
    failed, while in fact the measurement was never done.

    Returns: the downloaded directory, or None if NO checkpoint was requested
    (the case where the base model is measured on purpose).
    """
    prefix = spec.get("checkpoint_prefix")
    if not prefix:
        # No checkpoint was requested: the base model will be measured. This
        # may be a deliberate choice (reference measurement) but it is LOGGED.
        reporter.log(
            "No checkpoint given; measuring the BASE MODEL. "
            "The results DO NOT REPRESENT the fine-tuned model."
        )
        return None

    target = OUTPUT_DIR / subdir
    downloaded = download_prefix(prefix, target)
    if not downloaded or not target.exists() or not any(target.rglob("*")):
        raise RuntimeError(
            f"Could not download the checkpoint: {prefix}. Evaluation stopped - "
            "measuring nothing is better than falling back to the base model "
            "and measuring another model."
        )
    reporter.log(f"Downloaded the checkpoint: {downloaded} files ({prefix}).")
    return target


def weights_label(directory: Path | None, base_ref: str | None) -> str:
    """The "what was measured" label written to reports."""
    if directory is None:
        return f"base:{base_ref}"
    return f"checkpoint:{directory.name}"


def load_model_and_tokenizer(spec: dict[str, Any], reporter: Reporter) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    base_ref = spec.get("base_model")
    if not base_ref:
        raise RuntimeError("No base model reference.")

    adapter_dir = resolve_weights(spec, reporter, subdir="adapter")

    config = spec.get("config") or {}
    # The platform always writes it (default: serving precision, bf16). If it is
    # missing, also serving precision: measuring with a 4-bit base does not
    # measure the served model.
    quantization = config.get("quantization", "none")
    quantization_config = None
    if quantization == "4bit-nf4":
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif quantization == "8bit":
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)

    tokenizer = AutoTokenizer.from_pretrained(base_ref, token=os.environ.get("HF_TOKEN") or None)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_ref,
        quantization_config=quantization_config,
        dtype=torch.bfloat16,
        device_map={"": 0} if torch.cuda.is_available() else None,
        token=os.environ.get("HF_TOKEN") or None,
    )
    if adapter_dir is not None:
        configs = list(adapter_dir.rglob("adapter_config.json"))
        if not configs:
            # The checkpoint downloaded but has no adapter: it may be a FULL
            # MODEL checkpoint (like llm-continued-pretrain) or a broken
            # upload. Instead of silently measuring the base model, try to
            # load the full model from there.
            if any(adapter_dir.rglob("config.json")):
                root = next(adapter_dir.rglob("config.json")).parent
                model = AutoModelForCausalLM.from_pretrained(
                    str(root),
                    quantization_config=quantization_config,
                    dtype=torch.bfloat16,
                    device_map={"": 0} if torch.cuda.is_available() else None,
                )
                reporter.log(f"Loaded the full-model checkpoint: {root}")
            else:
                raise RuntimeError(
                    "The checkpoint was downloaded but neither an adapter nor a full model "
                    "was found: "
                    f"{sorted(p.name for p in adapter_dir.rglob('*'))[:10]}"
                )
        else:
            from peft import PeftModel

            adapter_root = configs[0].parent
            model = PeftModel.from_pretrained(model, str(adapter_root))
            reporter.log(f"Loaded the LoRA adapter: {adapter_root}")
    model.eval()
    return model, tokenizer


# Task types suitable for generation-based scoring. Describes the same set as
# `EVALUABLE_TASK_TYPES` in the backend.
EVALUABLE_LLM_TASKS = frozenset({"llm-sft"})

IGNORE_INDEX = -100
# Same value as the backend's `evaluation.LOSS_SCOPE_COMPLETION`.
LOSS_SCOPE_COMPLETION = "completion"


def completion_labels(
    tokenizer: Any, messages: list[dict[str, str]]
) -> tuple[list[int], list[int]]:
    """The SAME mask as `SftDataset` (train_on_completions_only) in training.

    Tokens of assistant messages become labels; everything else (system, user,
    template) is masked with IGNORE_INDEX. Encoding is also
    `add_special_tokens=False` as in training: the template already writes the
    special tokens; adding a second BOS would change the loss.
    """

    def render(chunk: list[dict[str, str]], *, generation: bool = False) -> str:
        return tokenizer.apply_chat_template(
            chunk, tokenize=False, add_generation_prompt=generation
        )

    def encode(text: str) -> list[int]:
        return list(tokenizer(text, add_special_tokens=False)["input_ids"])

    full_ids = encode(render(messages))
    labels = [IGNORE_INDEX] * len(full_ids)
    for position, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prefix_len = len(encode(render(messages[:position], generation=True))) if position else 0
        upto_len = len(encode(render(messages[: position + 1])))
        for i in range(prefix_len, min(upto_len, len(labels))):
            labels[i] = full_ids[i]
    return full_ids, labels


def prompt_and_reference(
    messages: list[dict[str, str]],
) -> tuple[list[dict[str, str]], str]:
    """Prompt to generate from and the reference: the conversation up to the LAST
    assistant reply.

    In a multi-turn chat, earlier assistant replies stay in the prompt; the model
    generates only the last reply. ALL assistant messages used to be dropped from
    the prompt: the model saw consecutive user messages and not its own earlier
    replies (live, 2026-10-09: all of the SOC data is 2-3 turns).
    """
    last = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=None)
    if last is None:
        return list(messages), ""
    return list(messages[:last]), messages[last]["content"]


def split_reasoning(text: str) -> tuple[str, str | None]:
    """Split off the reasoning block (`<think>...</think>`) at the start of the answer.

    The template of hybrid models such as Qwen3 writes an empty block at the start
    of every assistant answer in training (`<think>\n\n</think>\n\n`); the model
    learns this and writes it when generating too. The tags are not counted as
    special tokens, so they stay in the text and ROUGE and the judge measure the
    answer together with the tags. The score goes to the answer; the raw text is
    stored separately. An unclosed block (the budget ran out while thinking)
    means no answer was produced: the answer comes back empty.
    """
    stripped = text.lstrip()
    if not stripped.startswith("<think>"):
        return text, None
    end = stripped.find("</think>")
    if end < 0:
        return "", stripped[len("<think>") :]
    return stripped[end + len("</think>") :].lstrip(), stripped[len("<think>") : end]


def evaluate_llm(
    spec: dict[str, Any], rows: list[dict[str, Any]], reporter: Reporter
) -> list[dict[str, Any]]:
    model, tokenizer = load_model_and_tokenizer(spec, reporter)
    config = spec.get("config") or {}
    dataset_format = (spec.get("dataset") or {}).get("format", "instruction")
    max_new_tokens = int(config.get("generation_max_new_tokens", 128))
    predictions: list[dict[str, Any]] = []

    for index, row in enumerate(rows):
        stop_if_cancelled(reporter)
        messages = build_messages(row, dataset_format, config.get("system_prompt"))
        prompt_messages, reference = prompt_and_reference(messages)
        prompt_text = tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )

        # Loss ONLY over the answer tokens (same as the
        # train_on_completions_only mask in training). It used to be over the
        # whole sequence including the prompt while carrying the same name as
        # eval/loss in training (live: 3.92 vs 2.94) - two incomparable numbers.
        input_ids, labels = completion_labels(tokenizer, messages)
        loss_tokens = sum(1 for label in labels[1:] if label != IGNORE_INDEX)
        loss: float | None = None
        if loss_tokens:
            with torch.no_grad():
                loss = float(
                    model(
                        input_ids=torch.tensor([input_ids], device=model.device),
                        labels=torch.tensor([labels], device=model.device),
                    ).loss
                )

        started = time.time()
        generation_inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(
                **generation_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        completion = tokenizer.decode(
            generated[0][generation_inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        answer, reasoning = split_reasoning(completion)
        record: dict[str, Any] = {
            "id": index,
            "text": prompt_text[-2000:],
            "y_true": reference,
            "y_pred": answer,
            "processing_seconds": round(time.time() - started, 4),
        }
        if reasoning is not None:
            record.update({"y_pred_raw": completion, "reasoning_chars": len(reasoning.strip())})
        if loss is not None:
            record.update(
                {"loss": loss, "loss_tokens": loss_tokens, "loss_scope": LOSS_SCOPE_COMPLETION}
            )
        predictions.append(record)
        if index % 10 == 0:
            reporter.progress(step=index, epoch=0.0, total_steps=len(rows))
            reporter.heartbeat()
    return predictions


def evaluate_llm_remote(
    spec: dict[str, Any], rows: list[dict[str, Any]], reporter: Reporter
) -> list[dict[str, Any]]:
    """Produce predictions from the OpenAI-compatible endpoint of an inference session.

    Same data, same message construction and same prediction row: comparable with
    runs measured on a local model. Generation is deterministic
    (temperature 0). Answer loss is NOT MEASURED on this path: the endpoint gives
    no logits; the row carries no `loss` and the backend produces no loss metric.
    """
    import requests

    endpoint = spec["endpoint"]
    url = f"{str(endpoint['base_url']).rstrip('/')}/v1/chat/completions"
    config = spec.get("config") or {}
    dataset_format = (spec.get("dataset") or {}).get("format", "instruction")
    max_new_tokens = int(config.get("generation_max_new_tokens", 128))
    reporter.log(
        f"Generating predictions from the session: {endpoint['model']} ({endpoint['base_url']})"
    )
    predictions: list[dict[str, Any]] = []
    with requests.Session() as http:
        for index, row in enumerate(rows):
            stop_if_cancelled(reporter)
            messages = build_messages(row, dataset_format, config.get("system_prompt"))
            prompt_messages, reference = prompt_and_reference(messages)
            started = time.time()
            response = http.post(
                url,
                json={
                    "model": endpoint["model"],
                    "messages": prompt_messages,
                    "max_tokens": max_new_tokens,
                    "temperature": 0,
                },
                timeout=600,
            )
            if response.status_code != 200:
                raise RuntimeError(
                    f"The session did not answer (HTTP {response.status_code}): "
                    f"{response.text[:300]}"
                )
            body = response.json()
            completion = str((body["choices"][0].get("message") or {}).get("content") or "")
            usage = body.get("usage") or {}
            answer, reasoning = split_reasoning(completion)
            record = {
                "id": index,
                "text": "\n".join(f"{m['role']}: {m['content']}" for m in prompt_messages)[-2000:],
                "y_true": reference,
                "y_pred": answer,
                "processing_seconds": round(time.time() - started, 4),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            }
            if reasoning is not None:
                record.update({"y_pred_raw": completion, "reasoning_chars": len(reasoning.strip())})
            predictions.append(record)
            if index % 10 == 0:
                reporter.progress(step=index, epoch=0.0, total_steps=len(rows))
                reporter.heartbeat()
    return predictions


# --- LLM-as-judge -----------------------------------------------------------


def _parse_score(text: str, low: int, high: int) -> int | None:
    """Read a single integer from the judge's answer.

    An unreadable answer DOES NOT COUNT AS ZERO: zero means "very bad", while
    what is known here is "the judge said nothing". Mixing the two silently
    drags the average down. Unreadable answers are counted separately
    (`parse_failure_rate`) because a high rate shows the judge is not useful.
    """
    import re

    match = re.search(r"-?\d+", text)
    if not match:
        return None
    value = int(match.group())
    if value < low or value > high:
        return None
    return value


def _judge_prompt(tokenizer: Any, text: str) -> str:
    """Prompt sent to the judge; thinking mode off.

    The template of hybrid models such as Qwen3 turns thinking on by default:
    the judge writes `<think>` first and the 8-token score budget runs out
    before reaching a number, so every call counts as "unreadable".
    `enable_thinking=False` writes an empty thinking block into the prompt in
    these templates; templates that do not use the variable ignore it.
    """
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def run_judge(
    spec: dict[str, Any], predictions: list[dict[str, Any]], reporter: Reporter
) -> dict[str, Any] | None:
    """Score predictions against the rubric and ALSO measure the JUDGE.

    The judge is a model; the number it produces is not assumed to measure
    anything. So three validity signals are produced alongside the scores:

      - `parse_failure_rate`: how many answers were unreadable,
      - score distribution: a judge that gives everything the same score does
        not discriminate,
      - **reference check**: the gold answer itself is scored. A good judge
        should score it higher than the model's answer; if the gap is closed,
        the score cannot be trusted.
    """
    judge = spec.get("judge")
    if not judge:
        return None

    model_ref = judge["model_ref"]
    low, high = int(judge["scale"][0]), int(judge["scale"][1])
    template = judge["prompt_template"]
    criteria = judge["rubric"]
    max_new_tokens = int(judge.get("max_new_tokens", 8))
    endpoint = judge.get("endpoint")

    reporter.stage("judging")
    reporter.log(
        f"Judge: {model_ref} | rubric: {[c['key'] for c in criteria]} | "
        f"scale: {low}-{high} | fingerprint: {judge.get('fingerprint')}"
        + (
            f" | on session: {endpoint['model']} ({judge.get('concurrency', 1)} parallel requests)"
            if endpoint
            else ""
        )
    )
    complete = (
        _session_completer(endpoint, int(judge.get("concurrency", 8)), reporter)
        if endpoint
        else _local_completer(model_ref)
    )

    def score_text(prompt: str, reference: str, answer: str, criterion: dict[str, str]) -> str:
        return template.format(
            criterion=criterion["key"],
            criterion_description=criterion["description"],
            prompt=prompt[-1500:],
            reference=reference[-1500:],
            answer=answer[-1500:],
            low=low,
            high=high,
        )

    # Scoring: all prompts are built first, then completed chunk by chunk (in
    # parallel on a session). Cancellation and heartbeat are checked between chunks.
    calls = [
        (
            index,
            criterion,
            score_text(
                str(row.get("text", "")),
                str(row.get("y_true", "")),
                str(row.get("y_pred", "")),
                criterion,
            ),
        )
        for index, row in enumerate(predictions)
        for criterion in criteria
    ]
    outputs = _complete_all(complete, [text for _, _, text in calls], max_new_tokens, reporter)
    attempted = 0
    failed = 0
    by_row: dict[int, tuple[dict[str, int], list[str]]] = {
        index: ({}, []) for index in range(len(predictions))
    }
    for (index, criterion, _), completion in zip(calls, outputs, strict=True):
        attempted += 1
        value = _parse_score(completion, low, high)
        scores, unparsed = by_row[index]
        if value is None:
            failed += 1
            unparsed.append(criterion["key"])
        else:
            scores[criterion["key"]] = value
    for index, row in enumerate(predictions):
        scores, unparsed = by_row[index]
        row["judge_scores"] = scores
        # Unreadable criteria are written EXPLICITLY: the backend computes the
        # parse failure rate per call (example x criterion) from here. With
        # only `judge_scores`, an unreadable criterion would be invisible in an
        # example that got a score from the remaining criterion.
        row["judge_unparsed"] = unparsed
        if scores:
            row["judge_score"] = round(sum(scores.values()) / len(scores), 4)

    # Reference check: the gold answer itself is scored.
    probe_limit = int(judge.get("reference_probe", 0))
    probe_rows = predictions[:probe_limit]
    probe_calls = [
        (
            position,
            score_text(
                str(row.get("text", "")), str(row.get("y_true", "")), str(row.get("y_true", "")), c
            ),
        )
        for position, row in enumerate(probe_rows)
        for c in criteria
    ]
    probe_outputs = _complete_all(
        complete, [text for _, text in probe_calls], max_new_tokens, reporter
    )
    probe_values: dict[int, list[int]] = {position: [] for position in range(len(probe_rows))}
    for (position, _), completion in zip(probe_calls, probe_outputs, strict=True):
        value = _parse_score(completion, low, high)
        if value is not None:
            probe_values[position].append(value)
    reference_scores = [sum(v) / len(v) for v in probe_values.values() if v]

    # Position swap: the same pair is asked in BOTH ORDERS.
    #
    # If the judge looks at content, it picks the same answer in both orders. If it
    # looks at position, it picks the same POSITION in both and the two replies
    # contradict. Only raw decisions are recorded here; the backend computes the
    # rates (see services/judge.summarize_position_probe). If the container wrote
    # a rate, how that rate was produced could not be checked.
    pairwise_template = judge.get("pairwise_template")
    # SEPARATE budget for the swap: models first repeat the heading and then write
    # the choice. The scoring budget (8 tokens) cut this off and the choice never
    # appeared.
    pairwise_max_new_tokens = int(judge.get("pairwise_max_new_tokens", 24))

    def compare_text(prompt: str, answer_a: str, answer_b: str, criterion: dict[str, str]) -> str:
        return pairwise_template.format(
            criterion=criterion["key"],
            criterion_description=criterion["description"],
            prompt=prompt[-1500:],
            answer_a=answer_a[-1500:],
            answer_b=answer_b[-1500:],
        )

    position_limit = int(judge.get("position_probe", 0))
    position_pairs: list[dict[str, Any]] = []
    skipped_identical = 0
    if pairwise_template and position_limit > 0 and criteria:
        reporter.log(f"Position swap: at most {position_limit} pairs, each pair in both orders.")
        # The swap runs with ONE criterion: bias is a property of the judge, not
        # of the criterion. Repeating it for every criterion multiplies the cost
        # by the number of criteria and gives the same signal.
        criterion = criteria[0]
        chosen: list[tuple[dict[str, Any], str, str, str]] = []
        for row in predictions:
            if len(chosen) >= position_limit:
                break
            model_answer = str(row.get("y_pred", "")).strip()
            gold_answer = str(row.get("y_true", "")).strip()
            if not model_answer or not gold_answer:
                continue
            if model_answer == gold_answer:
                # If both answers are the same there is no CONTENT to compare
                # and every preference necessarily comes from position. This
                # does not measure bias on real data; it is left out and its
                # count is written.
                skipped_identical += 1
                continue
            chosen.append((row, str(row.get("text", "")), model_answer, gold_answer))
        texts: list[str] = []
        for _, prompt_text, model_answer, gold_answer in chosen:
            # Answer 1 = model, answer 2 = gold; then the reverse order.
            texts.append(compare_text(prompt_text, model_answer, gold_answer, criterion))
            texts.append(compare_text(prompt_text, gold_answer, model_answer, criterion))
        raws = _complete_all(complete, texts, pairwise_max_new_tokens, reporter)
        for number, (row, _, _, _) in enumerate(chosen):
            first_raw, second_raw = raws[2 * number], raws[2 * number + 1]
            first, second = _parse_score(first_raw, 1, 2), _parse_score(second_raw, 1, 2)
            pair: dict[str, Any] = {
                "id": row.get("id"),
                "first_order": first,
                "second_order": second,
            }
            # The raw answer is stored ONLY when unreadable: for a readable
            # preference it adds no information and bloats the file. Without the
            # raw answer, the REASON for an unreadable preference cannot be found
            # (did it stay silent, or write something else).
            if first is None:
                pair["first_raw"] = first_raw[:200]
            if second is None:
                pair["second_raw"] = second_raw[:200]
            position_pairs.append(pair)
        reporter.log(
            f"Position swap finished: {len(position_pairs)} pairs, "
            f"{skipped_identical} pairs skipped because the answers were identical."
        )

    scored = [r["judge_score"] for r in predictions if "judge_score" in r]
    result: dict[str, Any] = {
        "model_ref": model_ref,
        "fingerprint": judge.get("fingerprint"),
        "scale": [low, high],
        "criteria": [c["key"] for c in criteria],
        "scored_count": len(scored),
        "parse_failure_rate": round(failed / attempted, 4) if attempted else None,
        "reference_probe_count": len(reference_scores),
        "reference_mean": (
            round(sum(reference_scores) / len(reference_scores), 4) if reference_scores else None
        ),
        "position_probe": {
            "criterion": criteria[0]["key"] if (position_pairs and criteria) else None,
            "skipped_identical": skipped_identical,
            "pairs": position_pairs,
        },
    }
    if judge.get("runtime"):
        result["runtime"] = judge["runtime"]
    reporter.log(
        f"Judge finished: {len(scored)} examples scored, "
        f"unparsed rate {result['parse_failure_rate']}"
    )
    return result


# Number of calls per chunk: cancellation and heartbeat are checked between chunks.
JUDGE_CHUNK = 32


def _complete_all(
    complete: Any, texts: list[str], max_new_tokens: int, reporter: Reporter
) -> list[str]:
    """Complete prompts in order; cancellation and heartbeat between chunks."""
    outputs: list[str] = []
    for start in range(0, len(texts), JUDGE_CHUNK):
        stop_if_cancelled(reporter)
        outputs.extend(complete(texts[start : start + JUDGE_CHUNK], max_new_tokens))
        reporter.heartbeat()
    return outputs


def _local_completer(model_ref: str) -> Any:
    """Judge in the container: transformers in bf16, one by one, no sampling."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    token = os.environ.get("HF_TOKEN") or None
    tokenizer = AutoTokenizer.from_pretrained(model_ref, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_ref,
        dtype=torch.bfloat16,
        device_map={"": 0} if torch.cuda.is_available() else None,
        token=token,
    )
    model.eval()

    def complete(texts: list[str], max_new_tokens: int) -> list[str]:
        outputs = []
        for text in texts:
            rendered = _judge_prompt(tokenizer, text)
            inputs = tokenizer(rendered, return_tensors="pt", truncation=True, max_length=3072)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    # No temperature, no sampling: the same answer gets the same score.
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            outputs.append(
                tokenizer.decode(
                    generated[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
                )
            )
        return outputs

    return complete


# Retry count of the scoring request sent to the session (transient network/engine error).
JUDGE_SESSION_RETRIES = 3


def _session_completer(endpoint: dict[str, Any], concurrency: int, reporter: Reporter) -> Any:
    """Judge on an inference session: parallel requests to the OpenAI-compatible
    endpoint, temperature 0.

    Thinking mode is requested off (`chat_template_kwargs.enable_thinking`), same as
    `_judge_prompt` on the local path: the 8-token score budget must not go to
    thinking. If an engine that does not know this field returns 400, the request
    is repeated without it. If the session does not respond, the judge does not
    silently count "unreadable"; evaluation stops.
    """
    from concurrent.futures import ThreadPoolExecutor

    import requests

    url = f"{str(endpoint['base_url']).rstrip('/')}/v1/chat/completions"
    state = {"template_kwargs": True}
    http = requests.Session()

    def one(text: str, max_new_tokens: int) -> str:
        body: dict[str, Any] = {
            "model": endpoint["model"],
            "messages": [{"role": "user", "content": text}],
            "max_tokens": max_new_tokens,
            "temperature": 0,
            "seed": 0,
        }
        last_error = ""
        for attempt in range(JUDGE_SESSION_RETRIES):
            if state["template_kwargs"]:
                body["chat_template_kwargs"] = {"enable_thinking": False}
            else:
                body.pop("chat_template_kwargs", None)
            try:
                response = http.post(url, json=body, timeout=600)
            except requests.RequestException as exc:
                last_error = str(exc)[:200]
                time.sleep(2 * (attempt + 1))
                continue
            if response.status_code == 400 and "chat_template_kwargs" in response.text:
                state["template_kwargs"] = False
                continue
            if response.status_code >= 500:
                last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                time.sleep(2 * (attempt + 1))
                continue
            if response.status_code != 200:
                raise RuntimeError(
                    f"The judge session rejected the request (HTTP {response.status_code}): "
                    f"{response.text[:300]}"
                )
            message = (response.json().get("choices") or [{}])[0].get("message") or {}
            return str(message.get("content") or "")
        raise RuntimeError(f"The judge session did not answer: {last_error}")

    pool = ThreadPoolExecutor(max_workers=max(1, concurrency))

    def complete(texts: list[str], max_new_tokens: int) -> list[str]:
        return list(pool.map(lambda text: one(text, max_new_tokens), texts))

    return complete


def encoder_max_length(configured: int, tokenizer: Any, reporter: Reporter) -> int:
    """Length limited by the encoder's position table.

    The schema limit went above 4,096 (GitHub #3); an encoder with 512 positions
    fails with an index error on a longer sequence. The cap reported by the
    tokenizer (`model_max_length`, otherwise a very large number) is used and
    logged explicitly.
    """
    limit = getattr(tokenizer, "model_max_length", None)
    if isinstance(limit, int) and 0 < limit < configured:
        reporter.log(
            f"max_seq_length {configured}; the model holds at most {limit} positions, "
            f"using {limit}."
        )
        return limit
    return configured


def evaluate_classification(
    spec: dict[str, Any], rows: list[dict[str, Any]], reporter: Reporter
) -> list[dict[str, Any]]:
    import numpy as np
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    weights = resolve_weights(spec, reporter, subdir="model")
    model_ref = str(weights) if weights is not None else spec["base_model"]
    reporter.log(f"Measured weights: {weights_label(weights, spec.get('base_model'))}")

    tokenizer = AutoTokenizer.from_pretrained(model_ref)
    # Weights stored in fp16 (deberta-v3) must not run in half precision on the CPU.
    model = AutoModelForSequenceClassification.from_pretrained(model_ref, **full_precision_kwarg())
    # The label mapping comes from the checkpoint. The base model has only
    # LABEL_0/LABEL_1; in that case every prediction is wrong and the score
    # is a fake 0.0 - this must be SAID.
    if weights is not None and set(model.config.id2label.values()) <= {"LABEL_0", "LABEL_1"}:
        reporter.log(
            "WARNING: the checkpoint has no label mapping (id2label); "
            "predictions will come out as LABEL_0/LABEL_1 and the scores will be meaningless.",
            level="WARNING",
        )
    model.eval()
    id2label = model.config.id2label

    config = spec.get("config") or {}
    subgroup_field = config.get("subgroup_field")
    batch_size = int(config.get("per_device_batch_size", 8))
    max_length = encoder_max_length(int(config.get("max_seq_length", 256)), tokenizer, reporter)
    predictions: list[dict[str, Any]] = []

    for start in range(0, len(rows), batch_size):
        stop_if_cancelled(reporter)
        chunk = rows[start : start + batch_size]
        # Latency is measured here too: classification is the most common task
        # and "quality went up, but did latency go up too" can only be answered
        # by measuring. In batched inference the time belongs to the batch; it
        # is split evenly per example.
        batch_started = time.time()
        encoded = tokenizer(
            [str(row["text"]) for row in chunk],
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(**encoded).logits
        probabilities = torch.softmax(logits, dim=-1).cpu().numpy()
        per_example = (time.time() - batch_started) / max(1, len(chunk))
        for offset, row in enumerate(chunk):
            index = int(np.argmax(probabilities[offset]))
            record = {
                "id": start + offset,
                "text": str(row["text"])[:1000],
                "y_true": str(row["label"]),
                "y_pred": str(id2label[index]),
                # `y_score` is the probability of the model's LAST class; WHICH
                # class it is is written in `y_score_label`. The backend picks
                # the positive class itself and finds its score via
                # `probability_labels`: the alphabetically last label used to
                # count as positive while the score came from the model's last
                # class - the two could be different classes.
                "y_score": float(probabilities[offset][-1]),
                "y_score_label": str(id2label[len(probabilities[offset]) - 1]),
                "probabilities": [round(float(p), 6) for p in probabilities[offset]],
                "probability_labels": [str(id2label[i]) for i in range(len(probabilities[offset]))],
                # Probability of the predicted class (for the "most confident
                # mistakes" ranking in error analysis).
                "confidence": round(float(probabilities[offset][index]), 6),
                "processing_seconds": round(per_example, 6),
            }
            if subgroup_field and subgroup_field in row:
                record[subgroup_field] = row[subgroup_field]
            predictions.append(record)
        reporter.progress(step=start, epoch=0.0, total_steps=len(rows))
    return predictions


# Whisper's decoder holds a fixed number of POSITIONS (`max_target_positions`,
# 448 for small) and generation does not start from an empty sequence: start
# tokens such as language, task and timestamp are already placed.
#
# So passing a fixed `max_new_tokens=448` ALWAYS blew up:
#   4 (start tokens) + 448 = 452 > 448 -> ValueError
# I.e. ASR evaluation with whisper had never worked.
WHISPER_DECODER_PROMPT_TOKENS = 8


def whisper_max_new_tokens(model: Any) -> int:
    """Safe generation length derived from the model's own limit."""
    limit = getattr(model.config, "max_target_positions", None) or getattr(
        model.config, "max_length", 448
    )
    return max(1, int(limit) - WHISPER_DECODER_PROMPT_TOKENS)


def whisper_generation_kwargs(row: dict[str, Any]) -> dict[str, str]:
    """Transcribe in the row's language: the <|lang|><|transcribe|> prefix from training.

    If no language is given, Whisper guesses the language itself and may take a
    path other than the prefix forced in training; the manifest's `language`
    field is required.
    """
    language = str(row.get("language") or "").strip()
    return {"language": language, "task": "transcribe"} if language else {}


def evaluate_asr(
    spec: dict[str, Any], rows: list[dict[str, Any]], reporter: Reporter
) -> list[dict[str, Any]]:
    from common.audio import TARGET_SAMPLE_RATE, audio_path_for, load_and_resample
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    adapter_dir = resolve_weights(spec, reporter, subdir="model")
    # For Whisper the checkpoint is a LoRA adapter: the base model is loaded and
    # the adapter is applied on top. But if the checkpoint was REQUESTED and did
    # not download, `resolve_weights` already stops.
    model_ref = spec.get("base_model") or (str(adapter_dir) if adapter_dir else None)
    if not model_ref:
        raise RuntimeError("Neither a base model nor a checkpoint was given.")
    reporter.log(f"Measured weights: {weights_label(adapter_dir, spec.get('base_model'))}")

    processor = AutoProcessor.from_pretrained(model_ref)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_ref, **full_precision_kwarg())
    if adapter_dir is not None and any(adapter_dir.rglob("adapter_config.json")):
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, str(next(adapter_dir.rglob("adapter_config.json")).parent)
        )
    model.eval()
    # The model used to stay on the CPU: the container took the GPU but Whisper
    # generated on the CPU (live, 2026-10-09: GPU 1%, CPU 670%, minutes for 60
    # utterances). If CUDA is present the model moves there; on Mac the behaviour
    # is unchanged (CPU).
    if torch.cuda.is_available():
        model.to("cuda")
    max_new_tokens = whisper_max_new_tokens(model)
    reporter.log(f"Generation limit: max_new_tokens={max_new_tokens}, device: {model.device}")

    predictions: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        stop_if_cancelled(reporter)
        waveform = load_and_resample(audio_path_for(str(row["audio_path"])))
        features = processor.feature_extractor(
            waveform, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt"
        ).input_features
        started = time.time()
        with torch.no_grad():
            generated = model.generate(
                features.to(model.device),
                max_new_tokens=max_new_tokens,
                **whisper_generation_kwargs(row),
            )
        text = processor.tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
        predictions.append(
            {
                "id": index,
                "y_true": str(row["text"]),
                "y_pred": text,
                "duration": float(row.get("duration", len(waveform) / TARGET_SAMPLE_RATE)),
                "processing_seconds": round(time.time() - started, 4),
                "audio_path": row["audio_path"],
            }
        )
        if index % 10 == 0:
            reporter.progress(step=index, epoch=0.0, total_steps=len(rows))
    return predictions


def select_split(splits: dict[str, list[dict[str, Any]]], split_name: str) -> list[dict[str, Any]]:
    """Rows of the requested split; STOPS if it is missing or empty.

    It used to be `splits.get(ad) or splits.get("validation") or splits["train"]`:
    a missing (`holdout`) or empty `test` split was SILENTLY replaced by
    validation, and if that was missing too, by the TRAINING data. A model
    measured on training data could be reported as a "test result" and the
    evidence row looked "complete". Measuring nothing is better than measuring
    another split.
    """
    rows = splits.get(split_name)
    if rows:
        return rows
    available = ", ".join(f"{name} ({len(values)})" for name, values in splits.items() if values)
    raise ValueError(
        f"The '{split_name}' split is missing from the dataset or empty. Available splits: "
        f"{available or 'none'}. Evaluation does not fall back to another split; set the "
        "evaluation set's metric_config.split field to an existing split."
    )


def main() -> int:
    spec = load_config()
    # Event sending is OFF: events go to the `/internal/runs/{run_id}/events`
    # endpoint and that only knows `TrainingRun`. An evaluation run is NOT a
    # TrainingRun, so every event got a 404 and printed "olay reddedildi"
    # (event rejected) lines to the logs - trying to send with nowhere to send
    # to. The worker already writes the status to the database; output is
    # collected via stdout. MLflow and artifact upload are not affected.
    reporter = Reporter(
        ReporterConfig(
            api_url="",
            artifact_prefix=f"evaluations/{spec['eval_run_id']}",
        )
    )
    reporter.stage("loading_model")

    try:
        config = spec.get("config") or {}
        set_seed(int(config.get("seed", 42)))
        write_versions({"mode": "evaluation"})

        splits = load_dataset_rows(spec)
        split_name = (spec.get("dataset") or {}).get("eval_split", "test")
        rows = select_split(splits, split_name)
        max_samples = config.get("max_samples")
        if max_samples:
            rows = rows[: int(max_samples)]
        reporter.log(f"Evaluation: {len(rows)} examples ({split_name} split).")

        reporter.stage("evaluating")
        task_type = spec.get("task_type", "llm-sft")
        # EXPLICIT dispatch. Every unknown type used to fall through to
        # `evaluate_llm`; on a dataset without a chat field this stopped with
        # `apply_chat_template([])` -> IndexError. The backend already refuses
        # to create the set via `assert_evaluable`; this second line of defence
        # is for old records and direct calls.
        if task_type == "text-classification":
            predictions = evaluate_classification(spec, rows, reporter)
        elif task_type == "asr":
            predictions = evaluate_asr(spec, rows, reporter)
        elif task_type in EVALUABLE_LLM_TASKS and spec.get("endpoint"):
            predictions = evaluate_llm_remote(spec, rows, reporter)
        elif task_type in EVALUABLE_LLM_TASKS:
            predictions = evaluate_llm(spec, rows, reporter)
        else:
            raise ValueError(
                f"No evaluation runner for task type '{task_type}'. "
                f"Runnable: text-classification, asr, "
                f"{', '.join(sorted(EVALUABLE_LLM_TASKS))}."
            )

        # The judge enriches predictions IN PLACE: it adds `judge_scores` and
        # `judge_score` to every row. Scoring happens in the backend, when the
        # predictions file is read.
        judge_summary = run_judge(spec, predictions, reporter)

        output = OUTPUT_DIR / "predictions.jsonl"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            "\n".join(json.dumps(p, ensure_ascii=False) for p in predictions) + "\n",
            encoding="utf-8",
        )
        upload_file(
            output,
            spec["predictions_key"],
            bucket=spec.get("artifact_bucket", "artifacts"),
        )
        if judge_summary is not None:
            summary_path = OUTPUT_DIR / "judge.json"
            summary_path.write_text(
                json.dumps(judge_summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            # The key comes from the platform. Deriving it here with `replace`
            # would define the path the backend reads a SECOND time elsewhere,
            # and when one changed the other would silently drift apart.
            upload_file(
                summary_path,
                spec.get(
                    "judge_metadata_key",
                    spec["predictions_key"].replace("predictions.jsonl", "judge.json"),
                ),
                bucket=spec.get("artifact_bucket", "artifacts"),
            )
        reporter.log(f"Wrote {len(predictions)} predictions.")
        reporter.stage("done")
        return EXIT_SUCCESS

    except EvaluationCancelled as exc:
        reporter.log(str(exc), level="WARNING")
        return EXIT_CANCELLED
    except Exception as exc:
        import traceback

        reporter.error("runtime", {"message": f"{type(exc).__name__}: {exc}"[:1000]})
        reporter.log(traceback.format_exc(), level="ERROR")
        return EXIT_ERROR
    finally:
        reporter.close()


if __name__ == "__main__":
    sys.exit(main())
