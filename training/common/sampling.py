"""Periodic generation sampling (Section 7.3c).

This code used to live in `llm_sft_lora/train.py`. The `llm-orpo-lora` template
DECLARES `supports_generation_samples=True`, but it had neither a
`sample_prompts` field in its config nor sampling code in its script: the
"Generation samples" tab was PERMANENTLY empty for that template. A feature
that is promised but not delivered is worse than one that does not exist - the
user expects it and thinks the gap is their own mistake.

Instead of copying the code it was moved to a shared module: keeping the same
contract in two places caused drift many times in this project.
"""

from __future__ import annotations

import contextlib
import json
from typing import Any

import torch

from common import training_backend
from common.reporter import OUTPUT_DIR, Reporter, upload_file


def capture_rng_state() -> dict[str, Any]:
    """Save the random state before generation (see `sample`)."""
    states: dict[str, Any] = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    mps = getattr(torch, "mps", None)
    if mps is not None and torch.backends.mps.is_available():
        with contextlib.suppress(Exception):
            states["mps"] = mps.get_rng_state()
    return states


def restore_rng_state(states: dict[str, Any]) -> None:
    torch.set_rng_state(states["cpu"])
    if "cuda" in states:
        torch.cuda.set_rng_state_all(states["cuda"])
    if "mps" in states:
        with contextlib.suppress(Exception):
            torch.mps.set_rng_state(states["mps"])


def build_sampler(reporter: Reporter, config: dict[str, Any], artifact_prefix: str) -> Any:
    """Periodic generation sampling (Section 7.3c)."""
    prompts = list(config.get("sample_prompts") or [])
    max_new_tokens = int(config.get("sample_max_new_tokens", 128))
    temperature = float(config.get("sample_temperature", 0.7))
    system_prompt = config.get("system_prompt")

    def sample(step: int, model: Any, tokenizer: Any) -> None:
        if model is None or tokenizer is None or not prompts:
            return
        model.eval()
        records: list[dict[str, Any]] = []
        # Sampling must NOT CONSUME the RNG stream. Generation with
        # `do_sample=True` draws random numbers; if the state is not restored,
        # the dropout draws of later steps shift and two runs with the same seed
        # give different losses. The platform promises "same seed, same result"
        # (repro bundle, run.seed); a measuring tool must not break that promise.
        rng_states = capture_rng_state()
        # An Unsloth model is switched to inference mode before generation, then back.
        with torch.no_grad(), training_backend.generation(model):
            for prompt in prompts:
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = tokenizer(text, return_tensors="pt").to(model.device)
                generated = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0,
                    temperature=max(temperature, 1e-5),
                    pad_token_id=tokenizer.pad_token_id,
                )
                completion = tokenizer.decode(
                    generated[0][inputs["input_ids"].shape[1] :],
                    skip_special_tokens=True,
                )
                records.append({"step": step, "prompt": prompt, "output": completion})
        restore_rng_state(rng_states)
        model.train()

        local = OUTPUT_DIR / "samples" / f"step-{step}.jsonl"
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )
        key = f"{artifact_prefix}/samples/step-{step}.jsonl"
        upload_file(local, key)
        reporter.sample_generation(
            step=step,
            artifact_key=key,
            count=len(records),
            size_bytes=local.stat().st_size,
        )

    return sample
