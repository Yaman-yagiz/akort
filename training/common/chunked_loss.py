"""Chunked language-model loss: `lm_head` runs only on the tokens that enter the loss.

The standard path (`ForCausalLMLoss`) builds the `[token, vocab]` logit tensor for
the WHOLE sequence and upcasts it to fp32. With Qwen2.5's 151,936-token vocabulary
and 1,024 tokens this alone is ~620 MB; backprop adds its gradient and
intermediate copies. In SFT the prompt tokens do not enter the loss
(`labels == -100`): in the Turkish Dolly benchmark only 18% of tokens were labelled.

Benchmark (2026-10-13, RTX 4060, Qwen2.5-1.5B bf16 LoRA, same data and recipe):
the plain TRL script's share of work was 4.2 GB, the platform script 5.45 GB. The
difference was TRL 1.13's default `chunked_nll` loss. This module applies the same
math (TRL, Apache-2.0, `trl/trainer/sft_trainer.py` design):

1. The backbone (`base_model`) produces the last hidden states; `lm_head` is not called.
2. Labelled positions are gathered to the front and split into `CHUNK_TOKENS` chunks.
3. Each chunk's logits live only in its own forward/backward step
   (gradient checkpointing); peak logit memory is `CHUNK_TOKENS x vocab`.
4. The loss sum is divided by the Trainer's `num_items_in_batch`: with gradient
   accumulation it matches the standard loss.

Calls without labels (generation, sampling, instruction probe) go to the original
forward. If `lm_head` is wrapped by an adapter (`lm_head` in the target modules,
embeddings in `modules_to_save`) the patch is NOT applied: reading the weight
directly would skip the adapter's contribution.
"""

from __future__ import annotations

import functools
import types
from typing import Any

import torch
import torch.utils.checkpoint
from torch.nn import functional

# Tokens per chunk: peak logit memory is linear in this (256 x 152k x 4 B ~ 155 MB).
CHUNK_TOKENS = 256
IGNORE_INDEX = -100
NAME = "chunked_nll"


def _chunk_loss(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    labels: torch.Tensor,
    logit_scale: float,
    softcap: float | None,
) -> torch.Tensor:
    # Projection in the compute dtype, softmax in fp32 (like lm_head and ForCausalLMLoss).
    logits = (hidden @ weight.to(hidden.dtype).t()).float()
    if bias is not None:
        logits = logits + bias.float()
    if logit_scale != 1.0:
        logits = logits * logit_scale
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    return functional.cross_entropy(logits, labels, ignore_index=IGNORE_INDEX, reduction="sum")


def chunked_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    num_items_in_batch: torch.Tensor | int | None = None,
    chunk_tokens: int = CHUNK_TOKENS,
    logit_scale: float = 1.0,
    softcap: float | None = None,
) -> torch.Tensor:
    """Next-token loss from `(B, S, H)` hidden states and `(B, S)` labels."""
    hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.size(-1))
    targets = labels[..., 1:].reshape(-1).to(hidden.device)
    valid = targets != IGNORE_INDEX
    count = int(valid.sum())
    # At least one chunk runs: even in a fully masked batch the loss must reach
    # every trained parameter (with zero gradient).
    keep = valid.nonzero(as_tuple=True)[0] if count else torch.arange(1, device=hidden.device)
    hidden = hidden.index_select(0, keep)
    targets = targets.index_select(0, keep)
    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, max(1, hidden.size(0)), chunk_tokens):
        total = total + torch.utils.checkpoint.checkpoint(
            _chunk_loss,
            hidden[start : start + chunk_tokens],
            weight,
            bias,
            targets[start : start + chunk_tokens],
            logit_scale,
            softcap,
            use_reentrant=False,
        )
    if num_items_in_batch is None:
        return total / max(1, count)
    if isinstance(num_items_in_batch, torch.Tensor):
        num_items_in_batch = num_items_in_batch.to(total.device)
    return total / num_items_in_batch


def _adapted(module: Any) -> bool:
    """Whether `lm_head` is a PEFT layer or a `modules_to_save` copy."""
    try:
        from peft.tuners.tuners_utils import BaseTunerLayer
        from peft.utils.other import ModulesToSaveWrapper
    except ImportError:  # pragma: no cover - peft is in every LLM image
        return False
    return isinstance(module, BaseTunerLayer | ModulesToSaveWrapper)


def enable(model: Any) -> str | None:
    """Wrap the model's forward with the chunked loss; return the reason if it cannot.

    On a PEFT model the inner causal model is patched: the LoRA layers are in
    the module tree, so it works even though `PeftModel.forward` is skipped.
    """
    target = model.get_base_model() if hasattr(model, "get_base_model") else model
    config = getattr(target, "config", None)
    lm_head = target.get_output_embeddings() if hasattr(target, "get_output_embeddings") else None
    backbone = getattr(target, "base_model", None)
    if config is None or lm_head is None or backbone is None or backbone is target:
        return "architecture not supported (body or lm_head not found)"
    if _adapted(lm_head):
        return "lm_head is trained with an adapter"
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    if getattr(text_config, "output_router_logits", False):
        return "the MoE auxiliary (router) loss is not computed on this path"
    softcap = getattr(text_config, "final_logit_softcapping", None)
    logit_scale = getattr(text_config, "logit_scale", None)
    logit_scale = 1.0 if logit_scale is None else float(logit_scale)
    original = target.forward

    # The original signature is kept: `generate` checks its inputs against forward's
    # signature. The unbound function's signature is wrapped, not the bound method's,
    # so `MethodType` drops the first parameter (`self`) from the right place.
    @functools.wraps(getattr(original, "__func__", original))
    def forward(
        self: Any,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        num_items_in_batch: torch.Tensor | int | None = None,
        **kwargs: Any,
    ) -> Any:
        if labels is None:
            return original(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        from transformers.modeling_outputs import CausalLMOutputWithPast

        kwargs.pop("use_cache", None)
        kwargs.pop("logits_to_keep", None)
        outputs = backbone(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False, **kwargs
        )
        loss = chunked_cross_entropy(
            outputs.last_hidden_state,
            lm_head.weight,
            labels,
            bias=lm_head.bias,
            num_items_in_batch=num_items_in_batch,
            logit_scale=logit_scale,
            softcap=softcap,
        )
        return CausalLMOutputWithPast(loss=loss, logits=None)

    target.forward = types.MethodType(forward, target)
    return None


def apply(model: Any, reporter: Any) -> str:
    """Try `enable`, log the outcome and return the name of the loss in use."""
    reason = enable(model)
    if reason is None:
        reporter.log(
            f"Loss: chunked ({NAME}); lm_head only on labeled tokens, "
            f"in chunks of {CHUNK_TOKENS} tokens"
        )
        return NAME
    reporter.log(f"Loss: standard (nll); chunked loss not applied: {reason}")
    return "nll"
