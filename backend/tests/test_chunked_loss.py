"""Does the chunked LM loss (training/common/chunked_loss.py) match the standard loss.

Comparison (2026-10-13): with the same data and recipe, a plain TRL script's job
share was 4.2 GB and the platform script used 5.45 GB; the difference was the
default `chunked_nll` loss of TRL 1.13 (lm_head only on labelled tokens). The
patch must keep the same math: the loss, the LoRA gradients, the gradient
accumulation scaling.

The numeric check runs in the training image, on CPU, with a small random Llama
(no download); the repo's `training/common` is mounted over the image's copy.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from .conftest import requires_docker

REPO = Path(__file__).resolve().parents[2]
IMAGE = "akort/training-llm-sft-lora:1"

CHECK = r"""
import json, sys, torch
sys.path.insert(0, "/app")
from transformers import LlamaConfig, LlamaForCausalLM
from peft import LoraConfig, get_peft_model
from common import chunked_loss

torch.manual_seed(0)
def build(**extra):
    config = LlamaConfig(vocab_size=1000, hidden_size=64, intermediate_size=128,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         tie_word_embeddings=True)
    torch.manual_seed(0)
    base = LlamaForCausalLM(config)
    lora = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj", "up_proj"],
                      task_type="CAUSAL_LM", **extra)
    return get_peft_model(base, lora)

ids = torch.randint(0, 1000, (2, 600))
labels = ids.clone()
labels[:, :100] = -100              # the prompt is not in the loss; ~900 tokens = 4 chunks
labels[1, 520:] = -100              # padding
mask = torch.ones_like(ids)
mask[1, 520:] = 0

def run(model, **kw):
    model.zero_grad()
    out = model(input_ids=ids, attention_mask=mask, labels=labels, **kw)
    out.loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    return out, grads

standard = build()
ref_out, ref_grads = run(standard)
patched = build()
reason = chunked_loss.enable(patched)
out, grads = run(patched)
grad_diff = max((grads[n] - ref_grads[n]).abs().max().item() for n in ref_grads)
grad_scale = max(ref_grads[n].abs().max().item() for n in ref_grads)

# Gradient accumulation: the loss is divided by `num_items_in_batch`.
valid = int((labels[..., 1:] != -100).sum())
scaled = build(); chunked_loss.enable(scaled)
s_out, _ = run(scaled, num_items_in_batch=torch.tensor(valid * 4))

# Generation (no labels) goes to the original forward; the signature is kept.
generated = patched.generate(input_ids=ids[:1, :5], attention_mask=mask[:1, :5],
                             max_new_tokens=3, do_sample=False)

skipped = chunked_loss.enable(build(modules_to_save=["lm_head"]))
print(json.dumps({
    "reason": reason,
    "valid": valid,
    "standard_loss": ref_out.loss.item(),
    "chunked_loss": out.loss.item(),
    "logits_none": out.logits is None,
    "grad_diff": grad_diff,
    "grad_scale": grad_scale,
    "scaled_ratio": s_out.loss.item() / out.loss.item(),
    "generated": generated.shape[1],
    "skipped": skipped,
}))
"""


def _image_present() -> bool:
    result = subprocess.run(
        ["docker", "image", "inspect", IMAGE],  # noqa: S607
        capture_output=True,
        check=False,
    )
    return result.returncode == 0


@requires_docker
@pytest.mark.integration
@pytest.mark.skipif(not _image_present(), reason=f"{IMAGE} not present locally")
def test_the_chunked_loss_matches_the_standard_loss_and_gradients(tmp_path: Path) -> None:
    script = tmp_path / "check.py"
    script.write_text(CHECK)
    result = subprocess.run(
        [  # noqa: S607
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--memory",
            "2g",
            "--memory-swap",
            "2g",
            "-v",
            f"{REPO / 'training' / 'common'}:/app/common:ro",
            "-v",
            f"{script}:/check.py:ro",
            "--entrypoint",
            "python3",
            IMAGE,
            "/check.py",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    found = json.loads(result.stdout.strip().splitlines()[-1])
    assert found["reason"] is None
    assert found["valid"] > 3 * 256, "more than one chunk must be tested"
    assert found["logits_none"] is True
    assert found["chunked_loss"] == pytest.approx(found["standard_loss"], rel=1e-5)
    assert found["grad_diff"] <= 1e-5 * found["grad_scale"] + 1e-7, found
    # Total / (4 x valid tokens): a quarter of the standard loss.
    assert found["scaled_ratio"] == pytest.approx(0.25, rel=1e-5)
    assert found["generated"] == 8
    assert found["skipped"] == "lm_head is trained with an adapter"
