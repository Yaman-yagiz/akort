"""Building the LoRA adapter: from scratch or from a previous version.

SFT -> DPO is the standard step of the LLM pipeline. The platform had both
templates but they could not be chained: training could only start from a
base model in the catalog.

The two paths must NOT be mixed up:

  - `resume_from_checkpoint`: SAME template, the training STATE (optimizer,
    scheduler, step counter) is restored and the run continues where it stopped.
  - `init_from_weights`: ONLY the weights are taken, the optimizer is built
    from scratch, steps start at 0, the template may differ.

This module implements the second, and all three templates go through it.
Keeping the same contract in three places caused drift many times in this project.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from common.reporter import OUTPUT_DIR, Reporter, download_prefix

# peft's embedding layer names (peft.utils.constants.EMBEDDING_LAYER_NAMES).
EMBEDDING_LAYER_NAMES = ("embed_tokens", "lm_head")


def embedding_save_choice(model: Any, built_vocab: int | None) -> bool | str:
    """NETWORK-FREE decision for `save_pretrained(save_embedding_layers=...)`.

    peft's default `"auto"`, when the embeddings are not targeted, looks up the
    base model's `config.json` on the Hub on EVERY save (HEAD request) to find
    out whether the vocabulary was resized. Live (legal SFT): the request broke
    on two saves and was retried; on an offline install every save slows down
    with retries. The same decision is made locally: if the vocabulary grew
    after the adapter was built, embeddings are saved; if the embeddings are
    targeted (the first branch of `"auto"`) they are saved too; otherwise not.
    The platform never resizes the vocabulary; the check is there in case it
    does later.
    """
    current = getattr(getattr(model, "config", None), "vocab_size", None)
    if built_vocab is not None and current is not None and current != built_vocab:
        return True
    targets = [
        getattr(config, "target_modules", None)
        for config in (getattr(model, "peft_config", None) or {}).values()
    ]
    if any(isinstance(target, str) for target in targets):
        # A pattern (e.g. regex): peft matches it itself. The platform uses a list.
        return "auto"
    return any(name in (target or ()) for target in targets for name in EMBEDDING_LAYER_NAMES)


def pin_embedding_save(model: Any) -> Any:
    """Wrap `model.save_pretrained` with the network-free decision (Trainer calls it too)."""
    built_vocab = getattr(getattr(model, "config", None), "vocab_size", None)
    save = model.save_pretrained

    def save_pretrained(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("save_embedding_layers", embedding_save_choice(model, built_vocab))
        return save(*args, **kwargs)

    model.save_pretrained = save_pretrained
    return model


def find_adapter_dir(root: Path) -> Path | None:
    """Directory that contains `adapter_config.json`. None if not found."""
    config = next(root.rglob("adapter_config.json"), None)
    return config.parent if config else None


def build_peft_model(
    model: Any,
    spec: dict[str, Any],
    reporter: Reporter,
    *,
    lora_config: Any,
    get_peft_model: Any,
) -> Any:
    """Build the adapter: from the PREVIOUS weights if requested, otherwise from scratch.

    If previous weights are REQUESTED but cannot be downloaded it **raises**.
    Silently starting from scratch would rerun from the start a training the
    user believes is chained - the same as B1: a number that looks right
    measures the wrong thing.
    """
    prefix = spec.get("init_from_weights")
    if not prefix:
        return pin_embedding_save(get_peft_model(model, lora_config))

    from peft import PeftModel

    local = OUTPUT_DIR / "init-weights"
    downloaded = download_prefix(str(prefix), local)
    if not downloaded:
        raise RuntimeError(
            f"Could not download the initial weights: {prefix}. Training "
            "stopped - starting from scratch instead of the requested weights "
            "would rerun from the beginning a training the user believes is "
            "chained."
        )

    adapter_dir = find_adapter_dir(local)
    if adapter_dir is None:
        raise RuntimeError(
            f"No `adapter_config.json` among the {downloaded} downloaded files: "
            f"{prefix}. This checkpoint does not carry a LoRA adapter."
        )

    # Without `is_trainable=True` the adapter loads FROZEN and training learns
    # nothing: the loss seems to drop, the weights do not change.
    model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    reporter.log(
        f"Starting from the previous version's adapter: {adapter_dir.name} "
        f"({downloaded} files, {trainable:,} trainable parameters). "
        "The optimizer is built from scratch; this is not a RESUME but a new training."
    )
    return pin_embedding_save(model)
