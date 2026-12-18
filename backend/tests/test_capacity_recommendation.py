"""What trade-off the recommended configuration makes.

The real complaint surfaced when the DGX Spark profile was added: on a machine
with 96 GB of usable memory, 4-bit quantization was recommended and 7.9% of
the memory was used. Quantization is not free - it costs quality - and it was
not needed there.

Cause: quantization was the OUTER loop of the search and `4bit-nf4` was at the
head of the list, so the first option that fit was always 4-bit. It went
unnoticed on the 8 GB reference machine because there is no other option there.
"""

from __future__ import annotations

import pytest
from app.services.capacity import (
    SEARCH_SEQ_LENGTHS,
    ModelShape,
    find_feasible_training_config,
)
from app.services.hardware import get_profile

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

MISTRAL_7B = ModelShape(7_250_000_000, 4096, 32, 32768, 32, 8, 32768)
QWEN_05B = ModelShape(494_000_000, 896, 24, 151936, 14, 2, 32768)
QWEN_15B = ModelShape(1_540_000_000, 1536, 28, 151936, 12, 2, 32768)
QWEN_3B = ModelShape(3_090_000_000, 2048, 36, 151936, 16, 2, 32768)


def _recommend(profile_key: str, shape: ModelShape) -> dict:
    config = find_feasible_training_config(
        profile=get_profile(profile_key),
        shape=shape,
        target_modules=TARGET_MODULES,
    )
    assert config is not None, f"{profile_key}: konfigurasyon bulunamadi"
    return config


def _fits_at(profile_key: str, shape: ModelShape, seq_len: int) -> bool:
    """Does it fit COMFORTABLY (green) in this context with any quantization/batch.

    The recommender searches the green zone first; a borderline (yellow) option
    is returned only if there is no green one, and with the `tight` flag.
    """
    config = find_feasible_training_config(
        profile=get_profile(profile_key),
        shape=shape,
        target_modules=TARGET_MODULES,
        min_seq_length=seq_len,
    )
    return config is not None and config["max_seq_length"] >= seq_len and config["zone"] == "green"


@pytest.mark.parametrize("profile_key", ["dgx-spark-gb10-128gb", "h100-80gb", "rtx-4090-24gb"])
def test_large_memory_does_not_quantize_needlessly(profile_key: str) -> None:
    """Quality is not sacrificed while there is room."""
    config = _recommend(profile_key, MISTRAL_7B)
    assert config["quantization"] == "none-bf16", config


def test_small_card_still_quantizes_when_it_must() -> None:
    """The fix must NOT BREAK the 8 GB reference machine.

    A 7B model does not fit in 7.7 GB at bf16; 4-bit is the right answer there.
    The context is the LONGEST candidate that fits: the next one up does not fit
    by the estimate. (2048 used to be expected here; the catalog's RTX 4060
    measurement shows 7600 MB at 512 tokens for a 4-bit 7B, so 2048 is not
    realistic on this card.)
    """
    config = _recommend("rtx-4060-8gb", MISTRAL_7B)
    assert config["quantization"] == "4bit-nf4", config
    longer = [s for s in SEARCH_SEQ_LENGTHS if s > config["max_seq_length"]]
    if longer:
        assert _fits_at("rtx-4060-8gb", MISTRAL_7B, min(longer)) is False, config


def test_small_card_uses_bf16_for_a_small_model() -> None:
    """Even at 8 GB, quantization is not needed if it fits."""
    config = _recommend("rtx-4060-8gb", QWEN_05B)
    assert config["quantization"] == "none-bf16", config


def test_context_is_preferred_over_quantization_quality() -> None:
    """The context is searched in the OUTER loop: a short context breaks the task,
    while quantization only lowers quality somewhat.

    A 3B (152k vocabulary) fits at bf16 in 8 GB only with a very short context; the
    right answer is 2048 with 4-bit/8-bit. 4096 does not fit on this card.
    """
    config = _recommend("rtx-4060-8gb", QWEN_3B)
    assert config["max_seq_length"] == 2048, config
    assert config["quantization"] in {"8bit", "4bit-nf4"}, config
    assert _fits_at("rtx-4060-8gb", QWEN_3B, 4096) is False


def test_a_small_llm_needs_no_quantization_with_the_chunked_loss() -> None:
    """With the chunked loss (training/common/chunked_loss.py) the logit tensor is
    one chunk in size: a 1.5B fits in 8 GB at bf16 with 2048 tokens, batch 2.

    Measured (2026-10-13, RTX 4060, full-length 2048 x 2 SFT): the job's share
    was 4.848 MB, the estimate 5.779 MB. With the old loss (full logits, fp32)
    the logits alone of the same setting were 7.5 GB; the recommendation dropped
    to 8-bit at 1024.
    """
    config = _recommend("rtx-4060-8gb", QWEN_15B)
    assert config["quantization"] == "none-bf16", config
    assert config["max_seq_length"] == 2048, config


def test_recommendation_fits_the_budget() -> None:
    """The recommended configuration must really fit."""
    for profile_key in ("rtx-4060-8gb", "dgx-spark-gb10-128gb"):
        profile = get_profile(profile_key)
        config = _recommend(profile_key, MISTRAL_7B)
        assert config["estimated_vram_mb"] <= profile.usable_memory_mb, (
            f"{profile_key}: {config['estimated_vram_mb']} > {profile.usable_memory_mb}"
        )


def test_gb10_profile_is_unified_memory_on_cuda() -> None:
    """GB10 is a new combination: CUDA backend + unified memory.

    Until now unified memory existed only on the Apple (MPS) side.
    """
    profile = get_profile("dgx-spark-gb10-128gb")
    assert profile.backend == "cuda"
    assert profile.unified_memory is True
    assert profile.usable_memory_mb < profile.accelerator_memory_mb
    # Unmeasured assumptions and the arm64 restriction must be carried as NOTES.
    assert any("aarch64" in note.text for note in profile.notes)
