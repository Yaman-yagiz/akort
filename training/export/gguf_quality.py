"""GGUF quality measurement: llama.cpp tool commands and parsing their output.

Every quantization is compared with a BF16 (or F16) reference on the same
evaluation text (`llama-perplexity --kl-divergence`):

- KLD: how far the quantized model's token probabilities deviate from the
  reference (mean, median, 99% and 99.9% percentiles). More sensitive than
  perplexity: two models can hit the same perplexity yet give probability to
  different tokens.
- Same-token rate (`Same top p`): the percentage of positions where both models
  pick the same most likely token.
- Perplexity and its ratio to the reference.

This module only builds commands and parses text; running them is in `gguf_export`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

# Lines of llama-perplexity's KL summary (perplexity.cpp, kl_divergence).
_KLD_PATTERNS: dict[str, str] = {
    "ppl": r"Mean PPL\(Q\)\s*:\s*([0-9.]+)",
    "ppl_base": r"Mean PPL\(base\)\s*:\s*([0-9.]+)",
    "ppl_ratio": r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*([0-9.]+)",
    "kld_mean": r"Mean\s+KLD:\s*([0-9.eE+-]+)",
    "kld_max": r"Maximum KLD:\s*([0-9.eE+-]+)",
    "kld_p999": r"99\.9%\s+KLD:\s*([0-9.eE+-]+)",
    "kld_p99": r"99\.0%\s+KLD:\s*([0-9.eE+-]+)",
    "kld_median": r"Median\s+KLD:\s*([0-9.eE+-]+)",
    "same_top_p": r"Same top p:\s*([0-9.]+)",
    "rms_dp": r"RMS \u0394p\s*:\s*([0-9.]+)",
}
_FINAL_PPL = re.compile(r"Final estimate: PPL = ([0-9.]+)")


def parse_kld(output: str) -> dict[str, float]:
    """Summary values from the `--kl-divergence` output (a key not found is left out)."""
    found: dict[str, float] = {}
    for key, pattern in _KLD_PATTERNS.items():
        match = re.search(pattern, output)
        if match:
            found[key] = float(match.group(1))
    return found


def parse_final_ppl(output: str) -> float | None:
    """Perplexity of the reference pass (`Final estimate: PPL = ...`)."""
    matches = _FINAL_PPL.findall(output)
    return float(matches[-1]) if matches else None


def _repack_args(no_repack: bool) -> list[str]:
    return ["--no-repack"] if no_repack else []


def imatrix_command(
    binary: Path,
    model: Path,
    text: Path,
    output: Path,
    *,
    chunks: int,
    context: int,
    threads: int,
    no_repack: bool = False,
) -> list[str]:
    return [
        str(binary),
        "-m",
        str(model),
        "-f",
        str(text),
        "-o",
        str(output),
        "--chunks",
        str(chunks),
        "-c",
        str(context),
        "-t",
        str(threads),
        *_repack_args(no_repack),
    ]


def reference_command(
    binary: Path,
    model: Path,
    text: Path,
    logits: Path,
    *,
    chunks: int,
    context: int,
    threads: int,
    no_repack: bool = False,
) -> list[str]:
    """Saves the reference model's probabilities (the baseline of later comparisons)."""
    return [
        str(binary),
        "-m",
        str(model),
        "-f",
        str(text),
        "--kl-divergence-base",
        str(logits),
        "--chunks",
        str(chunks),
        "-c",
        str(context),
        "-t",
        str(threads),
        *_repack_args(no_repack),
    ]


def kld_command(
    binary: Path,
    model: Path,
    logits: Path,
    *,
    chunks: int,
    context: int,
    threads: int,
    no_repack: bool = False,
) -> list[str]:
    """Compares a quantized model with the saved reference probabilities."""
    return [
        str(binary),
        "-m",
        str(model),
        "--kl-divergence-base",
        str(logits),
        "--kl-divergence",
        "--chunks",
        str(chunks),
        "-c",
        str(context),
        "-t",
        str(threads),
        *_repack_args(no_repack),
    ]


def quality_report(
    *,
    reference: dict[str, Any],
    rows: dict[str, dict[str, Any]],
    evaluation: dict[str, Any] | None,
    imatrix: dict[str, Any] | None,
) -> dict[str, Any]:
    """The summary written to the export result (ExportJob.quality_json)."""
    return {
        "reference": reference,
        "evaluation": evaluation,
        "imatrix": imatrix,
        "quantizations": rows,
    }
