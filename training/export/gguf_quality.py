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


# The reference file keeps each position's log-probabilities only down to 16 below the
# most likely token (llama-perplexity's `log_softmax`: `min_logit = max(min_logit,
# max_logit - 16)`); a less likely token is stored at that floor. On text where the
# actual next token is often that unlikely (raw text for an instruction-tuned model, a
# language the model hardly knows), the perplexity recomputed from the file
# (`ppl_base`) falls below the reference pass's own, and llama.cpp's `ppl_ratio`,
# measured against it, overstates the loss. Live: Gemma 4 12B on raw Turkish text,
# reference pass 127.7 and 106.3 from the file (-17 %); BİLGE 27B on translation text,
# 6.071 and 6.061 (-0.2 %).
REFERENCE_PPL_TOLERANCE = 0.05


def reference_check(
    reference_ppl: float | None, rows: dict[str, dict[str, Any]]
) -> dict[str, Any] | None:
    """Does the saved reference reproduce the reference pass's perplexity on this text?

    None when there is nothing to compare (no evaluation, or no measured type).
    """
    stored = [
        float(row["ppl_base"])
        for row in rows.values()
        if isinstance(row.get("ppl_base"), int | float)
    ]
    if not reference_ppl or not stored:
        return None
    # Every type is compared with the same file, so the values are the same.
    stored_ppl = sum(stored) / len(stored)
    gap = stored_ppl / reference_ppl - 1
    return {
        "ppl": reference_ppl,
        "stored_ppl": round(stored_ppl, 4),
        "gap": round(gap, 4),
        "consistent": abs(gap) <= REFERENCE_PPL_TOLERANCE,
    }


def quality_report(
    *,
    reference: dict[str, Any],
    rows: dict[str, dict[str, Any]],
    evaluation: dict[str, Any] | None,
    imatrix: dict[str, Any] | None,
    comparisons: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The summary written to the export result (ExportJob.quality_json).

    Each measured type, and each other GGUF file compared on the same text
    (`comparisons`), also gets its perplexity ratio to the reference pass
    (`ppl_ratio_reference`), which the stored floor cannot distort.
    """
    reference_ppl = reference.get("ppl")

    def with_ratio(row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        if reference_ppl and isinstance(row.get("ppl"), int | float):
            out["ppl_ratio_reference"] = round(row["ppl"] / reference_ppl, 6)
        return out

    measured = {name: with_ratio(row) for name, row in rows.items()}
    report: dict[str, Any] = {
        "reference": reference,
        "evaluation": evaluation,
        "imatrix": imatrix,
        "quantizations": measured,
    }
    if comparisons:
        report["comparisons"] = {name: with_ratio(row) for name, row in comparisons.items()}
    check = reference_check(reference_ppl, measured)
    if check is not None:
        report["reference_check"] = check
    return report
