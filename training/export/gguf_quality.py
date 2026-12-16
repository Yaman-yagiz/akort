"""GGUF kalite olcumu: llama.cpp araclarinin komutlari ve ciktilarinin okunmasi.

Her quantization, ayni degerlendirme metninde BF16 (ya da F16) referansla
karsilastirilir (`llama-perplexity --kl-divergence`):

- KLD: quantize modelin token olasiliklarinin referanstan ne kadar saptigi
  (ortalama, medyan, %99 ve %99,9 dilimleri). Perplexity'den daha hassastir:
  iki model ayni perplexity'yi tutturup farkli tokenlara olasilik verebilir.
- Ayni token orani (`Same top p`): iki modelin en olasi tokeni ayni secme yuzdesi.
- Perplexity ve referansa orani.

Bu modul yalnizca komut kurar ve metin okur; calistirma `gguf_export`tadir.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

# llama-perplexity'nin KL ozetindeki satirlar (perplexity.cpp, kl_divergence).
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
    """`--kl-divergence` ciktisindaki ozet degerleri (bulunamayan anahtar yazilmaz)."""
    found: dict[str, float] = {}
    for key, pattern in _KLD_PATTERNS.items():
        match = re.search(pattern, output)
        if match:
            found[key] = float(match.group(1))
    return found


def parse_final_ppl(output: str) -> float | None:
    """Referans kosusunun perplexity'si (`Final estimate: PPL = ...`)."""
    matches = _FINAL_PPL.findall(output)
    return float(matches[-1]) if matches else None


def imatrix_command(
    binary: Path, model: Path, text: Path, output: Path, *, chunks: int, context: int, threads: int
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
) -> list[str]:
    """Referans modelin olasiliklarini kaydeder (sonraki karsilastirmalarin tabani)."""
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
    ]


def kld_command(
    binary: Path, model: Path, logits: Path, *, chunks: int, context: int, threads: int
) -> list[str]:
    """Quantize modeli kaydedilen referans olasiliklariyla karsilastirir."""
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
    ]


def quality_report(
    *,
    reference: dict[str, Any],
    rows: dict[str, dict[str, Any]],
    evaluation: dict[str, Any] | None,
    imatrix: dict[str, Any] | None,
) -> dict[str, Any]:
    """Export sonucuna (ExportJob.quality_json) yazilan ozet."""
    return {
        "reference": reference,
        "evaluation": evaluation,
        "imatrix": imatrix,
        "quantizations": rows,
    }
