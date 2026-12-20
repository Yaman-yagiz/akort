"""Model card draft (README.md) for a GGUF series to be published to the Hub.

The draft is edited in the publish window; it only writes what the platform
knows: source model, file table (size and measured quality), measurement and
imatrix method, usage and source information. License obligations (required
notices, naming rules, use restrictions) are specific to the model; the draft
marks them clearly for the publisher to complete.

The structure follows the layout of established GGUF repositories on the Hub:
YAML front matter (`base_model_relation: quantized`), file table, a "which file"
guide, usage.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ConflictError
from app.models.dataset import Dataset, DatasetVersion
from app.models.enums import ExportStatus, ExportTarget
from app.models.model import BaseModelCatalog
from app.models.outputs import Artifact, ExportJob

# Guide order: largest to smallest, a short description per family name.
GUIDE: dict[str, str] = {
    "BF16": "Reference precision; for re-quantizing or the best possible quality.",
    "F16": "Half precision reference.",
    "Q8_0": "Near-lossless. Use it when it fits.",
    "Q6_K": "Very high quality.",
    "Q5_K_M": "High quality.",
    "Q5_K_S": "High quality, slightly smaller.",
    "Q4_K_M": "Good quality; the usual default.",
    "Q4_K_S": "Slightly smaller than Q4_K_M.",
    "Q4_0": "Fast on ARM and some CPUs (online repacking).",
    "IQ4_NL": "4-bit non-linear; good on ARM.",
    "IQ4_XS": "Similar to Q4_K_S, smaller.",
    "Q3_K_L": "Lower quality; for limited memory.",
    "Q3_K_M": "Lower quality; for limited memory.",
    "Q3_K_S": "Low quality.",
    "IQ3_M": "Low quality, usable; better than Q3_K_S at its size.",
    "IQ3_S": "Low quality.",
    "IQ3_XS": "Low quality.",
    "IQ3_XXS": "Low quality.",
    "Q2_K": "Very low quality; last resort.",
    "IQ2_M": "Very low quality; surprisingly usable for its size.",
    "IQ2_S": "Very low quality.",
    "IQ2_XS": "Very low quality.",
    "IQ2_XXS": "Very low quality.",
    "IQ1_M": "Experimental.",
    "IQ1_S": "Experimental.",
}


def _gb(size: int | None) -> str:
    return f"{(size or 0) / 1e9:.2f} GB"


def _num(value: Any, digits: int) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


async def _dataset_label(session: AsyncSession, version_id: str | None) -> str:
    if not version_id:
        return "—"
    row = (
        await session.execute(
            select(Dataset.name, DatasetVersion.version_no)
            .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
            .where(DatasetVersion.id == uuid.UUID(version_id))
        )
    ).one_or_none()
    return f'"{row[0]}" v{row[1]}' if row else version_id


async def draft_card(
    session: AsyncSession,
    job: ExportJob,
    *,
    repo_id: str | None,
    existing: dict[str, Any] | None = None,
) -> str:
    """README.md draft for a completed GGUF export built from a base model (untrained).

    `existing` (a series published in parts, see hub_series): the files and quality
    rows already in the repository are listed together with this export's.
    """
    if (
        job.base_model_id is None
        or job.target != str(ExportTarget.GGUF)
        or job.status != str(ExportStatus.COMPLETED)
    ):
        raise ConflictError(
            "A model card draft is only for a completed GGUF export built from a base model.",
            code="hub_card_not_available",
        )
    base = await session.get(BaseModelCatalog, job.base_model_id)
    assert base is not None
    artifacts = (
        (
            await session.execute(
                select(Artifact)
                .where(Artifact.export_job_id == job.id)
                .order_by(Artifact.created_at)
            )
        )
        .scalars()
        .all()
    )
    config = job.config_json or {}
    quality = job.quality_json or {}
    published: dict[str, int] = dict((existing or {}).get("files") or {})
    published_rows = ((existing or {}).get("quality") or {}).get("quantizations") or {}
    rows: dict[str, dict[str, Any]] = {**published_rows, **(quality.get("quantizations") or {})}
    prefix = str(config.get("file_prefix") or "model")
    source = base.hf_id or base.display_name
    repo = repo_id or f"<namespace>/{prefix}-GGUF"
    title = repo.split("/", 1)[-1]
    commit = str((job.tool_versions_json or {}).get("llama_cpp_commit") or "unknown")
    revision = (quality.get("source") or {}).get("revision")
    # (name, size): files already in the repository, then this export's (same name wins).
    sizes = {
        name: size
        for name, size in published.items()
        if name.endswith(".gguf") and not name.endswith(".imatrix.gguf")
    }
    sizes.update({a.name: a.size_bytes for a in artifacts if a.type == "gguf"})
    ggufs = sorted(sizes.items(), key=lambda item: -item[1])
    names = {a.name for a in artifacts} | set(published)
    license_files = [a.name for a in artifacts if a.type == "license"]
    imatrix = quality.get("imatrix")
    evaluation = quality.get("evaluation")
    reference = quality.get("reference") or {}

    front = [
        "---",
        f"base_model: {source}",
        "base_model_relation: quantized",
        f"license: {base.license or 'other'}",
    ]
    if "LICENSE" in names:
        front.append("license_link: LICENSE")
    front += ["pipeline_tag: text-generation", "library_name: gguf", "tags:", "- gguf"]
    front += ["- llama.cpp", "- quantized"] + (["- imatrix"] if imatrix else []) + ["---"]

    lines = [*front, "", f"# {title}", ""]
    lines += [
        f"GGUF quantizations of [{source}](https://huggingface.co/{source}) for "
        "[llama.cpp](https://github.com/ggml-org/llama.cpp) and compatible apps "
        "(Ollama, LM Studio, llama-server).",
        "",
        f"- Converted and quantized with llama.cpp `{commit[:7]}`"
        + (", using an importance matrix (imatrix)." if imatrix else "."),
        "- Produced with [Akort](https://github.com/Yaman-yagiz/akort), an open-source "
        "platform for training and exporting models.",
        "- These files are a modified (quantized) version of the original model. The "
        "original model's license and terms apply"
        + (f"; see {', '.join(f'`{n}`' for n in license_files)}." if license_files else "."),
        "",
        "> **Before publishing:** complete this section with what the original license "
        "requires (required notices and attribution, naming rules for derived models, use "
        "restrictions to pass on). Remove this note.",
        "",
        "## Files",
        "",
        "| File | Type | Size | KLD (mean) ↓ | Same top token ↑ | Notes |",
        "|---|---|---|---|---|---|",
    ]
    for name, size in ggufs:
        quant = str(name.rsplit("-", 1)[-1].removesuffix(".gguf"))
        row = rows.get(quant, {})
        top = row.get("same_top_p")
        lines.append(
            f"| [{name}](./{name}) | {quant} | {_gb(size)} | "
            f"{_num(row.get('kld_mean'), 4)} | {'—' if top is None else f'{top:.1f} %'} | "
            f"{GUIDE.get(quant, '')} |"
        )
    extras = [n for n in (f"{prefix}.imatrix.gguf", f"{prefix}.quality.json") if n in names]
    if extras:
        lines += ["", "Also in the repository: " + ", ".join(f"`{n}`" for n in extras) + "."]

    lines += [
        "",
        "## Which file should I use?",
        "",
        "Pick the largest file that fits in your GPU memory (or system RAM for CPU "
        "inference) with 1–2 GB to spare for the context. `Q4_K_M` is the usual default; "
        "`Q5_K_M` and `Q6_K` are closer to the original, `Q3`/`IQ3` and below trade "
        "quality for memory. The table above measures that trade-off on the same text.",
    ]
    if evaluation:
        lines += [
            "",
            "## How quality was measured",
            "",
            f"Every file was compared with the {reference.get('type', 'BF16')} reference on "
            f"{evaluation.get('chunks')} chunks of {evaluation.get('context')} tokens of "
            f"held-out text ({evaluation.get('rows')} documents from dataset "
            f"{await _dataset_label(session, evaluation.get('dataset_version_id'))}, "
            f"SHA-256 `{str(evaluation.get('sha256', ''))[:16]}…`) with "
            "`llama-perplexity --kl-divergence`.",
            "",
            "- **KLD**: how far the file's next-token probabilities are from the reference "
            "(Kullback–Leibler divergence). Lower is better.",
            "- **Same top token**: how often the file and the reference pick the same most "
            "likely next token.",
            f"- Reference perplexity on this text: {_num(reference.get('ppl'), 3)}.",
        ]
        check = quality.get("reference_check") or {}
        if check.get("consistent") is False:
            lines += [
                "",
                f"> **Note on this text:** the saved reference gives a perplexity of "
                f"{_num(check.get('stored_ppl'), 3)} instead of {_num(check.get('ppl'), 3)} "
                f"({check.get('gap', 0) * 100:+.0f} %). The model often gave the actual next "
                "token a very low probability, which llama.cpp stores at a floor. KLD and "
                "the same-top-token rate describe text the model finds unlikely; compare "
                "them only with files measured on the same text.",
            ]
    published_comparisons = ((existing or {}).get("quality") or {}).get("comparisons") or {}
    comparisons = {**published_comparisons, **(quality.get("comparisons") or {})}
    if evaluation and comparisons:
        lines += [
            "",
            "### Other GGUF releases on the same text",
            "",
            "Measured against the same reference on the same text and with the same settings. "
            "They are not part of this repository.",
            "",
            "| File | Size | KLD (mean) ↓ | Same top token ↑ |",
            "|---|---|---|---|",
        ]
        for row in comparisons.values():
            revision = str(row.get("revision") or "main")
            link = (
                f"[{row.get('repo_id')}/{row.get('file')}](https://huggingface.co/"
                f"{row.get('repo_id')}/blob/{revision}/{row.get('file')})"
            )
            if row.get("error"):
                lines.append(f"| {link} | — | not measured | — |")
                continue
            top = row.get("same_top_p")
            lines.append(
                f"| {link} | {_gb(row.get('size_bytes'))} | {_num(row.get('kld_mean'), 4)} | "
                f"{'—' if top is None else f'{top:.1f} %'} |"
            )
    if imatrix:
        lines += [
            "",
            "## Importance matrix",
            "",
            f"Computed with `llama-imatrix` on {imatrix.get('computed_on', 'Q8_0')} from "
            f"{imatrix.get('chunks')} chunks of {imatrix.get('context')} tokens of calibration "
            f"text ({imatrix.get('rows')} documents from dataset "
            f"{await _dataset_label(session, imatrix.get('dataset_version_id'))}, SHA-256 "
            f"`{str(imatrix.get('sha256', ''))[:16]}…`). The calibration text is separate "
            "from the evaluation text.",
        ]
    q4 = next((name for name, _size in ggufs if name.endswith("-Q4_K_M.gguf")), None)
    example = q4 or (ggufs[len(ggufs) // 2][0] if ggufs else f"{prefix}-Q4_K_M.gguf")
    tag = example.rsplit("-", 1)[-1].removesuffix(".gguf")
    lines += [
        "",
        "## Usage",
        "",
        "```bash",
        "# llama.cpp",
        f"llama-cli -hf {repo}:{tag}",
        f"llama-server -hf {repo}:{tag}",
        "",
        "# Ollama",
        f"ollama run hf.co/{repo}:{tag}",
        "",
        "# Download a single file",
        f'hf download {repo} --include "{example}" --local-dir .',
        "```",
        "",
        "## Provenance",
        "",
        f"- Original model: [{source}](https://huggingface.co/{source})"
        + (f" (revision `{revision}`)" if revision else ""),
        f"- llama.cpp: `{commit}`",
        f"- Akort export job: `{job.id}`",
        "- `SHA256SUMS` lists the checksum of every file.",
        "",
    ]
    return "\n".join(lines)
