"""Fictional VRAM "measurements" in the catalog are removed from calibration.

Since the first version (2026-09-19) the seed catalog wrote a peak memory
"measured on an RTX 4060" for some models; at that time the platform had never
run on any NVIDIA card. These records entered calibration in
`vram_profile_json.measured_peaks` as if they were real measurements. Example:
for Qwen2.5-0.5B "4-bit, 2048 tokens, batch 2 -> 2600 MB"; the same setting at
full length does not fit on an 8 GB card (Arch, RTX 4060, 2026-10-07, measured).

The seed does not overwrite `vram_profile_json` on existing rows (the runs'
measurements accumulate there); so the records are deleted here. Only records
written by the seed, which carry NO `run_id` and whose values match exactly, are
removed; measurements from runs are kept. Verified configurations
(`verified_configs_json`) are updated by the seed with real measurements.

Revision ID: 0029_catalog_seed_measurements
"""

from __future__ import annotations

import json

import sqlalchemy as sa
from alembic import op

revision: str = "0029_catalog_seed_measurements"
down_revision: str | None = "0028_instruction_probe_runs"
branch_labels = None
depends_on = None

# Model key -> what the seed wrote (quantization, seq, batch, peak_mb).
_SEEDED = {
    "qwen2.5-0.5b-instruct": ("4bit-nf4", 2048, 2, 2600),
    "qwen2.5-1.5b-instruct": ("4bit-nf4", 1024, 1, 4100),
    "llama-3.2-1b-instruct": ("4bit-nf4", 1024, 1, 3800),
    "llama-3.2-3b-instruct": ("4bit-nf4", 1024, 1, 6200),
    "mistral-7b-instruct-v0.3": ("4bit-nf4", 512, 1, 7600),
    "bert-base-turkish-cased": ("none", 256, 16, 3400),
    "deberta-v3-base": ("none", 256, 16, 4600),
    "multilingual-e5-small": ("none", 256, 32, 3100),
    "whisper-small": ("none", 448, 4, 4800),
}


def _is_seeded(key: str, peak: dict) -> bool:
    if peak.get("run_id"):
        return False
    seeded = _SEEDED.get(key)
    return (
        seeded is not None
        and (
            peak.get("quantization"),
            peak.get("seq"),
            peak.get("batch"),
            peak.get("peak_mb"),
        )
        == seeded
    )


def upgrade() -> None:
    bind = op.get_bind()
    rows = bind.execute(
        sa.text("SELECT id, key, vram_profile_json FROM base_models WHERE key IN :keys").bindparams(
            sa.bindparam("keys", value=tuple(_SEEDED), expanding=True)
        )
    ).fetchall()
    for row_id, key, profile in rows:
        profile = dict(profile or {})
        peaks = list(profile.get("measured_peaks") or [])
        kept = [peak for peak in peaks if not _is_seeded(key, peak)]
        if len(kept) == len(peaks):
            continue
        profile["measured_peaks"] = kept
        bind.execute(
            sa.text(
                "UPDATE base_models SET vram_profile_json = CAST(:profile AS JSONB) WHERE id = :id"
            ),
            {"profile": json.dumps(profile), "id": row_id},
        )


def downgrade() -> None:
    # The fictional records are not written back.
    pass
