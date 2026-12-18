"""The job's training backend: Hugging Face or Unsloth (`training_jobs.training_backend`).

Unsloth runs in a separate image that speeds up LLM LoRA/QLoRA training on
NVIDIA GPUs. The chosen backend is resolved when the job is created and written
to this column; the runner reads from here which image to start, and the
evidence and the VRAM calibration read which backend ran.

Existing LLM jobs ran with Hugging Face; their records are filled in as `hf`.
Templates without a backend (classification, embedding...) stay NULL.

Revision ID: 0021_training_backend
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0021_training_backend"
down_revision: str | None = "0020_davinci_image_names"
branch_labels = None
depends_on = None

LLM_TEMPLATES = ("llm-sft-lora", "llm-orpo-lora", "llm-continued-pretrain")


def upgrade() -> None:
    op.add_column("training_jobs", sa.Column("training_backend", sa.String(16), nullable=True))
    templates = ", ".join(f"'{key}'" for key in LLM_TEMPLATES)
    op.execute(
        f"UPDATE training_jobs SET training_backend = 'hf' WHERE template_key IN ({templates})"
    )


def downgrade() -> None:
    op.drop_column("training_jobs", "training_backend")
