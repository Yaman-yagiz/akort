"""Isin egitim arka ucu: Hugging Face ya da Unsloth (`training_jobs.training_backend`).

Unsloth, LLM LoRA/QLoRA egitimini NVIDIA GPU'larda hizlandiran ayri bir
imajda kosar. Hangi arka ucun secildigi is olusturulurken cozulur ve bu
kolona yazilir; kosucu hangi imaji baslatacagini, kanit ve VRAM kalibrasyonu
hangi arka ucun kostugunu buradan okur.

Mevcut LLM isleri Hugging Face ile kostu; kayitlari `hf` olarak doldurulur.
Arka ucu olmayan sablonlarda (siniflandirma, gomme...) NULL kalir.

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
