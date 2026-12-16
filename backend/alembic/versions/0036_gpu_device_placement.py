"""Birden fazla GPU'lu makinede kart secimi ve yerlesimi.

Is konteyneri butun kartlari aliyor, model 0. karta sabitleniyordu; bellek
defteri, telemetri ve on kontrol tek kart varsayiyordu (services/gpu_devices).

- `training_jobs.requested_device_index`: kullanicinin istedigi kart (bos = Otomatik).
- `training_runs.device_index`: kosunun gercekte kostugu kart.
- `inference_sessions.requested_device_index` / `device_index`: istek ve yerlesim.
- `memory_reservations.requested_device_index` / `device_index`: defterin karari.
- `gpu_telemetry.device_index`: ornegin hangi karttan okundugu.

Bos `device_index` eski kayittir ya da kart bilinmiyordur; 0. kart sayilir.

Revision ID: 0036_gpu_device_placement
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0036_gpu_device_placement"
down_revision: str | None = "0035_peak_memory_method"
branch_labels = None
depends_on = None

COLUMNS: tuple[tuple[str, str], ...] = (
    ("training_jobs", "requested_device_index"),
    ("training_runs", "device_index"),
    ("inference_sessions", "requested_device_index"),
    ("inference_sessions", "device_index"),
    ("memory_reservations", "requested_device_index"),
    ("memory_reservations", "device_index"),
    ("gpu_telemetry", "device_index"),
)


def upgrade() -> None:
    for table, column in COLUMNS:
        op.add_column(table, sa.Column(column, sa.Integer(), nullable=True))


def downgrade() -> None:
    for table, column in reversed(COLUMNS):
        op.drop_column(table, column)
