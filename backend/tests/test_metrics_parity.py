"""Metrik modulu, egitim container'i ile backend arasinda ayni olmalidir.

`scripts/sync_metrics.py` bu dosyayi uretir; bu test farki yakalar.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_training_metrics_copy_is_in_sync() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "sync_metrics.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
