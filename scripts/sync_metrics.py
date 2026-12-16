#!/usr/bin/env python3
"""Metrik modullerini backend'den training/common'a senkronize eder.

Uc modul kopyalanir:

  - `metrics_compute.py`  -> `training/common/metrics.py`
    (metriklerin HESABI: F1, WER, retrieval...)
  - `metric_semantics.py` -> `training/common/metric_semantics.py`
    (metrigin ANLAMI: dusuk mu iyi, yuksek mi; birincil metrik)
  - `instruction_probes.py` -> `training/common/instruction_probes.py`
    (talimat izleme sinamasi: oturumdaki sinama ile egitim sirasindaki
    talimat izleme korumasi AYNI seti ve ayni kurallari kullanir)

Ikincisi eskiden yoktu: egitim tarafi yonu kendi alt-dizgi kuraliyla
tahmin ediyordu (`"loss" in key or key.endswith(("wer", "cer"))`).
`eval_wer_normalized` bu kurala uymadigi icin ASR'de erken durdurma ve
"en iyi checkpoint" en KOTU modeli seciyordu (BUG-training-13). Yon kurali
artik tek yerde yazilir ve iki taraf ayni dosyayi kullanir.

Kullanim: python scripts/sync_metrics.py [--check]
`--check` yalnizca farki bildirir (CI icin; backend/tests/test_metrics_parity.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVICES = ROOT / "backend" / "app" / "services"
COMMON = ROOT / "training" / "common"

HEADER = '''"""{title} - `backend/app/services/{source}` KOPYASI.

Bu dosya elle duzenlenmez. Tek dogruluk kaynagi backend'deki modul'dur;
`scripts/sync_metrics.py` ile senkronize edilir ve
`backend/tests/test_metrics_parity.py` iki dosyanin ayni oldugunu dogrular.
Boylece egitim container'i ile backend ayni mantigi kullanir.
"""
'''

# (kaynak, hedef, baslik)
PAIRS: tuple[tuple[str, str, str], ...] = (
    ("metrics_compute.py", "metrics.py", "Degerlendirme metrikleri"),
    ("metric_semantics.py", "metric_semantics.py", "Metrik anlami (yon, tur, birincil metrik)"),
    ("instruction_probes.py", "instruction_probes.py", "Talimat izleme sinamasi"),
)


def rendered(source: str, title: str) -> str:
    body = (SERVICES / source).read_text(encoding="utf-8")
    without_docstring = body.split('"""', 2)[2].lstrip("\n")
    return HEADER.format(title=title, source=source) + without_docstring


def main() -> int:
    check = "--check" in sys.argv
    stale: list[str] = []
    for source, target, title in PAIRS:
        expected = rendered(source, title)
        path = COMMON / target
        if check:
            current = path.read_text(encoding="utf-8") if path.exists() else ""
            if current != expected:
                stale.append(f"training/common/{target}")
            continue
        path.write_text(expected, encoding="utf-8")
        print(f"yazildi: {path}")
    if check:
        if stale:
            print(
                f"guncel degil: {', '.join(stale)}. "
                "Calistirin: make sync-metrics (python scripts/sync_metrics.py)"
            )
            return 1
        print("metrics parity ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
