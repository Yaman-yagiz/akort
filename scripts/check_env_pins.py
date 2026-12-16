#!/usr/bin/env python3
"""Host sanal ortami depodaki sabit surumlerle ayni mi (`make worker-host`).

Neden: host yolunda (Mac, local-process) worker `backend/.venv`, egitim
`training/.venv` ile kosar ve bu ortamlar depo guncellense de kendiliginden
yenilenmez. Canli (Mac, 2026-10-25): egitim ortaminda transformers 4.57.6
kalmisti (depo 5.17.0), SFT `warmup_steps` tur hatasiyla nedeni gorunmeden
dustu; worker ortaminda FastAPI 0.115.6 (depo 0.136.3) ve transformers 4.57.6
vardi. Konteyner yolunda imaj yeniden kurulur, host yolunda bu denetim kurar.

Yalnizca `ad==surum` satirlari denetlenir (aralik verilenler platforma gore
degisir). Standart kitaplikla yazildi: denetlenen ortamin Python'uyla calisir.

Kullanim: python check_env_pins.py <requirements.txt>...  (cikis 1 = uyumsuz)
"""

from __future__ import annotations

import re
import sys
from importlib import metadata
from pathlib import Path

PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?==([^\s;#]+)")


def pins(requirements: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    for line in requirements.read_text(encoding="utf-8").splitlines():
        match = PIN.match(line.strip())
        if match:
            found[match.group(1)] = match.group(2)
    return found


def mismatches(*requirements: Path) -> list[str]:
    wanted_by_name: dict[str, str] = {}
    for path in requirements:
        wanted_by_name.update(pins(path))
    problems: list[str] = []
    for name, wanted in wanted_by_name.items():
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            problems.append(f"{name}: kurulu degil (beklenen {wanted})")
            continue
        if installed != wanted:
            problems.append(f"{name}: {installed} kurulu, depo {wanted} sabitliyor")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    problems = mismatches(*(Path(arg) for arg in argv[1:]))
    for problem in problems:
        print(f"  - {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
