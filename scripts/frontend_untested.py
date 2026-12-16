#!/usr/bin/env python3
"""Arayuzde hic calismamis fonksiyonlar: test edilmemis dugme ve islevlerin listesi.

Vitest'in istanbul cikisini (`coverage-final.json`) okur; sayfa ve alan
bilesenlerinde (src/pages, src/components/domain) cagri sayisi sifir olan
fonksiyonlari dosya ve satirla yazar. Bunlarin cogu bir tiklama, gonderme ya da
degisim isleyicisidir: kullanicinin bastigi bir dugmenin hic denenmedigini
soyler.

Kullanim:
    cd frontend && npx vitest run --coverage --coverage.reporter=json
    python3 scripts/frontend_untested.py frontend/coverage/coverage-final.json [--json cikti.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCOPES = ("src/pages/", "src/components/domain/")


def untested(coverage: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    found: dict[str, list[dict[str, Any]]] = {}
    for path, data in coverage.items():
        relative = path.split("/frontend/", 1)[-1]
        if not relative.startswith(SCOPES) or ".test." in relative:
            continue
        missed = []
        for key, fn in (data.get("fnMap") or {}).items():
            if (data.get("f") or {}).get(key, 0) == 0:
                missed.append(
                    {"name": fn.get("name") or "(anonim)", "line": fn["loc"]["start"]["line"]}
                )
        if missed:
            found[relative] = sorted(missed, key=lambda item: item["line"])
    return found


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("coverage", type=Path)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)
    found = untested(json.loads(args.coverage.read_text(encoding="utf-8")))
    total = sum(len(items) for items in found.values())
    print(f"Hic calismamis fonksiyon: {total} ({len(found)} dosya)")
    for path in sorted(found, key=lambda p: -len(found[p])):
        items = found[path]
        names = ", ".join(f"{item['name']}:{item['line']}" for item in items[:12])
        more = f" (+{len(items) - 12})" if len(items) > 12 else ""
        print(f"  {len(items):>3}  {path}  {names}{more}")
    if args.json:
        args.json.write_text(json.dumps(found, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
