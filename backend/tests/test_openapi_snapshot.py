"""Sozlesme belgesi canli API ile ayni mi.

Neden bu test var
-----------------
`docs/api/openapi.json` elle guncellenmiyordu ve sessizce sapti. Olcum:
depodaki anlik goruntu 128 operation, canli API 143. On alti uc hic
belgelenmemisti; bir uc (`/audit-logs/actions` -> `/audit-logs/facets`)
yeniden adlandirildigi halde eski adiyla duruyordu.

Sapmanin zararlisi eksik uc degil, BELGEYE GUVENILMESIdir: istemci
ureten, entegre olan ya da denetleyen herkes yanlis bir sozlesme okur.
Ve sapma sessiz oldugu icin her turda buyur.

Kontrol testte durur, yalnizca CI adiminda degil: `make lint` veya
`pytest` koşturan herkes aninda gorur.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.cli import render_openapi

SNAPSHOT = Path(__file__).resolve().parents[2] / "docs" / "api" / "openapi.json"

HTTP_METHODS = frozenset({"get", "post", "put", "patch", "delete", "head", "options"})


def _operations(document: dict) -> set[tuple[str, str]]:
    return {
        (path, method)
        for path, item in document.get("paths", {}).items()
        for method in item
        if method in HTTP_METHODS
    }


def test_the_snapshot_matches_the_live_schema() -> None:
    assert SNAPSHOT.exists(), f"{SNAPSHOT} yok; `make openapi` calistirin."
    current = SNAPSHOT.read_text(encoding="utf-8")
    rendered = render_openapi()
    if current == rendered:
        return

    # Esit degilse FARKI soyle. "Dosyalar farkli" mesaji kimseye yardim
    # etmez; hangi ucun eksik oldugunu gormek gerekir.
    live = _operations(json.loads(rendered))
    snapshot = _operations(json.loads(current))
    missing = sorted(f"{m.upper()} {p}" for p, m in live - snapshot)
    stale = sorted(f"{m.upper()} {p}" for p, m in snapshot - live)
    raise AssertionError(
        "The OpenAPI snapshot is out of date. Run `make openapi`.\n"
        f"Belgede olmayan uclar ({len(missing)}): {missing}\n"
        f"Artik var olmayan uclar ({len(stale)}): {stale}\n"
        "Uc listeleri ayniysa fark govdededir (sema, aciklama, tip)."
    )


def test_the_check_command_agrees_with_this_test() -> None:
    """`--check` ile bu test AYNI seyi olcmeli.

    Ikisi ayri karsilastirma yapsaydi biri gecerken digeri kalabilirdi
    ve hangisine guvenilecegi belirsiz olurdu.
    """
    from app.cli import main

    assert main(["export-openapi", str(SNAPSHOT), "--check"]) == 0
