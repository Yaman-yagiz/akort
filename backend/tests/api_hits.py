"""Testlerin cagirdigi API uclari (uc kapsama olcumu, scripts/api_coverage.py).

`AKORT_API_HITS=<dosya>` verilince test uygulamasina bir ASGI ara katmani
eklenir: her HTTP istegi bittikten sonra eslesen rotanin yontemi ve yol
SABLONU (`/api/v1/runs/{run_id}/logs`) kaydedilir; oturum sonunda dosyaya
yazilir. Urun koduna dokunulmaz; degisken yoksa hicbir sey eklenmez.

Kayit yolu degil sablonu tutar: ayni ucun farkli kimliklerle cagrilmasi tek
kayittir. Yanit kodu da tutulur; "uc hic basarili cagrilmadi" ile "uc hic
cagrilmadi" ayri gorulur.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

HITS: dict[tuple[str, str], set[int]] = {}


def enabled() -> bool:
    return bool(os.environ.get("AKORT_API_HITS", "").strip())


class RouteRecorder:
    """Saf ASGI ara katmani; yaniti degistirmez, yalnizca kodu dinler."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        status: list[int] = []

        async def capture(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                status.append(int(message.get("status", 0)))
            await send(message)

        try:
            await self.app(scope, receive, capture)
        finally:
            route = scope.get("route")
            path = getattr(route, "path", None)
            if path:
                HITS.setdefault((str(scope.get("method", "GET")), path), set()).update(status)


def write(source: str) -> None:
    """Kayitlari dosyaya ekler (birden fazla oturum ayni dosyayi buyutur)."""
    target = Path(os.environ["AKORT_API_HITS"]).expanduser()
    existing: dict[str, Any] = {}
    if target.is_file():
        existing = json.loads(target.read_text(encoding="utf-8") or "{}")
    bucket = existing.setdefault(source, {})
    for (method, path), codes in HITS.items():
        key = f"{method} {path}"
        bucket[key] = sorted(set(bucket.get(key, [])) | codes)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(existing, indent=1, sort_keys=True), encoding="utf-8")
