#!/usr/bin/env python3
"""API endpoint coverage report: in which test layer each endpoint of the app was called.

Sources (collected with `AKORT_API_HITS=<file>`, backend/tests/api_hits.py):
  in_process  backend/tests (ASGI client; the route template is recorded)
  live        backend/tests_live (HTTP to a running install; concrete path mapped to template)

For each endpoint: in which layer it was called, whether it got a successful (2xx/3xx)
response. Endpoints never called and endpoints that only got error codes are listed separately.

Usage:
    cd backend && AKORT_API_HITS=/tmp/hits.json .venv/bin/python -m pytest -q
    backend/.venv/bin/python scripts/api_coverage.py /tmp/hits.json [--json report.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
IGNORED_METHODS = {"HEAD", "OPTIONS"}


def app_routes() -> list[dict[str, Any]]:
    sys.path.insert(0, str(REPO / "backend"))
    from app.core.routes import api_routes
    from app.main import create_app

    routes = []
    # Effective routes: `app.routes` holds one node per included router since FastAPI 0.137.
    for route in api_routes(create_app()):
        for method in sorted(set(route.methods or ()) - IGNORED_METHODS):
            routes.append(
                {
                    "method": method,
                    "path": route.path,
                    "regex": route.path_regex,
                    "tag": (route.tags or ["-"])[0],
                    "summary": route.summary or route.name,
                }
            )
    return routes


def _ok(codes: list[int]) -> bool:
    return any(200 <= code < 400 for code in codes)


def classify(routes: list[dict[str, Any]], hits: dict[str, dict[str, list[int]]]) -> list[dict]:
    in_process = hits.get("in_process", {})
    live: dict[tuple[str, str], list[int]] = defaultdict(list)
    for key, codes in hits.get("live", {}).items():
        method, _, concrete = key.partition(" ")
        for route in routes:
            if route["method"] == method and route["regex"].match(concrete):
                live[(method, route["path"])].extend(codes)
                break
    rows = []
    for route in routes:
        key = (route["method"], route["path"])
        unit = in_process.get(f"{route['method']} {route['path']}", [])
        live_codes = live.get(key, [])
        rows.append(
            {
                "method": route["method"],
                "path": route["path"],
                "tag": route["tag"],
                "summary": route["summary"],
                "in_process": sorted(set(unit)),
                "live": sorted(set(live_codes)),
                "covered": bool(unit or live_codes),
                "succeeded": _ok(unit) or _ok(live_codes),
            }
        )
    return rows


def report(rows: list[dict[str, Any]]) -> str:
    lines = []
    by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_tag[row["tag"]].append(row)
    total = len(rows)
    covered = sum(row["covered"] for row in rows)
    succeeded = sum(row["succeeded"] for row in rows)
    lines.append(
        f"Endpoints: {total}  called: {covered} ({100 * covered // max(1, total)}%)  "
        f"with a successful response: {succeeded}  never called: {total - covered}"
    )
    lines.append("")
    lines.append(f"{'tag':<18} {'eps':>4} {'unit/integr.':>13} {'live':>6} {'none':>4}")
    for tag in sorted(by_tag):
        items = by_tag[tag]
        lines.append(
            f"{tag:<18} {len(items):>4} {sum(bool(i['in_process']) for i in items):>13} "
            f"{sum(bool(i['live']) for i in items):>6} {sum(not i['covered'] for i in items):>4}"
        )
    missing = [row for row in rows if not row["covered"]]
    if missing:
        lines.append("")
        lines.append("Endpoints never called:")
        for row in sorted(missing, key=lambda r: (r["tag"], r["path"], r["method"])):
            lines.append(f"  {row['method']:<6} {row['path']}  ({row['summary']})")
    failing = [row for row in rows if row["covered"] and not row["succeeded"]]
    if failing:
        lines.append("")
        lines.append("Endpoints that only got error codes (success path not tried):")
        for row in sorted(failing, key=lambda r: (r["tag"], r["path"])):
            codes = sorted(set(row["in_process"]) | set(row["live"]))
            lines.append(f"  {row['method']:<6} {row['path']}  {codes}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("hits", type=Path)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)
    hits = json.loads(args.hits.read_text(encoding="utf-8")) if args.hits.is_file() else {}
    rows = classify(app_routes(), hits)
    print(report(rows))
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
