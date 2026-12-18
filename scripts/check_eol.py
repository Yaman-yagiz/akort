#!/usr/bin/env python3
"""End-of-life (EOL) runtimes and abandoned dependencies.

`make eol-check` (in make ci, before the tests). What is checked:

1. Runtimes pinned in Dockerfiles, compose and CI (Python, Debian,
   Node, nginx, PostgreSQL, Valkey, Ubuntu, Grafana, Prometheus):
   per the repository copy of the endoflife.date data (`scripts/eol_data.json`),
   ERROR if past end of life, WARNING if it ends within `WARN_DAYS`.
2. Image inventory: every image in Dockerfiles and compose is either bound to a rule
   or listed in `UNTRACKED` with a reason. A new image does not slip through silently.
3. npm: a `deprecated` direct dependency is an ERROR, an indirect one a WARNING
   (the `deprecated` field in package-lock).

`WAIVERS`: a known problem can be accepted with an end date and a reason;
once the date passes it is an ERROR again. The gate reads the data offline. `--refresh`
refreshes it from endoflife.date (weekly security workflow); without network it fails,
it does not say "passed" with old data.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().with_name("eol_data.json")
API = "https://endoflife.date/api/{product}.json"
WARN_DAYS = 180
FIELDS = ("cycle", "releaseDate", "eol", "support", "lts", "latest", "extendedSupport")


def _same(value: str, _cycles: list[dict[str, Any]]) -> str:
    return value


def _debian(codename: str, _cycles: list[dict[str, Any]]) -> str:
    return {"bookworm": "12", "trixie": "13", "forky": "14"}[codename]


def _newest_in_major(value: str, cycles: list[dict[str, Any]]) -> str:
    """Floating tag such as `valkey:8`: the newest cycle of that major version."""
    if "." in value:
        return value
    majors = [c["cycle"] for c in cycles if str(c["cycle"]).split(".")[0] == value]
    return max(majors, key=lambda cycle: [int(part) for part in str(cycle).split(".")])


@dataclass(frozen=True)
class Rule:
    product: str
    files: tuple[str, ...]
    pattern: str
    to_cycle: Callable[[str, list[dict[str, Any]]], str] = _same


WORKFLOWS = (".github/workflows/ci.yml", ".github/workflows/security.yml")
PYTHON_IMAGES = ("backend/Dockerfile", "training/Dockerfile.base-cpu")
COMPOSE = ("infra/docker-compose.yml",)
RULES = (
    Rule("python", PYTHON_IMAGES, r"^FROM python:(\d+\.\d+)-"),
    Rule("python", WORKFLOWS, r"python-version: '(\d+\.\d+)'"),
    Rule("debian", PYTHON_IMAGES, r"^FROM python:\S+-(bookworm|trixie|forky)\b", _debian),
    Rule("nodejs", ("frontend/Dockerfile",), r"^FROM node:(\d+)"),
    Rule("nodejs", WORKFLOWS, r"node-version: '(\d+)'"),
    Rule("nginx", ("frontend/Dockerfile",), r"^FROM nginx:(\d+\.\d+)"),
    Rule("postgresql", COMPOSE, r"image: pgvector/pgvector:pg(\d+)"),
    Rule(
        "valkey",
        COMPOSE,
        r"image: \$\{VALKEY_IMAGE:-valkey/valkey:(\d+(?:\.\d+)?)",
        _newest_in_major,
    ),
    Rule(
        "ubuntu",
        ("training/inference/Dockerfile.trtllm", "training/inference/Dockerfile.llamacpp"),
        r"-ubuntu(\d+\.\d+)",
    ),
    Rule("grafana", COMPOSE, r"image: grafana/grafana:(\d+\.\d+)"),
    Rule("prometheus", COMPOSE, r"image: prom/prometheus:v(\d+\.\d+)"),
)
PRODUCTS = sorted({rule.product for rule in RULES})
# Image repositories covered by the rules.
TRACKED_IMAGES = {
    "python",
    "node",
    "nginx",
    "pgvector/pgvector",
    "valkey/valkey",
    "nvidia/cuda",
    # NGC mirror of the same CUDA image (llama.cpp base; present locally on Spark).
    "nvcr.io/nvidia/cuda",
    "grafana/grafana",
    "prom/prometheus",
}
# Images endoflife.date does not track: repository -> reason. An entry no longer needed is an ERROR.
UNTRACKED = {
    "akort/*": "the platform's own images; their bases are checked separately",
    "pgsty/minio": "not on endoflife.date; pinned by dated release (RELEASE.*) and digest",
    "tecnativa/docker-socket-proxy": "not on endoflife.date",
    "prom/alertmanager": "not on endoflife.date",
    "ghcr.io/mlflow/mlflow": "not on endoflife.date; MLflow is optional (ADR-0019)",
    "pytorch/pytorch": "PyTorch has no official EOL schedule",
    "vllm/vllm-openai": "vLLM has no official EOL schedule",
    "nvcr.io/nvidia/pytorch": "monthly NGC releases; no official EOL schedule (Spark base)",
    "aquasec/trivy": "scanning tool; pinned by digest",
}
# Time-limited acceptance of a known problem: key -> (last day, reason).
WAIVERS: dict[str, tuple[str, str]] = {}


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    accepted: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)


def _as_date(value: Any) -> date | None:
    return date.fromisoformat(value) if isinstance(value, str) else None


def _waive(report: Report, key: str, message: str, today: date) -> bool:
    waiver = WAIVERS.get(key)
    if waiver is None:
        return False
    until, reason = waiver
    if today > date.fromisoformat(until):
        report.errors.append(f"{message} (waiver expired {until}: {reason})")
    else:
        report.accepted.append(f"{message} -> waived until {until}: {reason}")
    return True


def check_runtimes(repo: Path, data: dict[str, Any], today: date, report: Report) -> None:
    products = data["products"]
    for rule in RULES:
        cycles = products[rule.product]
        for name in rule.files:
            text = (repo / name).read_text(encoding="utf-8")
            found = re.findall(rule.pattern, text, flags=re.MULTILINE)
            if not found:
                report.errors.append(
                    f"{name}: rule '{rule.product}' did not match ({rule.pattern}); "
                    "dosya degistiyse scripts/check_eol.py RULES'u guncelleyin"
                )
            for value in sorted(set(found)):
                cycle = rule.to_cycle(value, cycles)
                _check_cycle(rule.product, cycle, cycles, name, today, report)


def _check_cycle(
    product: str, cycle: str, cycles: list[dict[str, Any]], where: str, today: date, report: Report
) -> None:
    label = f"{where}: {product} {cycle}"
    row = next((c for c in cycles if str(c["cycle"]) == cycle), None)
    if row is None:
        report.errors.append(f"{label}: this cycle is not in the endoflife.date data (--refresh)")
        return
    eol = row.get("eol")
    end = _as_date(eol)
    if eol is True or (end is not None and end <= today):
        message = f"{label}: end of life ({eol})"
        if not _waive(report, f"{product}:{cycle}", message, today):
            report.errors.append(message)
    elif end is not None and end <= today + timedelta(days=WARN_DAYS):
        report.warnings.append(f"{label}: end of life on {eol} ({(end - today).days} days)")


def _image_refs(repo: Path) -> set[str]:
    refs: set[str] = set()
    for dockerfile in repo.glob("**/Dockerfile*"):
        if "node_modules" in dockerfile.parts:
            continue
        text = dockerfile.read_text(encoding="utf-8")
        stages = set(re.findall(r"^FROM \S+ AS (\S+)", text, flags=re.MULTILINE | re.IGNORECASE))
        for ref in re.findall(r"^FROM (\S+)", text, flags=re.MULTILINE):
            if not ref.startswith("$") and ref not in stages:
                refs.add(ref)
        refs.update(re.findall(r"^ARG \w*IMAGE=(\S+)", text, flags=re.MULTILINE))
    makefile = repo / "Makefile"
    if makefile.exists():
        for ref in re.findall(r"^\w*IMAGE \?= (\S+)", makefile.read_text(encoding="utf-8"), re.M):
            if not ref.startswith("$"):
                refs.add(ref)
    for compose in repo.glob("infra/docker-compose*.yml"):
        for ref in re.findall(r"^\s+image: (\S+)", compose.read_text(encoding="utf-8"), re.M):
            default = re.fullmatch(r"\$\{\w+:-(.+)\}", ref)
            refs.add(default.group(1) if default else ref)
    return refs


def _repository(ref: str) -> str:
    name = ref.split("@", 1)[0]
    last = name.rsplit("/", 1)[-1]
    return name[: len(name) - len(last)] + last.split(":", 1)[0]


def check_images(repo: Path, report: Report) -> None:
    repositories = {_repository(ref) for ref in _image_refs(repo)}
    used: set[str] = set()
    for repository in sorted(repositories):
        if repository in TRACKED_IMAGES:
            continue
        matches = [p for p in UNTRACKED if re.fullmatch(p.replace("*", ".+"), repository)]
        pattern = matches[0] if matches else None
        if pattern is None:
            report.errors.append(
                f"untracked image '{repository}': add it to RULES in check_eol.py "
                "ya da UNTRACKED'a nedeniyle ekleyin"
            )
        else:
            used.add(pattern)
            report.info.append(f"{repository}: EOL not tracked ({UNTRACKED[pattern]})")
    for pattern in sorted(set(UNTRACKED) - used):
        report.errors.append(f"UNTRACKED['{pattern}'] is stale: the image is no longer used")


def check_npm(repo: Path, today: date, report: Report) -> None:
    frontend = repo / "frontend"
    manifest = json.loads((frontend / "package.json").read_text(encoding="utf-8"))
    direct = set(manifest.get("dependencies", {})) | set(manifest.get("devDependencies", {}))
    lock = json.loads((frontend / "package-lock.json").read_text(encoding="utf-8"))
    for path, entry in sorted(lock.get("packages", {}).items()):
        if not path or "deprecated" not in entry:
            continue
        name = path.rsplit("node_modules/", 1)[-1]
        message = f"npm {name} {entry.get('version')}: {entry['deprecated'][:160]}"
        if name not in direct:
            report.warnings.append(f"{message} (transitive dependency)")
        elif not _waive(report, f"npm:{name}", message, today):
            report.errors.append(message)


def check(repo: Path, data: dict[str, Any], today: date) -> Report:
    report = Report()
    check_runtimes(repo, data, today, report)
    check_images(repo, report)
    check_npm(repo, today, report)
    return report


def refresh() -> dict[str, Any]:
    products = {}
    for product in PRODUCTS:
        with urllib.request.urlopen(API.format(product=product), timeout=30) as response:
            rows = json.loads(response.read())
        products[product] = [{key: row.get(key) for key in FIELDS} for row in rows]
    fetched = date.today().isoformat()
    return {"source": "https://endoflife.date", "fetched": fetched, "products": products}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--refresh", action="store_true", help="refresh the data from endoflife.date"
    )
    parser.add_argument("--today", type=date.fromisoformat, default=date.today())
    args = parser.parse_args(argv)
    if args.refresh:
        try:
            data = refresh()
        except OSError as exc:
            print(f"ERROR could not read endoflife.date: {exc}")
            return 2
        DATA.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"eol: data refreshed ({len(data['products'])} products)")
    data = json.loads(DATA.read_text(encoding="utf-8"))
    report = check(REPO, data, args.today)
    for prefix, lines in (
        ("INFO", report.info),
        ("WAIVED", report.accepted),
        ("WARNING", report.warnings),
        ("ERROR", report.errors),
    ):
        for line in lines:
            print(f"{prefix} {line}")
    print(
        f"eol: {len(report.errors)} errors, {len(report.warnings)} warnings, "
        f"{len(report.accepted)} waived (data {data['fetched']})"
    )
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
