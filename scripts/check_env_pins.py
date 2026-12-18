#!/usr/bin/env python3
"""Does the host virtual env match the versions pinned in the repo (`make worker-host`).

Why: on the host path (Mac, local-process) the worker runs with `backend/.venv` and
training with `training/.venv`, and these envs do not refresh by themselves when
the repo is updated. Live (Mac, 2026-10-25): the training env still had transformers 4.57.6
(repo 5.17.0), and SFT failed with a `warmup_steps` type error without showing why;
the worker env had FastAPI 0.115.6 (repo 0.136.3) and transformers 4.57.6.
On the container path the image is rebuilt; on the host path this check does that job.

Only `name==version` lines are checked (ranges differ per
platform). Written with the standard library: it runs with the checked env's Python.

Usage: python check_env_pins.py <requirements.txt>...  (exit 1 = mismatch)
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
            problems.append(f"{name}: not installed (expected {wanted})")
            continue
        if installed != wanted:
            problems.append(f"{name}: {installed} installed, the repository pins {wanted}")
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
