#!/usr/bin/env python3
"""Unused Python code: functions, methods, classes, properties, unreachable code.

`make deadcode-backend` (in make ci, before the tests). vulture scans all
sources. Tests and migrations are USAGE sources: code called there counts
as used, and definitions there are not reported. Unused imports and
local variables are ruff's job (F401, F841). Schema fields (pydantic, ORM) are read
by name by the framework, so variables and attributes are not reported.

Product code called only from tests is an error too: the test exercises a path the
product never runs, and the real behaviour stays untested (on 2026-10-21 three
such cases came up: empty content check, GPU-second rule, overlap measurement).
Test helpers kept in product code on purpose stay in `TEST_ONLY_OK` with a reason.

Exit 1: there is unused code or code called only from tests, or an allow
list has an entry that is no longer needed (so the lists do not rot).
"""

from __future__ import annotations

import fnmatch
import sys
from pathlib import Path

import vulture
from vulture.core import Item

REPO = Path(__file__).resolve().parents[1]
SOURCES = ("backend/app", "training", "scripts", "agent")
# Usage sources: calls here count, definitions are not reported.
MIGRATIONS = ("backend/alembic",)
TESTS = ("backend/tests", "backend/tests_live")
KINDS = {"function", "method", "class", "property", "unreachable_code"}
# Local virtual envs and installed packages in the root directories are not sources.
# vulture scans a directory without looking at .gitignore: training/.venv (16k files),
# installed on the Mac for host training, was scanned too, and the gate failed with a
# RecursionError in a sympy file (2026-11-22). CI's clean checkout does not have it.
EXCLUDE = ["*/.venv/*", "*/venv/*", "*/site-packages/*", "*/node_modules/*"]

# Decorators that REGISTER the function with a framework: the call is not visible in code.
IGNORE_DECORATORS = [
    "@router.*",  # FastAPI routes
    "@app.*",  # FastAPI application hooks (exception_handler, get)
    "@model_validator",  # pydantic
    "@field_validator",
    "@computed_field",
]

# Hooks called by name: pattern -> reason. An entry no longer needed fails the gate.
IGNORE_NAMES = {
    "do_GET": "http.server.BaseHTTPRequestHandler request hook",
    "do_POST": "http.server.BaseHTTPRequestHandler request hook",
    "log_message": "http.server.BaseHTTPRequestHandler logging hook",
    "dispatch": "Starlette BaseHTTPMiddleware hook",
    "on_*": "transformers TrainerCallback event hooks",
    "act_*": "scripts/e2e/ui_walkthrough.py calls the steps with getattr",
    "truncated_chunk_count": "RagIndex property; the pydantic schema (from_attributes) reads it",
    "truncated_ratio": "RagIndex property; the pydantic schema (from_attributes) reads it",
}


# Test helpers not called in production but kept in product code on purpose:
# "file:name" -> reason. An entry no longer needed fails the gate.
TEST_ONLY_OK = {
    "backend/app/core/totp.py:code_at": (
        "MFA tests generate the RFC 6238 code; verification (`match`) uses the same `hotp`"
    ),
    "backend/app/services/host_metrics.py:reset_host_metrics_cache": "cache test hook",
    "backend/app/services/paired.py:whole_file_value": (
        "parity test that each paired statistic gives the scorer's number on the whole file; "
        "the product path (`paired_difference`) runs the same statistic with weights"
    ),
    "backend/app/services/nvml_telemetry.py:as_dict": (
        "parity test that the backend and the host agent give the same result on the same hardware"
    ),
    "backend/app/services/training_jobs.py:preview_fingerprint_for_request": (
        "tests open the job with the fingerprint the API expects; production verifies it "
        "with assert_preview_fingerprint, and drift is caught in the tests"
    ),
}


def _relative(item: Item) -> Path:
    return Path(item.filename).resolve().relative_to(REPO)


def _in_sources(item: Item) -> bool:
    return any(_relative(item).is_relative_to(root) for root in SOURCES)


def scan(roots: tuple[str, ...]) -> list[Item]:
    finder = vulture.Vulture(ignore_decorators=IGNORE_DECORATORS)
    finder.scavenge([str(REPO / root) for root in roots], exclude=EXCLUDE)
    return [i for i in finder.get_unused_code() if i.typ in KINDS and _in_sources(i)]


def _hook(item: Item) -> bool:
    return any(fnmatch.fnmatchcase(item.name, pattern) for pattern in IGNORE_NAMES)


def _key(item: Item) -> str:
    return f"{_relative(item)}:{item.name}"


def _line(item: Item) -> str:
    kind = "unreachable code" if item.typ == "unreachable_code" else item.typ
    return f"{_relative(item)}:{item.first_lineno}: {kind} '{item.name}'"


def main() -> int:
    everywhere = scan(SOURCES + MIGRATIONS + TESTS)
    product = scan(SOURCES + MIGRATIONS)
    unused_keys = {_key(i) for i in everywhere}
    tests_only = [i for i in product if _key(i) not in unused_keys and not _hook(i)]
    unused = [i for i in everywhere if not _hook(i)]
    test_only = [i for i in tests_only if _key(i) not in TEST_ONLY_OK]
    stale = [
        f"IGNORE_NAMES['{pattern}']"
        for pattern in IGNORE_NAMES
        if not any(fnmatch.fnmatchcase(i.name, pattern) for i in product)
    ]
    stale += [
        f"TEST_ONLY_OK['{key}']" for key in TEST_ONLY_OK if key not in {_key(i) for i in tests_only}
    ]

    for item in unused:
        print(f"UNUSED {_line(item)}")
    for item in test_only:
        print(f"TEST-ONLY {_line(item)}")
    for entry in stale:
        print(f"STALE ALLOWANCE scripts/deadcode.py {entry}: no matching definition left")
    if unused or test_only or stale:
        print(
            f"deadcode: {len(unused)} unused, {len(test_only)} called only from tests, "
            f"{len(stale)} stale allowances. Delete the code; tests should exercise the path "
            "the product uses. If a framework calls it by name, add it to IGNORE_NAMES; if "
            "it is a deliberate test helper, add it to TEST_ONLY_OK, with a reason."
        )
        return 1
    print(f"deadcode: clean ({len(IGNORE_NAMES)} hook patterns, {len(TEST_ONLY_OK)} test helpers)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
