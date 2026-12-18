"""Does the contract document match the live API.

Why this test exists
--------------------
`docs/api/openapi.json` was not updated by hand and silently drifted. Measured:
the snapshot in the repo had 128 operations, the live API 143. Sixteen endpoints
were never documented; one endpoint (`/audit-logs/actions` -> `/audit-logs/facets`)
was still listed under its old name after being renamed.

The harm of drift is not a missing endpoint but TRUSTING THE DOCUMENT: anyone
generating a client, integrating or auditing reads a wrong contract.
And because the drift is silent, it grows every round.

The check lives in the test, not only in a CI step: anyone running `make lint` or
`pytest` sees it immediately.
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
    assert SNAPSHOT.exists(), f"{SNAPSHOT} missing; run `make openapi`."
    current = SNAPSHOT.read_text(encoding="utf-8")
    rendered = render_openapi()
    if current == rendered:
        return

    # If not equal, say WHAT differs. A "files differ" message helps nobody;
    # one needs to see which endpoint is missing.
    live = _operations(json.loads(rendered))
    snapshot = _operations(json.loads(current))
    missing = sorted(f"{m.upper()} {p}" for p, m in live - snapshot)
    stale = sorted(f"{m.upper()} {p}" for p, m in snapshot - live)
    raise AssertionError(
        "The OpenAPI snapshot is out of date. Run `make openapi`.\n"
        f"Endpoints missing from the document ({len(missing)}): {missing}\n"
        f"Endpoints that no longer exist ({len(stale)}): {stale}\n"
        "If the endpoint lists match, the difference is in the body (schema, description, type)."
    )


def test_the_check_command_agrees_with_this_test() -> None:
    """This test must measure the SAME thing as `--check`.

    If the two made separate comparisons, one could pass while the other failed
    and it would be unclear which one to trust.
    """
    from app.cli import main

    assert main(["export-openapi", str(SNAPSHOT), "--check"]) == 0
