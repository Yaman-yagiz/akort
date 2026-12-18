"""Every error code the API can return has a text in both interface languages.

The frontend shows `errors.<code>` from `frontend/src/i18n/{en,tr}.ts` and falls back to the
server's own message when there is none (`localizeApiError` in `frontend/src/lib/api.ts`).
On 2026-12-18, 79 codes had no text, so the English interface showed Turkish server messages
for them. This test reads the backend source (AST, no imports) and fails when a new code
arrives without its two texts.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
APP = REPO / "backend" / "app"
I18N = REPO / "frontend" / "src" / "i18n"

# Objects that are not exceptions but whose code becomes an API error code:
# publish blockers (`ConflictError(code=errors[0].code)` in services/exports.py and
# services/approvals.py), publish config errors (`ValidationError(code=exc.code)`) and
# network-egress findings (`ValidationError(code=blocking.code)` in services/egress_gate.py).
# Only the "error" severity is raised; warnings are shown elsewhere.
RAISED_AS_API_ERRORS = {"PublishBlocker", "PublishConfigError", "EgressFinding"}
DEFAULT_SEVERITY = {"PublishBlocker": "error", "PublishConfigError": "error"}

# Codes only machines ever receive; no interface shows them.
MACHINE_ONLY = {
    # Prometheus scraping /metrics.
    "metrics_unauthorized",
    "metrics_forbidden",
    # Alertmanager posting to /internal/alerts.
    "invalid_alert_token",
    "alert_receiver_disabled",
    # Job containers reporting to the internal API with their job token.
    "missing_job_token",
    "job_token_run_mismatch",
    # The /docs HTML page, outside the single-page app.
    "api_docs_disabled",
}


def _sources() -> Iterator[tuple[Path, ast.Module]]:
    for path in sorted(APP.rglob("*.py")):
        yield path, ast.parse(path.read_text(encoding="utf-8"))


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _error_classes(trees: list[tuple[Path, ast.Module]]) -> set[str]:
    """`AppError` and every class that inherits from it, found by name."""
    bases: dict[str, set[str]] = {}
    for _, tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases[node.name] = {
                    b.id if isinstance(b, ast.Name) else b.attr
                    for b in node.bases
                    if isinstance(b, ast.Name | ast.Attribute)
                }
    found = {"AppError"}
    while True:
        more = {name for name, parents in bases.items() if parents & found} - found
        if not more:
            return found
        found |= more


def api_error_codes() -> dict[str, str]:
    """Code -> first place it is raised (`file:line`)."""
    trees = list(_sources())
    error_classes = _error_classes(trees)
    codes: dict[str, str] = {}
    for path, tree in trees:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            keywords = {k.arg: k.value for k in node.keywords if k.arg}
            code = keywords.get("code")
            if not (isinstance(code, ast.Constant) and isinstance(code.value, str)):
                continue
            if name in RAISED_AS_API_ERRORS:
                severity = keywords.get("severity")
                value = (
                    severity.value
                    if isinstance(severity, ast.Constant)
                    else DEFAULT_SEVERITY.get(name)
                )
                if value != "error":
                    continue
            elif name not in error_classes:
                continue
            codes.setdefault(code.value, f"{path.relative_to(REPO)}:{node.lineno}")
    return codes


def generic_codes() -> set[str]:
    """Codes the frontend deliberately leaves to the server message (`GENERIC_CODES`)."""
    source = (REPO / "frontend" / "src" / "lib" / "api.ts").read_text(encoding="utf-8")
    block = re.search(r"GENERIC_CODES = new Set\(\[(.*?)\]\)", source, re.S)
    assert block, "GENERIC_CODES not found in frontend/src/lib/api.ts"
    return set(re.findall(r"'([a-z0-9_]+)'", block.group(1)))


def error_texts(language: str) -> set[str]:
    """Keys of the top-level `errors` block of one translation file."""
    source = (I18N / f"{language}.ts").read_text(encoding="utf-8")
    block = re.search(r"\n  errors: \{\n(.*?)\n  \},\n", source, re.S)
    assert block, f"no top-level errors block in {language}.ts"
    return set(re.findall(r"^    ([A-Za-z0-9_]+):", block.group(1), re.M))


def test_the_scan_finds_codes_raised_in_every_way() -> None:
    codes = api_error_codes()
    assert len(codes) > 300
    assert "email_taken" in codes  # ConflictError(..., code=...)
    assert "hf_publish_token_missing" in codes  # PublishBlocker, default severity
    assert "egress_model_not_cached" in codes  # EgressFinding with severity="error"
    assert "egress_not_enforced" not in codes  # EgressFinding warning: never raised


def test_every_api_error_code_has_a_text_in_both_languages() -> None:
    wanted = {
        code: where
        for code, where in api_error_codes().items()
        if code not in MACHINE_ONLY and code not in generic_codes()
    }
    for language in ("en", "tr"):
        texts = error_texts(language)
        missing = sorted(f"{code} ({where})" for code, where in wanted.items() if code not in texts)
        assert missing == [], f"errors.<code> missing in {language}.ts: {missing}"


def test_the_machine_only_list_has_no_stale_codes() -> None:
    codes = api_error_codes()
    assert sorted(MACHINE_ONLY - codes.keys()) == []
