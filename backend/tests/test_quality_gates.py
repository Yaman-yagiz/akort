"""The quality gate is a single list: `make ci` == the CI workflow; pre-commit hook.

The local gate (`make check`) and `.github/workflows/ci.yml` used to be written
separately and drifted: format/E501 errors that passed locally blew up in CI,
`make check` did not run the metric sync, OpenAPI, compose or the frontend build,
and the ruff scopes differed. Now the workflow only calls Makefile targets; these
tests keep the two from diverging again.

The hook tests run with real `ruff` and `git` in a temporary repo.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
MAKEFILE = REPO / "Makefile"
WORKFLOW = REPO / ".github" / "workflows" / "ci.yml"
HOOK = REPO / "scripts" / "git-hooks" / "pre-commit"
GATE_JOBS = ("static", "backend", "frontend", "images")
# Targets that run before the tests (make ci-static) and the tests (make ci-tests).
TEST_TARGETS = {"test-backend", "test-frontend", "build-frontend"}
# Commands that could drift from the local gate if written outside the Makefile in the workflow.
RAW_GATE_COMMAND = re.compile(
    r"\b(ruff|mypy|pytest|vitest|eslint|prettier|tsc|vulture|knip)\b"
    r"|npm run|compose\.sh config|sync_metrics|deadcode\.py|check_eol"
)

BASH = shutil.which("bash") or "/bin/bash"

needs_make = pytest.mark.skipif(shutil.which("make") is None, reason="no make")


def _makefile() -> str:
    return MAKEFILE.read_text(encoding="utf-8")


def _prerequisites(target: str) -> list[str]:
    match = re.search(rf"^{re.escape(target)}:([^#\n]*)", _makefile(), re.MULTILINE)
    assert match, f"no `{target}` target in the Makefile"
    return match.group(1).split()


def _submake_targets(target: str) -> list[str]:
    """The `$(MAKE) --no-print-directory <targets>` call in the target's recipe."""
    match = re.search(
        rf"^{re.escape(target)}:[^\n]*\n\t@?\$\(MAKE\) --no-print-directory ([^\n]+)",
        _makefile(),
        re.MULTILINE,
    )
    return match.group(1).split() if match else []


def _gate_leaves(target: str = "ci") -> set[str]:
    leaves: set[str] = set()
    for item in _prerequisites(target) + _submake_targets(target):
        if _prerequisites(item) or _submake_targets(item):
            leaves |= _gate_leaves(item)
        else:
            leaves.add(item)
    return leaves


def _jobs() -> dict[str, Any]:
    jobs: dict[str, Any] = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    return jobs


def _workflow_runs() -> list[str]:
    jobs = _jobs()
    return [step["run"] for job in GATE_JOBS for step in jobs[job]["steps"] if "run" in step]


def _make_steps(job: str) -> list[str]:
    runs = [step["run"] for step in _jobs()[job]["steps"] if "run" in step]
    return [target for run in runs for target in re.findall(r"\bmake ([a-z][\w-]*)", run)]


def _make_variable(name: str) -> list[str]:
    match = re.search(rf"^{name} :?= (.+)$", _makefile(), re.MULTILINE)
    assert match, f"{name} missing from the Makefile"
    return match.group(1).split()


def _hook_array(name: str) -> list[str]:
    match = re.search(rf"^{name}=\(([^)]*)\)", HOOK.read_text(encoding="utf-8"), re.MULTILINE)
    assert match, f"no {name} array in the hook"
    return match.group(1).split()


def test_ci_workflow_runs_exactly_the_make_ci_gate() -> None:
    called = {
        target for run in _workflow_runs() for target in re.findall(r"\bmake ([a-z][\w-]*)", run)
    }
    assert called == _gate_leaves()
    assert {
        "lint-backend",
        "deadcode-backend",
        "deadcode-frontend",
        "eol-check",
        "openapi-check",
        "test-backend",
        "build-frontend",
    } <= called


def test_static_checks_run_before_tests_in_the_workflow() -> None:
    jobs = _jobs()
    assert _make_steps("static") and not set(_make_steps("static")) & TEST_TARGETS
    for job in ("backend", "frontend", "images"):
        assert jobs[job]["needs"] == "static", job
    for job in ("backend", "frontend"):
        steps = _make_steps(job)
        first_test = min(steps.index(t) for t in TEST_TARGETS if t in steps)
        assert all(t not in TEST_TARGETS for t in steps[:first_test]), steps
        assert any(t.startswith("deadcode-") for t in steps[:first_test]), steps


def test_ci_workflow_has_no_raw_gate_commands() -> None:
    offending = [run for run in _workflow_runs() if RAW_GATE_COMMAND.search(run)]
    assert offending == [], "the check must be written as a Makefile target"


@needs_make
def test_make_ci_runs_every_check_with_coverage_gates() -> None:
    dry_run = subprocess.run(
        ["make", "-n", "ci", "BIN="],  # noqa: S607
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    static = (
        "ruff check backend training scripts agent",
        "scripts/deadcode.py",
        "run deadcode",
        "scripts/check_eol.py",
        "export-openapi ../docs/api/openapi.json --check",
    )
    tests = ("pytest -q -rs --cov=app", "run test:coverage", "run build")
    last_static = max(dry_run.index(command) for command in static)
    assert all(dry_run.index(command) > last_static for command in tests), (
        "tests after the static checks"
    )
    for command in (
        "ruff check backend training scripts agent",
        "ruff format --check backend/app backend/tests backend/tests_live",
        "sync_metrics.py --check",
        "mypy app",
        "export-openapi ../docs/api/openapi.json --check",
        "pytest -q -rs --cov=app",
        "run lint",
        "run format:check",
        "run typecheck",
        "run test:coverage",
        "run build",
        "config --quiet",
    ):
        assert command in dry_run, command


def test_coverage_thresholds_are_enforced() -> None:
    pyproject = tomllib.loads((REPO / "backend" / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["tool"]["coverage"]["report"]["fail_under"] > 0

    package = (REPO / "frontend" / "package.json").read_text(encoding="utf-8")
    assert '"test:coverage": "vitest run --coverage"' in package
    vitest = (REPO / "frontend" / "vitest.config.ts").read_text(encoding="utf-8")
    thresholds = re.search(r"thresholds: \{([^}]*)\}", vitest)
    assert thresholds, "vitest.config.ts does not define a coverage threshold"
    values = dict(re.findall(r"(\w+): (\d+)", thresholds.group(1)))
    assert set(values) == {"statements", "branches", "functions", "lines"}
    assert all(int(value) > 0 for value in values.values())


def test_hook_scope_matches_makefile() -> None:
    assert _hook_array("lint_paths") == _make_variable("RUFF_LINT_PATHS")
    assert _hook_array("format_paths") == _make_variable("RUFF_FORMAT_PATHS")
    assert os.access(HOOK, os.X_OK), "the hook must be executable"


# --- pre-commit hook (real ruff + git) --------------------------------------


def _ruff() -> str | None:
    found = shutil.which("ruff")
    if found:
        return found
    local = Path(sys.executable).with_name("ruff")
    return str(local) if local.exists() else None


needs_ruff = pytest.mark.skipif(_ruff() is None, reason="no ruff")


def _clean_env(**extra: str) -> dict[str, str]:
    # If the tests run inside a git hook, GIT_DIR/GIT_INDEX_FILE point at the real
    # repo instead of the temporary one.
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(extra)
    return env


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, env=_clean_env(), check=True)  # noqa: S607


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    shutil.copy(REPO / "ruff.toml", tmp_path / "ruff.toml")
    return tmp_path


def _write(repo: Path, relative: str, content: str, *, stage: bool = True) -> None:
    path = repo / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    if stage:
        _git(repo, "add", relative)


def _hook(repo: Path, **env: str) -> subprocess.CompletedProcess[str]:
    ruff = _ruff()
    assert ruff
    return subprocess.run(
        [BASH, str(HOOK)],
        cwd=repo,
        env=_clean_env(**({"AKORT_RUFF": ruff} | env)),
        capture_output=True,
        text=True,
        check=False,
    )


@needs_ruff
def test_hook_rejects_lint_error(repo: Path) -> None:
    _write(repo, "backend/app/service.py", "import os\n")

    result = _hook(repo)

    assert result.returncode == 1
    assert "backend/app/service.py" in result.stdout
    assert "F401" in result.stdout


@needs_ruff
def test_hook_rejects_unformatted_file(repo: Path) -> None:
    _write(repo, "training/common/step.py", "x=1\n")

    result = _hook(repo)

    assert result.returncode == 1
    assert "format difference: training/common/step.py" in result.stderr


@needs_ruff
def test_hook_checks_staged_content_not_worktree(repo: Path) -> None:
    _write(repo, "scripts/tool.py", "import os\n")
    _write(repo, "scripts/tool.py", "x = 1\n", stage=False)

    assert _hook(repo).returncode == 1

    _git(repo, "add", "scripts/tool.py")
    _write(repo, "scripts/tool.py", "import os\n", stage=False)

    assert _hook(repo).returncode == 0


def test_hook_does_not_pipe_staged_content_into_tools() -> None:
    """`git show | ruff`: ruff exited without reading input for an excluded file,
    `git show` got SIGPIPE (141) writing to the closed pipe, and pipefail rejected
    the commit with no explanation. Timing-dependent: every time on macOS, rarely
    on fast Linux (2026-11-22)."""
    text = HOOK.read_text(encoding="utf-8")
    assert not re.search(r'git show [^\n]*\|\s*"\$(ruff|prettier)"', text)


@needs_ruff
def test_hook_follows_scope_and_excludes(repo: Path) -> None:
    _write(repo, "backend/app/ok.py", "x = 1\n")
    # ruff.toml extend-exclude: generated migration files
    _write(repo, "backend/alembic/versions/0001_x.py", "import os\nx=1\n")
    # In lint scope, not in format scope (same as make lint-backend)
    _write(repo, "backend/alembic/env.py", "x=1\n")
    # Out-of-scope directory
    _write(repo, "docs/example.py", "import os\nx=1\n")

    result = _hook(repo)

    assert result.returncode == 0, result.stdout + result.stderr


@needs_ruff
def test_hook_reports_skipped_prettier_without_node_modules(repo: Path) -> None:
    _write(repo, "frontend/src/page.ts", "const a = 1\n")

    result = _hook(repo)

    assert result.returncode == 0
    assert "prettier check SKIPPED (1 file(s))" in result.stderr


def test_hook_fails_without_ruff(repo: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    git = shutil.which("git")
    assert git
    bin_dir = tmp_path_factory.mktemp("bin")
    (bin_dir / "git").symlink_to(git)
    _write(repo, "backend/app/ok.py", "x = 1\n")

    result = subprocess.run(
        [BASH, str(HOOK)],
        cwd=repo,
        env=_clean_env(PATH=str(bin_dir)),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "ruff not found" in result.stderr


@needs_ruff
def test_hook_rejects_a_large_new_file_but_not_an_existing_one(repo: Path) -> None:
    _write(repo, "docs/big.json", "x" * (513 * 1024))

    result = _hook(repo)

    assert result.returncode == 1
    assert "large file: docs/big.json (513 KB > 512 KB)" in result.stderr

    _git(
        repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--no-verify", "-m", "x"
    )
    _write(repo, "docs/big.json", "y" * (600 * 1024))

    assert _hook(repo).returncode == 0, "an existing large file can be updated"


@needs_ruff
def test_hook_rejects_unresolved_merge_conflict_even_in_a_large_file(repo: Path) -> None:
    # Early match in a large file: with grep -q, SIGPIPE + pipefail would swallow the match.
    conflict = "<<<<<<< HEAD\na\n=======\nb\n>>>>>>> dal\n" + "satir\n" * 40_000
    _write(repo, "docs/notes.md", conflict)

    result = _hook(repo)

    assert result.returncode == 1
    assert "merge conflict marker: docs/notes.md" in result.stderr
