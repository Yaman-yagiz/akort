"""Code hygiene gates that run before the tests: unused code and end of life.

`scripts/deadcode.py` (vulture) and `scripts/check_eol.py` are tested in temporary
directories with the real tools: the gate finds what it should, does not report what
it should not (framework hooks, code used in tests), and the allow/accept lists do
not rot.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        f"_hygiene_{name}", REPO / "scripts" / f"{name}.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclass fields look the module up by name
    spec.loader.exec_module(module)
    return module


# --- unused code (vulture) ----------------------------------------------------


@pytest.fixture
def deadcode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    pytest.importorskip("vulture")
    module = _load("deadcode")
    (tmp_path / "app").mkdir()
    (tmp_path / "tests").mkdir()
    monkeypatch.setattr(module, "REPO", tmp_path)
    monkeypatch.setattr(module, "SOURCES", ("app",))
    monkeypatch.setattr(module, "MIGRATIONS", ())
    monkeypatch.setattr(module, "TESTS", ("tests",))
    monkeypatch.setattr(module, "IGNORE_NAMES", {"hook_*": "cerceve adla cagirir"})
    monkeypatch.setattr(module, "TEST_ONLY_OK", {})
    return module


SERVICE = (
    "def used():\n    return 1\n\n\n"
    "def tested_only():\n    return 2\n\n\n"
    "def unused():\n    return 3\n\n\n"
    "def hook_ping():\n    return 4\n\n\n"
    "class Orphan:\n    pass\n\n\n"
    "VALUE = used()\n"
)
TEST_SERVICE = (
    "from app.service import tested_only\n\n\ndef test_it():\n    assert tested_only() == 2\n"
)


def _flagged(out: str, prefix: str) -> set[str]:
    return {line.split("'")[1] for line in out.splitlines() if line.startswith(prefix)}


def test_deadcode_reports_unused_and_test_only_definitions(
    deadcode: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "app" / "service.py").write_text(SERVICE, encoding="utf-8")
    (tmp_path / "tests" / "test_service.py").write_text(TEST_SERVICE, encoding="utf-8")

    assert deadcode.main() == 1
    out = capsys.readouterr().out

    assert _flagged(out, "UNUSED") == {"unused", "Orphan"}, out
    # Called only in tests: the test exercises a path the product does not run.
    assert _flagged(out, "TEST-ONLY") == {"tested_only"}, out
    assert "hook_ping" not in out, "an allowed hook is not reported"


def test_deadcode_accepts_a_documented_test_helper(
    deadcode: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "app" / "service.py").write_text(SERVICE, encoding="utf-8")
    (tmp_path / "tests" / "test_service.py").write_text(TEST_SERVICE, encoding="utf-8")
    monkeypatch.setattr(deadcode, "TEST_ONLY_OK", {"app/service.py:tested_only": "test kancasi"})

    deadcode.main()
    out = capsys.readouterr().out
    assert _flagged(out, "TEST-ONLY") == set(), out

    monkeypatch.setattr(
        deadcode,
        "TEST_ONLY_OK",
        {"app/service.py:tested_only": "test kancasi", "app/service.py:gone": "artik yok"},
    )
    deadcode.main()
    assert "STALE ALLOWANCE scripts/deadcode.py TEST_ONLY_OK['app/service.py:gone']" in (
        capsys.readouterr().out
    )


def test_deadcode_rejects_a_stale_allowance(
    deadcode: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "app" / "service.py").write_text(
        "def used():\n    return 1\n\n\nVALUE = used()\n", encoding="utf-8"
    )
    monkeypatch.setattr(deadcode, "IGNORE_NAMES", {"hook_*": "artik boyle bir kanca yok"})

    assert deadcode.main() == 1
    assert "STALE ALLOWANCE scripts/deadcode.py IGNORE_NAMES['hook_*']" in capsys.readouterr().out

    monkeypatch.setattr(deadcode, "IGNORE_NAMES", {})
    assert deadcode.main() == 0


def test_deadcode_passes_on_the_repository() -> None:
    pytest.importorskip("vulture")
    assert _load("deadcode").main() == 0


def test_deadcode_skips_local_virtualenvs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A virtual environment in the root directory is not source. training/.venv, set up
    on the Mac for host training, was scanned and vulture failed with a RecursionError
    in a sympy file (2026-11-22)."""
    pytest.importorskip("vulture")
    deadcode = _load("deadcode")
    root = tmp_path.resolve()
    vendored = root / "training" / ".venv" / "lib" / "site-packages" / "pkg"
    vendored.mkdir(parents=True)
    (vendored / "mod.py").write_text("def vendored_helper():\n    pass\n", encoding="utf-8")
    (root / "training" / "job.py").write_text("def unused_helper():\n    pass\n", encoding="utf-8")
    monkeypatch.setattr(deadcode, "REPO", root)

    names = {item.name for item in deadcode.scan(("training",))}

    assert names == {"unused_helper"}


# --- end of life (EOL) ----------------------------------------------------------

TODAY = date(2026, 10, 21)
DATA: dict[str, Any] = {
    "fetched": "2026-10-21",
    "products": {
        "python": [
            {"cycle": "3.12", "eol": "2028-10-31"},
            {"cycle": "3.10", "eol": "2026-10-04"},
            {"cycle": "3.11", "eol": "2027-01-31"},
        ],
        "redis": [
            {"cycle": "7.4", "eol": "2029-12-01"},
            {"cycle": "7.10", "eol": "2030-01-01"},
            {"cycle": "6.2", "eol": "2025-01-01"},
        ],
    },
}


@pytest.fixture
def eol(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module = _load("check_eol")
    rule = module.Rule
    monkeypatch.setattr(
        module,
        "RULES",
        (
            rule("python", ("Dockerfile",), r"^FROM python:(\d+\.\d+)-"),
            rule(
                "redis",
                ("infra/docker-compose.yml",),
                r"image: redis:(\d+(?:\.\d+)?)",
                module._newest_in_major,
            ),
        ),
    )
    monkeypatch.setattr(module, "TRACKED_IMAGES", {"python", "redis"})
    monkeypatch.setattr(module, "UNTRACKED", {"acme/*": "kendi imajimiz"})
    monkeypatch.setattr(module, "WAIVERS", {})
    (tmp_path / "infra").mkdir()
    (tmp_path / "frontend").mkdir()
    (tmp_path / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")
    (tmp_path / "infra" / "docker-compose.yml").write_text(
        "services:\n  r:\n    image: redis:7-alpine\n  a:\n    image: acme/api:1\n",
        encoding="utf-8",
    )
    _npm(tmp_path, {})
    return module


def _npm(root: Path, deprecated: dict[str, str]) -> None:
    (root / "frontend" / "package.json").write_text(
        json.dumps({"dependencies": {"charts": "^2"}}), encoding="utf-8"
    )
    packages: dict[str, Any] = {"": {}, "node_modules/charts": {"version": "2.0.0"}}
    packages["node_modules/old-shim"] = {"version": "1.0.0"}
    for name, message in deprecated.items():
        packages[f"node_modules/{name}"]["deprecated"] = message
    (root / "frontend" / "package-lock.json").write_text(
        json.dumps({"packages": packages}), encoding="utf-8"
    )


def test_eol_passes_supported_runtimes(eol: ModuleType, tmp_path: Path) -> None:
    report = eol.check(tmp_path, DATA, TODAY)

    assert report.errors == [] and report.warnings == []
    assert report.info == ["acme/api: EOL not tracked (kendi imajimiz)"]


def test_eol_fails_an_ended_runtime_and_warns_before_the_end(
    eol: ModuleType, tmp_path: Path
) -> None:
    (tmp_path / "Dockerfile").write_text(
        "FROM python:3.10-slim\nFROM python:3.11-slim\n", encoding="utf-8"
    )

    report = eol.check(tmp_path, DATA, TODAY)

    assert report.errors == ["Dockerfile: python 3.10: end of life (2026-10-04)"]
    assert report.warnings == ["Dockerfile: python 3.11: end of life on 2027-01-31 (102 days)"]


def test_eol_floating_major_tag_uses_its_newest_cycle(eol: ModuleType) -> None:
    cycles = DATA["products"]["redis"]

    assert eol._newest_in_major("7", cycles) == "7.10", "not 7.4: versions sort numerically"
    assert eol._newest_in_major("6.2", cycles) == "6.2"


def test_eol_fails_when_a_rule_no_longer_matches(eol: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "Dockerfile").write_text("FROM debian:13\n", encoding="utf-8")

    report = eol.check(tmp_path, DATA, TODAY)

    assert any("rule 'python' did not match" in error for error in report.errors), report.errors
    assert any("untracked image 'debian'" in error for error in report.errors), report.errors


def test_eol_rejects_a_stale_untracked_entry(
    eol: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(eol, "UNTRACKED", {"acme/*": "kendi imajimiz", "gone/proxy": "kaldirildi"})

    report = eol.check(tmp_path, DATA, TODAY)

    assert report.errors == ["UNTRACKED['gone/proxy'] is stale: the image is no longer used"]


def test_eol_deprecated_npm_packages(
    eol: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _npm(tmp_path, {"charts": "2.x artik gelistirilmiyor", "old-shim": "yerine x kullanin"})

    report = eol.check(tmp_path, DATA, TODAY)
    assert report.errors == ["npm charts 2.0.0: 2.x artik gelistirilmiyor"]
    assert report.warnings == ["npm old-shim 1.0.0: yerine x kullanin (transitive dependency)"]

    monkeypatch.setattr(eol, "WAIVERS", {"npm:charts": ("2026-12-31", "gecis planli")})
    report = eol.check(tmp_path, DATA, TODAY)
    assert report.errors == []
    assert report.accepted == [
        "npm charts 2.0.0: 2.x artik gelistirilmiyor -> waived until 2026-12-31: gecis planli"
    ]

    report = eol.check(tmp_path, DATA, date(2027, 1, 1))
    assert report.errors == [
        "npm charts 2.0.0: 2.x artik gelistirilmiyor (waiver expired 2026-12-31: gecis planli)"
    ]
