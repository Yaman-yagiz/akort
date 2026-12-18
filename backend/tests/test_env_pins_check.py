"""Does the host environment check (scripts/check_env_pins.py) catch stale ones.

On the Mac `backend/.venv` and `training/.venv` were not refreshed automatically
when the repo was updated; SFT failed with an old transformers without a visible
cause. `make worker-host` refuses to start with this check.
"""

from __future__ import annotations

import importlib.util
import sys
from importlib import metadata
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parents[2]


def _tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_check_env_pins", REPO / "scripts" / "check_env_pins.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_only_exact_pins_are_checked(tmp_path: Path) -> None:
    requirements = tmp_path / "req.txt"
    requirements.write_text(
        "# yorum\ntorch>=2.5.0\nhttpx[http2]==1.0 ; python_version > '3'\nnumpy>=1.26,<2.2\n"
        "librosa==0.10.2.post1  # ses\n",
        encoding="utf-8",
    )
    assert _tool().pins(requirements) == {"httpx": "1.0", "librosa": "0.10.2.post1"}


def test_a_matching_env_passes_and_a_stale_one_is_named(tmp_path: Path) -> None:
    tool = _tool()
    installed = metadata.version("httpx")
    requirements = tmp_path / "req.txt"
    requirements.write_text(f"httpx=={installed}\n", encoding="utf-8")
    assert tool.main(["x", str(requirements)]) == 0

    requirements.write_text("httpx==0.0.1\n", encoding="utf-8")
    extra = tmp_path / "extra.txt"
    extra.write_text("yok-boyle-paket==1.0\n", encoding="utf-8")
    problems = tool.mismatches(requirements, extra)
    assert problems == [
        f"httpx: {installed} installed, the repository pins 0.0.1",
        "yok-boyle-paket: not installed (expected 1.0)",
    ]
    assert tool.main(["x", str(requirements), str(extra)]) == 1


def test_the_host_worker_target_checks_both_envs() -> None:
    makefile = (REPO / "Makefile").read_text(encoding="utf-8")
    target = makefile.split("worker-host: ##", 1)[1].split("\n.PHONY", 1)[0]
    # Collapse line continuations (`\` + newline) and indentation to a single space.
    target = " ".join(target.replace("\\\n", " ").split())
    assert (
        "$(BACKEND)/.venv/bin/python scripts/check_env_pins.py "
        "$(BACKEND)/requirements.txt $(BACKEND)/requirements-extra.txt"
    ) in target
    assert (
        "$(TRAINING)/.venv/bin/python scripts/check_env_pins.py "
        "$(TRAINING)/requirements-host-mac.txt"
    ) in target
    assert target.count("exit 1") >= 2
