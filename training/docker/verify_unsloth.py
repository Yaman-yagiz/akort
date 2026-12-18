"""VERIFIES version compatibility while the Unsloth image builds; a mismatch fails the build.

Runs without a GPU (`import unsloth` needs a GPU; here only package metadata
is read). Checks:

  1. unsloth and unsloth_zoo match the pins in the repo (requirements-unsloth.txt).
  2. The torch family matches the base (constraints-base.txt): the Unsloth
     install did not replace the CUDA torch.
  3. The platform's shared pins (transformers, peft, datasets, bitsandbytes,
     accelerate, trl) match the template image: both backends run the same versions.
  4. EVERY dependency of unsloth and unsloth_zoo that applies in this environment
     is installed and within its version range. The one deliberate exception:
     xformers on the NGC base (UNSLOTH_XFORMERS empty; the PyPI wheel does not
     match NGC torch).
"""

from __future__ import annotations

import os
import re
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

APP = Path("/app")
PIN = re.compile(r"^\s*([A-Za-z0-9_.\-]+)==([^\s#;]+)")
# In base images triton sometimes comes under the name `pytorch-triton`.
ALIASES = {"triton": ("triton", "pytorch-triton")}
SHARED = ("transformers", "peft", "datasets", "bitsandbytes", "accelerate")


def pins(path: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    if not path.is_file():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        match = PIN.match(line)
        if match:
            found[canonicalize_name(match.group(1))] = match.group(2)
    return found


def installed(name: str) -> str | None:
    for candidate in ALIASES.get(canonicalize_name(name), (name,)):
        try:
            return metadata.version(candidate)
        except metadata.PackageNotFoundError:
            continue
    return None


def collect_problems(
    app: Path,
    *,
    environment: dict[str, str] | None = None,
    requires: Any = metadata.requires,
    version_of: Any = installed,
    with_xformers: bool = False,
) -> list[str]:
    """Inconsistencies (empty: the image is consistent)."""
    problems: list[str] = []
    core = pins(app / "requirements-unsloth.txt")
    for name in ("unsloth", "unsloth-zoo"):
        want, have = core.get(name), version_of(name)
        if want is None or have != want:
            problems.append(f"{name}: pinned {want}, installed {have}")

    for name, want in pins(app / "constraints-base.txt").items():
        have = version_of(name)
        if have != want:
            problems.append(f"{name}: base {want}, now {have} (the torch family must not change)")

    shared = pins(app / "requirements-train.txt")
    shared.update(pins(app / "requirements-unsloth-deps.txt"))
    for name in (*SHARED, "trl"):
        want, have = shared.get(canonicalize_name(name)), version_of(name)
        if want is not None and have != want:
            problems.append(f"{name}: shared pin {want}, installed {have}")

    marker_environment = {**(environment or default_environment()), "extra": ""}
    omitted = set() if with_xformers else {"xformers"}
    for package in ("unsloth", "unsloth_zoo"):
        for raw in requires(package) or []:
            requirement = Requirement(raw)
            if requirement.marker is not None and not requirement.marker.evaluate(
                marker_environment
            ):
                continue
            name = canonicalize_name(requirement.name)
            if name in omitted:
                print(f"  deliberately not installed: {requirement} ({package})")
                continue
            have = version_of(requirement.name)
            if have is None:
                problems.append(f"{package} -> {requirement}: not installed")
            elif not requirement.specifier.contains(have, prereleases=True):
                problems.append(f"{package} -> {requirement}: installed {have}")
    return problems


# AGPL-3.0 licensed apps of the unsloth distribution that training does not use.
EXTRA_TOP_LEVEL = ("studio/", "unsloth_cli/")


def prune_extras(distribution: str = "unsloth") -> int:
    """Delete the Unsloth Studio and CLI directories; return the deleted file count.

    Only directories with these top-level names in the `unsloth` distribution's
    RECORD are deleted; `import unsloth` does not load them.
    """
    import shutil

    roots: set[Path] = set()
    removed = 0
    for entry in metadata.files(distribution) or []:
        name = str(entry)
        if name.startswith(EXTRA_TOP_LEVEL):
            removed += 1
            located = Path(str(entry.locate()))
            roots.add(located.parents[len(Path(name).parts) - 2])
    for root in sorted(roots):
        if root.name in {prefix.rstrip("/") for prefix in EXTRA_TOP_LEVEL} and root.is_dir():
            shutil.rmtree(root)
    names = ", ".join(root.name for root in sorted(roots))
    print(f"Removed Unsloth Studio/CLI: {removed} files ({names})")
    return removed


def main() -> int:
    if "--prune-extras" in sys.argv:
        prune_extras()
        return 0
    problems = collect_problems(APP, with_xformers=bool(os.environ.get("UNSLOTH_XFORMERS")))
    if problems:
        print("Unsloth image INCONSISTENT:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    summary = {
        name: installed(name) for name in ("unsloth", "unsloth-zoo", "torch", *SHARED, "trl")
    }
    print("Unsloth image consistent:", ", ".join(f"{k}={v}" for k, v in summary.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
