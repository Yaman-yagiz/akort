"""Unsloth imaji derlenirken surum uyumunu DOGRULAR; uyumsuzsa derleme duser.

GPU olmadan calisir (`import unsloth` GPU ister; burada yalnizca paket
metadatasi okunur). Denetlenenler:

  1. unsloth ve unsloth_zoo depodaki sabitlerle (requirements-unsloth.txt) ayni.
  2. torch ailesi tabandakiyle ayni (constraints-base.txt): Unsloth kurulumu
     CUDA'li torch'u degistirmemis.
  3. Platformun ortak sabitleri (transformers, peft, datasets, bitsandbytes,
     accelerate, trl) sablon imajindakiyle ayni: iki arka uc ayni surumle kosar.
  4. unsloth ve unsloth_zoo'nun bu ortamda gecerli HER bagimliligi kurulu ve
     surum araligini sagliyor. Bilincli tek istisna: NGC tabaninda xformers
     (UNSLOTH_XFORMERS bos; PyPI tekerlegi NGC torch'uyla eslesmez).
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
# Taban imajlarda triton bazen `pytorch-triton` adiyla gelir.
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
    """Tutarsizliklar (bos: imaj tutarli)."""
    problems: list[str] = []
    core = pins(app / "requirements-unsloth.txt")
    for name in ("unsloth", "unsloth-zoo"):
        want, have = core.get(name), version_of(name)
        if want is None or have != want:
            problems.append(f"{name}: sabit {want}, kurulu {have}")

    for name, want in pins(app / "constraints-base.txt").items():
        have = version_of(name)
        if have != want:
            problems.append(f"{name}: taban {want}, simdi {have} (torch ailesi degismemeli)")

    shared = pins(app / "requirements-train.txt")
    shared.update(pins(app / "requirements-unsloth-deps.txt"))
    for name in (*SHARED, "trl"):
        want, have = shared.get(canonicalize_name(name)), version_of(name)
        if want is not None and have != want:
            problems.append(f"{name}: ortak sabit {want}, kurulu {have}")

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
                print(f"  bilincli olarak kurulmadi: {requirement} ({package})")
                continue
            have = version_of(requirement.name)
            if have is None:
                problems.append(f"{package} -> {requirement}: kurulu degil")
            elif not requirement.specifier.contains(have, prereleases=True):
                problems.append(f"{package} -> {requirement}: kurulu {have}")
    return problems


# unsloth dagitiminin egitimde kullanilmayan, AGPL-3.0 lisansli uygulamalari.
EXTRA_TOP_LEVEL = ("studio/", "unsloth_cli/")


def prune_extras(distribution: str = "unsloth") -> int:
    """Unsloth Studio ve CLI dizinlerini siler; silinen dosya sayisi.

    Yalnizca `unsloth` dagitiminin KAYDINDA (RECORD) bu ust duzey adlarla
    gecen dizinler silinir; `import unsloth` onlari yuklemez.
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
    print(f"Unsloth Studio/CLI silindi: {removed} dosya ({names})")
    return removed


def main() -> int:
    if "--prune-extras" in sys.argv:
        prune_extras()
        return 0
    problems = collect_problems(APP, with_xformers=bool(os.environ.get("UNSLOTH_XFORMERS")))
    if problems:
        print("Unsloth imaji TUTARSIZ:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    summary = {
        name: installed(name) for name in ("unsloth", "unsloth-zoo", "torch", *SHARED, "trl")
    }
    print("Unsloth imaji tutarli:", ", ".join(f"{k}={v}" for k, v in summary.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
