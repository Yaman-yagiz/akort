"""Built images and images allowed to run are the SAME set (M5).

BUG-DEPLOY-5: the `local_docker` allowlist was written by hand and lacked the HF Hub
export and RAG indexing images; both features were refused with "Image allowlist'te
degil". Also `make build-export` tried to build a Dockerfile that does NOT EXIST in
the repository (`Dockerfile.gguf`, never committed because of the `*.gguf` pattern
in `.gitignore`).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BUILD_LINE = re.compile(r"docker build\b[^\n]*?-f (\S+)[^\n]*?-t (\S+) \.")
# Bases used only in FROM are never run; they must not be in the allowlist.
BASE_IMAGES = {"training-base", "training-base-cpu"}


def _makefile_builds() -> dict[str, str]:
    """image tag -> Dockerfile path (every `docker build` in the Makefile)."""
    text = (REPO / "Makefile").read_text(encoding="utf-8").replace("\\\n", " ")
    builds: dict[str, str] = {}
    for dockerfile, tag in BUILD_LINE.findall(text):
        builds[tag] = dockerfile
    assert builds, "no docker build line found in the Makefile"
    return builds


def _name(tag: str) -> str:
    return tag.split("/", 1)[1].split(":", 1)[0]


def test_every_allowed_image_has_a_build_target() -> None:
    from app.compute.local_docker import allowed_images

    built = set(_makefile_builds())
    missing = sorted(allowed_images() - built)
    assert not missing, f"image in the allowlist but not built by the Makefile: {missing}"


def test_every_built_runtime_image_is_allowed() -> None:
    from app.compute.local_docker import allowed_images

    allowed = allowed_images()
    extra = sorted(
        tag for tag in _makefile_builds() if _name(tag) not in BASE_IMAGES and tag not in allowed
    )
    assert not extra, f"image built but not allowed to run: {extra}"
    assert not any(_name(tag) in BASE_IMAGES for tag in allowed)


def test_every_dockerfile_in_the_makefile_is_in_the_repository() -> None:
    missing = [path for path in set(_makefile_builds().values()) if not (REPO / path).is_file()]
    assert not missing, f"Dockerfile built by the Makefile but missing from the repo: {missing}"
    if shutil.which("git") is None:
        return
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", "training/export/Dockerfile.gguf"],  # noqa: S607
        cwd=REPO,
        capture_output=True,
        check=False,
    )
    assert ignored.returncode == 1, "Dockerfile.gguf is swallowed by .gitignore"
