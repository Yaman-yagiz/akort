"""Derlenen imajlar ile calistirilmasina izin verilen imajlar AYNI kume (M5).

BUG-DEPLOY-5: `local_docker` allowlist'i elle yaziliydi ve HF Hub export'u
ile RAG indeksleme imajlarini icermiyordu; iki ozellik de "Image allowlist'te
degil" ile reddediliyordu. Ayrica `make build-export` depoda OLMAYAN bir
Dockerfile'i (`Dockerfile.gguf`, `.gitignore`daki `*.gguf` kalibi yuzunden
hic islenmemisti) derlemeye calisiyordu.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BUILD_LINE = re.compile(r"docker build\b[^\n]*?-f (\S+)[^\n]*?-t (\S+) \.")
# Yalnizca FROM olarak kullanilan tabanlar calistirilmaz; allowlist'te olmamali.
BASE_IMAGES = {"training-base", "training-base-cpu"}


def _makefile_builds() -> dict[str, str]:
    """imaj etiketi -> Dockerfile yolu (Makefile'daki her `docker build`)."""
    text = (REPO / "Makefile").read_text(encoding="utf-8").replace("\\\n", " ")
    builds: dict[str, str] = {}
    for dockerfile, tag in BUILD_LINE.findall(text):
        builds[tag] = dockerfile
    assert builds, "Makefile'da docker build satiri bulunamadi"
    return builds


def _name(tag: str) -> str:
    return tag.split("/", 1)[1].split(":", 1)[0]


def test_every_allowed_image_has_a_build_target() -> None:
    from app.compute.local_docker import allowed_images

    built = set(_makefile_builds())
    missing = sorted(allowed_images() - built)
    assert not missing, f"allowlist'te olup Makefile'da derlenmeyen imaj: {missing}"


def test_every_built_runtime_image_is_allowed() -> None:
    from app.compute.local_docker import allowed_images

    allowed = allowed_images()
    extra = sorted(
        tag for tag in _makefile_builds() if _name(tag) not in BASE_IMAGES and tag not in allowed
    )
    assert not extra, f"derlenen ama calistirilamayan imaj: {extra}"
    assert not any(_name(tag) in BASE_IMAGES for tag in allowed)


def test_every_dockerfile_in_the_makefile_is_in_the_repository() -> None:
    missing = [path for path in set(_makefile_builds().values()) if not (REPO / path).is_file()]
    assert not missing, f"Makefile'in derledigi ama depoda olmayan Dockerfile: {missing}"
    if shutil.which("git") is None:
        return
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", "training/export/Dockerfile.gguf"],  # noqa: S607
        cwd=REPO,
        capture_output=True,
        check=False,
    )
    assert ignored.returncode == 1, "Dockerfile.gguf .gitignore tarafindan yutuluyor"
