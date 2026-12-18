"""Source commit of the images, and the repro bundle.

The repro bundle asked for the commit with `git rev-parse` inside the container; the
image had no `.git`. Live, all 191 repro bundles had `git.commit: null` and every run
was judged not reproducible with the "Git commit'i saptanamadi" (Git commit could not be
determined) blocker. The commit is now written into the image at build time (OCI
revision label, `AKORT_GIT_REVISION` in the API/worker).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from app.compute import get_provider
from app.core import build_info
from app.services import repro

from .test_deploy_config import _compose, _make_dry_run, needs_compose

REPO = Path(__file__).resolve().parents[2]
SHA = "0123456789abcdef0123456789abcdef01234567"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (SHA, {"commit": SHA, "dirty": False}),
        (f"{SHA}-dirty", {"commit": SHA, "dirty": True}),
        ("unknown", {"commit": None, "dirty": False}),
        ("", {"commit": None, "dirty": False}),
        (None, {"commit": None, "dirty": False}),
    ],
)
def test_the_revision_string_is_parsed(value: str | None, expected: dict[str, Any]) -> None:
    assert build_info.parse_revision(value) == expected


def _without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_repository(*_args: Any, **_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(stdout="")

    monkeypatch.setattr(repro.subprocess, "run", no_repository)


def test_inside_a_container_the_commit_comes_from_the_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _without_git(monkeypatch)
    monkeypatch.setenv(build_info.REVISION_ENV, SHA)
    info = repro._git_info()
    assert info["commit"] == SHA
    assert info["dirty"] is False
    assert info["source"] == "image"


def test_an_image_built_from_a_dirty_tree_still_blocks_reproducibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _without_git(monkeypatch)
    monkeypatch.setenv(build_info.REVISION_ENV, f"{SHA}-dirty")
    git = repro._git_info()
    assert git["dirty"] is True
    from .test_environment_fingerprint import _assess

    verdict = _assess(git=git)
    assert verdict["verdict"] == repro.NOT_REPRODUCIBLE
    assert any("kirli" in blocker.lower() for blocker in verdict["blockers"])


def test_an_image_without_a_revision_still_reports_the_missing_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _without_git(monkeypatch)
    monkeypatch.delenv(build_info.REVISION_ENV, raising=False)
    git = repro._git_info()
    assert git["commit"] is None
    from .test_environment_fingerprint import _assess

    verdict = _assess(git=git)
    assert any("commit" in blocker.lower() for blocker in verdict["blockers"])


def test_the_repository_wins_when_the_worker_runs_on_the_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if shutil.which("git") is None:
        pytest.skip("git yok")
    monkeypatch.setenv(build_info.REVISION_ENV, "f" * 40)
    monkeypatch.chdir(REPO)
    info = repro._git_info()
    assert info["source"] == "git"
    assert info["commit"] != "f" * 40


# --- Training image label ------------------------------------------------------


class _FakeImages:
    def __init__(self, labels: dict[str, str] | None) -> None:
        self.labels = labels

    def get(self, ref: str) -> SimpleNamespace:
        config = {"Labels": self.labels} if self.labels is not None else {}
        return SimpleNamespace(
            id="sha256:" + "b" * 64,
            attrs={"RepoDigests": [], "Created": "2026-10-08T00:00:00Z", "Config": config},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("labels", "revision", "dirty"),
    [
        ({build_info.REVISION_LABEL: SHA}, SHA, False),
        ({build_info.REVISION_LABEL: f"{SHA}-dirty"}, SHA, True),
        ({build_info.REVISION_LABEL: "unknown"}, None, False),
        (None, None, False),
    ],
)
async def test_the_training_image_label_is_recorded(
    monkeypatch: pytest.MonkeyPatch,
    labels: dict[str, str] | None,
    revision: str | None,
    dirty: bool,
) -> None:
    provider: Any = get_provider("local-docker")
    monkeypatch.setattr(provider, "_client", SimpleNamespace(images=_FakeImages(labels)))
    result = await provider.image_fingerprint("akort/training-x:1")
    assert result["resolved"] is True
    assert result["revision"] == revision
    assert result["revision_dirty"] is dirty


def test_a_training_image_without_a_revision_label_is_a_caveat() -> None:
    from .test_environment_fingerprint import RESOLVED_IMAGE, _assess

    unlabeled = {key: value for key, value in RESOLVED_IMAGE.items() if key != "revision"}
    verdict = _assess(image=unlabeled)
    assert verdict["verdict"] == repro.BEST_EFFORT
    assert any(build_info.REVISION_LABEL in caveat for caveat in verdict["caveats"])

    dirty = {**RESOLVED_IMAGE, "revision_dirty": True}
    verdict = _assess(image=dirty)
    assert verdict["verdict"] == repro.BEST_EFFORT
    assert any("kirli" in caveat.lower() for caveat in verdict["caveats"])


# --- Build paths ---------------------------------------------------------------


def test_the_revision_script_prints_a_commit_or_unknown() -> None:
    result = subprocess.run(
        [str(REPO / "scripts" / "git_revision.sh")],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert re.fullmatch(r"([0-9a-f]{40}(-dirty)?|unknown)", result.stdout.strip())


# Base images that never run. A label that changes with every commit changes the base's
# identity and would make all child images reinstall their pip layers
# (live: the tabular image re-downloaded xgboost on every build).
BASES = {"Dockerfile.base", "Dockerfile.base-cpu"}


def _dockerfiles() -> list[Path]:
    files = [REPO / "backend" / "Dockerfile", REPO / "frontend" / "Dockerfile"]
    training = sorted((REPO / "training").glob("**/Dockerfile*"))
    return files + [path for path in training if path.name not in BASES]


def test_base_images_do_not_carry_a_revision() -> None:
    for name in BASES:
        text = (REPO / "training" / name).read_text(encoding="utf-8")
        assert "ARG GIT_REVISION" not in text, name
    makefile = (REPO / "Makefile").read_text(encoding="utf-8")
    for line in makefile.splitlines():
        if "-f training/Dockerfile.base" in line:
            assert "REVISION_ARG" not in line, line


def test_every_platform_image_carries_its_revision() -> None:
    """The label must be in the LAST stage: an earlier stage is not carried into the final image."""
    for dockerfile in _dockerfiles():
        text = dockerfile.read_text(encoding="utf-8")
        last_stage = text[text.rindex("\nFROM ") :] if "\nFROM " in text else text
        assert "ARG GIT_REVISION" in last_stage, dockerfile
        assert f'{build_info.REVISION_LABEL}="${{GIT_REVISION}}"' in last_stage, dockerfile
    api = (REPO / "backend" / "Dockerfile").read_text(encoding="utf-8")
    assert f'ENV {build_info.REVISION_ENV}="${{GIT_REVISION}}"' in api


@pytest.mark.skipif(shutil.which("make") is None, reason="make yok")
def test_every_make_image_build_passes_the_revision() -> None:
    targets = ("build-training-all", "build-export", "build-training-unsloth")
    output = _make_dry_run(*targets, "GIT_REVISION=" + SHA)
    builds = [line for line in output.splitlines() if line.startswith("docker build")]
    assert builds
    for line in builds:
        if "-f training/Dockerfile.base" in line:
            continue
        assert f"--build-arg GIT_REVISION={SHA}" in line, line


@needs_compose
def test_compose_builds_pass_the_revision() -> None:
    services = _compose()["services"]
    built = {name: s["build"] for name, s in services.items() if "build" in s}
    assert built["api"]["args"]["GIT_REVISION"]
    assert built["web"]["args"]["GIT_REVISION"]


@needs_compose
def test_the_api_image_is_built_by_one_service_only() -> None:
    """Three services used to build the same tag in parallel. With Docker's containerd
    image store a fresh install then failed at random: `image already exists`."""
    services = _compose()["services"]
    image = services["api"]["image"]
    builders = [n for n, s in services.items() if "build" in s and s.get("image") == image]
    assert builders == ["api"]
    for name in ("worker-gpu", "worker-cpu"):
        assert services[name]["image"] == image
        assert services[name]["pull_policy"] == "never", name


@needs_compose
def test_dev_hot_reload_does_not_claim_the_image_commit() -> None:
    """In dev, the code comes via a bind mount; the image's commit is not the running code."""
    services = _compose("docker-compose.dev.yml")["services"]
    for name in ("api", "worker-gpu", "worker-cpu"):
        assert services[name]["environment"][build_info.REVISION_ENV] == "", name


def test_the_compose_wrapper_fills_the_revision() -> None:
    wrapper = (REPO / "scripts" / "compose.sh").read_text(encoding="utf-8")
    assert "scripts/git_revision.sh" in wrapper
    assert "export GIT_REVISION" in wrapper
