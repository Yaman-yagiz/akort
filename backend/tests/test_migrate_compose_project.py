"""scripts/migrate_compose_project.sh: no data is lost when the project name changes.

The script is tried on randomly prefixed THROWAWAY volumes without touching the
running stack AT ALL (`--from`/`--to`): the real `mtp_*` / `akort_*`
volumes are not accessed; the .env and image tag steps are turned off.
"""

from __future__ import annotations

import subprocess
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "migrate_compose_project.sh"
HELPER = "alpine"


def _docker(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args],  # noqa: S607
        capture_output=True,
        text=True,
        check=check,
        timeout=120,
    )


def _migrate(source: str, target: str, *extra: str) -> subprocess.CompletedProcess[str]:
    command = ["bash", str(SCRIPT), "--from", source, "--to", target, "--no-env", "--no-retag"]
    return subprocess.run(
        [*command, *extra],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
        env={"PATH": "/usr/local/bin:/usr/bin:/bin:/opt/homebrew/bin", "HELPER_IMAGE": HELPER},
    )


@pytest.fixture
def prefixes() -> Iterator[tuple[str, str]]:
    if _docker("image", "inspect", HELPER, check=False).returncode != 0:
        pytest.skip(f"{HELPER} image not present locally (the test does not pull images)")
    token = uuid.uuid4().hex[:8]
    source, target = f"migsrc{token}", f"migdst{token}"
    yield source, target
    names = _docker("volume", "ls", "-q", check=False).stdout.split()
    leftovers = [n for n in names if n.startswith((f"{source}_", f"{target}_"))]
    if leftovers:
        _docker("volume", "rm", "-f", *leftovers, check=False)


def _seed(volume: str, content: str) -> None:
    _docker("volume", "create", volume)
    _docker(
        "run", "--rm", "-v", f"{volume}:/v", HELPER,
        "sh", "-c", f"mkdir -p /v/alt && echo '{content}' > /v/alt/veri.txt && chown 999:999 /v/alt/veri.txt",
    )  # fmt: skip


def _read(volume: str) -> str:
    return _docker(
        "run", "--rm", "-v", f"{volume}:/v:ro", HELPER, "sh", "-c",
        "cat /v/alt/veri.txt; stat -c '%u' /v/alt/veri.txt",
    ).stdout  # fmt: skip


def test_dry_run_changes_nothing(prefixes: tuple[str, str]) -> None:
    source, target = prefixes
    _seed(f"{source}_postgres-data", "veritabani")
    result = _migrate(source, target, "--dry-run")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[dry-run]" in result.stdout
    assert _docker("volume", "inspect", f"{target}_postgres-data", check=False).returncode != 0


def test_copies_preserve_content_and_ownership_and_keep_the_source(
    prefixes: tuple[str, str],
) -> None:
    source, target = prefixes
    _seed(f"{source}_postgres-data", "veritabani")
    _seed(f"{source}_workspaces", "is-dizini")

    result = _migrate(source, target)
    assert result.returncode == 0, result.stdout + result.stderr
    assert _read(f"{target}_postgres-data").split() == ["veritabani", "999"]
    assert _read(f"{target}_workspaces").split() == ["is-dizini", "999"]
    # The source is NOT DELETED; the delete command is only printed.
    assert _read(f"{source}_postgres-data").split() == ["veritabani", "999"]
    assert f"docker volume rm {source}_postgres-data" in result.stdout
    labels = _docker(
        "volume", "inspect", "-f", "{{index .Labels \"com.docker.compose.project\"}}",
        f"{target}_postgres-data",
    ).stdout.strip()  # fmt: skip
    assert labels == target


def test_a_non_empty_target_is_never_overwritten(prefixes: tuple[str, str]) -> None:
    source, target = prefixes
    _seed(f"{source}_postgres-data", "eski")
    _seed(f"{target}_postgres-data", "yeni-kurulumun-verisi")

    result = _migrate(source, target)
    assert result.returncode == 1
    assert "is NOT empty" in result.stdout
    assert _read(f"{target}_postgres-data").split()[0] == "yeni-kurulumun-verisi"


def test_a_volume_in_use_blocks_the_copy(prefixes: tuple[str, str]) -> None:
    source, target = prefixes
    volume = f"{source}_redis-data"
    _seed(volume, "canli")
    name = f"{source}-canli"
    _docker("run", "-d", "--name", name, "-v", f"{volume}:/data", HELPER, "sleep", "60")
    try:
        result = _migrate(source, target)
    finally:
        _docker("rm", "-f", name, check=False)
    assert result.returncode == 1
    assert "is in use" in result.stdout
    assert _docker("volume", "inspect", f"{target}_redis-data", check=False).returncode != 0
