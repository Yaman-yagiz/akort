"""P7: the effect of job container hardening in a REAL container.

The options the provider uses (`job_container_hardening`) are applied as-is to
an alpine container and measured from inside: capabilities, privilege
escalation, read-only root, writable tmpfs mounts, process limit, private IPC
and /dev/shm.
"""

from __future__ import annotations

import pytest

from .conftest import requires_docker

PROBE = r"""
set -u
echo "cap=$(awk '/^CapEff/ {print $2}' /proc/self/status)"
echo "nnp=$(awk '/^NoNewPrivs/ {print $2}' /proc/self/status)"
touch /koke-yazma 2>/dev/null && echo "root=yazilabilir" || echo "root=salt-okunur"
touch /tmp/a /home/trainer/a && echo "tmpfs=yazilabilir" || echo "tmpfs=yazilamaz"
for d in /tmp /home/trainer; do
  cp /bin/busybox "$d/true" && "$d/true" && echo "exec_$d=evet" || echo "exec_$d=hayir"
done
echo "home_owner=$(stat -c %u /home/trainer)"
if [ -f /sys/fs/cgroup/pids.max ]; then echo "pids=$(cat /sys/fs/cgroup/pids.max)";
else echo "pids=$(cat /sys/fs/cgroup/pids/pids.max)"; fi
echo "shm_kb=$(df -k /dev/shm | awk 'NR==2 {print $2}')"
echo "uid=$(id -u)"
"""


def _docker_image(name: str) -> bool:
    import subprocess

    return (
        subprocess.run(
            ["docker", "image", "inspect", name],  # noqa: S607
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )


@requires_docker
@pytest.mark.skipif(not _docker_image("alpine"), reason="alpine imaji yerelde yok (test cekmez)")
def test_the_hardening_holds_inside_a_real_container(monkeypatch: pytest.MonkeyPatch) -> None:
    import docker
    from app.compute.local_docker import job_container_hardening
    from app.core.config import settings

    monkeypatch.setattr(settings, "job_shm_size", "64m")
    monkeypatch.setattr(settings, "job_pids_limit", 300)
    options = job_container_hardening()
    client = docker.from_env()
    container = client.containers.run(
        "alpine",
        ["sh", "-c", PROBE],
        user="1000:1000",
        detach=True,
        **options,
    )
    try:
        container.wait(timeout=60)
        output = container.logs().decode()
        inspected = client.api.inspect_container(container.id)["HostConfig"]
    finally:
        container.remove(force=True)
    facts = dict(line.split("=", 1) for line in output.split() if "=" in line)
    assert facts["cap"] == "0000000000000000", output
    assert facts["nnp"] == "1", output
    assert facts["root"] == "salt-okunur", output
    assert facts["tmpfs"] == "yazilabilir", output
    # Triton loads the module it compiles from ~/.triton/cache: noexec broke
    # vLLM and 4-bit training (Docker adds noexec unless `exec` is written).
    assert facts["exec_/tmp"] == "evet", output
    assert facts["exec_/home/trainer"] == "evet", output
    assert facts["home_owner"] == "1000", output
    assert facts["pids"] == "300", output
    assert 60 * 1024 <= int(facts["shm_kb"]) <= 64 * 1024, output
    assert facts["uid"] == "1000"
    assert inspected["IpcMode"] == "private"
    assert inspected["ReadonlyRootfs"] is True
    assert inspected["CapDrop"] == ["ALL"]
