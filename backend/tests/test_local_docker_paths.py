"""Container path of the local-docker provider (M2, M3, M5, S4, S6).

No real Docker daemon is used: instead of `docker.from_env()` a fake client that
records calls is given, and WHAT the provider tells the daemon is checked.

- M2 / BUG-DEPLOY-2: the job directory is mounted as the RUN SUBDIRECTORY of the
  named volume the worker writes to (or bind-mounted directly if the host has the same path).
- M3 / BUG-DEPLOY-3: the HF cache is mounted and HF_HOME points to it.
- M5 / BUG-DEPLOY-5: the allowlist takes template + export + RAG images from one source.
- An image is NEVER pulled; if missing, an explicit "build it" error.
- S4 / S6: memory cap environment variables, cgroup limit for a GPU-less job, free
  memory gate.
"""

from __future__ import annotations

import types
import uuid
from pathlib import Path
from typing import Any

import pytest
from app.compute import local_docker
from app.compute.base import RunSpec, S3Credentials
from app.core.config import settings


class FakeContainer:
    def __init__(self) -> None:
        self.id = "c0ffee" * 10
        self.started = False
        self.removed = False

    def start(self) -> None:
        self.started = True

    def remove(self, force: bool = False) -> None:
        self.removed = True


class FakeDocker:
    """As much of `docker.DockerClient` as the provider uses."""

    def __init__(
        self,
        *,
        images: set[str],
        api_version: str = "1.47",
        networks: dict[str, bool] | None = None,
        attached: dict[str, set[str]] | None = None,
    ) -> None:
        self._images = images
        self.created: list[dict[str, Any]] = []
        self.api = types.SimpleNamespace(api_version=api_version)
        # Network name -> `Internal`. Default: compose's three networks.
        self._networks = (
            {"akort_internal": False, "akort_isolated": True, "akort_egress": False}
            if networks is None
            else networks
        )
        # Network name -> attached compose services (as in compose).
        self._attached = (
            {
                "akort_internal": {"postgres", "redis", "minio", "mlflow", "api"},
                "akort_isolated": {"minio", "mlflow", "api"},
                "akort_egress": {"minio", "mlflow", "api"},
            }
            if attached is None
            else attached
        )
        outer = self

        class _Images:
            def get(self, ref: str) -> Any:
                if ref not in outer._images:
                    import docker.errors

                    raise docker.errors.ImageNotFound(f"missing: {ref}")
                return types.SimpleNamespace(id="sha256:abc", attrs={})

            def pull(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover
                raise AssertionError("the image must NOT BE PULLED")

        class _Containers:
            def create(self, image: str, **kwargs: Any) -> FakeContainer:
                outer.created.append({"image": image, **kwargs})
                return FakeContainer()

            def run(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover
                raise AssertionError("containers.run may pull the image; create must be used")

            def list(self, *, filters: dict[str, str], **kwargs: Any) -> list[Any]:
                service = filters["label"].split("=", 1)[1]
                members = outer._attached.get(filters["network"], set())
                return [types.SimpleNamespace(name=service)] if service in members else []

        class _Networks:
            def get(self, name: str) -> Any:
                if name not in outer._networks:
                    import docker.errors

                    raise docker.errors.NotFound(f"no network: {name}")
                return types.SimpleNamespace(
                    name=name, attrs={"Name": name, "Internal": outer._networks[name]}
                )

        self.images = _Images()
        self.containers = _Containers()
        self.networks = _Networks()


@pytest.fixture
def workspace_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    root = tmp_path / "workspaces"
    root.mkdir()
    monkeypatch.setattr(settings, "host_workspace_root", str(root))
    monkeypatch.setattr(settings, "training_workspace_volume", "akort_workspaces")
    monkeypatch.setattr(settings, "training_hf_cache_volume", "akort_hf-cache")
    monkeypatch.setattr(settings, "training_cuda_memory_fraction", 0.0)
    monkeypatch.setattr(settings, "training_cpu_job_memory_limit_mb", 0)
    # The automatic host RAM limit is turned on in the tests at the end of this file.
    monkeypatch.setattr(settings, "training_job_memory_limit_mb", 0)
    monkeypatch.setattr(settings, "training_min_mem_available_mb", 0)
    # The local model directory in the developer's .env must not change the mount list.
    monkeypatch.setattr(settings, "local_models_dir", "")
    monkeypatch.setattr(settings, "ollama_models_dir", "")
    return root


# The job's temporary S3 identity (services/scoped_credentials.py). In the default
# `scoped` mode the provider refuses a spec without credentials.
FAKE_CREDENTIALS = S3Credentials(
    access_key_id="GECICIANAHTAR",
    secret_access_key="gecici-sir-degeri-123",
    session_token="gecici-oturum-anahtari-456",
)


def _spec(
    workspace: Path,
    *,
    image: str | None = None,
    gpu: bool = True,
    allow_egress: bool = False,
    credentials: S3Credentials | None = FAKE_CREDENTIALS,
) -> RunSpec:
    from app.templates import get_template

    template = get_template("llm-sft-lora")
    run_id = uuid.uuid4()
    return RunSpec(
        job_id=run_id,
        run_id=run_id,
        template_key=template.key,
        image_ref=image or template.image_ref,
        entrypoint=template.entrypoint,
        config={},
        workspace_path=str(workspace),
        job_token="t",
        gpu_required=gpu,
        allow_egress=allow_egress,
        s3_credentials=credentials,
    )


def _provider(monkeypatch: pytest.MonkeyPatch, client: FakeDocker) -> Any:
    provider = local_docker.LocalDockerProvider()
    monkeypatch.setattr(provider, "_docker", lambda: client)

    async def no_token(access: str) -> None:
        return None

    monkeypatch.setattr(local_docker, "hf_token_for", no_token)
    return provider


# --- mounts ------------------------------------------------------------------


def test_volume_mode_mounts_only_the_run_subdirectory(workspace_root: Path) -> None:
    mounts = local_docker._workspace_mounts(str(workspace_root / "run-1"))
    workspace, cache = mounts
    assert workspace["Type"] == "volume"
    assert workspace["Source"] == "akort_workspaces"
    assert workspace["Target"] == "/workspace"
    assert workspace["VolumeOptions"]["Subpath"] == "run-1"
    assert cache["Type"] == "volume" and cache["Source"] == "akort_hf-cache"
    assert cache["Target"] == local_docker.CONTAINER_HF_HOME


def test_bind_mode_uses_the_same_path_and_never_creates_it(
    workspace_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Datadir mode: the path is the same on the host. A Mount does not create a missing source."""
    monkeypatch.setattr(settings, "training_workspace_volume", "")
    monkeypatch.setattr(settings, "training_hf_cache_volume", "/srv/akort/hf-cache")
    workspace, cache = local_docker._workspace_mounts(str(workspace_root / "run-2"))
    assert workspace["Type"] == "bind"
    assert workspace["Source"] == str(workspace_root / "run-2")
    assert cache["Type"] == "bind" and cache["Source"] == "/srv/akort/hf-cache"


def test_a_workspace_outside_the_root_is_refused(workspace_root: Path) -> None:
    with pytest.raises(ValueError, match="is not under"):
        local_docker._workspace_mounts(str(workspace_root.parent / "baska"))
    with pytest.raises(ValueError):
        local_docker._workspace_mounts(str(workspace_root))


def test_hf_home_points_at_what_is_mounted(
    workspace_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The API's /cache/hf used to be passed but NOT MOUNTED (PermissionError)."""
    assert local_docker.container_hf_home() == "/cache/hf"
    monkeypatch.setattr(settings, "training_hf_cache_volume", "")
    assert local_docker.container_hf_home() == "/workspace/cache/hf"
    assert len(local_docker._workspace_mounts(str(workspace_root / "r"))) == 1


# --- allowlist (M5) ----------------------------------------------------------


def test_the_allowlist_is_built_from_every_image_user() -> None:
    from app.services.exports import EXPORT_IMAGES
    from app.templates import all_templates
    from app.workers.rag_runner import RAG_INDEX_IMAGE

    allowed = local_docker.allowed_images()
    assert set(EXPORT_IMAGES.values()) <= allowed, "export image missing (BUG-DEPLOY-5)"
    assert RAG_INDEX_IMAGE in allowed, "RAG indexing image missing (BUG-DEPLOY-5)"
    assert {t.image_ref for t in all_templates()} <= allowed


# --- launch ------------------------------------------------------------------


async def test_launch_creates_without_pulling_and_wires_the_paths(
    workspace_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = workspace_root / "run-3"
    workspace.mkdir()
    spec = _spec(workspace)
    client = FakeDocker(images={spec.image_ref})
    provider = _provider(monkeypatch, client)

    result = await provider.launch(spec)

    assert result.started is True
    (created,) = client.created
    assert created["image"] == spec.image_ref
    assert [m["Target"] for m in created["mounts"]] == ["/workspace", "/cache/hf"]
    assert created["mounts"][0]["VolumeOptions"]["Subpath"] == "run-3"
    assert created["working_dir"] == "/workspace"
    env = created["environment"]
    assert env["HF_HOME"] == "/cache/hf"
    assert env["WORKSPACE"] == "/workspace"
    assert env["MTP_UNIFIED_MEMORY"] == "0"
    assert "HF_XET_DISABLE_MEMORY_DERIVED_DOWNLOAD_BUFFERS" not in env
    assert "MTP_CUDA_MEMORY_FRACTION" not in env, "no ceiling is passed while it is off"
    # Freed large buffers do not stay in the container (model loading).
    assert env["MALLOC_MMAP_THRESHOLD_"] == "131072"
    assert "mem_limit" not in created
    assert created["device_requests"], "a GPU job must request a GPU"
    # P7: no host IPC, dropped capabilities, no privilege escalation, process cap,
    # read-only root (writable: job directory, HF cache, /tmp, $HOME).
    assert created["ipc_mode"] == "private"
    assert created["shm_size"] == settings.job_shm_size
    assert created["cap_drop"] == ["ALL"]
    assert created["security_opt"] == ["no-new-privileges:true"]
    assert created["pids_limit"] == settings.job_pids_limit
    assert created["read_only"] is True
    assert set(created["tmpfs"]) == {"/tmp", "/home/trainer"}  # noqa: S108 - inside the container
    assert "uid=1000" in created["tmpfs"]["/home/trainer"]
    assert "privileged" not in created and "cap_add" not in created


async def test_local_model_directories_are_mounted_read_only_at_the_same_path(
    workspace_root: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The catalog's `local_path` is valid in the container too (GitHub #4)."""
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(settings, "local_models_dir", str(models))
    # A configured but nonexistent directory is not mounted (Docker would create it as root).
    monkeypatch.setattr(settings, "ollama_models_dir", str(tmp_path / "ollama-yok"))
    workspace = workspace_root / "run-m"
    workspace.mkdir()
    spec = _spec(workspace)
    client = FakeDocker(images={spec.image_ref})

    await _provider(monkeypatch, client).launch(spec)

    (created,) = client.created
    mount = next(m for m in created["mounts"] if m["Target"] == str(models))
    assert mount["Type"] == "bind" and mount["Source"] == str(models)
    assert mount["ReadOnly"] is True
    assert [m["Target"] for m in created["mounts"]] == ["/workspace", "/cache/hf", str(models)]


async def test_a_writable_root_can_be_chosen_without_losing_the_rest(
    workspace_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If a template tries to write to the root and fails, the root can be made writable;
    the capability and IPC restrictions still apply."""
    monkeypatch.setattr(settings, "job_read_only_rootfs", False)
    workspace = workspace_root / "run-rw"
    workspace.mkdir()
    spec = _spec(workspace)
    client = FakeDocker(images={spec.image_ref})
    await _provider(monkeypatch, client).launch(spec)
    (created,) = client.created
    assert "read_only" not in created and "tmpfs" not in created
    assert created["cap_drop"] == ["ALL"] and created["ipc_mode"] == "private"


async def test_a_missing_image_is_an_error_not_a_pull(
    workspace_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _spec(workspace_root / "run-4")
    provider = _provider(monkeypatch, FakeDocker(images=set()))
    with pytest.raises(RuntimeError, match="worker never pulls images"):
        await provider.launch(spec)


async def test_an_image_outside_the_allowlist_is_refused(
    workspace_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _spec(workspace_root / "run-5", image="evil/miner:latest")
    client = FakeDocker(images={"evil/miner:latest"})
    provider = _provider(monkeypatch, client)
    with pytest.raises(PermissionError, match="allowlist"):
        await provider.launch(spec)
    assert client.created == []


async def test_an_old_daemon_cannot_silently_mount_the_whole_volume(
    workspace_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """API < 1.45 ignores Subpath and mounts the WHOLE volume: launch is refused."""
    workspace = workspace_root / "run-6"
    workspace.mkdir()
    spec = _spec(workspace)
    client = FakeDocker(images={spec.image_ref}, api_version="1.43")
    provider = _provider(monkeypatch, client)
    with pytest.raises(RuntimeError, match=r"1\.45"):
        await provider.launch(spec)
    assert client.created == []


async def test_memory_guard_settings_reach_the_container(
    workspace_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = workspace_root / "run-7"
    workspace.mkdir()
    monkeypatch.setattr(settings, "training_cuda_memory_fraction", 0.75)
    monkeypatch.setattr(settings, "vllm_gpu_memory_utilization", 0.5)
    monkeypatch.setattr(settings, "training_cpu_job_memory_limit_mb", 49152)
    gpu_spec = _spec(workspace)
    cpu_spec = _spec(workspace, gpu=False)
    client = FakeDocker(images={gpu_spec.image_ref})
    provider = _provider(monkeypatch, client)
    provider._unified_memory = True

    await provider.launch(gpu_spec)
    await provider.launch(cpu_spec)

    gpu_call, cpu_call = client.created
    assert gpu_call["environment"]["MTP_CUDA_MEMORY_FRACTION"] == "0.75"
    assert gpu_call["environment"]["MTP_VLLM_GPU_MEMORY_UTILIZATION"] == "0.5"
    assert gpu_call["environment"]["MTP_UNIFIED_MEMORY"] == "1"
    # The Hub download buffer does not grow with the machine's 128 GB (live: 10.6 GB).
    for call in (gpu_call, cpu_call):
        assert call["environment"]["HF_XET_DISABLE_MEMORY_DERIVED_DOWNLOAD_BUFFERS"] == "1"
    # cgroup does not limit CUDA: a GPU job gets NO memory limit.
    assert "mem_limit" not in gpu_call
    # A job not asking for a GPU (GGUF, RAG) gets a host RAM limit; no cap.
    assert cpu_call["mem_limit"] == "49152m" == cpu_call["memswap_limit"]
    assert "MTP_CUDA_MEMORY_FRACTION" not in cpu_call["environment"]
    assert not cpu_call["device_requests"]


# --- free memory gate (S6) ---------------------------------------------------


async def test_the_memory_gate_refuses_when_the_pool_is_short(
    workspace_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = workspace_root / "run-8"
    workspace.mkdir()
    monkeypatch.setattr(settings, "training_min_mem_available_mb", 16384)
    monkeypatch.setattr(settings, "training_memory_wait_seconds", 0)
    monkeypatch.setattr(local_docker, "available_memory_mb", lambda: 4096)
    spec = _spec(workspace)
    client = FakeDocker(images={spec.image_ref})
    provider = _provider(monkeypatch, client)
    with pytest.raises(local_docker.MemoryHeadroomError, match="4096 MB"):
        await provider.launch(spec)
    assert client.created == [], "no container may be created without memory"


async def test_the_memory_gate_waits_until_memory_frees_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    readings = iter([2000, 3000, 20000])
    monkeypatch.setattr(local_docker, "available_memory_mb", lambda: next(readings))
    seen = await local_docker.wait_for_memory_headroom(
        needed_mb=16384, timeout_seconds=5, poll_seconds=0.01
    )
    assert seen == 20000


async def test_the_memory_gate_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "training_min_mem_available_mb", 0)

    def boom() -> int:  # pragma: no cover
        raise AssertionError("a closed gate must not read memory")

    monkeypatch.setattr(local_docker, "available_memory_mb", boom)
    assert await local_docker.wait_for_memory_headroom() is None


# --- host RAM limit (automatic, 2026-10-07) ----------------------------------
#
# Arch (15 GB RAM, no swap): an unlimited RAG job grew to 8 GB and put the host under
# memory pressure; MinIO could not do disk I/O for 35 s. On a discrete GPU every job
# container now gets a limit of the free memory seen at start minus a reserve.


async def _launch_both(
    workspace_root: Path, monkeypatch: pytest.MonkeyPatch, *, unified: bool, free_mb: int
) -> list[dict[str, Any]]:
    workspace = workspace_root / f"run-ram-{uuid.uuid4().hex[:6]}"
    workspace.mkdir()
    monkeypatch.setattr(local_docker, "available_memory_mb", lambda: free_mb)
    gpu_spec = _spec(workspace)
    cpu_spec = _spec(workspace, gpu=False)
    client = FakeDocker(images={gpu_spec.image_ref})
    provider = _provider(monkeypatch, client)
    provider._unified_memory = unified
    await provider.launch(gpu_spec)
    await provider.launch(cpu_spec)
    return client.created


async def test_every_job_gets_a_host_ram_limit_from_the_free_memory(
    workspace_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "training_job_memory_limit_mb", -1)
    monkeypatch.setattr(settings, "training_job_memory_headroom_mb", 1536)
    created = await _launch_both(workspace_root, monkeypatch, unified=False, free_mb=9000)
    for call in created:
        assert call["mem_limit"] == "7464m" == call["memswap_limit"]
        # The script writes the limit to the job log; the label is for diagnosis.
        assert call["environment"]["MTP_HOST_MEMORY_LIMIT_MB"] == "7464"
        assert call["labels"]["akort.memory_limit_mb"] == "7464"


async def test_the_automatic_limit_never_drops_below_the_floor(
    workspace_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "training_job_memory_limit_mb", -1)
    created = await _launch_both(workspace_root, monkeypatch, unified=False, free_mb=2500)
    floor = f"{local_docker.JOB_MEMORY_LIMIT_FLOOR_MB}m"
    assert [call["mem_limit"] for call in created] == [floor, floor]


async def test_unified_memory_gpu_jobs_keep_the_cuda_cap_instead(
    workspace_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On unified memory cgroup does not limit CUDA allocation; a GPU job gets no limit."""
    monkeypatch.setattr(settings, "training_job_memory_limit_mb", -1)
    gpu_call, cpu_call = await _launch_both(
        workspace_root, monkeypatch, unified=True, free_mb=100_000
    )
    assert "mem_limit" not in gpu_call
    assert "MTP_HOST_MEMORY_LIMIT_MB" not in gpu_call["environment"]
    assert gpu_call["labels"]["akort.memory_limit_mb"] == "0"
    assert cpu_call["mem_limit"] == f"{100_000 - settings.training_job_memory_headroom_mb}m"


@pytest.mark.parametrize(("configured", "expected"), [(0, None), (6000, "6000m")])
async def test_the_limit_can_be_switched_off_or_fixed(
    workspace_root: Path, monkeypatch: pytest.MonkeyPatch, configured: int, expected: str | None
) -> None:
    monkeypatch.setattr(settings, "training_job_memory_limit_mb", configured)
    created = await _launch_both(workspace_root, monkeypatch, unified=False, free_mb=9000)
    assert [call.get("mem_limit") for call in created] == [expected, expected]


def test_an_explicit_cpu_job_limit_comes_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """On Spark GGUF conversion is limited to 48 GB; the automatic limit does not override it."""
    monkeypatch.setattr(settings, "training_cpu_job_memory_limit_mb", 49152)
    monkeypatch.setattr(settings, "training_job_memory_limit_mb", -1)
    cpu_job = types.SimpleNamespace(gpu_required=False)
    assert local_docker.job_memory_limit_mb(cpu_job, unified_memory=True, available_mb=100_000) == (
        49152,
        "cpu-isi",
    )


class _FinishedContainer:
    def __init__(self, *, oom_killed: bool, limit_bytes: int, status_code: int = 137) -> None:
        self.attrs = {
            "State": {"OOMKilled": oom_killed, "Error": "", "FinishedAt": "2026-10-07T00:00:00Z"},
            "HostConfig": {"Memory": limit_bytes},
        }
        self.status_code = status_code
        self.stopped_with: int | None = None

    def wait(self, **kwargs: Any) -> dict[str, int]:
        # Real docker-py signature: request settings such as `timeout` come as kwargs.
        return {"StatusCode": self.status_code}

    def reload(self) -> None:
        return None

    def stop(self, timeout: int) -> None:
        self.stopped_with = timeout


@pytest.mark.parametrize(
    ("limit_bytes", "limit_mb", "message"),
    [
        (7464 * 1024 * 1024, 7464, "The container exceeded its host RAM limit (7464 MB)"),
        (0, None, "The host ran out of RAM"),
    ],
)
async def test_an_oom_killed_container_is_reported_as_host_ram(
    monkeypatch: pytest.MonkeyPatch, limit_bytes: int, limit_mb: int | None, message: str
) -> None:
    from app.compute.base import EXIT_OOM, host_oom_message, is_host_oom

    container = _FinishedContainer(oom_killed=True, limit_bytes=limit_bytes)
    client = types.SimpleNamespace(containers=types.SimpleNamespace(get=lambda _id: container))
    provider = _provider(monkeypatch, client)  # type: ignore[arg-type]

    outcome = await provider.wait("c0ffee")

    assert outcome.exit_code == EXIT_OOM
    assert is_host_oom(outcome)
    assert outcome.detail["memory_limit_mb"] == limit_mb
    assert (host_oom_message(outcome) or "").startswith(message)


def test_the_malloc_threshold_can_be_turned_off(
    workspace_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "training_job_malloc_mmap_threshold", 0)
    env = local_docker.job_resource_env(_spec(workspace_root), unified_memory=False)
    assert "MALLOC_MMAP_THRESHOLD_" not in env


@pytest.mark.parametrize(
    ("status_code", "forced", "reason"),
    [
        (137, True, "no exit within 120 s, force-killed"),
        (143, False, "terminated by signal 15"),
    ],
)
async def test_a_cancelled_container_killed_by_a_signal_is_cancelled(
    monkeypatch: pytest.MonkeyPatch, status_code: int, forced: bool, reason: str
) -> None:
    """Docker SIGKILLs (137) a container that does not respond to SIGTERM in time.

    On Arch an Unsloth job stuck at the host RAM limit was cancelled; the job was
    written as `failed / runtime`. The process provider's rule (BUG-27) applies here
    too: a job with a cancel request that died by signal was cancelled.
    """
    from app.compute.base import EXIT_CANCELLED
    from app.services import failure_text

    container = _FinishedContainer(oom_killed=False, limit_bytes=0, status_code=status_code)
    client = types.SimpleNamespace(containers=types.SimpleNamespace(get=lambda _id: container))
    provider = _provider(monkeypatch, client)  # type: ignore[arg-type]

    await provider.cancel("c0ffee", grace_seconds=120)
    outcome = await provider.wait("c0ffee")

    assert container.stopped_with == 120
    assert outcome.exit_code == EXIT_CANCELLED
    assert outcome.error_code == "cancelled"
    assert reason in (outcome.error_message or "")
    assert outcome.detail["forced_kill"] is forced
    assert outcome.detail["raw_exit_code"] == status_code
    assert failure_text.recognize(outcome.error_message or "") is not None


async def test_a_crash_during_cancel_stays_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    container = _FinishedContainer(oom_killed=False, limit_bytes=0, status_code=1)
    client = types.SimpleNamespace(containers=types.SimpleNamespace(get=lambda _id: container))
    provider = _provider(monkeypatch, client)  # type: ignore[arg-type]

    await provider.cancel("c0ffee", grace_seconds=120)
    outcome = await provider.wait("c0ffee")

    assert outcome.exit_code == 1
    assert outcome.detail["during_cancel"] is True
    assert "The training process crashed during cancellation (exit code 1)" in (
        outcome.error_message or ""
    )


@pytest.mark.parametrize("status_code", [0, 3])
async def test_a_clean_exit_after_cancel_is_what_the_process_said(
    monkeypatch: pytest.MonkeyPatch, status_code: int
) -> None:
    container = _FinishedContainer(oom_killed=False, limit_bytes=0, status_code=status_code)
    client = types.SimpleNamespace(containers=types.SimpleNamespace(get=lambda _id: container))
    provider = _provider(monkeypatch, client)  # type: ignore[arg-type]

    await provider.cancel("c0ffee", grace_seconds=120)
    outcome = await provider.wait("c0ffee")

    assert outcome.exit_code == status_code
    assert "during_cancel" not in outcome.detail


async def test_a_signal_death_without_cancel_is_not_a_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = _FinishedContainer(oom_killed=False, limit_bytes=0, status_code=137)
    client = types.SimpleNamespace(containers=types.SimpleNamespace(get=lambda _id: container))
    provider = _provider(monkeypatch, client)  # type: ignore[arg-type]

    outcome = await provider.wait("c0ffee")

    assert outcome.exit_code == 137
    assert "forced_kill" not in outcome.detail


# --- job host memory -----------------------------------------------------------

MiB = 1024 * 1024


@pytest.mark.parametrize(
    ("stats", "expected"),
    [
        # cgroup v2: anon + shmem; the file cache is not counted.
        (
            {
                "memory_stats": {
                    "usage": 9000 * MiB,
                    "stats": {"anon": 2500 * MiB, "shmem": 300 * MiB, "file": 6000 * MiB},
                }
            },
            2800,
        ),
        # cgroup v1 uses the name `rss`.
        ({"memory_stats": {"stats": {"rss": 1200 * MiB, "cache": 4000 * MiB}}}, 1200),
        # Container finished: Docker returns empty memory_stats.
        ({"memory_stats": {}}, None),
        ({}, None),
    ],
)
def test_job_memory_counts_anonymous_and_shared_memory(
    stats: dict[str, Any], expected: int | None
) -> None:
    assert local_docker.job_memory_mb(stats) == expected


class _RunningContainer:
    def __init__(self, stats: dict[str, Any] | Exception) -> None:
        self._stats = stats
        self.stats_kwargs: dict[str, Any] = {}

    def stats(self, **kwargs: Any) -> dict[str, Any]:
        self.stats_kwargs = kwargs
        if isinstance(self._stats, Exception):
            raise self._stats
        return self._stats


async def test_the_job_memory_sample_reads_one_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    container = _RunningContainer({"memory_stats": {"stats": {"anon": 3000 * MiB, "shmem": 0}}})
    client = types.SimpleNamespace(containers=types.SimpleNamespace(get=lambda _id: container))
    provider = _provider(monkeypatch, client)  # type: ignore[arg-type]

    assert await provider.sample_job_memory("c0ffee") == 3000
    # A single read, not a stream; `one_shot` skips the wait between two samples.
    assert container.stats_kwargs == {"stream": False, "one_shot": True}


async def test_a_failed_job_memory_sample_is_no_measurement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = _RunningContainer(RuntimeError("daemon did not respond"))
    client = types.SimpleNamespace(containers=types.SimpleNamespace(get=lambda _id: container))
    provider = _provider(monkeypatch, client)  # type: ignore[arg-type]

    assert await provider.sample_job_memory("c0ffee") is None
