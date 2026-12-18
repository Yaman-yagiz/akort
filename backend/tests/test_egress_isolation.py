"""`allow_egress=false` is enforced at the network level (BUG-DEPLOY-17).

Previously `allow_egress` was only a container label. Now:

- local-docker: the job runs on an `internal: true` network (compose `isolated`);
  if the network is missing or not internal, the job is not started. HF offline mode.
- local-process: network-level isolation is not possible; HF offline mode and a
  preflight warning.
- Preflight reports a model missing from the shared cache while egress is off,
  before the job enters the queue.

The real Docker test verifies that the network defined by compose is really
`Internal=True` and that a container on that network cannot reach the outside.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from pathlib import Path
from typing import Any

import pytest
import yaml
from app.compute import egress, local_docker
from app.core.config import settings

from .conftest import _has_docker, requires_docker
from .test_local_docker_paths import FakeDocker, _provider, _spec

REPO = Path(__file__).resolve().parents[2]
COMPOSE = REPO / "infra" / "docker-compose.yml"


def _compose() -> dict[str, Any]:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


@pytest.fixture
def bind_workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    monkeypatch.setattr(settings, "training_workspace_volume", "")
    monkeypatch.setattr(settings, "training_hf_cache_volume", "")
    monkeypatch.setattr(settings, "training_min_mem_available_mb", 0)
    monkeypatch.setattr(settings, "training_network", "akort_egress")
    monkeypatch.setattr(settings, "training_isolated_network", "akort_isolated")
    return tmp_path


# --- compose ---------------------------------------------------------------


def test_compose_declares_an_internal_network_with_only_what_jobs_need() -> None:
    config = _compose()
    isolated = config["networks"]["isolated"]
    assert isolated["internal"] is True
    assert isolated["name"] == settings.model_fields["training_isolated_network"].default
    env = config["x-backend-env"]
    assert env["TRAINING_ISOLATED_NETWORK"] == isolated["name"]
    # Workers take the setting from compose; the value in .env must reach compose.
    assert env["ALLOW_TRAINING_EGRESS"].startswith("${ALLOW_TRAINING_EGRESS")
    assert env["S3_CREDENTIAL_MODE"] == "${S3_CREDENTIAL_MODE:-scoped}"

    attached = {
        name
        for name, service in config["services"].items()
        if "isolated" in (service.get("networks") or [])
    }
    # MinIO (data), MLflow (metrics; optional `mlflow` profile), API (event
    # notification) and the workers that reach the inference session as clients. Postgres,
    # Redis and the UI must NOT be on this network. Workers listen on no port (test
    # below): a job container cannot connect to them, the Docker socket is unreachable.
    assert attached == {"minio", "mlflow", "api", "worker-gpu", "worker-cpu"}
    assert config["services"]["mlflow"]["profiles"] == ["mlflow"]


def test_env_example_documents_the_new_settings() -> None:
    example = (REPO / ".env.example").read_text(encoding="utf-8")
    for line in (
        "TRAINING_ISOLATED_NETWORK=akort_isolated",
        "ALLOW_TRAINING_EGRESS=true",
        "S3_CREDENTIAL_MODE=scoped",
        "SCOPED_CREDENTIALS_TTL_HOURS=72",
    ):
        assert f"\n{line}\n" in example, line


# --- local-docker: network choice (fake client) ------------------------------


async def test_a_job_without_egress_runs_on_the_isolated_network(
    bind_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _spec(bind_workspace / "run", allow_egress=False)
    client = FakeDocker(images={spec.image_ref})
    await _provider(monkeypatch, client).launch(spec)

    (created,) = client.created
    assert created["network"] == "akort_isolated"
    assert created["labels"]["akort.egress"] == "deny"
    env = created["environment"]
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"


async def test_a_job_with_egress_runs_on_the_egress_network(
    bind_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _spec(bind_workspace / "run", allow_egress=True)
    # No isolated network at all: a job with egress on must not look for it.
    client = FakeDocker(
        images={spec.image_ref}, networks={"akort_internal": False, "akort_egress": False}
    )
    await _provider(monkeypatch, client).launch(spec)

    (created,) = client.created
    assert created["network"] == "akort_egress"
    assert created["labels"]["akort.egress"] == "allow"
    assert not set(egress.OFFLINE_ENV) & set(created["environment"])


@pytest.mark.parametrize("service", ["postgres", "redis"])
async def test_an_egress_job_never_joins_the_database_or_queue_network(
    bind_workspace: Path, monkeypatch: pytest.MonkeyPatch, service: str
) -> None:
    """Old TRAINING_NETWORK=akort_internal: a job with egress on could reach Postgres and
    Redis (the queue). The job is NOT STARTED."""
    monkeypatch.setattr(settings, "training_network", "akort_internal")
    spec = _spec(bind_workspace / "run", allow_egress=True)
    client = FakeDocker(
        images={spec.image_ref},
        attached={"akort_internal": {service, "minio"}},
    )
    with pytest.raises(egress.IsolatedNetworkError, match=service):
        await _provider(monkeypatch, client).launch(spec)
    assert client.created == []


async def test_an_egress_job_without_its_network_is_not_started(
    bind_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _spec(bind_workspace / "run", allow_egress=True)
    client = FakeDocker(images={spec.image_ref}, networks={"akort_isolated": True})
    with pytest.raises(egress.IsolatedNetworkError, match="TRAINING_NETWORK"):
        await _provider(monkeypatch, client).launch(spec)
    assert client.created == []


def test_compose_keeps_the_database_and_queue_off_the_egress_network() -> None:
    config = _compose()
    assert config["networks"]["egress"]["name"] == settings.model_fields["training_network"].default
    assert config["networks"]["egress"].get("internal") is not True  # model download
    assert config["x-backend-env"]["TRAINING_NETWORK"] == config["networks"]["egress"]["name"]
    attached = {
        name
        for name, service in config["services"].items()
        if "egress" in (service.get("networks") or [])
    }
    assert attached == {"minio", "mlflow", "api", "worker-gpu", "worker-cpu"}


def test_workers_on_job_networks_listen_on_nothing() -> None:
    """Workers are only clients on the job networks: they publish and open no port.

    If a job container (trust_remote_code, pickle weights) could reach the worker,
    there would be a path to the Docker socket.
    """
    config = _compose()
    for name in ("worker-gpu", "worker-cpu"):
        service = config["services"][name]
        assert not service.get("ports"), name
        assert not service.get("expose"), name
        assert service["command"][0] == "arq", name


async def test_the_caller_cannot_switch_offline_mode_back_on(
    bind_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _spec(bind_workspace / "run", allow_egress=False)
    spec.env = {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}
    client = FakeDocker(images={spec.image_ref})
    await _provider(monkeypatch, client).launch(spec)
    env = client.created[0]["environment"]
    assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"


@pytest.mark.parametrize(
    ("networks", "match"),
    [
        ({"akort_internal": False}, "No isolated network"),
        ({"akort_internal": False, "akort_isolated": False}, "is NOT internal"),
    ],
)
async def test_without_a_real_internal_network_the_job_is_not_started(
    bind_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    networks: dict[str, bool],
    match: str,
) -> None:
    """If the network is missing or not internal, the job does NOT RUN on an open network."""
    spec = _spec(bind_workspace / "run", allow_egress=False)
    client = FakeDocker(images={spec.image_ref}, networks=networks)
    with pytest.raises(egress.IsolatedNetworkError, match=match):
        await _provider(monkeypatch, client).launch(spec)
    assert client.created == []


async def test_the_network_is_checked_before_waiting_for_memory(
    bind_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Waiting minutes for memory and then failing on the network would make no sense."""

    async def never(**_: Any) -> None:  # pragma: no cover
        raise AssertionError("the network error must come before the memory gate")

    monkeypatch.setattr(local_docker, "wait_for_memory_headroom", never)
    spec = _spec(bind_workspace / "run", allow_egress=False)
    client = FakeDocker(images={spec.image_ref}, networks={})
    with pytest.raises(egress.IsolatedNetworkError):
        await _provider(monkeypatch, client).launch(spec)


# --- local-process ---------------------------------------------------------------


async def _process_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, allow_egress: bool
) -> dict[str, str]:
    from app.compute import local_process

    from .test_local_process import make_spec

    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    captured: dict[str, str] = {}

    async def fake_exec(*args: object, **kwargs: object) -> object:
        captured.update(kwargs.get("env") or {})  # type: ignore[arg-type]
        return type("P", (), {"pid": 4343})()

    monkeypatch.setattr("app.compute.local_process._in_container", lambda: False)
    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    spec = make_spec("llm-sft-lora", "python -u /app/train.py")
    spec.workspace_path = str(tmp_path / "run")
    spec.allow_egress = allow_egress
    await local_process.LocalProcessProvider().launch(spec)
    return captured


async def test_local_process_goes_offline_without_egress(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env = await _process_env(monkeypatch, tmp_path, allow_egress=False)
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["AWS_SESSION_TOKEN"], "the host process gets temporary credentials too"


async def test_local_process_with_egress_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env = await _process_env(monkeypatch, tmp_path, allow_egress=True)
    assert not set(egress.OFFLINE_ENV) & set(env)


# --- runners apply the setting -----------------------------------------------------


def test_training_snapshot_follows_the_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.models.training import TrainingJob
    from app.workers import runner

    job = TrainingJob(
        project_id=uuid.uuid4(),
        name="x",
        template_key="llm-sft-lora",
        config_json={},
        is_mock=False,
    )
    monkeypatch.setattr(settings, "allow_training_egress", False)
    assert runner._snapshot(job)["allow_egress"] is False
    monkeypatch.setattr(settings, "allow_training_egress", True)
    assert runner._snapshot(job)["allow_egress"] is True


def test_every_job_runner_uses_the_setting_not_a_constant() -> None:
    """Evaluation, export and RAG apply the setting too; except HF Hub publishing."""
    import inspect

    from app.workers import evaluation_runner, export_runner, rag_runner

    for module in (evaluation_runner, export_runner, rag_runner):
        source = inspect.getsource(module)
        assert "allow_egress=True" not in source, module.__name__
        assert "settings.allow_training_egress" in source, module.__name__
    assert "target == ExportTarget.HF_HUB" in inspect.getsource(export_runner.run_export_job)


# --- preflight -------------------------------------------------------------------


def _cache_with(tmp_path: Path, repo_id: str | None) -> Path:
    home = tmp_path / "hf"
    (home / "hub").mkdir(parents=True)
    if repo_id:
        snapshot = egress.hf_cache_model_dir(home, repo_id) / "snapshots" / "abc123"
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}", encoding="utf-8")
    return home


def _findings(**overrides: Any) -> list[egress.EgressFinding]:
    arguments: dict[str, Any] = {
        "provider": "local-docker",
        "allow_egress": False,
        "hf_home": "/yok",
        "shared_cache": "akort_hf-cache",
        "model_ref": "Qwen/Qwen2.5-0.5B-Instruct",
    }
    arguments.update(overrides)
    return egress.preflight_findings(**arguments)


def test_preflight_is_silent_when_egress_is_allowed() -> None:
    assert _findings(allow_egress=True) == []
    assert _findings(provider="local-process", allow_egress=True) == []
    assert _findings(provider="mock") == []


def test_preflight_says_early_that_an_uncached_model_cannot_be_fetched(tmp_path: Path) -> None:
    home = _cache_with(tmp_path, "baska/model")
    (finding,) = _findings(hf_home=str(home))
    assert finding.code == "egress_model_not_cached"
    assert finding.severity == "error"
    assert "Qwen/Qwen2.5-0.5B-Instruct" in finding.message
    assert "is not in the shared HF cache" in finding.message


def test_preflight_passes_a_cached_model(tmp_path: Path) -> None:
    home = _cache_with(tmp_path, "Qwen/Qwen2.5-0.5B-Instruct")
    assert _findings(hf_home=str(home)) == []
    # A model on a local path is not downloaded; a template that needs no model is not asked.
    assert _findings(local_path="/models/qwen") == []
    assert _findings(model_ref=None) == []


def test_preflight_warns_when_the_cache_cannot_be_seen() -> None:
    (finding,) = _findings(hf_home="/bu/surecte/yok")
    assert finding.code == "egress_model_cache_unknown"
    assert finding.severity == "warning"


def test_preflight_errors_without_a_shared_cache(tmp_path: Path) -> None:
    (finding,) = _findings(hf_home=str(_cache_with(tmp_path, None)), shared_cache="")
    assert finding.code == "egress_model_cache_missing"
    assert finding.severity == "error"


def test_local_process_preflight_says_isolation_is_not_enforced() -> None:
    (finding,) = _findings(provider="local-process", model_ref=None)
    assert finding.code == "egress_not_enforced"
    assert finding.severity == "warning"
    assert finding.message.startswith(
        "This provider cannot restrict the network at the network level; only Hugging Face "
        "offline mode is enabled."
    )


@pytest.mark.integration
@requires_docker
async def test_training_preflight_carries_the_egress_warning(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The UI text comes with the server message (i18n key: egress_not_enforced)."""
    monkeypatch.setattr(settings, "allow_training_egress", False)
    monkeypatch.setattr(settings, "compute_provider", "local-process")
    response = await client.post(
        "/api/v1/training/preflight",
        json={
            "project_id": str(seeded["project_id"]),
            "template_key": "llm-sft-lora",
            "config": {},
            "base_model_id": str(seeded["base_model_id"]),
        },
        headers=researcher_headers,
    )
    assert response.status_code == 200, response.text
    issues = {issue["code"]: issue for issue in response.json()["issues"]}
    assert issues["egress_not_enforced"]["severity"] == "warning"

    monkeypatch.setattr(settings, "allow_training_egress", True)
    again = await client.post(
        "/api/v1/training/preflight",
        json={
            "project_id": str(seeded["project_id"]),
            "template_key": "llm-sft-lora",
            "config": {},
            "base_model_id": str(seeded["base_model_id"]),
        },
        headers=researcher_headers,
    )
    assert "egress_not_enforced" not in {i["code"] for i in again.json()["issues"]}


# --- real Docker -----------------------------------------------------------------

# testcontainers already pulls it; it has busybox tools and redis-cli.
PROBE_IMAGE = "valkey/valkey:8.1-alpine"


@pytest.mark.integration
@requires_docker
def test_a_real_docker_network_from_compose_is_internal_and_cuts_egress() -> None:
    """The network created from compose's `isolated` definition is really Internal=True.

    Also: a container on that network reaches a service attached to both networks BY NAME
    (that is how MinIO/MLflow/API connect) but cannot reach the internet. Everything
    created is deleted at the end of the test.
    """
    if not _has_docker():  # pragma: no cover - the marker already skips
        pytest.skip("No Docker")
    import docker

    client = docker.from_env()
    definition = _compose()["networks"]["isolated"]
    tag = uuid.uuid4().hex[:8]
    created_networks: list[Any] = []
    created_containers: list[Any] = []
    try:
        isolated = client.networks.create(
            f"akort-test-isolated-{tag}",
            driver=definition.get("driver", "bridge"),
            internal=bool(definition.get("internal")),
            labels={"akort.test": "egress"},
        )
        created_networks.append(isolated)
        isolated.reload()
        assert isolated.attrs["Internal"] is True
        egress.require_isolated_network(client, isolated.name)

        open_net = client.networks.create(
            f"akort-test-open-{tag}", driver="bridge", labels={"akort.test": "egress"}
        )
        created_networks.append(open_net)
        with pytest.raises(egress.IsolatedNetworkError, match="is NOT internal"):
            egress.require_isolated_network(client, open_net.name)

        # A "service" attached to both networks (like MinIO): found by name on the inner network.
        service = client.containers.run(
            PROBE_IMAGE,
            name=f"akort-test-svc-{tag}",
            network=open_net.name,
            detach=True,
            labels={"akort.test": "egress"},
        )
        created_containers.append(service)
        isolated.connect(service, aliases=["servis"])

        probe = client.containers.run(
            PROBE_IMAGE,
            command=[
                "sh",
                "-c",
                "for i in 1 2 3 4 5 6 7 8 9 10; do redis-cli -h servis ping && break; sleep 1; "
                "done; wget -q -T 5 -O /dev/null http://1.1.1.1 "
                "&& echo DISARI-ACIK || echo DISARI-KAPALI",
            ],
            name=f"akort-test-probe-{tag}",
            network=isolated.name,
            detach=True,
            labels={"akort.test": "egress"},
        )
        created_containers.append(probe)
        probe.wait(timeout=60)
        output = probe.logs().decode("utf-8", errors="replace")
        assert "PONG" in output, output
        assert "DISARI-KAPALI" in output, output
    finally:
        # Cleanup must not change the test result; leftovers are found by their label.
        for resource in (*created_containers, *created_networks):
            with contextlib.suppress(Exception):
                if resource in created_containers:
                    resource.remove(force=True)
                else:
                    resource.remove()
        client.close()


def test_the_isolated_network_check_runs_off_the_event_loop() -> None:
    """The Docker call is blocking; launch moves it to a worker thread."""
    import inspect

    source = inspect.getsource(local_docker.LocalDockerProvider.launch)
    assert "self._run_sync(egress.require_isolated_network" in source
    assert asyncio.iscoroutinefunction(local_docker.LocalDockerProvider.launch)
