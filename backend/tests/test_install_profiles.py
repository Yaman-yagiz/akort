"""Install profiles: scripts/compose.sh and scripts/init_env.sh.

In-office use: DGX Spark office server, NVIDIA workstation, Mac/Arch
development. The profile chosen once is written to .env; run.sh, make and backup /
restore use the same layers. The scripts are run with a temporary .env
(AKORT_ENV_FILE); the repo's .env is not touched.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
COMPOSE_SH = REPO / "scripts" / "compose.sh"
INIT_ENV = REPO / "scripts" / "init_env.sh"

needs_compose = pytest.mark.skipif(shutil.which("docker") is None, reason="no docker CLI")


def _env(env_file: Path, **extra: str) -> dict[str, str]:
    base = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("AKORT_", "SECRET_KEY", "COMPOSE_"))
    }
    return {**base, "AKORT_ENV_FILE": str(env_file), **extra}


def _run(
    script: Path, env_file: Path, *args: str, **extra: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(script), *args],  # noqa: S607
        capture_output=True,
        text=True,
        env=_env(env_file, **extra),
        cwd=REPO,
        check=False,
        timeout=120,
    )


def _values(env_file: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in env_file.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Z_][A-Z0-9_]*)=(.*)$", line)
        if match:
            values[match.group(1)] = match.group(2)
    return values


def _layers(env_file: Path, **extra: str) -> list[str]:
    result = _run(COMPOSE_SH, env_file, "--print-files", **extra)
    assert result.returncode == 0, result.stderr
    return [Path(item).name for item in result.stdout.split() if item != "-f"]


# --- compose.sh: profile -> layers --------------------------------------------


@pytest.mark.parametrize(
    ("profile", "layers"),
    [
        ("spark", ["docker-compose.yml", "docker-compose.gpu.yml", "docker-compose.spark.yml"]),
        ("nvidia", ["docker-compose.yml", "docker-compose.gpu.yml"]),
        ("mac", ["docker-compose.yml", "docker-compose.hostworker.yml"]),
        ("demo", ["docker-compose.yml"]),
    ],
)
def test_the_profile_decides_the_compose_layers(
    tmp_path: Path, profile: str, layers: list[str]
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"AKORT_PROFILE={profile}\n", encoding="utf-8")
    assert _layers(env_file) == layers


def test_the_data_dir_layer_is_added_last_whenever_it_is_configured(tmp_path: Path) -> None:
    """Previously added only when `DATADIR=1` was given; `make up` and restore forgot it."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "AKORT_PROFILE=spark\nAKORT_DATA_DIR=/srv/akort\nAKORT_HOST_METRICS=1\n",
        encoding="utf-8",
    )
    layers = _layers(env_file)
    assert layers[-1] == "docker-compose.datadir.yml"
    assert "docker-compose.hostmetrics.yml" in layers


def test_the_tls_layer_follows_the_setting_and_comes_before_the_data_dir(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "AKORT_PROFILE=spark\nAKORT_TLS=1\nAKORT_DATA_DIR=/srv/akort\n", encoding="utf-8"
    )
    layers = _layers(env_file)
    assert layers[-2:] == ["docker-compose.tls.yml", "docker-compose.datadir.yml"]
    env_file.write_text("AKORT_PROFILE=spark\nAKORT_TLS=0\n", encoding="utf-8")
    assert "docker-compose.tls.yml" not in _layers(env_file)


def test_local_model_layers_follow_their_settings_and_come_before_the_data_dir(
    tmp_path: Path,
) -> None:
    """Local model directories are mounted at the same path as on the host (GitHub #4)."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "AKORT_PROFILE=nvidia\nLOCAL_MODELS_DIR=/srv/models\n"
        "OLLAMA_MODELS_DIR=/home/u/.ollama/models\nAKORT_DATA_DIR=/srv/akort\n",
        encoding="utf-8",
    )
    assert _layers(env_file)[-3:] == [
        "docker-compose.localmodels.yml",
        "docker-compose.ollama.yml",
        "docker-compose.datadir.yml",
    ]
    env_file.write_text("AKORT_PROFILE=nvidia\nLOCAL_MODELS_DIR=\n", encoding="utf-8")
    layers = _layers(env_file)
    assert "docker-compose.localmodels.yml" not in layers
    assert "docker-compose.ollama.yml" not in layers


def test_a_new_install_gets_a_local_model_directory(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    result = _run(INIT_ENV, env_file, "--profile", "nvidia")
    assert result.returncode == 0, result.stderr
    models = _values(env_file)["LOCAL_MODELS_DIR"]
    assert models == str(tmp_path / "volumes" / "models")
    assert Path(models).is_dir(), "compose does not create the source; init_env does"


def test_an_existing_install_gets_the_directory_once_and_keeps_an_opt_out(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("AKORT_PROFILE=nvidia\nSECRET_KEY=" + "a" * 64 + "\n", encoding="utf-8")
    assert _run(INIT_ENV, env_file).returncode == 0
    assert _values(env_file)["LOCAL_MODELS_DIR"] == str(tmp_path / "volumes" / "models")
    # If the user turned it off (empty), the next run does not turn it back on.
    text = env_file.read_text(encoding="utf-8")
    env_file.write_text(
        re.sub(r"^LOCAL_MODELS_DIR=.*$", "LOCAL_MODELS_DIR=", text, flags=re.M), encoding="utf-8"
    )
    assert _run(INIT_ENV, env_file).returncode == 0
    assert _values(env_file)["LOCAL_MODELS_DIR"] == ""


def test_an_environment_variable_overrides_the_saved_profile(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("AKORT_PROFILE=demo\n", encoding="utf-8")
    assert "docker-compose.gpu.yml" in _layers(env_file, AKORT_PROFILE="nvidia")


def test_an_unknown_profile_stops_instead_of_falling_back(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("AKORT_PROFILE=bulut\n", encoding="utf-8")
    result = _run(COMPOSE_SH, env_file, "--print-files")
    assert result.returncode == 2
    assert "bulut" in result.stderr


def test_every_entry_point_uses_the_same_compose_wrapper() -> None:
    for relative in ("run.sh", "scripts/backup.sh", "scripts/restore.sh"):
        text = (REPO / relative).read_text(encoding="utf-8")
        assert "scripts/compose.sh" in text, relative
        assert "-f infra/docker-compose.yml" not in text, relative
    makefile = (REPO / "Makefile").read_text(encoding="utf-8")
    assert "COMPOSE := ./scripts/compose.sh" in makefile
    assert "COMPOSE_GPU" not in makefile and "COMPOSE_SPARK" not in makefile


# --- init_env.sh: first install and existing .env -------------------------------


def test_an_office_spark_install_gets_random_secrets_and_opens_to_the_lan(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"
    result = _run(INIT_ENV, env_file, "--profile", "spark", "--host", "akort.ofis")
    assert result.returncode == 0, result.stderr
    values = _values(env_file)
    assert values["AKORT_PROFILE"] == "spark"
    assert values["COMPUTE_PROVIDER"] == "local-docker"
    assert values["AKORT_LAN_BIND"] == "0.0.0.0"
    # In an install open to the network TLS is on by default: the browser reaches S3
    # through the HTTPS proxy, MinIO's plain port stays local only.
    assert values["AKORT_TLS"] == "1"
    assert values["S3_PUBLIC_ENDPOINT"] == "https://akort.ofis:9443"
    assert values["CORS_ORIGINS"] == "https://akort.ofis"
    assert values["AKORT_S3_BIND"] == "127.0.0.1"
    assert values["ENVIRONMENT"] == "prod"
    assert values["SEED_DEMO_USERS"] == "false"
    for key in (
        "SECRET_KEY",
        "ENCRYPTION_KEY",
        "POSTGRES_PASSWORD",
        "MINIO_ROOT_PASSWORD",
        "SEED_ADMIN_PASSWORD",
        "REDIS_PASSWORD",
    ):
        assert len(values[key]) >= 24, key
        assert "change-me" not in values[key], key
        assert values[key] not in {"admin12345", "akort123!."}, key
    assert values["TRAINING_NETWORK"] == "akort_egress"
    # The key for stored secrets is separate from the session key.
    assert values["ENCRYPTION_KEY"] != values["SECRET_KEY"]
    # Only the owner can read it.
    assert (env_file.stat().st_mode & 0o077) == 0
    # The first admin password is told once.
    assert values["SEED_ADMIN_PASSWORD"] in result.stdout


def test_the_generated_office_env_passes_the_prod_startup_checks(tmp_path: Path) -> None:
    from app.core.config import Settings

    env_file = tmp_path / ".env"
    assert _run(INIT_ENV, env_file, "--profile", "spark", "--host", "10.0.0.5").returncode == 0
    settings = Settings(_env_file=str(env_file))  # type: ignore[call-arg]
    assert settings.environment == "prod"
    assert settings.seed_demo_users is False


def test_a_mac_install_stays_local_with_demo_accounts(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    assert _run(INIT_ENV, env_file, "--profile", "mac").returncode == 0
    values = _values(env_file)
    assert values["COMPUTE_PROVIDER"] == "local-process"
    assert values["AKORT_LAN_BIND"] == "127.0.0.1"
    assert values["SEED_DEMO_USERS"] == "true"
    assert values["ENVIRONMENT"] == "dev"
    assert values["AKORT_TLS"] == "0"
    assert values["S3_PUBLIC_ENDPOINT"] == "http://localhost:9000"


def test_an_office_install_can_opt_out_of_tls(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    result = _run(INIT_ENV, env_file, "--profile", "spark", "--host", "gpu-1", "--no-tls")
    assert result.returncode == 0, result.stderr
    values = _values(env_file)
    assert values["AKORT_TLS"] == "0"
    assert values["S3_PUBLIC_ENDPOINT"] == "http://gpu-1:9000"
    assert values["CORS_ORIGINS"] == "http://gpu-1:8080"
    # The browser goes straight to MinIO with a signed URL: the S3 port is open to the network.
    assert values["AKORT_S3_BIND"] == "0.0.0.0"


def test_turning_tls_on_and_off_rewrites_the_addresses(tmp_path: Path) -> None:
    """--tls / --no-tls on an existing install: same secrets, addresses with the new scheme."""
    env_file = tmp_path / ".env"
    assert (
        _run(INIT_ENV, env_file, "--profile", "spark", "--host", "gpu-1", "--no-tls").returncode
        == 0
    )
    before = _values(env_file)
    assert _run(INIT_ENV, env_file, "--tls").returncode == 0
    values = _values(env_file)
    assert values["AKORT_TLS"] == "1"
    assert values["AKORT_PUBLIC_HOST"] == "gpu-1"
    assert values["S3_PUBLIC_ENDPOINT"] == "https://gpu-1:9443"
    assert values["CORS_ORIGINS"] == "https://gpu-1"
    assert values["AKORT_S3_BIND"] == "127.0.0.1"
    assert values["SECRET_KEY"] == before["SECRET_KEY"]

    # Can be tried on a local development machine too; 443 may be in use.
    local = tmp_path / "local.env"
    assert _run(INIT_ENV, local, "--profile", "mac").returncode == 0
    with local.open("a", encoding="utf-8") as handle:
        handle.write("WEB_TLS_PORT=18443\nS3_TLS_PORT=19443\n")
    assert _run(INIT_ENV, local, "--tls").returncode == 0
    values = _values(local)
    assert values["S3_PUBLIC_ENDPOINT"] == "https://localhost:19443"
    assert values["CORS_ORIGINS"] == "http://localhost:5173,https://localhost:18443"
    assert _run(INIT_ENV, local, "--no-tls").returncode == 0
    values = _values(local)
    assert values["S3_PUBLIC_ENDPOINT"] == "http://localhost:9000"
    assert values["CORS_ORIGINS"] == "http://localhost:5173,http://localhost:8080"


def test_an_existing_env_keeps_its_secrets(tmp_path: Path) -> None:
    """The database was set up with the existing password: changing it breaks the install."""
    env_file = tmp_path / ".env"
    assert _run(INIT_ENV, env_file, "--profile", "nvidia").returncode == 0
    before = _values(env_file)
    result = _run(INIT_ENV, env_file, "--profile", "spark", "--lan", "--host", "gpu-1")
    assert result.returncode == 0, result.stderr
    after = _values(env_file)
    for key in ("SECRET_KEY", "POSTGRES_PASSWORD", "MINIO_ROOT_PASSWORD", "SEED_ADMIN_PASSWORD"):
        assert after[key] == before[key], key
    assert after["AKORT_PROFILE"] == "spark"
    assert after["S3_PUBLIC_ENDPOINT"] == "http://gpu-1:9000"


def test_an_existing_install_gets_a_redis_password_and_the_egress_network(
    tmp_path: Path,
) -> None:
    """The Redis password is not tied to the data: it is added to an existing install too. The
    old TRAINING_NETWORK (the worker's network: Postgres, Redis) moves to the new network."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "AKORT_PROFILE=nvidia\nSECRET_KEY=" + "a" * 64 + "\nTRAINING_NETWORK=akort_internal\n",
        encoding="utf-8",
    )
    result = _run(INIT_ENV, env_file)
    assert result.returncode == 0, result.stderr
    values = _values(env_file)
    assert len(values["REDIS_PASSWORD"]) >= 24
    assert values["TRAINING_NETWORK"] == "akort_egress"
    assert values["SECRET_KEY"] == "a" * 64
    # A second run does not change the password.
    assert _run(INIT_ENV, env_file).returncode == 0
    assert _values(env_file)["REDIS_PASSWORD"] == values["REDIS_PASSWORD"]


def test_opening_an_old_default_install_to_the_lan_warns(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text((REPO / ".env.example").read_text(encoding="utf-8"), encoding="utf-8")
    result = _run(INIT_ENV, env_file, "--lan", "--host", "gpu-1")
    assert result.returncode == 0, result.stderr
    # The admin password in the example is the shared password of the office machines (user
    # decision, 2026-10-25); the warning is for default secrets tied to the data.
    assert "POSTGRES_PASSWORD" in result.stderr and "MINIO_ROOT_PASSWORD" in result.stderr


def _published(env_file: Path) -> dict[tuple[str, str], str | None]:
    result = _run(COMPOSE_SH, env_file, "--profile", "monitoring", "config", "--format", "json")
    assert result.returncode == 0, result.stderr
    return {
        (name, str(port["target"])): port.get("host_ip")
        for name, service in json.loads(result.stdout)["services"].items()
        for port in service.get("ports", [])
    }


@needs_compose
@pytest.mark.parametrize(
    ("tls", "lan_ports"),
    [
        # HTTPS: 80 only redirects; S3 via the proxy in the web container (9443).
        ("--tls", {("web", "80"), ("web", "443"), ("web", "9443")}),
        ("--no-tls", {("web", "80"), ("minio", "9000")}),
    ],
)
def test_only_the_web_ui_and_s3_api_are_reachable_from_the_office_network(
    tmp_path: Path, tls: str, lan_ports: set[tuple[str, str]]
) -> None:
    env_file = tmp_path / ".env"
    assert _run(INIT_ENV, env_file, "--profile", "spark", "--host", "gpu-1", tls).returncode == 0
    published = _published(env_file)
    lan = {key for key, host in published.items() if host != "127.0.0.1"}
    assert lan == lan_ports, published
    for key in (("api", "8000"), ("minio", "9001"), ("minio", "9000")):
        if key not in lan_ports:
            assert published[key] == "127.0.0.1", key
    # MLflow is optional (ADR-0019): off in a new install.
    assert ("mlflow", "5000") not in published


@needs_compose
def test_mlflow_starts_only_when_the_platform_points_at_it(tmp_path: Path) -> None:
    """A single setting: MLFLOW_TRACKING_URI. compose.sh turns the profile on itself and
    keeps COMPOSE_PROFILES from `.env` and `--profile` from the command line."""
    env_file = tmp_path / ".env"
    assert _run(INIT_ENV, env_file, "--profile", "spark", "--host", "gpu-1").returncode == 0

    def services(*args: str) -> set[str]:
        result = _run(COMPOSE_SH, env_file, *args, "config", "--services")
        assert result.returncode == 0, result.stderr
        return set(result.stdout.split())

    assert "mlflow" not in services()
    with env_file.open("a", encoding="utf-8") as handle:
        handle.write("MLFLOW_TRACKING_URI=http://mlflow:5000\nCOMPOSE_PROFILES=monitoring\n")
    enabled = services()
    assert {"mlflow", "prometheus", "alertmanager"} <= enabled
    # A profile on the command line does not override COMPOSE_PROFILES; they merge.
    assert {"mlflow", "prometheus"} <= services("--profile", "monitoring")
    with env_file.open("a", encoding="utf-8") as handle:
        handle.write("MLFLOW_TRACKING_URI=http://mlflow-dis.ofis:5000\n")
    # Another MLflow server: the platform's service does not start.
    assert "mlflow" not in services()


@needs_compose
def test_an_existing_lan_install_without_the_new_s3_bind_keeps_s3_reachable(
    tmp_path: Path,
) -> None:
    """An old .env has no AKORT_S3_BIND: MinIO follows AKORT_LAN_BIND as before."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "AKORT_PROFILE=nvidia\nAKORT_LAN_BIND=0.0.0.0\nREDIS_PASSWORD=x\nSECRET_KEY="
        + "a" * 64
        + "\n",
        encoding="utf-8",
    )
    assert _published(env_file)[("minio", "9000")] == "0.0.0.0"


def test_a_duplicated_key_is_rewritten_once_and_the_new_value_wins(tmp_path: Path) -> None:
    """The old `make env` appended SECRET_KEY at the end: with two definitions the last one wins.

    Changing the first definition and leaving the second would make the change ineffective.
    """
    env_file = tmp_path / ".env"
    env_file.write_text(
        "S3_PUBLIC_ENDPOINT=http://localhost:9000\nFOO=1\n"
        "S3_PUBLIC_ENDPOINT=http://eski:9000\nSECRET_KEY=" + "a" * 64 + "\n",
        encoding="utf-8",
    )
    assert _run(INIT_ENV, env_file, "--lan", "--host", "gpu-1").returncode == 0
    lines = env_file.read_text(encoding="utf-8").splitlines()
    assert [line for line in lines if line.startswith("S3_PUBLIC_ENDPOINT=")] == [
        "S3_PUBLIC_ENDPOINT=http://gpu-1:9000"
    ]
    assert "FOO=1" in lines


def test_run_sh_refuses_a_profile_this_machine_cannot_run_before_writing(tmp_path: Path) -> None:
    """On x86_64 Linux, asking for `--spark` stops WITHOUT WRITING to .env."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    uname = fake_bin / "uname"
    uname.write_text(
        '#!/bin/sh\ncase "$1" in -m) echo x86_64 ;; *) echo Linux ;; esac\n', encoding="utf-8"
    )
    uname.chmod(0o755)
    env_file = REPO / ".env"
    before = env_file.read_text(encoding="utf-8") if env_file.exists() else None
    result = subprocess.run(
        ["bash", str(REPO / "run.sh"), "--spark"],  # noqa: S607
        capture_output=True,
        text=True,
        cwd=REPO,
        check=False,
        timeout=60,
        env={**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}"},
    )
    assert result.returncode != 0
    assert "spark profile" in result.stdout + result.stderr
    after = env_file.read_text(encoding="utf-8") if env_file.exists() else None
    assert after == before, ".env must not change"


# --- scripts/images.sh: prebuilt images, or a build here ----------------------------

IMAGES_SH = REPO / "scripts" / "images.sh"
REGISTRY = "ghcr.io/yaman-yagiz/akort"
# Every Makefile target the job images come from (what a full local build runs).
ALL_JOB_TARGETS = {
    "build-training-base",
    "build-training",
    "build-training-audio",
    "build-training-preference",
    "build-training-encoder",
    "build-training-vision",
    "build-training-tabular",
    "build-export",
    "build-inference-llamacpp",
}


def _list(group: str) -> list[str]:
    result = subprocess.run(
        ["bash", str(IMAGES_SH), "--list", group],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return result.stdout.split()


def _fake_tools(
    tmp_path: Path, failing: str = "", machine: str = "", compute_cap: str = ""
) -> tuple[Path, Path]:
    """`docker` and `make` that only record their calls. `docker pull` fails for the
    images named in `failing` (a glob: `*` fails every pull)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    log = tmp_path / "calls.log"
    log.touch()
    tools = {
        "docker": (
            f'set -f\necho "docker $*" >> "{log}"\n'
            'if [ "$1" = pull ]; then\n'
            "  for ref; do :; done\n"
            f"  for bad in {failing or '__none__'}; do\n"
            '    case "$ref" in *-$bad:*) echo "manifest unknown" >&2; exit 1 ;; esac\n'
            "  done\n"
            "fi\n"
        ),
        "make": f'echo "make $*" >> "{log}"\n',
    }
    if machine:
        tools["uname"] = f'case "$1" in -m) echo {machine} ;; *) echo Linux ;; esac\n'
    if compute_cap:
        tools["nvidia-smi"] = f"printf '%s\\n' {compute_cap}\n"
    for name, body in tools.items():
        path = bin_dir / name
        path.write_text("#!/bin/sh\n" + body + "exit 0\n", encoding="utf-8")
        path.chmod(0o755)
    return bin_dir, log


def _images(
    tmp_path: Path,
    *args: str,
    failing: str = "",
    machine: str = "",
    compute_cap: str = "",
    **extra: str,
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    bin_dir, log = _fake_tools(tmp_path, failing, machine, compute_cap)
    settings = {"AKORT_PROFILE": "nvidia", "AKORT_IMAGE_TAG": "sha-abc", "TRAINING_BASE": ""}
    result = _run(
        IMAGES_SH,
        tmp_path / ".env",
        *args,
        **{**settings, **extra, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
    )
    return result, log.read_text(encoding="utf-8").splitlines()


def _pulls(calls: list[str]) -> list[str]:
    return [call.split()[-1] for call in calls if call.startswith("docker pull ")]


def _make_targets(calls: list[str]) -> list[str]:
    runs = [call.split()[1:] for call in calls if call.startswith("make ")]
    assert len(runs) <= 1, runs
    return [arg for arg in runs[0] if not arg.startswith("-")] if runs else []


def test_every_job_image_is_pulled_and_tagged_with_the_name_the_code_runs(
    tmp_path: Path,
) -> None:
    result, calls = _images(tmp_path, "jobs")
    assert result.returncode == 0, result.stdout + result.stderr
    jobs = _list("jobs")
    assert _pulls(calls) == [f"{REGISTRY}-{name}:sha-abc" for name in jobs]
    for name in jobs:
        assert f"docker tag {REGISTRY}-{name}:sha-abc akort/{name}:1" in calls, name
    assert _make_targets(calls) == [], "nothing is built when every pull works"


def test_the_services_are_pulled_and_built_only_when_the_pull_fails(tmp_path: Path) -> None:
    result, calls = _images(tmp_path, "services")
    assert result.returncode == 0, result.stdout + result.stderr
    assert _pulls(calls) == [f"{REGISTRY}-api:sha-abc", f"{REGISTRY}-web:sha-abc"]
    assert f"docker tag {REGISTRY}-api:sha-abc akort/api:1" in calls
    assert not any(call.startswith("docker compose") and call.endswith(" build") for call in calls)

    result, calls = _images(tmp_path / "unpublished", "services", failing="api")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "manifest unknown" in result.stdout
    # The previous behaviour: compose builds the API and web images from this checkout.
    assert any(call.startswith("docker compose") and call.endswith(" build") for call in calls)


@pytest.mark.parametrize("missing", _list("jobs")[1:])
def test_an_image_missing_from_the_release_builds_only_its_family(
    tmp_path: Path, missing: str
) -> None:
    result, calls = _images(tmp_path, "jobs", failing=missing)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(_pulls(calls)) == len(_list("jobs")), "the other images are still pulled"
    targets = _make_targets(calls)
    assert targets and set(targets) < ALL_JOB_TARGETS, targets
    if shutil.which("make") is None:
        return
    dry_run = subprocess.run(
        ["make", "-n", *targets, "CUDA_ARCHITECTURES=89"],  # noqa: S607
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert f"-t akort/{missing}:1 ." in dry_run.stdout.replace("\\\n", " "), targets


def test_an_unreachable_registry_is_tried_once_then_everything_is_built(tmp_path: Path) -> None:
    """Air-gapped without AKORT_BUILD_IMAGES, or a commit between releases: one failed pull
    is enough, not twenty timeouts."""
    result, calls = _images(tmp_path, "jobs", failing="*")
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(_pulls(calls)) == 1
    make = next(call for call in calls if call.startswith("make "))
    assert " -k " in f" {make} ", "one image that fails to build must not stop the others"
    assert set(_make_targets(calls)) == ALL_JOB_TARGETS


def test_building_on_request_never_pulls(tmp_path: Path) -> None:
    result, calls = _images(tmp_path, "services", "jobs", AKORT_BUILD_IMAGES="1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert _pulls(calls) == []
    assert any(call.startswith("docker compose") and call.endswith(" build") for call in calls)
    assert set(_make_targets(calls)) == ALL_JOB_TARGETS
    # The same from .env (an air-gapped install keeps it there).
    env_file = tmp_path / "saved" / ".env"
    env_file.parent.mkdir()
    env_file.write_text("AKORT_BUILD_IMAGES=1\n", encoding="utf-8")
    result = _run(IMAGES_SH, env_file, "--tag", AKORT_IMAGE_TAG="sha-abc")
    assert result.stdout.strip() == ""


@pytest.mark.parametrize("profile", ["mac", "demo"])
def test_profiles_without_job_containers_get_no_job_images(tmp_path: Path, profile: str) -> None:
    result, calls = _images(tmp_path, "jobs", AKORT_PROFILE=profile)
    assert result.returncode == 0, result.stdout + result.stderr
    assert _pulls(calls) == [] and _make_targets(calls) == []


@pytest.mark.parametrize(
    ("training_base", "compute_cap"),
    [("ngc", ""), ("", "12.0"), ("", "8.9 12.0")],
)
def test_rtx_50xx_on_x86_builds_the_ngc_images_here(
    tmp_path: Path, training_base: str, compute_cap: str
) -> None:
    """The x86_64 release images are on the CUDA 12.4 base, which has no Blackwell kernels."""
    result, calls = _images(
        tmp_path, "jobs", machine="x86_64", compute_cap=compute_cap, TRAINING_BASE=training_base
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert _pulls(calls) == []
    make = next(call for call in calls if call.startswith("make "))
    assert make.endswith("TRAINING_BASE=ngc")
    # An Ada card alone keeps the prebuilt images.
    _, calls = _images(tmp_path / "ada", "jobs", machine="x86_64", compute_cap="8.9")
    assert len(_pulls(calls)) == len(_list("jobs"))


def test_the_checkout_tag_is_its_commit_and_local_changes_are_built(tmp_path: Path) -> None:
    root = tmp_path / "akort"
    (root / "scripts").mkdir(parents=True)
    for name in ("images.sh", "git_revision.sh"):
        shutil.copy2(REPO / "scripts" / name, root / "scripts" / name)

    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],  # noqa: S607
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        return result.stdout.strip()

    def tag(**extra: str) -> str:
        result = _run(root / "scripts" / "images.sh", root / ".env", "--tag", **extra)
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    assert tag() == "", "no git history: the version is unknown"
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "release")
    assert tag() == f"sha-{git('rev-parse', 'HEAD')}"
    assert tag(AKORT_IMAGE_TAG="1.0.1") == "1.0.1"
    (root / "notes.txt").write_text("not committed\n", encoding="utf-8")
    assert tag() == "", "local changes are not in the prebuilt images"


def test_run_sh_pulls_before_it_starts_and_builds_on_request() -> None:
    text = (REPO / "run.sh").read_text(encoding="utf-8")
    assert re.search(r"--build\)\s+export AKORT_BUILD_IMAGES=1", text)
    assert "./run.sh --build" in text, "the flag is in the help text"
    services = text.index("./scripts/images.sh services")
    assert services < text.index("dc up -d\n"), "the images are there before compose starts"
    # Only development mode builds through compose; everything else goes through images.sh.
    assert "up -d --build" not in text
    assert "./scripts/images.sh jobs" in text
    makefile = (REPO / "Makefile").read_text(encoding="utf-8")
    up = makefile.split("\nup: ", 1)[1].split("\n\n", 1)[0]
    assert "./scripts/images.sh services" in up and "up -d --build" not in up
