"""Arch (x86_64 + NVIDIA) and DGX Spark deployment configuration.

Compose merges are resolved with `docker compose config` (no image is pulled,
no container is run); without the Docker CLI those tests are skipped. The rest
check file contents and settings.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

REPO = Path(__file__).resolve().parents[2]
INFRA = REPO / "infra"

needs_compose = pytest.mark.skipif(shutil.which("docker") is None, reason="no docker CLI")


@cache
def _compose(*overlays: str, data_dir: str = "") -> dict[str, Any]:
    files = ["-f", str(INFRA / "docker-compose.yml")]
    for overlay in overlays:
        files += ["-f", str(INFRA / overlay)]
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("TRAINING_", "DOCKER_GID", "MINIO_IMAGE", "AKORT_"))
    }
    env.update({"SECRET_KEY": "test", "REDIS_PASSWORD": "test", "COMPOSE_PROJECT_NAME": ""})
    if data_dir:
        env["AKORT_DATA_DIR"] = data_dir
    result = subprocess.run(
        ["docker", "compose", *files, "config", "--format", "json"],  # noqa: S607
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return dict(json.loads(result.stdout))


# --- M1: MinIO / mc -----------------------------------------------------------


def test_no_unpullable_minio_image_is_referenced() -> None:
    """BUG-DEPLOY-1: quay.io/minio/* and minio/* cannot be pulled anonymously (401)."""
    offenders = []
    for path in [*INFRA.rglob("*.yml"), *(REPO / "scripts").glob("*.sh"), REPO / "Makefile"]:
        # Comments tell the history; only real references count.
        text = "\n".join(
            line
            for line in path.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("#")
        )
        if re.search(r"quay\.io/minio|(?<![\w/])minio/(minio|mc)[:@]", text):
            offenders.append(path.relative_to(REPO).as_posix())
    assert not offenders, offenders


def test_backup_and_restore_no_longer_need_mc() -> None:
    for name in ("backup.sh", "restore.sh"):
        text = (REPO / "scripts" / name).read_text(encoding="utf-8")
        assert "MC_IMAGE" not in text and "mc mirror" not in text, name
        assert "s3_mirror" in text, name
    lib = (REPO / "scripts" / "lib_s3.sh").read_text(encoding="utf-8")
    # Image and network name come from compose (single source); credentials are not on
    # the command line.
    assert "compose_image" in lib and "compose_network" in lib
    assert "-e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY" in lib


@needs_compose
def test_minio_is_pinned_multi_arch_and_health_checked_over_http() -> None:
    minio = _compose()["services"]["minio"]
    assert minio["image"].startswith("pgsty/minio:RELEASE.")
    assert "@sha256:" in minio["image"], "must be pinned by tag + digest"
    assert minio["healthcheck"]["test"][:2] == ["CMD", "curl"]
    assert "/minio/health/live" in minio["healthcheck"]["test"][-1]


# --- M2/M3/M4: training from the container worker --------------------------


@needs_compose
def test_workers_reach_docker_only_through_the_proxy() -> None:
    """Whoever took over the worker took over the host through the socket; now it only
    sees the API sections the proxy opens. The socket is only in the proxy, read-only."""
    config = _compose()
    services = config["services"]
    for name in ("worker-gpu", "worker-cpu"):
        service = services[name]
        mounts = [str(volume.get("source", "")) for volume in service.get("volumes", [])]
        assert not any("docker.sock" in mount for mount in mounts), name
        assert service["environment"]["DOCKER_HOST"] == "tcp://docker-proxy:2375", name
        assert "docker-api" in service["networks"], name
    proxy = services["docker-proxy"]
    assert proxy["image"].startswith("tecnativa/docker-socket-proxy:v")
    socket = next(v for v in proxy["volumes"] if "docker.sock" in str(v.get("source")))
    assert socket.get("read_only") is True
    env = {key: str(value) for key, value in proxy["environment"].items()}
    for section in ("CONTAINERS", "IMAGES", "NETWORKS", "VOLUMES", "INFO", "POST"):
        assert env[section] == "1", section
    for section in ("EXEC", "BUILD", "SYSTEM", "EVENTS"):
        assert env[section] == "0", section
    # Only the workers reach the proxy; the API and the job networks stay outside.
    assert config["networks"]["docker-api"]["internal"] is True
    assert "docker-api" not in services["api"].get("networks", [])
    assert "ports" not in proxy


@needs_compose
def test_training_volumes_have_stable_names_matching_the_settings() -> None:
    config = _compose()
    env = config["services"]["worker-gpu"]["environment"]
    volumes = config["volumes"]
    assert env["TRAINING_WORKSPACE_VOLUME"] == volumes["workspaces"]["name"]
    assert env["TRAINING_HF_CACHE_VOLUME"] == volumes["hf-cache"]["name"]
    assert env["HOST_WORKSPACE_ROOT"] == "/workspaces"
    mounts = {v["target"]: v["source"] for v in config["services"]["worker-gpu"]["volumes"]}
    assert mounts["/workspaces"] == "workspaces"
    assert mounts["/cache/hf"] == "hf-cache"


@needs_compose
def test_the_gpu_overlay_makes_every_container_launcher_real() -> None:
    """worker-cpu (export, RAG) used to stay mock even in GPU mode."""
    services = _compose("docker-compose.gpu.yml")["services"]
    for name in ("api", "worker-gpu", "worker-cpu"):
        assert services[name]["environment"]["COMPUTE_PROVIDER"] == "local-docker", name


@needs_compose
def test_the_data_dir_layer_uses_identical_paths_on_both_sides() -> None:
    config = _compose("docker-compose.gpu.yml", "docker-compose.datadir.yml", data_dir="/srv/akort")
    worker = config["services"]["worker-gpu"]
    env = worker["environment"]
    assert env["HOST_WORKSPACE_ROOT"] == "/srv/akort/workspaces"
    assert env["TRAINING_WORKSPACE_VOLUME"] == ""
    assert env["TRAINING_HF_CACHE_VOLUME"] == "/srv/akort/hf-cache"
    mounts = {(v["source"], v["target"]) for v in worker["volumes"]}
    assert ("/srv/akort/workspaces", "/srv/akort/workspaces") in mounts
    assert ("/srv/akort/hf-cache", "/cache/hf") in mounts
    postgres = {v["target"]: v["source"] for v in config["services"]["postgres"]["volumes"]}
    assert postgres["/var/lib/postgresql/data"] == "/srv/akort/postgres"


# --- Spark overlay -------------------------------------------------------------


@needs_compose
def test_the_spark_overlay_sets_unified_memory_guards() -> None:
    services = _compose("docker-compose.gpu.yml", "docker-compose.spark.yml")["services"]
    env = services["worker-gpu"]["environment"]
    assert env["DEFAULT_HARDWARE_PROFILE"] == "dgx-spark-gb10-128gb"
    assert float(env["TRAINING_CUDA_MEMORY_FRACTION"]) == 0.75
    assert float(env["VLLM_GPU_MEMORY_UTILIZATION"]) == 0.5
    assert int(env["TRAINING_MIN_MEM_AVAILABLE_MB"]) > 0
    assert int(env["TRAINING_CPU_JOB_MEMORY_LIMIT_MB"]) > 0
    assert env["CPU_WORKER_MAX_JOBS"] == "1"
    assert env["UNIFIED_MEMORY_SINGLE_LANE"] == "true"
    # Memory ledger: the GPU queue has multiple slots; the API must see the same value
    # (preflight, the session form and the event processor learn from it that the ledger is on).
    assert int(env["GPU_WORKER_MAX_JOBS"]) > 1
    assert services["api"]["environment"]["GPU_WORKER_MAX_JOBS"] == env["GPU_WORKER_MAX_JOBS"]
    assert int(env["GPU_VRAM_TOTAL_MB"]) > 80_000, "a budget above the old le=80000 limit"
    for name in ("postgres", "redis", "minio", "api", "worker-gpu", "worker-cpu", "web"):
        assert services[name]["platform"] == "linux/arm64", name


@needs_compose
def test_base_defaults_do_not_change_discrete_gpu_behaviour() -> None:
    env = _compose("docker-compose.gpu.yml")["services"]["worker-gpu"]["environment"]
    assert env["TRAINING_CUDA_MEMORY_FRACTION"] == "0"
    assert env["TRAINING_MIN_MEM_AVAILABLE_MB"] == "0"
    assert env["TRAINING_CPU_JOB_MEMORY_LIMIT_MB"] == "0"
    assert env["VLLM_GPU_MEMORY_UTILIZATION"] == "0.85"
    # On a discrete GPU the GPU queue keeps a single slot; the memory ledger is off.
    assert env["GPU_WORKER_MAX_JOBS"] == "1"
    # Each job container gets a host RAM limit based on free memory at start
    # (workstation with little RAM: an unlimited job puts the host under memory pressure).
    assert env["TRAINING_JOB_MEMORY_LIMIT_MB"] == "-1"


# --- M6 / BUG-DEPLOY-7: max_vram_mb ---------------------------------------------


def test_a_budget_above_the_limit_fails_at_startup() -> None:
    from app.core.config import Settings

    with pytest.raises(ValidationError, match="TRAINING_MAX_VRAM_MB_LIMIT"):
        Settings(gpu_vram_total_mb=200_000, training_max_vram_mb_limit=100_000)
    ok = Settings(gpu_vram_total_mb=91_927)
    assert ok.training_max_vram_mb_limit >= 1_048_576


def test_blank_env_values_mean_defaults() -> None:
    """`KEY=` may stay empty in `.env`; it must not break startup."""
    from app.core.config import Settings

    settings = Settings(
        training_cuda_memory_fraction="",
        training_min_mem_available_mb="",
        cpu_worker_max_jobs="  ",
    )
    assert settings.training_cuda_memory_fraction == 0.0
    assert settings.training_min_mem_available_mb == 0
    assert settings.cpu_worker_max_jobs == 4


def test_the_training_schema_accepts_a_spark_budget() -> None:
    """Previously `le=80_000`: GPU_VRAM_TOTAL_MB=91927 made every submission 422."""
    from app.templates import get_template

    spec = get_template("llm-sft-lora")
    field = spec.config_schema()["properties"]["max_vram_mb"]
    assert field["maximum"] >= 1_048_576
    assert spec.parse_config({"max_vram_mb": 91_927}).max_vram_mb == 91_927


def test_the_cpu_queue_concurrency_comes_from_settings() -> None:
    from app.core.config import settings
    from app.workers.cpu_worker import WorkerSettings

    assert settings.cpu_worker_max_jobs == WorkerSettings.max_jobs


# --- Images ------------------------------------------------------------------


def _make_dry_run(*args: str) -> str:
    result = subprocess.run(
        ["make", "-n", *args],  # noqa: S607
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.skipif(shutil.which("make") is None, reason="no make")
def test_the_training_base_follows_the_architecture() -> None:
    x86 = _make_dry_run("build-training-base", "ARCH=x86_64")
    assert "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime" in x86
    assert "TRAIN_REQUIREMENTS=requirements-train.txt" in x86
    spark = _make_dry_run("build-training-base", "ARCH=aarch64")
    # Same as the host CUDA (DGX OS 7.5: 13.0.2) and NVIDIA's Spark PyTorch playbook.
    assert "nvcr.io/nvidia/pytorch:25.11-py3" in spark
    assert "requirements-train-ngc.txt" in spark
    # RTX 50xx (sm_120) on x86 needs the NGC base.
    blackwell = _make_dry_run("build-export", "ARCH=x86_64", "TRAINING_BASE=ngc")
    assert "Dockerfile.gguf" in blackwell
    # vLLM: the version pinned by the DGX Spark deployment guide, on every architecture.
    export_x86 = _make_dry_run("build-export", "ARCH=x86_64")
    for build in (blackwell, export_x86, _make_dry_run("build-export", "ARCH=aarch64")):
        assert "VLLM_BASE_IMAGE=vllm/vllm-openai:v0.28.0" in build
        # The same build is the inference session's image (second tag).
        assert "-t akort/inference-vllm:1" in build


def test_the_ngc_requirements_fit_aarch64() -> None:
    text = (REPO / "training/requirements-train-ngc.txt").read_text(encoding="utf-8")
    pins = dict(
        re.match(r"([A-Za-z0-9_.-]+)==(\S+)", line).groups()  # type: ignore[union-attr]
        for line in text.splitlines()
        if re.match(r"[A-Za-z0-9_.-]+==", line)
    )
    major, minor = (int(part) for part in pins["bitsandbytes"].split(".")[:2])
    assert (major, minor) >= (0, 49), "GB10 (sm_121) support arrived in bitsandbytes 0.49"
    assert "torch" not in pins and "numpy" not in pins, "NGC's torch/numpy must be kept"
    vision = (REPO / "training/requirements-vision.txt").read_text(encoding="utf-8")
    assert not re.search(r"^torchvision==", vision, re.MULTILINE)


def test_the_x86_training_pins_a_pyarrow_that_imports_with_its_numpy() -> None:
    """pyarrow 26 needs NumPy 2 but does not declare it in the package metadata; an
    unpinned pyarrow moved to the newest release on a clean build and every training in
    the x86 training image failed on the first import (Arch, 2026-11-22,
    make smoke-train-docker)."""
    text = (REPO / "training/requirements-train.txt").read_text(encoding="utf-8")
    pins = dict(
        re.match(r"([A-Za-z0-9_.-]+)==(\S+)", line).groups()  # type: ignore[union-attr]
        for line in text.splitlines()
        if re.match(r"[A-Za-z0-9_.-]+==", line)
    )
    assert pins["numpy"].startswith("1."), "the x86 base is pinned to numpy 1.x"
    assert "pyarrow" in pins, "with numpy pinned to 1.x, pyarrow must be pinned too"
    assert int(pins["pyarrow"].split(".")[0]) < 26, "pyarrow 26+ needs NumPy 2"


# Settings that only matter on the host (make worker-host): the container does not use them.
HOST_ONLY_SETTINGS = frozenset({"TRAINING_PYTHON"})


def test_every_documented_setting_reaches_the_containers() -> None:
    """Every setting documented in .env.example is passed to the container by compose.

    Found while adding MFA: 23 settings (METRICS_TOKEN, login rate limit, session
    durations...) were documented but missing from `x-backend-env`; even when written to
    .env they were silently not applied in the container.
    """
    from app.core.config import Settings

    example = (REPO / ".env.example").read_text(encoding="utf-8")
    documented = set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", example, re.MULTILINE))
    fields = {name.upper() for name in Settings.model_fields}
    compose = (INFRA / "docker-compose.yml").read_text(encoding="utf-8")
    block = compose.split("x-backend-env:", 1)[1].split("\nservices:", 1)[0]
    passed = set(re.findall(r"^\s+([A-Z][A-Z0-9_]+):\s", block, re.MULTILINE))
    missing = sorted((documented & fields) - passed - HOST_ONLY_SETTINGS)
    assert missing == [], f"documented settings not passed to the container: {missing}"


def test_a_blank_metrics_token_means_no_token() -> None:
    from app.core.config import Settings

    assert Settings(metrics_token="").metrics_token is None


def test_the_backend_image_brings_libsndfile_on_every_architecture() -> None:
    """The aarch64 wheel of soundfile 0.12.1 does not include libsndfile: on Spark audio
    analysis crashed with `cannot load library 'libsndfile.so'` (it did not show on x86_64
    because that wheel bundles the library)."""
    dockerfile = (REPO / "backend" / "Dockerfile").read_text(encoding="utf-8")
    apt = re.search(r"apt-get install[^&]*", dockerfile)
    assert apt is not None and "libsndfile1" in apt.group(0).split()
    extra = (REPO / "backend" / "requirements-extra.txt").read_text(encoding="utf-8")
    assert re.search(r"^soundfile==", extra, re.MULTILINE)


def test_the_api_tokenizes_sentencepiece_models_like_the_training_images() -> None:
    """The Mistral 7B v0.3 tokenizer could not be loaded in the API (no sentencepiece);
    since the tokenization preview is mandatory, training could not start at all."""
    pin = re.compile(r"^sentencepiece==([\w.]+)$", re.MULTILINE)
    extra = pin.search((REPO / "backend" / "requirements-extra.txt").read_text(encoding="utf-8"))
    train = pin.search((REPO / "training" / "requirements-train.txt").read_text(encoding="utf-8"))
    assert extra is not None and train is not None
    assert extra.group(1) == train.group(1)


def test_the_base_image_protects_its_torch_and_trainer_uid() -> None:
    dockerfile = (REPO / "training/Dockerfile.base").read_text(encoding="utf-8")
    assert "ARG TORCH_BASE_IMAGE" in dockerfile
    assert "pin_base_torch.sh" in dockerfile and "PIP_CONSTRAINT" in dockerfile
    assert "ensure_trainer_user.sh" in dockerfile
    vllm = (REPO / "training/export/Dockerfile.vllm").read_text(encoding="utf-8")
    assert "ARG VLLM_BASE_IMAGE" in vllm and "ensure_trainer_user.sh" in vllm
    assert "useradd --create-home --uid 1000 trainer || true" not in vllm


def test_the_gguf_image_does_not_replace_the_cuda_torch() -> None:
    """BUG-DEPLOY-13: the converter requirements downgraded torch to 2.2.1+cpu."""
    dockerfile = (REPO / "training/export/Dockerfile.gguf").read_text(encoding="utf-8")
    marker = "is NOT INSTALLED"
    assert marker in dockerfile, "the comment explaining the skipped requirements is gone"
    assert "requirements-convert_hf_to_gguf.txt" not in dockerfile.split(marker)[-1]
    assert "gguf-py" in dockerfile
    assert "ARG LLAMA_CPP_REF=" in dockerfile


def test_export_and_inference_images_use_the_same_llama_cpp() -> None:
    """The GGUF that export produces must open in the inference engine.

    Export was stuck at b4453 (2025-01): Qwen3/Gemma 3 could not be converted and
    the engine could not read new pre-tokenizers (BILGE: `bilge`).
    """

    def ref(path: str) -> int:
        text = (REPO / path).read_text(encoding="utf-8")
        match = re.search(r"^ARG LLAMA_CPP_REF=b(\d+)$", text, re.MULTILINE)
        assert match, f"{path}: LLAMA_CPP_REF must be pinned in the b<version> form"
        return int(match.group(1))

    export = ref("training/export/Dockerfile.gguf")
    inference = ref("training/inference/Dockerfile.llamacpp")
    assert export == inference
    assert export >= 13263  # BILGE pre-tokenizer (ggml-org/llama.cpp#34408)
    gguf = (REPO / "training/export/Dockerfile.gguf").read_text(encoding="utf-8")
    for tool in ("llama-quantize", "llama-imatrix", "llama-perplexity"):
        assert tool in gguf, tool


def test_the_build_context_is_trimmed() -> None:
    """BUG-DEPLOY-14: volumes/ (21 GB), virtual envs, node_modules went into the build context."""
    lines = (REPO / ".dockerignore").read_text(encoding="utf-8").splitlines()
    for pattern in ("volumes/", "backups/", "**/.venv", "**/node_modules", ".git", ".env"):
        assert pattern in lines, pattern
    assert "!training/export/Dockerfile.gguf" in lines


# --- Office server: refuse to start with default secrets ----------------------


def _prod(**overrides: object) -> object:
    from app.core.config import Settings

    good = {
        "environment": "prod",
        "secret_key": "a" * 64,
        "seed_admin_password": "Uzun-ve-rastgele-bir-parola-42",
        "postgres_password": "pg-" + "b" * 30,
        "minio_root_password": "s3-" + "c" * 30,
        "redis_password": "rd-" + "d" * 30,
        "cors_origins": "http://akort.ofis:8080",
    }
    # The repo's .env (development machine) must not affect the test.
    return Settings(_env_file=None, **{**good, **overrides})  # type: ignore[call-arg]


def test_an_office_server_with_generated_secrets_starts() -> None:
    assert _prod().environment == "prod"


@pytest.mark.parametrize(
    ("field", "value", "named"),
    [
        ("secret_key", "change-me-please-generate-a-32-byte-hex-secret", "SECRET_KEY"),
        ("secret_key", "kisa", "SECRET_KEY"),
        ("seed_admin_password", "admin12345", "SEED_ADMIN_PASSWORD"),
        ("postgres_password", "change-me-postgres", "POSTGRES_PASSWORD"),
        ("minio_root_password", "mtp-minio", "MINIO_ROOT_PASSWORD"),
        # The queue cannot be passwordless: a container on the same network could write jobs.
        ("redis_password", "", "REDIS_PASSWORD"),
        ("redis_password", "kisa", "REDIS_PASSWORD"),
        ("seed_demo_users", True, "SEED_DEMO_USERS"),
        ("cors_origins", "*", "CORS_ORIGINS"),
    ],
)
def test_prod_refuses_to_start_with_a_default_or_unsafe_setting(
    field: str, value: object, named: str
) -> None:
    with pytest.raises(ValidationError, match=named):
        _prod(**{field: value})


def test_development_keeps_the_convenient_defaults() -> None:
    from app.core.config import Settings

    settings = Settings(_env_file=None, environment="dev")  # type: ignore[call-arg]
    assert settings.seed_admin_password.get_secret_value() == "akort123!."
    assert settings.seed_demo_users is False, "demo accounts must be requested explicitly"


@needs_compose
def test_every_spark_job_fits_alone_and_jobs_never_overlap() -> None:
    """Unified memory budget: single lane + each cap fits on its own.

    Previously the training cap (0.75 x memory) and the limit of the GGUF container
    in the CPU queue (48 GB) could run at the same time; their sum exceeded the GB10's
    memory, and that meant a host lockup instead of a Python OOM.
    """
    from app.services.hardware import PROFILES

    usable = next(p for p in PROFILES if p.key == "dgx-spark-gb10-128gb").system_ram_mb
    services = _compose("docker-compose.gpu.yml", "docker-compose.spark.yml")["services"]
    for service in ("api", "worker-gpu", "worker-cpu"):
        assert services[service]["environment"]["UNIFIED_MEMORY_SINGLE_LANE"] == "true", service
    env = services["worker-gpu"]["environment"]
    reserve = int(env["TRAINING_HOST_MEMORY_RESERVE_MB"])
    caps = {
        "egitim": float(env["TRAINING_CUDA_MEMORY_FRACTION"]) * usable,
        "cpu konteyneri": int(env["TRAINING_CPU_JOB_MEMORY_LIMIT_MB"]),
        "vllm": float(env["VLLM_GPU_MEMORY_UTILIZATION"]) * usable,
    }
    for name, cap in caps.items():
        assert cap + reserve <= usable, (name, cap, reserve, usable)


def test_single_lane_routes_every_container_job_to_one_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import settings
    from app.models.enums import ExportTarget
    from app.services import exports
    from app.services.queue import QUEUE_CPU, QUEUE_GPU, container_queue

    monkeypatch.setattr(settings, "unified_memory_single_lane", False)
    assert exports.queue_for_target(ExportTarget.GGUF) == QUEUE_CPU
    assert exports.queue_for_target(ExportTarget.VLLM_READY) == QUEUE_GPU
    assert container_queue(QUEUE_CPU) == QUEUE_CPU

    monkeypatch.setattr(settings, "unified_memory_single_lane", True)
    for target in ExportTarget:
        assert exports.queue_for_target(target) == QUEUE_GPU, target
    assert container_queue(QUEUE_CPU) == QUEUE_GPU


def test_the_single_lane_worker_can_run_every_container_job() -> None:
    """In single lane RAG jobs come to the GPU queue; they must be registered there."""
    from app.workers import cpu_worker, gpu_worker

    def names(settings_cls: object) -> set[str]:
        return {
            getattr(fn, "__qualname__", getattr(fn, "__name__", ""))
            for fn in settings_cls.functions  # type: ignore[attr-defined]
        }

    gpu = names(gpu_worker.WorkerSettings)
    for name in ("run_training_job", "run_evaluation", "run_export_job"):
        assert any(name in item for item in gpu), name
    for name in ("build_rag_index", "run_rag_evaluation"):
        assert any(name in item for item in gpu), name
        assert any(name in item for item in names(cpu_worker.WorkerSettings)), name


def test_every_service_and_job_container_rotates_its_log() -> None:
    """Docker's default json-file driver grows the logs without limit.

    The daemon (`/etc/docker/daemon.json`) had no rotation setting; an API or worker
    running for months, or an inference session open for days, fills the disk.
    """
    from app.compute.local_docker import job_log_config

    for overlays in ((), ("docker-compose.gpu.yml", "docker-compose.spark.yml")):
        services = _compose(*overlays)["services"]
        for name, service in services.items():
            logging = service.get("logging") or {}
            assert logging.get("driver") == "json-file", name
            assert logging["options"]["max-size"] == "20m", name
            assert str(logging["options"]["max-file"]) == "5", name
    config = job_log_config()
    assert config["type"] == "json-file"
    assert config["config"] == {"max-size": "50m", "max-file": "4"}


def test_prometheus_mounts_every_rule_file_it_loads() -> None:
    """`rule_files` silently skips a path missing in the container: the Alerts page stayed empty."""
    import yaml

    config = yaml.safe_load((INFRA / "prometheus" / "prometheus.yml").read_text(encoding="utf-8"))
    compose = yaml.safe_load((INFRA / "docker-compose.yml").read_text(encoding="utf-8"))
    mounts = {
        volume.split(":")[1]
        for volume in compose["services"]["prometheus"]["volumes"]
        if volume.startswith("./")
    }
    missing = [path for path in config.get("rule_files") or [] if path not in mounts]
    assert not missing, f"rule file not wired in: {missing}"
    for path in config.get("rule_files") or []:
        local = INFRA / "prometheus" / Path(path).name
        assert local.exists(), local


# --- Release images (.github/workflows/release.yml) --------------------------------

RELEASE = REPO / ".github" / "workflows" / "release.yml"
BUILD_ACTION = REPO / ".github" / "actions" / "build-image" / "action.yml"
IMAGES_SH = REPO / "scripts" / "images.sh"
BASES = {"training-base", "training-base-cpu"}
# Images the code can launch that a release does not publish: an install builds them
# only when asked. A new image must be published or listed here with its reason.
NOT_PUBLISHED = {
    "training-llm-sft-lora-unsloth": "AGPL-3.0 files in unsloth; an install opts in",
    "training-llm-orpo-lora-unsloth": "AGPL-3.0 files in unsloth; an install opts in",
    "training-llm-continued-pretrain-unsloth": "AGPL-3.0 files in unsloth; an install opts in",
    "inference-trtllm": "25 GB (x86_64) to 60 GB (NGC): more than a CI runner's disk",
}


@cache
def _release() -> dict[str, Any]:
    import yaml

    return dict(yaml.safe_load(RELEASE.read_text(encoding="utf-8")))


def _release_builds() -> dict[str, dict[str, Any]]:
    """Image name -> its matrix entry (dockerfile, args, base); second names included."""
    builds: dict[str, dict[str, Any]] = {}
    for job in ("build", "bases", "derived"):
        matrix = _release()["jobs"][job]["strategy"]["matrix"]
        entries = {entry["image"]: entry for entry in matrix["include"]}
        assert sorted(entries) == sorted(matrix["image"]), f"{job}: image list and entries differ"
        assert matrix["arch"] == ["amd64", "arm64"], job
        for name, entry in entries.items():
            builds[name] = {**entry, "job": job}
            if entry.get("also"):
                builds[entry["also"]] = {**entry, "job": job}
    return builds


def _image_name(ref: str) -> str:
    return ref.split("/", 1)[1].split(":", 1)[0]


def _args(text: str | None) -> dict[str, str]:
    return dict(line.split("=", 1) for line in (text or "").split() if "=" in line)


def _images_sh(*args: str) -> str:
    result = subprocess.run(
        ["bash", str(IMAGES_SH), *args],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return result.stdout


def _makefile_default(name: str, prefix: str = "") -> str:
    text = (REPO / "Makefile").read_text(encoding="utf-8")
    match = re.search(rf"^{name} \?= ({re.escape(prefix)}\S+)$", text, re.MULTILINE)
    assert match, name
    return match.group(1)


def test_every_image_the_code_can_launch_is_published_or_built_on_request() -> None:
    from app.compute.local_docker import allowed_images

    allowed = {_image_name(ref) for ref in allowed_images()}
    published = set(_release_builds()) - BASES
    assert allowed - published == set(NOT_PUBLISHED), "publish it, or say why not"
    assert published - allowed == {"api", "web"}


def test_an_install_pulls_exactly_what_a_release_publishes() -> None:
    """scripts/images.sh pulls (and the publish step tags) the same list the matrices build."""
    services = _images_sh("--list", "services").split()
    jobs = _images_sh("--list", "jobs").split()
    assert services == ["api", "web"]
    assert sorted(services + jobs) == sorted(set(_release_builds()) - BASES)
    assert _images_sh("--list", "all").split() == services + jobs


def test_the_pulled_images_get_the_tag_the_code_runs() -> None:
    from app.compute.local_docker import allowed_images

    channel = _images_sh("--channel").strip()
    assert all(ref == f"akort/{_image_name(ref)}:{channel}" for ref in allowed_images())
    compose = (INFRA / "docker-compose.yml").read_text(encoding="utf-8")
    for service in ("api", "web"):
        assert f"image: akort/{service}:{channel}\n" in compose, service


def test_the_release_builds_each_image_from_the_same_dockerfile_as_a_local_build() -> None:
    import yaml

    text = (REPO / "Makefile").read_text(encoding="utf-8").replace("\\\n", " ")
    local = {
        _image_name(tag): dockerfile
        for dockerfile, tag in re.findall(r"docker build\b[^\n]*?-f (\S+)[^\n]*?-t (\S+) \.", text)
    }
    compose = yaml.safe_load((INFRA / "docker-compose.yml").read_text(encoding="utf-8"))
    for service in ("api", "web"):
        local[service] = compose["services"][service]["build"]["dockerfile"]
    for name, entry in _release_builds().items():
        assert entry["dockerfile"] == local[name], name
        if entry["job"] == "derived":
            # The base the Dockerfile starts from by default is the one the release builds on.
            dockerfile = (REPO / entry["dockerfile"]).read_text(encoding="utf-8")
            assert f"ARG BASE_IMAGE=akort/{entry['base']}:1\n" in dockerfile, name
            assert entry["base"] in BASES


def test_the_release_uses_the_makefile_bases_on_each_architecture() -> None:
    """amd64: the PyTorch base (Ampere, Ada). arm64: the NGC base, as on a DGX Spark."""
    builds = _release_builds()
    base = builds["training-base"]
    assert _args(base["args"]) == {
        "TORCH_BASE_IMAGE": _makefile_default("TORCH_BASE_IMAGE", "pytorch/"),
        "TRAIN_REQUIREMENTS": "requirements-train.txt",
    }
    assert _args(base["args-arm64"]) == {
        "TORCH_BASE_IMAGE": _makefile_default("NGC_PYTORCH_IMAGE"),
        "TRAIN_REQUIREMENTS": "requirements-train-ngc.txt",
    }
    vllm = _args(builds["export-vllm-check"]["args"])
    assert vllm["VLLM_BASE_IMAGE"] == _makefile_default("VLLM_BASE_IMAGE")
    assert builds["export-vllm-check"]["also"] == "inference-vllm"
    llamacpp = _args(builds["inference-llamacpp"]["args"])
    assert llamacpp["LLAMACPP_BASE_IMAGE"] == _makefile_default("LLAMACPP_BASE_IMAGE")


def test_the_prebuilt_llamacpp_runs_on_every_supported_gpu() -> None:
    """Built for a fixed list, not the build machine's card: Ampere and newer."""
    args = _args(_release_builds()["inference-llamacpp"]["args"])
    architectures = {int(item) for item in args["CUDA_ARCHITECTURES"].split(";")}
    # Ampere, Ada, Hopper, Blackwell (data centre, RTX 50xx) and DGX Spark GB10.
    assert {80, 86, 89, 90, 100, 120, 121} <= architectures
    assert min(architectures) >= 80


def test_each_image_is_built_natively_and_fails_alone() -> None:
    jobs = _release()["jobs"]
    for name in ("build", "bases", "derived"):
        job = jobs[name]
        assert job["strategy"]["fail-fast"] is False, name
        assert "matrix.arch == 'arm64'" in job["runs-on"], name
        assert "ubuntu-24.04-arm" in job["runs-on"], name
    # Derived images and the tags still go ahead when one build failed; the derived images
    # wait only for their bases.
    for name in ("derived", "publish"):
        assert "!cancelled()" in jobs[name]["if"], name
    assert jobs["derived"]["needs"] == ["plan", "bases"]
    assert set(jobs["publish"]["needs"]) == {"plan", "build", "bases", "derived"}
    text = RELEASE.read_text(encoding="utf-8") + BUILD_ACTION.read_text(encoding="utf-8")
    assert "setup-qemu-action" not in text, "no emulation: the NGC arm64 base is ~20 GB"


def test_only_the_release_jobs_that_push_can_write_packages() -> None:
    import yaml

    workflow = _release()
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    writers = {name for name, job in jobs.items() if job.get("permissions", {}).get("packages")}
    assert writers == {"build", "bases", "derived", "publish"}
    signers = {name for name, job in jobs.items() if job.get("permissions", {}).get("id-token")}
    assert signers == {"publish"}
    for name in ("ci.yml", "security.yml"):
        other = yaml.safe_load((RELEASE.parent / name).read_text(encoding="utf-8"))
        assert other["permissions"] == {"contents": "read"}, name
        for job in other["jobs"].values():
            assert "permissions" not in job, name


def test_release_actions_are_pinned_like_the_other_workflows() -> None:
    text = RELEASE.read_text(encoding="utf-8") + BUILD_ACTION.read_text(encoding="utf-8")
    uses = re.findall(r"uses:\s*(\S+)", text)
    assert "./.github/actions/build-image" in uses
    # A major tag (@v4) where the action publishes one; some (sigstore/cosign-installer)
    # publish only full versions, and a major tag that does not exist stops the job
    # before its first step, which is how the 1.1.0 images went unpublished.
    for ref in uses:
        if not ref.startswith("./"):
            assert re.fullmatch(r"[\w.-]+/[\w.-]+@v\d+(\.\d+\.\d+)?", ref), ref
    assert "sigstore/cosign-installer@v4" not in uses
    ci = (RELEASE.parent / "ci.yml").read_text(encoding="utf-8")
    checkout = re.search(r"uses: (actions/checkout@v\d+)", ci)
    assert checkout and checkout.group(1) in uses


def test_release_images_carry_the_commit_an_sbom_provenance_and_a_signature() -> None:
    import yaml

    action = yaml.safe_load(BUILD_ACTION.read_text(encoding="utf-8"))
    build = next(
        step["with"]
        for step in action["runs"]["steps"]
        if step.get("uses", "").startswith("docker/build-push-action@")
    )
    assert build["push"] is True and build["sbom"] is True
    assert build["provenance"] == "mode=max"
    assert build["platforms"] == "linux/${{ inputs.arch }}"
    # The commit goes in as a build argument, as in a local build: the bases stay without it.
    assert "GIT_REVISION=${{ github.sha }}" in build["build-args"]
    assert "org.opencontainers.image.source=" in build["labels"]
    assert "org.opencontainers.image.revision" not in build["labels"]
    publish = "\n".join(step.get("run", "") for step in _release()["jobs"]["publish"]["steps"])
    assert "cosign sign --yes" in publish
    assert "imagetools create" in publish


@pytest.mark.skipif(
    subprocess.run(
        ["bash", "-c", "(( BASH_VERSINFO[0] >= 4 ))"],  # noqa: S607
        check=False,
    ).returncode
    != 0,
    reason="the runner's bash 5 is needed (${var,,})",
)
@pytest.mark.parametrize(
    ("ref", "tags"),
    [
        ("refs/tags/v1.0.1", "1.0.1 sha-abc 1"),
        # A pre-release does not move the channel.
        ("refs/tags/v1.1.0-rc.1", "1.1.0-rc.1 sha-abc"),
        # A manual run on a branch: only the commit.
        ("refs/heads/main", "sha-abc"),
    ],
)
def test_release_tags_are_the_version_the_channel_and_the_commit(
    tmp_path: Path, ref: str, tags: str
) -> None:
    step = next(s for s in _release()["jobs"]["plan"]["steps"] if s.get("id") == "tags")
    output, summary = tmp_path / "output", tmp_path / "summary"
    env = {
        **os.environ,
        "GITHUB_REF": ref,
        "GITHUB_REF_NAME": ref.rsplit("/", 1)[-1],
        "GITHUB_SHA": "abc",
        "GITHUB_REPOSITORY_OWNER": "Yaman-yagiz",
        "GITHUB_OUTPUT": str(output),
        "GITHUB_STEP_SUMMARY": str(summary),
    }
    result = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", step["run"]],  # noqa: S607
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    values = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
    assert values["tags"] == tags
    assert values["prefix"] == "ghcr.io/yaman-yagiz/akort", "GHCR names are lower case"
    assert values["stage"] == "sha-abc"
    env["GITHUB_REF"], env["GITHUB_REF_NAME"] = "refs/tags/v1.0", "v1.0"
    refused = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", step["run"]],  # noqa: S607
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert refused.returncode == 1 and "not a release tag" in refused.stdout
