"""Arch (x86_64 + NVIDIA) ve DGX Spark dagitim yapilandirmasi.

Compose birlesimleri `docker compose config` ile cozulur (imaj cekilmez,
konteyner calistirilmaz); Docker CLI yoksa o testler atlanir. Kalanlar
dosya icerigi ve ayar dogrulamasidir.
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

needs_compose = pytest.mark.skipif(shutil.which("docker") is None, reason="docker CLI yok")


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
    """BUG-DEPLOY-1: quay.io/minio/* ve minio/* anonim cekilemiyor (401)."""
    offenders = []
    for path in [*INFRA.rglob("*.yml"), *(REPO / "scripts").glob("*.sh"), REPO / "Makefile"]:
        # Yorumlar tarihi anlatir; yalnizca gercek referanslar sayilir.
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
    # Imaj ve ag adi compose'tan (tek kaynak); kimlik komut satirinda degil.
    assert "compose_image" in lib and "compose_network" in lib
    assert "-e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY" in lib


@needs_compose
def test_minio_is_pinned_multi_arch_and_health_checked_over_http() -> None:
    minio = _compose()["services"]["minio"]
    assert minio["image"].startswith("pgsty/minio:RELEASE.")
    assert "@sha256:" in minio["image"], "etiket + digest ile sabit olmali"
    assert minio["healthcheck"]["test"][:2] == ["CMD", "curl"]
    assert "/minio/health/live" in minio["healthcheck"]["test"][-1]


# --- M2/M3/M4: konteyner worker'dan egitim ---------------------------------


@needs_compose
def test_workers_reach_docker_only_through_the_proxy() -> None:
    """Worker'i ele geceren soketle host'u ele gecirirdi; artik yalnizca
    vekilin actigi API bolumlerini gorur. Soket yalnizca vekilde, salt okunur."""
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
    # Vekile yalnizca worker'lar ulasir; API ve is aglari disarida.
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
    """worker-cpu (export, RAG) eskiden GPU modunda bile mock kaliyordu."""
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
    # Bellek defteri: GPU kuyrugu cok yuvali; API de ayni degeri gormeli (on-ucus,
    # oturum formu ve olay islemcisi defterin etkin oldugunu buradan bilir).
    assert int(env["GPU_WORKER_MAX_JOBS"]) > 1
    assert services["api"]["environment"]["GPU_WORKER_MAX_JOBS"] == env["GPU_WORKER_MAX_JOBS"]
    assert int(env["GPU_VRAM_TOTAL_MB"]) > 80_000, "eski le=80000 sinirini asan butce"
    for name in ("postgres", "redis", "minio", "api", "worker-gpu", "worker-cpu", "web"):
        assert services[name]["platform"] == "linux/arm64", name


@needs_compose
def test_base_defaults_do_not_change_discrete_gpu_behaviour() -> None:
    env = _compose("docker-compose.gpu.yml")["services"]["worker-gpu"]["environment"]
    assert env["TRAINING_CUDA_MEMORY_FRACTION"] == "0"
    assert env["TRAINING_MIN_MEM_AVAILABLE_MB"] == "0"
    assert env["TRAINING_CPU_JOB_MEMORY_LIMIT_MB"] == "0"
    assert env["VLLM_GPU_MEMORY_UTILIZATION"] == "0.85"
    # Ayrik GPU'da GPU kuyrugu tek yuvali kalir; bellek defteri kapali.
    assert env["GPU_WORKER_MAX_JOBS"] == "1"
    # Her is konteyneri baslarken bos bellege gore host RAM siniri alir
    # (kucuk RAM'li is istasyonu: sinirsiz is host'u bellek baskisina sokar).
    assert env["TRAINING_JOB_MEMORY_LIMIT_MB"] == "-1"


# --- M6 / BUG-DEPLOY-7: max_vram_mb ---------------------------------------------


def test_a_budget_above_the_limit_fails_at_startup() -> None:
    from app.core.config import Settings

    with pytest.raises(ValidationError, match="TRAINING_MAX_VRAM_MB_LIMIT"):
        Settings(gpu_vram_total_mb=200_000, training_max_vram_mb_limit=100_000)
    ok = Settings(gpu_vram_total_mb=91_927)
    assert ok.training_max_vram_mb_limit >= 1_048_576


def test_blank_env_values_mean_defaults() -> None:
    """`.env`'de `ANAHTAR=` bos kalabilir; baslangici bozmamali."""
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
    """Eskiden `le=80_000`: GPU_VRAM_TOTAL_MB=91927 her gonderimi 422 yapiyordu."""
    from app.templates import get_template

    spec = get_template("llm-sft-lora")
    field = spec.config_schema()["properties"]["max_vram_mb"]
    assert field["maximum"] >= 1_048_576
    assert spec.parse_config({"max_vram_mb": 91_927}).max_vram_mb == 91_927


def test_the_cpu_queue_concurrency_comes_from_settings() -> None:
    from app.core.config import settings
    from app.workers.cpu_worker import WorkerSettings

    assert settings.cpu_worker_max_jobs == WorkerSettings.max_jobs


# --- Imajlar -----------------------------------------------------------------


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


@pytest.mark.skipif(shutil.which("make") is None, reason="make yok")
def test_the_training_base_follows_the_architecture() -> None:
    x86 = _make_dry_run("build-training-base", "ARCH=x86_64")
    assert "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime" in x86
    assert "TRAIN_REQUIREMENTS=requirements-train.txt" in x86
    spark = _make_dry_run("build-training-base", "ARCH=aarch64")
    # Host CUDA'si (DGX OS 7.5: 13.0.2) ve NVIDIA'nin Spark PyTorch playbook'u ile ayni.
    assert "nvcr.io/nvidia/pytorch:25.11-py3" in spark
    assert "requirements-train-ngc.txt" in spark
    # RTX 50xx (sm_120) x86'da NGC tabani ister.
    blackwell = _make_dry_run("build-export", "ARCH=x86_64", "TRAINING_BASE=ngc")
    assert "Dockerfile.gguf" in blackwell
    # vLLM: DGX Spark devreye alma kilavuzunun sabitledigi surum, her mimaride.
    export_x86 = _make_dry_run("build-export", "ARCH=x86_64")
    for build in (blackwell, export_x86, _make_dry_run("build-export", "ARCH=aarch64")):
        assert "VLLM_BASE_IMAGE=vllm/vllm-openai:v0.28.0" in build
        # Ayni derleme cikarim oturumunun imajidir (ikinci etiket).
        assert "-t akort/inference-vllm:1" in build


def test_the_ngc_requirements_fit_aarch64() -> None:
    text = (REPO / "training/requirements-train-ngc.txt").read_text(encoding="utf-8")
    pins = dict(
        re.match(r"([A-Za-z0-9_.-]+)==(\S+)", line).groups()  # type: ignore[union-attr]
        for line in text.splitlines()
        if re.match(r"[A-Za-z0-9_.-]+==", line)
    )
    major, minor = (int(part) for part in pins["bitsandbytes"].split(".")[:2])
    assert (major, minor) >= (0, 49), "GB10 (sm_121) destegi bitsandbytes 0.49 ile geldi"
    assert "torch" not in pins and "numpy" not in pins, "NGC'nin torch/numpy'si korunmali"
    vision = (REPO / "training/requirements-vision.txt").read_text(encoding="utf-8")
    assert not re.search(r"^torchvision==", vision, re.MULTILINE)


def test_the_x86_training_pins_a_pyarrow_that_imports_with_its_numpy() -> None:
    """pyarrow 26 NumPy 2 ister ama bunu paket bilgisinde belirtmez; sabitlenmeyen
    pyarrow temiz derlemede en yenisine cikiyor ve x86 egitim imajinda her egitim
    ilk import'ta dusuyordu (Arch, 2026-11-22, make smoke-train-docker)."""
    text = (REPO / "training/requirements-train.txt").read_text(encoding="utf-8")
    pins = dict(
        re.match(r"([A-Za-z0-9_.-]+)==(\S+)", line).groups()  # type: ignore[union-attr]
        for line in text.splitlines()
        if re.match(r"[A-Za-z0-9_.-]+==", line)
    )
    assert pins["numpy"].startswith("1."), "x86 tabani numpy 1.x ile sabitli"
    assert "pyarrow" in pins, "numpy 1.x sabitken pyarrow da sabitlenmeli"
    assert int(pins["pyarrow"].split(".")[0]) < 26, "pyarrow 26+ NumPy 2 ister"


# Yalnizca host'ta (make worker-host) anlamli olan ayarlar: konteyner kullanmaz.
HOST_ONLY_SETTINGS = frozenset({"TRAINING_PYTHON"})


def test_every_documented_setting_reaches_the_containers() -> None:
    """.env.example'da belgelenen her ayar compose ile konteynere gecirilir.

    MFA eklenirken bulundu: 23 ayar (METRICS_TOKEN, giris hiz siniri, oturum
    sureleri...) belgelenmis ama `x-backend-env`'de yoktu; .env'e yazilsalar da
    konteynerde sessizce uygulanmiyordu.
    """
    from app.core.config import Settings

    example = (REPO / ".env.example").read_text(encoding="utf-8")
    documented = set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", example, re.MULTILINE))
    fields = {name.upper() for name in Settings.model_fields}
    compose = (INFRA / "docker-compose.yml").read_text(encoding="utf-8")
    block = compose.split("x-backend-env:", 1)[1].split("\nservices:", 1)[0]
    passed = set(re.findall(r"^\s+([A-Z][A-Z0-9_]+):\s", block, re.MULTILINE))
    missing = sorted((documented & fields) - passed - HOST_ONLY_SETTINGS)
    assert missing == [], f"konteynere gecirilmeyen belgelenmis ayarlar: {missing}"


def test_a_blank_metrics_token_means_no_token() -> None:
    from app.core.config import Settings

    assert Settings(metrics_token="").metrics_token is None


def test_the_backend_image_brings_libsndfile_on_every_architecture() -> None:
    """soundfile 0.12.1'in aarch64 tekerlegi libsndfile icermez: Spark'ta ses
    analizi `cannot load library 'libsndfile.so'` ile cokuyordu (x86_64
    tekerlegi kutuphaneyi icinde getirdigi icin orada gorunmuyordu)."""
    dockerfile = (REPO / "backend" / "Dockerfile").read_text(encoding="utf-8")
    apt = re.search(r"apt-get install[^&]*", dockerfile)
    assert apt is not None and "libsndfile1" in apt.group(0).split()
    extra = (REPO / "backend" / "requirements-extra.txt").read_text(encoding="utf-8")
    assert re.search(r"^soundfile==", extra, re.MULTILINE)


def test_the_api_tokenizes_sentencepiece_models_like_the_training_images() -> None:
    """Mistral 7B v0.3'un tokenizer'i API'de yuklenemiyordu (sentencepiece yok);
    tokenizasyon onizlemesi zorunlu oldugu icin egitim hic baslatilamiyordu."""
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
    """BUG-DEPLOY-13: donusturucu gereksinimleri torch'u 2.2.1+cpu'ya indiriyordu."""
    dockerfile = (REPO / "training/export/Dockerfile.gguf").read_text(encoding="utf-8")
    assert "requirements-convert_hf_to_gguf.txt" not in dockerfile.split("KURULMAZ")[-1]
    assert "gguf-py" in dockerfile
    assert "ARG LLAMA_CPP_REF=" in dockerfile


def test_export_and_inference_images_use_the_same_llama_cpp() -> None:
    """Export'un urettigi GGUF, cikarim motorunda acilmali.

    Export b4453'te (2025-01) kalmisti: Qwen3/Gemma 3 donusturulemiyordu ve
    motor yeni on-tokenizer'lari (BILGE: `bilge`) okuyamazdi.
    """

    def ref(path: str) -> int:
        text = (REPO / path).read_text(encoding="utf-8")
        match = re.search(r"^ARG LLAMA_CPP_REF=b(\d+)$", text, re.MULTILINE)
        assert match, f"{path}: LLAMA_CPP_REF b<surum> biciminde sabit olmali"
        return int(match.group(1))

    export = ref("training/export/Dockerfile.gguf")
    inference = ref("training/inference/Dockerfile.llamacpp")
    assert export == inference
    assert export >= 13263  # BILGE on-tokenizer'i (ggml-org/llama.cpp#34408)
    gguf = (REPO / "training/export/Dockerfile.gguf").read_text(encoding="utf-8")
    for tool in ("llama-quantize", "llama-imatrix", "llama-perplexity"):
        assert tool in gguf, tool


def test_the_build_context_is_trimmed() -> None:
    """BUG-DEPLOY-14: volumes/ (21 GB), sanal ortamlar, node_modules baglama gidiyordu."""
    lines = (REPO / ".dockerignore").read_text(encoding="utf-8").splitlines()
    for pattern in ("volumes/", "backups/", "**/.venv", "**/node_modules", ".git", ".env"):
        assert pattern in lines, pattern
    assert "!training/export/Dockerfile.gguf" in lines


# --- Ofis sunucusu: varsayilan sirlarla acilmama ------------------------------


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
    # Depodaki .env (gelistirme makinesi) testi etkilemesin.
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
        # Kuyruk parolasiz kalamaz: ayni agdaki bir konteyner is yazabilirdi.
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
    assert settings.seed_demo_users is False, "demo hesaplar acikca istenmeli"


@needs_compose
def test_every_spark_job_fits_alone_and_jobs_never_overlap() -> None:
    """Birlesik bellek butcesi: tek serit + her tavan tek basina sigar.

    Eskiden egitim tavani (0.75 x bellek) ile CPU kuyrugundaki GGUF
    konteynerinin siniri (48 GB) ayni anda kosabiliyordu; toplamlari GB10'un
    bellegini asiyordu ve bu, Python OOM'u yerine host kilitlenmesi demekti.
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
    """Tek seritte RAG isleri GPU kuyruguna gelir; orada kayitli olmalari gerekir."""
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
    """Docker'in varsayilan json-file surucusu logu sinirsiz buyutur.

    Daemon'da (`/etc/docker/daemon.json`) dondurme ayari yoktu; aylarca acik
    kalan API, worker ya da gunlerce acik bir cikarim oturumu diski doldurur.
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
    """`rule_files` konteynerde olmayan yolu hata vermeden atlar: Alerts sayfasi bos kalirdi."""
    import yaml

    config = yaml.safe_load((INFRA / "prometheus" / "prometheus.yml").read_text(encoding="utf-8"))
    compose = yaml.safe_load((INFRA / "docker-compose.yml").read_text(encoding="utf-8"))
    mounts = {
        volume.split(":")[1]
        for volume in compose["services"]["prometheus"]["volumes"]
        if volume.startswith("./")
    }
    missing = [path for path in config.get("rule_files") or [] if path not in mounts]
    assert not missing, f"baglanmayan kural dosyasi: {missing}"
    for path in config.get("rule_files") or []:
        local = INFRA / "prometheus" / Path(path).name
        assert local.exists(), local
