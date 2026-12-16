"""Kurulum profilleri: scripts/compose.sh ve scripts/init_env.sh.

Ofis ici kullanim: DGX Spark ofis sunucusu, NVIDIA is istasyonu, Mac/Arch
gelistirme. Bir kez secilen profil .env'e yazilir; run.sh, make ve yedek /
geri yukleme ayni katmanlari kullanir. Betikler gecici bir .env ile
calistirilir (AKORT_ENV_FILE); depodaki .env'e dokunulmaz.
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

needs_compose = pytest.mark.skipif(shutil.which("docker") is None, reason="docker CLI yok")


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


# --- compose.sh: profil -> katmanlar ------------------------------------------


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
    """Eskiden yalnizca `DATADIR=1` verilince ekleniyordu; `make up` ve restore unutuyordu."""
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
    """Yerel model dizinleri host'taki ayni yolla baglanir (GitHub #4)."""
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
    assert Path(models).is_dir(), "compose kaynagi yaratmaz; init_env yaratir"


def test_an_existing_install_gets_the_directory_once_and_keeps_an_opt_out(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("AKORT_PROFILE=nvidia\nSECRET_KEY=" + "a" * 64 + "\n", encoding="utf-8")
    assert _run(INIT_ENV, env_file).returncode == 0
    assert _values(env_file)["LOCAL_MODELS_DIR"] == str(tmp_path / "volumes" / "models")
    # Kullanici kapattiysa (bos) sonraki calistirma geri acmaz.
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


# --- init_env.sh: ilk kurulum ve mevcut .env ------------------------------------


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
    # Ag icine acik kurulumda TLS varsayilan olarak acik: tarayici S3'e
    # HTTPS vekiliyle ulasir, MinIO'nun duz portu yalnizca yerel kalir.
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
    # Saklanan sirlarin anahtari oturum anahtarindan ayri.
    assert values["ENCRYPTION_KEY"] != values["SECRET_KEY"]
    # Yalnizca sahibi okuyabilir.
    assert (env_file.stat().st_mode & 0o077) == 0
    # Ilk admin parolasi bir kez soylenir.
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
    # Tarayici imzali adresle dogrudan MinIO'ya gider: S3 portu ag icine acik.
    assert values["AKORT_S3_BIND"] == "0.0.0.0"


def test_turning_tls_on_and_off_rewrites_the_addresses(tmp_path: Path) -> None:
    """Var olan kurulumda --tls / --no-tls: sirlar ayni, adresler yeni semayla."""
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

    # Yerel gelistirme makinesinde de denenebilir; 443 dolu olabilir.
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
    """Veritabani mevcut parolayla kuruldu: parolayi degistirmek kurulumu bozar."""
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
    """Redis parolasi veriye bagli degildir: var olan kuruluma da eklenir. Eski
    TRAINING_NETWORK (worker'in agi: Postgres, Redis) yeni aga tasinir."""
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
    # Ikinci calistirma parolayi degistirmez.
    assert _run(INIT_ENV, env_file).returncode == 0
    assert _values(env_file)["REDIS_PASSWORD"] == values["REDIS_PASSWORD"]


def test_opening_an_old_default_install_to_the_lan_warns(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text((REPO / ".env.example").read_text(encoding="utf-8"), encoding="utf-8")
    result = _run(INIT_ENV, env_file, "--lan", "--host", "gpu-1")
    assert result.returncode == 0, result.stderr
    # Ornekteki yonetici parolasi ofis makinelerinin ortak parolasidir (kullanici
    # karari, 2026-10-25); uyari veriye bagli varsayilan sirlar icindir.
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
        # HTTPS: 80 yalnizca yonlendirir; S3 web konteynerindeki vekilden (9443).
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
    # MLflow istege bagli (ADR-0019): yeni kurulumda kapali.
    assert ("mlflow", "5000") not in published


@needs_compose
def test_mlflow_starts_only_when_the_platform_points_at_it(tmp_path: Path) -> None:
    """Tek ayar: MLFLOW_TRACKING_URI. compose.sh profili kendisi acar ve
    `.env`'deki COMPOSE_PROFILES ile komut satirindaki `--profile`'i korur."""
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
    # Komut satirindaki profil COMPOSE_PROFILES'i ezmez, birlesir.
    assert {"mlflow", "prometheus"} <= services("--profile", "monitoring")
    with env_file.open("a", encoding="utf-8") as handle:
        handle.write("MLFLOW_TRACKING_URI=http://mlflow-dis.ofis:5000\n")
    # Baska bir MLflow sunucusu: platformun servisi baslamaz.
    assert "mlflow" not in services()


@needs_compose
def test_an_existing_lan_install_without_the_new_s3_bind_keeps_s3_reachable(
    tmp_path: Path,
) -> None:
    """Eski .env'de AKORT_S3_BIND yok: MinIO eskisi gibi AKORT_LAN_BIND'i izler."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "AKORT_PROFILE=nvidia\nAKORT_LAN_BIND=0.0.0.0\nREDIS_PASSWORD=x\nSECRET_KEY="
        + "a" * 64
        + "\n",
        encoding="utf-8",
    )
    assert _published(env_file)[("minio", "9000")] == "0.0.0.0"


def test_a_duplicated_key_is_rewritten_once_and_the_new_value_wins(tmp_path: Path) -> None:
    """Eski `make env` SECRET_KEY'i sona ekliyordu: iki tanimda sonuncusu gecerlidir.

    Ilk tanimi degistirip ikinciyi birakmak degisikligi etkisiz kilardi.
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
    """x86_64 Linux'ta `--spark` istenirse .env'e YAZILMADAN durur."""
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
    assert after == before, ".env degismemeli"
