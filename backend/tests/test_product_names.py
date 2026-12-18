"""Container, image, network and volume names follow the product name (akort).

What does not change is locked here too: Postgres user/database
defaults, seed emails, MinIO credential defaults and Prometheus
metric names (`mtp_*`) - changing these would break existing installs and
dashboards.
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


def _compose_config() -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("COMPOSE_PROJECT_NAME")}
    env["SECRET_KEY"] = "test"
    env["REDIS_PASSWORD"] = "test"
    result = subprocess.run(
        ["docker", "compose", "-f", "infra/docker-compose.yml", "config", "--format", "json"],  # noqa: S607
        cwd=REPO,
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return dict(json.loads(result.stdout))


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker CLI yok")
def test_the_compose_project_carries_the_product_name() -> None:
    config = _compose_config()
    assert config["name"] == "akort"
    assert config["networks"]["internal"]["name"] == "akort_internal"
    assert config["volumes"]["workspaces"]["name"] == "akort_workspaces"
    assert config["volumes"]["hf-cache"]["name"] == "akort_hf-cache"
    services = config["services"]
    for name in ("api", "worker-gpu", "worker-cpu"):
        assert services[name]["image"] == "akort/api:1", name
    assert services["web"]["image"] == "akort/web:1"
    # Job containers with egress on join NOT the worker's network (Postgres, Redis)
    # but only the `egress` network that MinIO/MLflow/API are attached to.
    env = services["worker-gpu"]["environment"]
    assert config["networks"]["egress"]["name"] == "akort_egress"
    assert env["TRAINING_NETWORK"] == config["networks"]["egress"]["name"]


def test_settings_and_env_example_agree() -> None:
    from app.core.config import Settings

    assert Settings.model_fields["training_network"].default == "akort_egress"
    example = (REPO / ".env.example").read_text(encoding="utf-8")
    assert re.search(r"^COMPOSE_PROJECT_NAME=akort$", example, re.MULTILINE)
    assert re.search(r"^TRAINING_NETWORK=akort_egress$", example, re.MULTILINE)


def test_job_containers_are_named_after_the_product() -> None:
    source = (REPO / "backend/app/compute/local_docker.py").read_text(encoding="utf-8")
    assert 'name=f"akort-run-{spec.run_id}"' in source
    assert '"akort.job_id"' in source


def test_every_built_image_uses_the_product_prefix() -> None:
    makefile = (REPO / "Makefile").read_text(encoding="utf-8")
    tags = re.findall(r"-t (\S+:\S+) \.", makefile)
    assert tags
    assert all(tag.startswith("akort/") for tag in tags), tags
    for dockerfile in REPO.glob("training/**/Dockerfile*"):
        text = dockerfile.read_text(encoding="utf-8")
        assert "mtp/" not in text, dockerfile


def test_what_must_not_change_did_not_change() -> None:
    """Existing installs' database, logins and dashboards must not break."""
    from app.core import metrics
    from app.core.config import Settings

    fields = Settings.model_fields
    assert fields["postgres_user"].default == "mtp"
    assert fields["postgres_db"].default == "mtp"
    assert fields["minio_root_user"].default == "mtp-minio"
    assert fields["seed_admin_email"].default == "admin@example.com"
    compose = (REPO / "infra/docker-compose.yml").read_text(encoding="utf-8")
    assert "${POSTGRES_USER:-mtp}" in compose and "${MINIO_ROOT_USER:-mtp-minio}" in compose
    exposed = metrics.gpu_vram_used_mb.describe()[0].name
    assert exposed == "akort_gpu_vram_used_mb"
