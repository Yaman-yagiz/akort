"""Encryption at rest in the object store: real MinIO + built-in KMS key.

That the file on disk is really encrypted was verified by hand (the same object is
plain text in an unencrypted bucket and not in an encrypted one; 2026-10-08). These
tests measure what the platform does: setting default encryption on a bucket,
encrypting existing objects in place without breaking metadata, presigned URL
reads keep working, and a clear error when there is no KMS key.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import os
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.core.config import settings
from app.services import object_encryption, storage
from pydantic import SecretStr

from .conftest import minio_test_image, requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def kms_minio() -> Iterator[Any]:
    from testcontainers.minio import MinioContainer

    key = "akort-test:" + base64.b64encode(os.urandom(32)).decode()
    with MinioContainer(minio_test_image()).with_env("MINIO_KMS_SECRET_KEY", key) as minio:
        yield minio


@pytest.fixture
def encrypted_store(kms_minio: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    endpoint = f"http://{kms_minio.get_config()['endpoint']}"
    monkeypatch.setattr(settings, "s3_endpoint", endpoint)
    monkeypatch.setattr(settings, "s3_public_endpoint", endpoint)
    monkeypatch.setattr(settings, "minio_root_user", kms_minio.access_key)
    monkeypatch.setattr(settings, "minio_root_password", SecretStr(kms_minio.secret_key))
    # Each test in its own buckets: objects of an earlier test must not skew the counts.
    suffix = uuid.uuid4().hex[:8]
    for name in ("datasets", "artifacts", "exports", "cache"):
        monkeypatch.setattr(settings, f"s3_bucket_{name}", f"{name}-{suffix}")
    return kms_minio


async def _head(bucket: str, key: str) -> dict[str, Any]:
    async with storage.s3_client() as client:
        return dict(await client.head_object(Bucket=bucket, Key=key))


async def test_new_objects_are_encrypted_and_still_readable(
    encrypted_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "s3_encryption", "sse-s3")
    await storage.ensure_buckets()
    bucket = settings.s3_bucket_datasets
    await storage.put_bytes(bucket, "satirlar.jsonl", b'{"text": "gizli"}\n')

    assert (await _head(bucket, "satirlar.jsonl")).get("ServerSideEncryption") == "AES256"
    assert await storage.get_bytes(bucket, "satirlar.jsonl") == b'{"text": "gizli"}\n'
    # The browser and job containers read via presigned URLs; decryption happens on the server.
    url = await storage.presigned_get_url(bucket, "satirlar.jsonl")
    async with httpx.AsyncClient() as client:
        response = await client.get(url)
    assert response.status_code == 200 and response.content == b'{"text": "gizli"}\n'

    report = await object_encryption.report()
    assert all(entry["default_encryption"] == "AES256" for entry in report["buckets"].values())
    assert report["buckets"][bucket] == {
        "default_encryption": "AES256",
        "objects": 1,
        "unencrypted": 0,
        "encrypted_now": 0,
    }
    # A second startup does not touch the buckets.
    await storage.ensure_buckets()


async def test_existing_objects_are_encrypted_in_place_with_their_metadata(
    encrypted_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An install where encryption is turned on later: objects written before stay plain."""
    await storage.ensure_buckets()  # encryption off
    bucket = settings.s3_bucket_artifacts
    digest = await storage.put_bytes(
        bucket, "runs/r1/metrics.json", b"{}", content_type="application/json"
    )

    monkeypatch.setattr(settings, "s3_encryption", "sse-s3")
    await storage.ensure_buckets()
    before = await object_encryption.report()
    assert before["buckets"][bucket]["unencrypted"] == 1

    applied = await object_encryption.report(apply=True)
    assert applied["buckets"][bucket]["encrypted_now"] == 1
    head = await _head(bucket, "runs/r1/metrics.json")
    assert head.get("ServerSideEncryption") == "AES256"
    assert head["ContentType"] == "application/json"
    assert head["Metadata"]["sha256"] == digest
    after = await object_encryption.report()
    assert after["buckets"][bucket]["unencrypted"] == 0


async def test_large_objects_are_copied_in_parts(
    encrypted_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A single CopyObject is limited to 5 GiB; larger objects are copied in parts."""
    await storage.ensure_buckets()
    bucket = settings.s3_bucket_exports
    data = os.urandom(11 * 1024 * 1024)
    await storage.put_bytes(bucket, "model.safetensors", data)

    monkeypatch.setattr(object_encryption, "SINGLE_COPY_LIMIT", 6 * 1024 * 1024)
    monkeypatch.setattr(object_encryption, "COPY_PART_SIZE", 5 * 1024 * 1024)
    monkeypatch.setattr(settings, "s3_encryption", "sse-s3")
    await storage.ensure_buckets()
    applied = await object_encryption.report(apply=True)

    assert applied["buckets"][bucket]["encrypted_now"] == 1
    assert (await _head(bucket, "model.safetensors")).get("ServerSideEncryption") == "AES256"
    restored = await storage.get_bytes(bucket, "model.safetensors")
    assert hashlib.sha256(restored).digest() == hashlib.sha256(data).digest()


async def test_without_a_kms_key_the_error_names_the_missing_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The session MinIO has no KMS key: it says so instead of silently writing plain."""
    monkeypatch.setattr(settings, "s3_encryption", "sse-s3")
    suffix = uuid.uuid4().hex[:8]
    for name in ("datasets", "artifacts", "exports", "cache"):
        monkeypatch.setattr(settings, f"s3_bucket_{name}", f"{name}-nokms-{suffix}")
    with pytest.raises(RuntimeError, match="MINIO_KMS_SECRET_KEY"):
        await storage.ensure_buckets()


def test_restore_writes_encrypted_objects_when_the_install_encrypts(
    kms_minio: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """If a restore created a new bucket, it would be created without default encryption."""
    spec = importlib.util.spec_from_file_location("s3_mirror_sse", REPO / "scripts/s3_mirror.py")
    assert spec and spec.loader
    mirror = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mirror
    try:
        spec.loader.exec_module(mirror)
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", kms_minio.access_key)
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", kms_minio.secret_key)
        s3 = mirror.client(f"http://{kms_minio.get_config()['endpoint']}")
        (tmp_path / "dir").mkdir()
        (tmp_path / "dir" / "a.txt").write_text("geri yuklenen")
        bucket = f"restore-{uuid.uuid4().hex[:8]}"
        mirror.push(s3, bucket, tmp_path / "dir", sse=True)
        assert s3.head_object(Bucket=bucket, Key="a.txt")["ServerSideEncryption"] == "AES256"
        rules = s3.get_bucket_encryption(Bucket=bucket)["ServerSideEncryptionConfiguration"]
        assert rules["Rules"][0]["ApplyServerSideEncryptionByDefault"]["SSEAlgorithm"] == "AES256"
    finally:
        sys.modules.pop(spec.name, None)


def _compose_services(kms_key: str) -> dict[str, Any]:
    """`docker compose config`; `_compose` is cached, so the environment is given here."""
    import json
    import subprocess

    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("AKORT_", "MINIO_KMS", "TRAINING_", "DOCKER_GID"))
    }
    env.update({"SECRET_KEY": "test", "REDIS_PASSWORD": "test", "COMPOSE_PROJECT_NAME": ""})
    env["MINIO_KMS_SECRET_KEY"] = kms_key
    compose_file = str(REPO / "infra" / "docker-compose.yml")
    command = ["docker", "compose", "-f", compose_file, "config", "--format", "json"]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO,
        check=True,
        timeout=60,
    )
    return dict(json.loads(result.stdout)["services"])


def test_compose_turns_encryption_on_only_with_a_key() -> None:
    assert _compose_services("")["api"]["environment"]["S3_ENCRYPTION"] == ""
    services = _compose_services("akort-sse:" + "A" * 43 + "=")
    for name in ("api", "worker-gpu", "worker-cpu"):
        assert services[name]["environment"]["S3_ENCRYPTION"] == "sse-s3", name
    assert services["minio"]["environment"]["MINIO_KMS_SECRET_KEY"].startswith("akort-sse:")
