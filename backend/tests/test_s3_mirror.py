"""Backup/restore object copy without `mc` (M1, BUG-DEPLOY-1).

`scripts/s3_mirror.py` is exercised against a real MinIO (testcontainers):
bucket -> directory -> another bucket round trip, metadata preservation
(`mc mirror` lost it when writing to local files), checkpoint exclusion,
`--remove` and counting.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def mirror() -> Any:
    spec = importlib.util.spec_from_file_location(
        "s3_mirror_under_test", REPO / "scripts/s3_mirror.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


@pytest.fixture
def s3(mirror: Any, services: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", services["s3_user"])
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", services["s3_password"])
    return mirror.client(services["s3_endpoint"])


def _bucket(s3: Any) -> str:
    name = f"mirror-{uuid.uuid4().hex[:10]}"
    s3.create_bucket(Bucket=name)
    return name


def test_roundtrip_keeps_metadata_and_honours_exclusions(
    mirror: Any, s3: Any, tmp_path: Path
) -> None:
    source = _bucket(s3)
    s3.put_object(
        Bucket=source,
        Key="datasets/v1/train.jsonl",
        Body=b'{"a": 1}\n',
        ContentType="application/x-ndjson",
        Metadata={"sha256": "abc123"},
    )
    s3.put_object(Bucket=source, Key="runs/r1/checkpoints/step-5/model.bin", Body=b"w" * 64)
    s3.put_object(Bucket=source, Key="runs/r1/logs/train.log", Body=b"log")
    s3.put_object(Bucket=source, Key="empty-dir/", Body=b"")  # directory marker

    assert mirror.count(s3, source) == 3, "a directory marker is not counted as an object"

    dest = tmp_path / "objects" / source
    meta = tmp_path / "objects" / ".meta" / f"{source}.jsonl"
    copied = mirror.pull(s3, source, dest, meta_path=meta, exclude=["runs/*/checkpoints/*"])
    assert copied == 2
    assert (dest / "datasets/v1/train.jsonl").read_bytes() == b'{"a": 1}\n'
    assert not (dest / "runs/r1/checkpoints").exists()
    records = {json.loads(line)["key"]: json.loads(line) for line in meta.read_text().splitlines()}
    assert records["datasets/v1/train.jsonl"]["metadata"] == {"sha256": "abc123"}
    assert records["datasets/v1/train.jsonl"]["content_type"] == "application/x-ndjson"

    target = f"mirror-{uuid.uuid4().hex[:10]}"  # bucket missing: push creates it
    assert mirror.push(s3, target, dest, meta_path=meta) == 2
    head = s3.head_object(Bucket=target, Key="datasets/v1/train.jsonl")
    assert head["Metadata"] == {"sha256": "abc123"}
    assert head["ContentType"] == "application/x-ndjson"
    assert mirror.count(s3, target) == 2


def test_push_with_remove_deletes_objects_the_backup_does_not_have(
    mirror: Any, s3: Any, tmp_path: Path
) -> None:
    bucket = _bucket(s3)
    s3.put_object(Bucket=bucket, Key="after-backup.txt", Body=b"orphan")
    src = tmp_path / "src"
    (src / "a").mkdir(parents=True)
    (src / "a" / "b.txt").write_text("data")
    mirror.push(s3, bucket, src, remove=True)
    keys = sorted(item["Key"] for item in s3.list_objects_v2(Bucket=bucket).get("Contents", []))
    assert keys == ["a/b.txt"]


def test_counting_a_missing_bucket_is_zero(mirror: Any, s3: Any) -> None:
    assert mirror.count(s3, f"missing-{uuid.uuid4().hex[:8]}") == 0


def test_keys_cannot_escape_the_backup_directory(mirror: Any, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes the backup directory"):
        mirror.local_path(tmp_path, "../../etc/passwd")
    assert mirror.local_path(tmp_path, "a/b.txt") == (tmp_path / "a/b.txt").resolve()


def test_credentials_never_travel_on_the_command_line(
    mirror: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.delenv("MINIO_ROOT_USER", raising=False)
    monkeypatch.delenv("MINIO_ROOT_PASSWORD", raising=False)
    with pytest.raises(SystemExit, match="No S3 credentials"):
        mirror.main(["--endpoint", "http://127.0.0.1:1", "count", "datasets"])
