"""Streaming publish to the Hub of a GGUF series produced from a base model.

If a 9B series (~70 GB) were first downloaded in full, the disk would fill by
a second copy. The worker downloads each file, pre-uploads it to the Hub if it
is large, and deletes it; at the end it makes a single commit. The Hub and the
object store are fakes.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import pytest

TRAINING_ROOT = Path(__file__).resolve().parents[2] / "training"


@pytest.fixture
def worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("WORKSPACE", str(tmp_path))
    monkeypatch.syspath_prepend(str(TRAINING_ROOT))
    for name in [n for n in sys.modules if n.split(".")[0] in {"common", "export"}]:
        del sys.modules[name]
    import export.hf_hub_export as module

    yield module
    for name in [n for n in sys.modules if n.split(".")[0] in {"common", "export"}]:
        del sys.modules[name]


class FakeS3:
    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects

    def download_file(self, bucket: str, key: str, path: str) -> None:
        Path(path).write_bytes(self.objects[key])


class FakeHub:
    def __init__(self, staging: Path) -> None:
        self.staging = staging
        self.preuploaded: list[str] = []
        self.on_disk_during_preupload: list[bool] = []
        self.commits: list[list[Any]] = []
        self.settings: dict[str, Any] = {}
        self.repos: list[dict[str, Any]] = []

    def create_repo(self, **kwargs: Any) -> None:
        self.repos.append(kwargs)

    def preupload_lfs_files(self, repo_id: str, additions: list[Any], **_: Any) -> None:
        for op in additions:
            self.preuploaded.append(op.path_in_repo)
            self.on_disk_during_preupload.append(Path(op.path_or_fileobj).exists())

    def create_commit(self, **kwargs: Any) -> Any:
        self.commits.append(kwargs["operations"])
        return type("Commit", (), {"commit_url": "https://hf.co/x/commit/1", "pr_url": None})()

    def update_repo_settings(self, **kwargs: Any) -> None:
        self.settings = kwargs


def _spec(objects: dict[str, bytes], *, private: bool) -> dict[str, Any]:
    prefix = "exports/base-models/b/gguf/j"
    return {
        "target": "huggingface-hub",
        "source": "base_model",
        "output_prefix": "exports/base-models/b/huggingface-hub/p",
        "config": {
            "repo_id": "someone/Akort-Bilge-9B-base-GGUF",
            "private": private,
            "gated": True,
        },
        "source_files": [
            {
                "name": key.rsplit("/", 1)[-1],
                "s3_key": key,
                "size_bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "type": "gguf" if key.endswith(".gguf") else "license",
            }
            for key, data in objects.items()
        ],
        "model_card": "---\nbase_model: BILGEM-AI/Bilge-9B-base\n---\n# Card\n",
        "_prefix": prefix,
    }


def test_files_are_streamed_one_by_one_and_committed_once(
    worker: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    big = b"G" * (worker.SMALL_FILE_BYTES + 1)
    objects = {
        "exports/base-models/b/gguf/j/LICENSE": b"Apache-2.0 + additional terms",
        "exports/base-models/b/gguf/j/Akort-Bilge-9B-base-Q4_K_M.gguf": big,
        "exports/base-models/b/gguf/j/Akort-Bilge-9B-base-Q8_0.gguf": big + b"8",
    }
    hub = FakeHub(tmp_path / "output" / "hub")
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr("common.reporter.s3_client", lambda: FakeS3(objects))
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token: hub)
    monkeypatch.setattr(worker, "tool_versions", lambda extra: extra)

    worker.run(_spec(objects, private=False))

    # Large files were pre-uploaded (they were on disk at that moment), then deleted.
    assert hub.preuploaded == [
        "Akort-Bilge-9B-base-Q4_K_M.gguf",
        "Akort-Bilge-9B-base-Q8_0.gguf",
    ]
    assert all(hub.on_disk_during_preupload)
    assert not list((tmp_path / "output" / "hub").glob("*.gguf"))
    # A single commit: source files + README.md + SHA256SUMS.
    assert len(hub.commits) == 1
    paths = [op.path_in_repo for op in hub.commits[0]]
    assert paths == [
        "LICENSE",
        "Akort-Bilge-9B-base-Q4_K_M.gguf",
        "Akort-Bilge-9B-base-Q8_0.gguf",
        "README.md",
        "SHA256SUMS",
    ]
    license_op = hub.commits[0][0]
    assert license_op.path_or_fileobj == b"Apache-2.0 + additional terms"
    sums = hub.commits[0][-1].path_or_fileobj.decode()
    assert f"{hashlib.sha256(big).hexdigest()}  Akort-Bilge-9B-base-Q4_K_M.gguf" in sums
    assert hub.settings == {"repo_id": "someone/Akort-Bilge-9B-base-GGUF", "gated": "auto"}
    assert hub.repos[0]["private"] is False


def test_a_private_repo_is_not_gated_and_a_bad_checksum_stops_the_publish(
    worker: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects = {"exports/base-models/b/gguf/j/Akort-Bilge-9B-base-Q4_K_M.gguf": b"Q4"}
    hub = FakeHub(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr("common.reporter.s3_client", lambda: FakeS3(objects))
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token: hub)
    monkeypatch.setattr(worker, "tool_versions", lambda extra: extra)

    worker.run(_spec(objects, private=True))
    assert hub.settings == {}

    spec = _spec(objects, private=True)
    spec["source_files"][0]["sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        worker.run(spec)


class FlakyHub(FakeHub):
    """Raises the given errors in order during pre-upload, then succeeds."""

    def __init__(self, staging: Path, failures: list[BaseException]) -> None:
        super().__init__(staging)
        self.failures = failures

    def preupload_lfs_files(self, repo_id: str, additions: list[Any], **kwargs: Any) -> None:
        if self.failures:
            raise self.failures.pop(0)
        super().preupload_lfs_files(repo_id, additions, **kwargs)


class Forbidden(Exception):
    def __init__(self) -> None:
        super().__init__("403 Forbidden: token has no write access")
        self.response = type("Response", (), {"status_code": 403})()


def _flaky_run(
    worker: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failures: list[BaseException],
    waits: list[float] | None = None,
) -> tuple[FlakyHub, list[float]]:
    big = b"G" * (worker.SMALL_FILE_BYTES + 1)
    objects = {"exports/base-models/b/gguf/j/Akort-Bilge-9B-base-Q4_K_M.gguf": big}
    hub = FlakyHub(tmp_path / "output" / "hub", failures)
    waits = [] if waits is None else waits
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr("common.reporter.s3_client", lambda: FakeS3(objects))
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token: hub)
    monkeypatch.setattr(worker, "tool_versions", lambda extra: extra)
    monkeypatch.setattr(worker.time, "sleep", waits.append)
    worker.run(_spec(objects, private=False))
    return hub, waits


def test_a_dropped_connection_is_retried_and_the_publish_completes(
    worker: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live 2026-12-17: a RemoteDisconnected during the Xet token refresh failed the whole publish."""
    failures: list[BaseException] = [
        ConnectionError("Network error: Token refresh failed: RemoteDisconnected"),
        TimeoutError("timed out"),
    ]
    hub, waits = _flaky_run(worker, tmp_path, monkeypatch, failures)
    assert waits == list(worker.RETRY_WAITS_SECONDS[:2])
    assert hub.preuploaded == ["Akort-Bilge-9B-base-Q4_K_M.gguf"]
    assert len(hub.commits) == 1


def test_an_http_4xx_is_not_retried_and_a_lasting_outage_gives_up(
    worker: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(Forbidden):
        _flaky_run(worker, tmp_path, monkeypatch, [Forbidden()])

    outage: list[BaseException] = [
        ConnectionError("down") for _ in range(len(worker.RETRY_WAITS_SECONDS) + 1)
    ]
    waits: list[float] = []
    with pytest.raises(ConnectionError):
        _flaky_run(worker, tmp_path, monkeypatch, outage, waits)
    assert waits == list(worker.RETRY_WAITS_SECONDS)
