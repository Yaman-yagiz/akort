"""Streaming publish to the Hub of a GGUF series produced from a base model.

If a 9B series (~70 GB) were first downloaded in full, the disk would fill by
a second copy. The worker downloads each file, pre-uploads it to the Hub if it
is large, and deletes it; at the end it makes a single commit. The Hub and the
object store are fakes.
"""

from __future__ import annotations

import hashlib
import json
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
        # Every call in order, to check that the gate and the visibility come first.
        self.events: list[str] = []

    def create_repo(self, **kwargs: Any) -> None:
        self.repos.append(kwargs)
        self.events.append(f"create private={kwargs['private']}")

    def preupload_lfs_files(self, repo_id: str, additions: list[Any], **_: Any) -> None:
        for op in additions:
            self.preuploaded.append(op.path_in_repo)
            self.on_disk_during_preupload.append(Path(op.path_or_fileobj).exists())
            self.events.append(f"upload {op.path_in_repo}")

    def create_commit(self, **kwargs: Any) -> Any:
        self.commits.append(kwargs["operations"])
        self.events.append("commit")
        return type("Commit", (), {"commit_url": "https://hf.co/x/commit/1", "pr_url": None})()

    def update_repo_settings(self, **kwargs: Any) -> None:
        self.settings.update(kwargs)
        self.events.append(" ".join(f"{k}={v}" for k, v in kwargs.items() if k != "repo_id"))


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
    assert hub.settings == {
        "repo_id": "someone/Akort-Bilge-9B-base-GGUF",
        "private": False,
        "gated": "auto",
    }
    # A new repository starts private and is gated before it opens, all before the
    # first file: it is never public without its gate.
    assert hub.events[:4] == [
        "create private=True",
        "gated=auto",
        "private=False",
        "upload Akort-Bilge-9B-base-Q4_K_M.gguf",
    ]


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
    # The visibility follows the publish; a private repository gets no gate.
    assert hub.settings == {"repo_id": "someone/Akort-Bilge-9B-base-GGUF", "private": True}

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


# --- A series built in parts: append to the repository ----------------------


class SeriesHub(FakeHub):
    """A Hub repository that already holds earlier parts of the series."""

    def __init__(self, staging: Path, files: dict[str, bytes] | None) -> None:
        super().__init__(staging)
        self.files = files

    def repo_exists(self, repo_id: str, **_: Any) -> bool:
        return self.files is not None

    def list_repo_files(self, repo_id: str, **_: Any) -> list[str]:
        assert self.files is not None
        return list(self.files)

    def hf_hub_download(self, *, repo_id: str, filename: str, local_dir: str, **_: Any) -> str:
        assert self.files is not None
        path = Path(local_dir) / filename
        path.write_bytes(self.files[filename])
        return str(path)


def _quality(rows: dict[str, Any], *, evaluation_sha: str = "e" * 64) -> bytes:
    report = {
        "reference": {"type": "BF16", "ppl": 9.5},
        "evaluation": {"sha256": evaluation_sha, "chunks": 20, "context": 512},
        "imatrix": {"sha256": "i" * 64, "chunks": 160, "context": 512},
        "quantizations": rows,
        "source": {"hf_id": "BILGEM-AI/Bilge-gemma3-27b-translate", "revision": "e9e6fcf"},
    }
    return json.dumps(report).encode()


PREFIX = "Akort-Bilge-gemma3-27b-translate"


def _append_spec(objects: dict[str, bytes], *, private: bool) -> dict[str, Any]:
    spec = _spec(objects, private=private)
    spec["config"]["repo_id"] = f"someone/{PREFIX}-GGUF"
    spec["config"]["append"] = True
    for item in spec["source_files"]:
        if item["name"].endswith(".quality.json"):
            item["type"] = "quality-report"
    return spec


def _part_two(big: bytes, *, evaluation_sha: str = "e" * 64) -> dict[str, bytes]:
    return {
        "exports/base-models/b/gguf/k/LICENSE": b"Gemma Terms of Use",
        f"exports/base-models/b/gguf/k/{PREFIX}-Q6_K.gguf": big,
        f"exports/base-models/b/gguf/k/{PREFIX}.quality.json": _quality(
            {"Q6_K": {"kld_mean": 0.01}}, evaluation_sha=evaluation_sha
        ),
    }


def _repo_after_part_one() -> dict[str, bytes]:
    q8 = b"8" * 10
    quality = _quality({"Q8_0": {"kld_mean": 0.002}})
    sums = (
        f"{hashlib.sha256(b'Gemma Terms of Use').hexdigest()}  LICENSE\n"
        f"{hashlib.sha256(q8).hexdigest()}  {PREFIX}-Q8_0.gguf\n"
        f"{hashlib.sha256(quality).hexdigest()}  {PREFIX}.quality.json\n"
    )
    return {
        "LICENSE": b"Gemma Terms of Use",
        f"{PREFIX}-Q8_0.gguf": q8,
        f"{PREFIX}.quality.json": quality,
        "README.md": b"# old card",
        "SHA256SUMS": sums.encode(),
    }


def test_a_part_is_added_and_the_checksums_and_quality_are_merged(
    worker: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    big = b"G" * (worker.SMALL_FILE_BYTES + 1)
    objects = _part_two(big)
    hub = SeriesHub(tmp_path / "output" / "hub", _repo_after_part_one())
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr("common.reporter.s3_client", lambda: FakeS3(objects))
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token: hub)
    monkeypatch.setattr(worker, "tool_versions", lambda extra: extra)

    worker.run(_append_spec(objects, private=True))

    # The existing repository is not created again; the part goes into one commit.
    assert hub.repos == []
    (operations,) = hub.commits
    by_name = {op.path_in_repo: op for op in operations}
    # The quality report is handled first (it decides whether the part fits).
    assert operations[0].path_in_repo == f"{PREFIX}.quality.json"
    merged = json.loads(by_name[f"{PREFIX}.quality.json"].path_or_fileobj)
    assert set(merged["quantizations"]) == {"Q8_0", "Q6_K"}
    sums = by_name["SHA256SUMS"].path_or_fileobj.decode()
    # The earlier part's file keeps its entry; the merged report gets its new checksum.
    assert f"{hashlib.sha256(b'8' * 10).hexdigest()}  {PREFIX}-Q8_0.gguf" in sums
    assert f"{hashlib.sha256(big).hexdigest()}  {PREFIX}-Q6_K.gguf" in sums
    merged_bytes = by_name[f"{PREFIX}.quality.json"].path_or_fileobj
    assert f"{hashlib.sha256(merged_bytes).hexdigest()}  {PREFIX}.quality.json" in sums
    assert sums.count(f"{PREFIX}.quality.json") == 1
    assert "README.md" not in sums
    assert hub.settings == {"repo_id": f"someone/{PREFIX}-GGUF", "private": True}


def test_a_part_measured_on_other_text_is_refused_before_the_large_files(
    worker: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    big = b"G" * (worker.SMALL_FILE_BYTES + 1)
    objects = _part_two(big, evaluation_sha="f" * 64)
    hub = SeriesHub(tmp_path / "output" / "hub", _repo_after_part_one())
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr("common.reporter.s3_client", lambda: FakeS3(objects))
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token: hub)

    with pytest.raises(RuntimeError, match="evaluation settings differ"):
        worker.run(_append_spec(objects, private=True))
    assert hub.preuploaded == [] and hub.commits == []


def test_the_first_part_creates_a_private_repository_and_the_last_opens_it(
    worker: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    big = b"G" * (worker.SMALL_FILE_BYTES + 1)
    objects = _part_two(big)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr("common.reporter.s3_client", lambda: FakeS3(objects))
    monkeypatch.setattr(worker, "tool_versions", lambda extra: extra)

    new_repo = SeriesHub(tmp_path / "output" / "hub", None)
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token: new_repo)
    worker.run(_append_spec(objects, private=True))
    assert new_repo.repos[0]["private"] is True
    sums = {op.path_in_repo: op for op in new_repo.commits[0]}["SHA256SUMS"]
    assert sums.path_or_fileobj.decode().count("\n") == 3

    # The last part asks for a public, gated repository: the settings follow it.
    last = SeriesHub(tmp_path / "output" / "hub", _repo_after_part_one())
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token: last)
    worker.run(_append_spec(objects, private=False))
    assert last.settings == {
        "repo_id": f"someone/{PREFIX}-GGUF",
        "private": False,
        "gated": "auto",
    }


def test_a_private_series_is_opened_before_its_files_so_the_private_quota_does_not_apply(
    worker: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live 2026-12-19: part 3 of the 27B series hit the account's private storage limit.

    The repository held ~87 GB privately; the part asked for a public, gated repository,
    but the old order uploaded first and opened it last, so the upload was refused.
    """
    big = b"G" * (worker.SMALL_FILE_BYTES + 1)
    objects = _part_two(big)
    hub = SeriesHub(tmp_path / "output" / "hub", _repo_after_part_one())
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr("common.reporter.s3_client", lambda: FakeS3(objects))
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token: hub)
    monkeypatch.setattr(worker, "tool_versions", lambda extra: extra)

    worker.run(_append_spec(objects, private=False))
    assert hub.repos == []
    assert hub.events == [
        "gated=auto",
        "private=False",
        f"upload {PREFIX}-Q6_K.gguf",
        "commit",
    ]


def test_a_full_private_storage_is_explained(
    worker: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class StorageFull(Exception):
        def __init__(self) -> None:
            super().__init__(
                "403 Forbidden: Private storage limit reached for user someone, "
                "please upgrade your plan to increase your private storage limit."
            )
            self.response = type("Response", (), {"status_code": 403})()

    big = b"G" * (worker.SMALL_FILE_BYTES + 1)
    objects = {"exports/base-models/b/gguf/j/Akort-Bilge-9B-base-Q4_K_M.gguf": big}
    hub = FlakyHub(tmp_path / "output" / "hub", [StorageFull()])
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr("common.reporter.s3_client", lambda: FakeS3(objects))
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token: hub)
    with pytest.raises(RuntimeError, match="private storage is full") as raised:
        worker.run(_spec(objects, private=True))
    assert isinstance(raised.value.__cause__, StorageFull)
    assert hub.commits == []


def test_merging_refuses_another_revision_of_the_original(worker: Any) -> None:
    existing = json.loads(_quality({"Q8_0": {}}))
    new = json.loads(_quality({"Q6_K": {}}))
    new["source"]["revision"] = "0000000"
    with pytest.raises(RuntimeError, match="revision 0000000"):
        worker.merge_quality(existing, new)
    # The reference check of the first part stands; an older report without one gets it.
    check = {"ppl": 9.5, "stored_ppl": 9.4, "gap": -0.0105, "consistent": True}
    later = {**json.loads(_quality({"Q6_K": {}})), "reference_check": {**check, "gap": 0.5}}
    merged = worker.merge_quality({**existing, "reference_check": check}, later)
    assert merged["reference_check"] == check
    assert worker.merge_quality(existing, later)["reference_check"]["gap"] == 0.5
    assert worker.parse_checksums("abc  a.gguf\n\nbad line\ndef  b.gguf\n") == {
        "a.gguf": "abc",
        "b.gguf": "def",
    }
