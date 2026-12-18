"""Files kept between the exports of one GGUF series (a large model in parts).

A 27B model's full series does not fit on a workstation disk at once: the download
(55 GB), the BF16 reference (55 GB) and the finished files (~140 GB for eight types)
pile up. With `keep_series` the series is built in parts of one or two types. The
first part converts the model, computes the importance matrix and the reference
probabilities and keeps them here; the following parts reuse them and only quantize,
measure and upload their own types. `release_series` deletes the kept files at the
end of the last part.

The directory sits in the shared model cache (`HF_HOME`), next to the Hub cache, so
it outlives the job workspace. A cache that lives inside the job workspace (no shared
volume configured) cannot keep anything; the platform refuses `keep_series` there.

Everything here is keyed by the source model, the intermediate type and the file
prefix (the prefix is written into the GGUF metadata). A kept file is reused only
when it was made by the same llama.cpp build and, for the importance matrix and the
reference probabilities, from the same text with the same chunk settings; otherwise
it is rebuilt, so every file in a series comes from the same inputs.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from common.reporter import WORKSPACE

from export.common import human_size, log

SERIES_DIRNAME = "akort-gguf-series"
META_NAME = "series.json"
LOCK_NAME = ".lock"
LICENSE_DIRNAME = "license"
SCHEMA = 1


def series_root() -> Path | None:
    """`<HF_HOME>/akort-gguf-series`, or None when the model cache is job-local."""
    home = os.environ.get("HF_HOME")
    if not home:
        return None
    root = Path(home)
    with contextlib.suppress(ValueError):
        root.resolve().relative_to(WORKSPACE.resolve())
        return None
    return root / SERIES_DIRNAME


def series_key(base_model: dict[str, Any], reference_type: str, prefix: str) -> str:
    """Directory name: readable prefix plus a hash of what the kept files depend on."""
    source = str(base_model.get("hf_id") or base_model.get("local_path") or "")
    identity = json.dumps(
        {"source": source, "type": reference_type.upper(), "prefix": prefix}, sort_keys=True
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{reference_type.upper()}-{digest}"


def _same_text(kept: dict[str, Any] | None, staged: dict[str, Any], cfg: dict[str, Any]) -> bool:
    """Was the kept file made from the same text with the same chunk settings?"""
    if not kept or not staged.get("sha256"):
        return False
    return (
        kept.get("sha256") == staged.get("sha256")
        and int(kept.get("chunks") or 0) == int(cfg["chunks"])
        and int(kept.get("context") or 0) == int(cfg["context"])
    )


class Series:
    """One series directory, locked for the duration of an export."""

    def __init__(self, directory: Path, *, reference_type: str, prefix: str) -> None:
        self.dir = directory
        self.reference_type = reference_type.upper()
        self.prefix = prefix
        self.meta: dict[str, Any] = {}
        self._lock: Any = None

    # --- lifecycle -----------------------------------------------------------

    def open(self) -> Series:
        self.dir.mkdir(parents=True, exist_ok=True)
        lock = (self.dir / LOCK_NAME).open("a+")
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lock.close()
            raise RuntimeError(
                "Another export is using the kept files of this model; wait until it "
                "finishes and start this part again."
            ) from exc
        self._lock = lock
        meta_path = self.dir / META_NAME
        if meta_path.is_file():
            try:
                self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                log("The kept series record is unreadable; the kept files are rebuilt.")
                self.meta = {}
        if self.meta.get("schema") != SCHEMA:
            self.meta = {}
        log(f"Series directory: {self.dir}")
        return self

    def close(self) -> None:
        if self._lock is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(self._lock.fileno(), fcntl.LOCK_UN)
            self._lock.close()
            self._lock = None

    def release(self) -> None:
        """Last part: the kept files are deleted."""
        size = self.size_bytes()
        self.close()
        shutil.rmtree(self.dir, ignore_errors=True)
        log(f"Kept series files deleted ({human_size(size)} freed): {self.dir}")

    def size_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.dir.rglob("*") if p.is_file())

    def _save(self) -> None:
        self.meta["schema"] = SCHEMA
        self.meta["updated_at"] = int(time.time())
        tmp = self.dir / f"{META_NAME}.tmp"
        tmp.write_text(json.dumps(self.meta, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.dir / META_NAME)

    # --- reference -----------------------------------------------------------

    @property
    def reference_path(self) -> Path:
        return self.dir / f"{self.prefix}-{self.reference_type}.gguf"

    def reference_ready(self, llama_cpp_commit: str) -> bool:
        """Can the kept reference be reused? A different llama.cpp build rebuilds everything."""
        kept = self.meta.get("reference") or {}
        if not kept:
            return False
        if kept.get("llama_cpp_commit") != llama_cpp_commit:
            log(
                f"llama.cpp changed since the kept files were made "
                f"({kept.get('llama_cpp_commit')} -> {llama_cpp_commit}); they are rebuilt so "
                "every file in the series comes from the same converter."
            )
            return False
        path = self.reference_path
        if not path.is_file() or path.stat().st_size != int(kept.get("size_bytes") or -1):
            log("The kept reference is missing or incomplete; it is rebuilt.")
            return False
        return True

    def reset(self) -> None:
        """Drops every kept file before a fresh conversion."""
        for path in self.dir.iterdir():
            if path.name in {LOCK_NAME}:
                continue
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
        self.meta = {}

    def record_reference(
        self,
        *,
        source: dict[str, Any] | None,
        llama_cpp_commit: str,
        seconds: float,
    ) -> None:
        self.meta["source"] = source
        self.meta["reference"] = {
            "type": self.reference_type,
            "file": self.reference_path.name,
            "size_bytes": self.reference_path.stat().st_size,
            "llama_cpp_commit": llama_cpp_commit,
            "seconds": round(seconds, 1),
        }
        self._save()

    @property
    def source(self) -> dict[str, Any] | None:
        source = self.meta.get("source")
        return dict(source) if isinstance(source, dict) else None

    # --- license files -------------------------------------------------------

    def keep_license_files(self, paths: list[Path]) -> None:
        target = self.dir / LICENSE_DIRNAME
        target.mkdir(exist_ok=True)
        for path in paths:
            shutil.copy2(path, target / path.name)
        self.meta["license_files"] = [p.name for p in paths]
        self._save()

    def license_files(self) -> list[Path]:
        names = self.meta.get("license_files") or []
        return [self.dir / LICENSE_DIRNAME / name for name in names]

    # --- importance matrix ---------------------------------------------------

    @property
    def imatrix_path(self) -> Path:
        return self.dir / f"{self.prefix}.imatrix.gguf"

    def kept_imatrix(self, staged: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any] | None:
        """The summary of the kept importance matrix if it was made from this text."""
        kept = self.meta.get("imatrix")
        if not _same_text(kept, staged, cfg) or not self.imatrix_path.is_file():
            return None
        assert kept is not None
        return dict(kept["info"])

    def record_imatrix(self, info: dict[str, Any]) -> None:
        self.meta["imatrix"] = {
            "sha256": info.get("sha256"),
            "chunks": info.get("chunks"),
            "context": info.get("context"),
            "info": info,
        }
        self._save()

    # --- reference probabilities ---------------------------------------------

    @property
    def logits_path(self) -> Path:
        return self.dir / "reference-logits.bin"

    def kept_evaluation(
        self, staged: dict[str, Any], cfg: dict[str, Any]
    ) -> tuple[float | None, dict[str, Any]] | None:
        """(reference perplexity, evaluation summary) if the kept probabilities fit this text."""
        kept = self.meta.get("evaluation")
        if not _same_text(kept, staged, cfg) or not self.logits_path.is_file():
            return None
        assert kept is not None
        return kept.get("ppl"), dict(kept["info"])

    def record_evaluation(self, ppl: float | None, info: dict[str, Any]) -> None:
        self.meta["evaluation"] = {
            "sha256": info.get("sha256"),
            "chunks": info.get("chunks"),
            "context": info.get("context"),
            "ppl": ppl,
            "info": info,
        }
        self._save()


def open_series(spec: dict[str, Any], reference_type: str, prefix: str) -> Series:
    """Opens (and locks) the series directory of this model."""
    root = series_root()
    if root is None:
        raise RuntimeError(
            "Keeping files between exports needs the shared model cache "
            "(TRAINING_HF_CACHE_VOLUME); this job's model cache is inside its workspace."
        )
    key = series_key(spec.get("base_model") or {}, reference_type, prefix)
    return Series(root / key, reference_type=reference_type, prefix=prefix).open()
