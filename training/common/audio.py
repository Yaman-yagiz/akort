"""Audio preprocessing and feature cache (Section 11.3).

Resample to 16 kHz mono, optional VAD/trim, feature cache generation.
The cache is versioned in MinIO's `cache` bucket and is not recomputed on
every run. Cache key = dataset content_hash + preprocessing config hash.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from common.reporter import DATA_DIR, WORKSPACE, s3_client

TARGET_SAMPLE_RATE = 16000


def preprocessing_cache_key(content_hash: str, preprocessing: dict[str, Any]) -> str:
    canonical = json.dumps(preprocessing, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode()).hexdigest()[:16]
    return f"audio-features/{content_hash}/{digest}"


def load_and_resample(path: Path, *, target_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Load an audio file as 16 kHz mono float32."""
    import librosa
    import soundfile as sf

    data, sample_rate = sf.read(str(path), always_2d=True, dtype="float32")
    mono = data.mean(axis=1)
    if sample_rate != target_sr:
        mono = librosa.resample(mono, orig_sr=sample_rate, target_sr=target_sr)
    return mono.astype(np.float32)


def trim_silence(waveform: np.ndarray, *, top_db: int = 30) -> np.ndarray:
    import librosa

    trimmed, _ = librosa.effects.trim(waveform, top_db=top_db)
    return trimmed if trimmed.size else waveform


class FeatureCache:
    """Feature cache versioned in MinIO's `cache` bucket."""

    def __init__(self, cache_key: str, local_root: Path | None = None) -> None:
        self.cache_key = cache_key
        self.bucket = os.environ.get("S3_BUCKET_CACHE", "cache")
        # The path must DERIVE from WORKSPACE, not be fixed. The `local-process`
        # provider runs on the host, where there is no `/workspace`; a fixed
        # path would fail with "Read-only file system: '/workspace'".
        # The same bug happened before with HF_HOME and was fixed there.
        self.local_root = local_root or (WORKSPACE / "cache" / "audio")
        self.local_root.mkdir(parents=True, exist_ok=True)
        self._client = s3_client()

    def _object_key(self, name: str) -> str:
        return f"{self.cache_key}/{name}.npy"

    def get(self, name: str) -> np.ndarray | None:
        local = self.local_root / f"{name}.npy"
        if local.exists():
            return np.load(local)
        try:
            self._client.download_file(self.bucket, self._object_key(name), str(local))
        except Exception:
            return None
        return np.load(local) if local.exists() else None

    def put(self, name: str, array: np.ndarray) -> None:
        local = self.local_root / f"{name}.npy"
        local.parent.mkdir(parents=True, exist_ok=True)
        np.save(local, array)
        with contextlib.suppress(Exception):
            self._client.upload_file(str(local), self.bucket, self._object_key(name))


def audio_path_for(relative: str) -> Path:
    from common.data import media_path

    return media_path(relative, DATA_DIR)


def safe_name(relative: str) -> str:
    return hashlib.sha256(relative.encode()).hexdigest()[:32]
