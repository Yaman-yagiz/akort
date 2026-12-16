"""Ses dosyalarinin gercek analizi (Bolum 11.2).

CPU worker'inda calisir. Manifest'te bildirilen sureler ile dosyalarin
gercek sureleri karsilastirilir; kirik/okunamayan dosyalar listelenir.
"""

from __future__ import annotations

import io
import uuid
from collections import Counter
from typing import Any

from sqlalchemy import select

from app.core.config import settings
from app.core.logging import get_logger
from app.db.session import session_scope
from app.models.dataset import Dataset, DatasetFile, DatasetVersion
from app.models.enums import DatasetFileRole, DatasetFormat
from app.services import storage
from app.services.dataset_validation import validate_content

log = get_logger(__name__)

MAX_FILES_TO_PROBE = 5000
SILENCE_RMS_THRESHOLD = 1e-3


def _soundfile_available() -> bool:
    try:
        import soundfile  # noqa: F401
    except (ImportError, OSError):
        # OSError: Python paketi var ama libsndfile yok. soundfile 0.12.1'in
        # aarch64 (DGX Spark) tekerlegi kutuphaneyi icermez; imaj kurmazsa
        # analiz cokuyordu.
        return False
    return True


def _load_audio(payload: bytes) -> tuple[Any, int] | None:
    import soundfile as sf

    try:
        data, sample_rate = sf.read(io.BytesIO(payload), always_2d=True)
    except Exception:
        return None
    return data, int(sample_rate)


async def record_failure(version_id: uuid.UUID, exc: BaseException) -> None:
    """Analiz dustuyse bu da kayda gecer: "olculmedi" ile "sorun yok" ayrilir."""
    async with session_scope() as session:
        version = (
            await session.execute(select(DatasetVersion).where(DatasetVersion.id == version_id))
        ).scalar_one_or_none()
        if version is None:
            return
        stats = dict(version.stats_json or {})
        stats["audio_analysis"] = {
            "measured": False,
            "reason": f"Analiz hatayla durdu: {type(exc).__name__}: {str(exc)[:200]}",
        }
        version.stats_json = stats


async def analyze_version(version_id: uuid.UUID) -> dict[str, Any]:
    """Manifest'i dogrular ve ses dosyalarini gercekten okuyarak analiz eder."""
    import numpy as np

    async with session_scope() as session:
        version = (
            await session.execute(select(DatasetVersion).where(DatasetVersion.id == version_id))
        ).scalar_one_or_none()
        if version is None:
            return {"status": "missing"}
        dataset = (
            await session.execute(select(Dataset).where(Dataset.id == version.dataset_id))
        ).scalar_one()
        files = list(
            (
                await session.execute(
                    select(DatasetFile)
                    .where(DatasetFile.dataset_version_id == version.id)
                    .order_by(DatasetFile.created_at, DatasetFile.id)
                )
            ).scalars()
        )

        if not _soundfile_available():
            # Okuyucu yokken her dosya "kirik" sayilirdi: olculmemis bir sey
            # olculmus gibi gosterilmez.
            stats = dict(version.stats_json or {})
            stats["audio_analysis"] = {
                "measured": False,
                "reason": "soundfile kutuphanesi kurulu degil; ses dosyalari okunamadi.",
            }
            version.stats_json = stats
            return {"status": "not_measured"}

        manifest_rows: list[dict[str, Any]] = []
        audio_files: dict[str, DatasetFile] = {}
        for file_row in files:
            if file_row.role == str(DatasetFileRole.MANIFEST):
                continue
            # Rol belirleyicidir, uzanti degil: medya `asset` rolunde yuklenir,
            # satir dosyasi ise `.json` gibi baska bir uzantiyla da gelebilir.
            if file_row.role == str(DatasetFileRole.ASSET):
                audio_files[file_row.filename] = file_row
            else:
                content = await storage.get_bytes(settings.s3_bucket_datasets, file_row.s3_key)
                report = validate_content(content, DatasetFormat(dataset.dataset_format))
                manifest_rows.extend(report.rows)

        durations: list[float] = []
        sample_rates: Counter[int] = Counter()
        channels: Counter[int] = Counter()
        broken: list[dict[str, Any]] = []
        silence_ratios: list[float] = []
        duration_mismatch: list[dict[str, Any]] = []
        probed = 0

        for row in manifest_rows[:MAX_FILES_TO_PROBE]:
            path = str(row.get("audio_path", ""))
            audio_file = audio_files.get(path) or audio_files.get(path.split("/")[-1])
            if audio_file is None:
                broken.append({"audio_path": path, "reason": "file_missing"})
                continue
            payload = await storage.get_bytes(settings.s3_bucket_datasets, audio_file.s3_key)
            loaded = _load_audio(payload)
            if loaded is None:
                broken.append({"audio_path": path, "reason": "unreadable"})
                continue
            data, sample_rate = loaded
            probed += 1
            duration = data.shape[0] / sample_rate if sample_rate else 0.0
            durations.append(duration)
            sample_rates[sample_rate] += 1
            channels[data.shape[1]] += 1

            declared = float(row.get("duration", 0) or 0)
            if declared and abs(declared - duration) > max(0.25, declared * 0.1):
                duration_mismatch.append(
                    {
                        "audio_path": path,
                        "declared": round(declared, 3),
                        "actual": round(duration, 3),
                    }
                )

            mono = data.mean(axis=1)
            frame = max(1, int(sample_rate * 0.02))
            frames = mono[: len(mono) // frame * frame].reshape(-1, frame)
            if frames.size:
                rms = np.sqrt((frames**2).mean(axis=1))
                silence_ratios.append(float((rms < SILENCE_RMS_THRESHOLD).mean()))

        stats = dict(version.stats_json or {})
        stats["audio_analysis"] = {
            "measured": True,
            "probed_files": probed,
            "manifest_rows": len(manifest_rows),
            "broken_files": broken[:100],
            "broken_count": len(broken),
            "sample_rate_distribution": dict(sample_rates),
            "channel_distribution": {str(k): v for k, v in channels.items()},
            "mono_ratio": round(channels.get(1, 0) / max(1, probed), 4),
            "actual_total_duration_seconds": round(sum(durations), 2),
            "actual_total_duration_hours": round(sum(durations) / 3600, 3),
            "mean_silence_ratio": (
                round(sum(silence_ratios) / len(silence_ratios), 4) if silence_ratios else 0.0
            ),
            "duration_mismatch": duration_mismatch[:100],
            "duration_mismatch_count": len(duration_mismatch),
        }

        # Analiz yeniden kosarsa ayni uyari ikinci kez eklenmez.
        warnings = [
            w
            for w in (stats.get("warnings") or [])
            if not (
                isinstance(w, dict) and w.get("code") in {"broken_audio_files", "duration_mismatch"}
            )
        ]
        if broken:
            examples = ", ".join(str(item["audio_path"]) for item in broken[:5])
            warnings.append(
                {
                    "code": "broken_audio_files",
                    "message": (
                        f"{len(broken)} ses dosyasi okunamadi veya eksik (or. {examples}). "
                        "Bu dosyalarla egitim duser; dosyalari duzeltip yeni versiyon olusturun."
                    ),
                    "broken_count": len(broken),
                }
            )
        if duration_mismatch:
            warnings.append(
                {
                    "code": "duration_mismatch",
                    "message": (
                        f"{len(duration_mismatch)} dosyada manifest suresi gercek "
                        "sureyle uyusmuyor."
                    ),
                }
            )
        if len(sample_rates) > 1 and not any(
            isinstance(w, dict) and w.get("code") == "mixed_sample_rates" for w in warnings
        ):
            warnings.append(
                {
                    "code": "mixed_sample_rates",
                    "message": "Farkli sample rate'ler var; on isleme 16 kHz'e resample edecek.",
                }
            )
        stats["warnings"] = warnings
        version.stats_json = stats

    log.info(
        "audio_analysis.completed",
        version_id=str(version_id),
        probed=probed,
        broken=len(broken),
    )
    return {"probed": probed, "broken": len(broken)}
