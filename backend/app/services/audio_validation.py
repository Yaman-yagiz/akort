"""Audio manifest validation (Section 6.3 / 11.2).

This validates the STRUCTURE of the manifest. Analysis of the audio files
themselves (duration histogram, sample rate distribution, broken files, silence
ratio) is done in `app.services.audio_analysis`, on the CPU worker.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from app.models.enums import DatasetFormat
from app.services.dataset_validation import (
    ValidationReport,
    _length_stats,
)

MAX_DURATION_SECONDS = 3600.0


def validate_asr_manifest(rows: list[dict[str, Any]]) -> ValidationReport:
    """JSONL: {"audio_path", "text", "duration", "speaker_id"?, "sample_rate", "language"}"""
    report = ValidationReport(format=str(DatasetFormat.ASR_MANIFEST))
    durations: list[float] = []
    text_lengths: list[int] = []
    sample_rates: Counter[int] = Counter()
    languages: Counter[str] = Counter()
    speakers: Counter[str] = Counter()
    seen_paths: set[str] = set()
    valid: list[dict[str, Any]] = []

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        audio_path = row.get("audio_path")
        text = row.get("text")
        duration = row.get("duration")
        sample_rate = row.get("sample_rate")
        language = row.get("language")
        speaker_id = row.get("speaker_id")

        if not isinstance(audio_path, str) or not audio_path.strip():
            report.add_error(line, "missing_audio_path", "'audio_path' must not be empty.")
            continue
        if audio_path.startswith("/") or ".." in audio_path:
            report.add_error(
                line,
                "unsafe_audio_path",
                "'audio_path' must be a path relative to the dataset root.",
            )
            continue
        if audio_path in seen_paths:
            report.add_error(
                line, "duplicate_audio_path", "The same audio file appears more than once."
            )
            continue
        if not isinstance(text, str) or not text.strip():
            report.add_error(line, "missing_text", "'text' must not be empty.")
            continue
        if not isinstance(duration, int | float) or not (
            0 < float(duration) <= MAX_DURATION_SECONDS
        ):
            report.add_error(
                line, "invalid_duration", "'duration' must be between 0 and 3600 seconds."
            )
            continue
        if not isinstance(sample_rate, int) or sample_rate <= 0:
            report.add_error(
                line, "invalid_sample_rate", "'sample_rate' must be a positive integer."
            )
            continue
        if not isinstance(language, str) or not language.strip():
            report.add_error(line, "missing_language", "'language' is required (e.g. 'tr').")
            continue
        if speaker_id is not None and not isinstance(speaker_id, str):
            report.add_error(line, "invalid_speaker_id", "'speaker_id' must be a string or null.")
            continue

        seen_paths.add(audio_path)
        durations.append(float(duration))
        text_lengths.append(len(text.strip()))
        sample_rates[int(sample_rate)] += 1
        languages[language.strip()] += 1
        if speaker_id:
            speakers[speaker_id] += 1
        valid.append(
            {
                "audio_path": audio_path,
                "text": text.strip(),
                "duration": float(duration),
                "sample_rate": int(sample_rate),
                "language": language.strip(),
                "speaker_id": speaker_id,
                "__line__": line,
            }
        )

    report.valid_row_count = len(valid)
    report.rows = valid
    total_seconds = sum(durations)
    report.stats = {
        "total_duration_seconds": round(total_seconds, 2),
        "total_duration_hours": round(total_seconds / 3600, 3),
        "duration": _length_stats([int(d * 1000) for d in durations]),
        "duration_seconds_histogram": _duration_histogram(durations),
        "sample_rate_distribution": dict(sample_rates.most_common()),
        "language_distribution": dict(languages.most_common()),
        "speaker_count": len(speakers),
        "speaker_distribution": dict(speakers.most_common(50)),
        "text_length": _length_stats(text_lengths),
        "chars_per_second": _chars_per_second_outliers(valid),
    }

    if len(sample_rates) > 1:
        report.warnings.append(
            {
                "code": "mixed_sample_rates",
                "message": "Sample rates differ; preprocessing will resample to 16 kHz.",
                "rates": dict(sample_rates),
            }
        )
    if total_seconds < 600 and valid:
        report.warnings.append(
            {
                "code": "small_corpus",
                "message": (
                    "Total duration is under 10 minutes; this may be too little for ASR "
                    "fine-tuning."
                ),
            }
        )
    return report


def _duration_histogram(durations: list[float]) -> list[dict[str, Any]]:
    if not durations:
        return []
    edges = [0, 1, 2, 3, 5, 8, 12, 20, 30, 60, 1e9]
    labels = ["0-1", "1-2", "2-3", "3-5", "5-8", "8-12", "12-20", "20-30", "30-60", "60+"]
    counts = [0] * (len(edges) - 1)
    for value in durations:
        for i in range(len(edges) - 1):
            if edges[i] <= value < edges[i + 1]:
                counts[i] += 1
                break
    return [{"bucket": labels[i], "count": counts[i]} for i in range(len(labels))]


def _chars_per_second_outliers(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Text length / duration ratio outlier detection (Section 11.2)."""
    ratios = [len(r["text"]) / r["duration"] for r in rows if r.get("duration", 0) > 0]
    if not ratios:
        return {}
    ordered = sorted(ratios)
    median = ordered[len(ordered) // 2]
    low_cut, high_cut = median * 0.33, median * 3.0
    outliers = [
        {"audio_path": r["audio_path"], "ratio": round(len(r["text"]) / r["duration"], 2)}
        for r in rows
        if r.get("duration", 0) > 0 and not (low_cut <= len(r["text"]) / r["duration"] <= high_cut)
    ]
    return {
        "median": round(median, 2),
        "outlier_count": len(outliers),
        "outliers": outliers[:50],
    }


def validate_audio_classification(rows: list[dict[str, Any]]) -> ValidationReport:
    """JSONL: {"audio_path": str, "label": str, "duration": float}"""
    report = ValidationReport(format=str(DatasetFormat.AUDIO_CLASSIFICATION))
    durations: list[float] = []
    labels: Counter[str] = Counter()
    seen_paths: set[str] = set()
    valid: list[dict[str, Any]] = []

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        audio_path = row.get("audio_path")
        label = row.get("label")
        duration = row.get("duration")
        if not isinstance(audio_path, str) or not audio_path.strip():
            report.add_error(line, "missing_audio_path", "'audio_path' must not be empty.")
            continue
        if audio_path.startswith("/") or ".." in audio_path:
            report.add_error(line, "unsafe_audio_path", "A relative path is expected.")
            continue
        if audio_path in seen_paths:
            report.add_error(
                line, "duplicate_audio_path", "The same audio file appears more than once."
            )
            continue
        if label is None or not isinstance(label, str | int):
            report.add_error(line, "missing_label", "'label' is required.")
            continue
        if not isinstance(duration, int | float) or not (
            0 < float(duration) <= MAX_DURATION_SECONDS
        ):
            report.add_error(line, "invalid_duration", "'duration' is not valid.")
            continue
        seen_paths.add(audio_path)
        durations.append(float(duration))
        labels[str(label)] += 1
        valid.append(
            {
                "audio_path": audio_path,
                "label": str(label),
                "duration": float(duration),
                "__line__": line,
            }
        )

    report.valid_row_count = len(valid)
    report.rows = valid
    total = max(1, len(valid))
    report.stats = {
        "total_duration_seconds": round(sum(durations), 2),
        "label_count": len(labels),
        "label_distribution": dict(labels.most_common()),
        "label_ratio": {k: round(v / total, 4) for k, v in labels.most_common()},
        "duration_seconds_histogram": _duration_histogram(durations),
    }
    if len(labels) < 2:
        report.warnings.append({"code": "single_class", "message": "There is only one class."})
    return report


AUDIO_VALIDATORS = {
    DatasetFormat.ASR_MANIFEST: validate_asr_manifest,
    DatasetFormat.AUDIO_CLASSIFICATION: validate_audio_classification,
}
