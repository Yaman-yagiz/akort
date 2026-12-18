"""Tests for the dataset format validators (Section 6.3)."""

from __future__ import annotations

import json

from app.models.enums import DatasetFormat
from app.services.dataset_validation import validate_content


def jsonl(rows: list[dict]) -> bytes:
    return ("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n").encode()


def test_text_classification_accepts_valid_rows() -> None:
    content = jsonl(
        [{"text": "SSH brute force denemesi", "label": "brute_force"} for _ in range(3)]
        + [{"text": "normal istek", "label": "benign"}]
    )
    report = validate_content(content, DatasetFormat.TEXT_CLASSIFICATION)
    assert report.is_valid
    assert report.valid_row_count == 4
    assert report.stats["label_count"] == 2


def test_text_classification_reports_missing_label() -> None:
    content = jsonl([{"text": "merhaba dunya"}])
    report = validate_content(content, DatasetFormat.TEXT_CLASSIFICATION)
    assert not report.is_valid
    assert report.errors[0].code == "missing_label"


def test_text_classification_rejects_short_text() -> None:
    content = jsonl([{"text": "ab", "label": "x"}])
    report = validate_content(content, DatasetFormat.TEXT_CLASSIFICATION)
    assert report.errors[0].code == "text_too_short"


def test_severe_imbalance_produces_warning() -> None:
    rows = [{"text": f"zararsiz kayit {i}", "label": "benign"} for i in range(200)]
    rows.append({"text": "tek saldiri kaydi", "label": "attack"})
    report = validate_content(jsonl(rows), DatasetFormat.TEXT_CLASSIFICATION)
    codes = {w["code"] for w in report.warnings}
    assert "severe_class_imbalance" in codes


def test_invalid_json_line_is_reported() -> None:
    content = b'{"text": "gecerli", "label": "a"}\nBOZUK SATIR\n'
    report = validate_content(content, DatasetFormat.TEXT_CLASSIFICATION)
    assert any(error.code == "invalid_json" for error in report.errors)


def test_instruction_format_requires_output() -> None:
    report = validate_content(
        jsonl([{"instruction": "ozetle", "input": None}]), DatasetFormat.INSTRUCTION
    )
    assert report.errors[0].code == "missing_output"


def test_instruction_format_valid() -> None:
    report = validate_content(
        jsonl([{"instruction": "ozetle", "input": "metin", "output": "ozet"}]),
        DatasetFormat.INSTRUCTION,
    )
    assert report.is_valid
    assert report.stats["with_input_ratio"] == 1.0


def test_messages_role_order_must_start_with_user() -> None:
    report = validate_content(
        jsonl([{"messages": [{"role": "assistant", "content": "cevap"}]}]),
        DatasetFormat.MESSAGES,
    )
    assert report.errors[0].code == "must_start_with_user"


def test_messages_must_end_with_assistant() -> None:
    report = validate_content(
        jsonl([{"messages": [{"role": "user", "content": "soru"}]}]),
        DatasetFormat.MESSAGES,
    )
    assert report.errors[0].code == "must_end_with_assistant"


def test_messages_rejects_consecutive_same_role() -> None:
    report = validate_content(
        jsonl(
            [
                {
                    "messages": [
                        {"role": "user", "content": "a"},
                        {"role": "user", "content": "b"},
                        {"role": "assistant", "content": "c"},
                    ]
                }
            ]
        ),
        DatasetFormat.MESSAGES,
    )
    assert report.errors[0].code == "consecutive_same_role"


def test_messages_system_must_be_first() -> None:
    report = validate_content(
        jsonl(
            [
                {
                    "messages": [
                        {"role": "user", "content": "a"},
                        {"role": "system", "content": "s"},
                        {"role": "assistant", "content": "c"},
                    ]
                }
            ]
        ),
        DatasetFormat.MESSAGES,
    )
    assert report.errors[0].code == "system_not_first"


def test_sharegpt_maps_roles() -> None:
    report = validate_content(
        jsonl(
            [
                {
                    "conversations": [
                        {"from": "human", "value": "soru"},
                        {"from": "gpt", "value": "cevap"},
                    ]
                }
            ]
        ),
        DatasetFormat.SHAREGPT,
    )
    assert report.is_valid
    assert report.rows[0]["messages"][0]["role"] == "user"
    assert report.rows[0]["messages"][1]["role"] == "assistant"


def test_embedding_warns_without_negatives() -> None:
    report = validate_content(
        jsonl([{"anchor": "a metni", "positive": "b metni", "negative": None}]),
        DatasetFormat.EMBEDDING_TRIPLET,
    )
    assert report.is_valid
    assert {w["code"] for w in report.warnings} == {"no_hard_negatives"}


def test_asr_manifest_validation() -> None:
    report = validate_content(
        jsonl(
            [
                {
                    "audio_path": "clips/a.wav",
                    "text": "merhaba dunya",
                    "duration": 2.5,
                    "sample_rate": 16000,
                    "language": "tr",
                    "speaker_id": "spk1",
                }
            ]
        ),
        DatasetFormat.ASR_MANIFEST,
    )
    assert report.is_valid
    assert report.stats["total_duration_seconds"] == 2.5
    assert report.stats["speaker_count"] == 1


def test_asr_manifest_rejects_absolute_path() -> None:
    report = validate_content(
        jsonl(
            [
                {
                    "audio_path": "/etc/passwd",
                    "text": "x",
                    "duration": 1.0,
                    "sample_rate": 16000,
                    "language": "tr",
                }
            ]
        ),
        DatasetFormat.ASR_MANIFEST,
    )
    assert report.errors[0].code == "unsafe_audio_path"


def test_audio_classification_validation() -> None:
    report = validate_content(
        jsonl(
            [
                {"audio_path": "a.wav", "label": "alarm", "duration": 1.2},
                {"audio_path": "b.wav", "label": "sessiz", "duration": 2.4},
            ]
        ),
        DatasetFormat.AUDIO_CLASSIFICATION,
    )
    assert report.is_valid
    assert report.stats["label_count"] == 2
