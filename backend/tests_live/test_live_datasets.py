"""Dataset area: live end-to-end tests.

Scope: each of the 13 formats (creation, upload, validation, statistics,
split, leakage), single and multipart upload, negative cases (broken JSONL,
missing field, wrong encoding, empty file, very large field), versioning,
privacy class, datasheet, card, download link, archiving, audit
log, role and project membership checks, and performance.

Each test produces its own data (small synthetic JSONL; large files in a temporary
directory). Demo files are read from `scripts/demo_data`.

Running:
    cd backend && .venv/bin/python -m pytest tests_live/test_live_datasets.py -q

Performance numbers are appended to the JSON file named by the `AKORT_QA_METRICS`
environment variable, if it is set.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import random
import statistics
import time
import urllib.parse
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests_live.conftest import Api, add_member, wait_until

DEMO = Path(__file__).resolve().parents[2] / "scripts" / "demo_data"
TERMINAL_VERSION = {"ready", "invalid"}
VALIDATION_TIMEOUT = float(os.environ.get("AKORT_QA_VALIDATION_TIMEOUT", "600"))

# Format -> (task type, modality). Same mapping as FORMAT_OPTIONS in the UI.
FORMAT_TASK: dict[str, tuple[str, str]] = {
    "text-classification": ("text-classification", "text"),
    "token-classification": ("token-classification", "text"),
    "instruction": ("llm-sft", "text"),
    "messages": ("llm-sft", "text"),
    "sharegpt": ("llm-sft", "text"),
    "preference": ("llm-preference", "text"),
    "raw-text": ("llm-pretrain", "text"),
    "embedding-triplet": ("embedding", "text"),
    "rerank-pair": ("reranking", "text"),
    "asr-manifest": ("asr", "audio"),
    "audio-classification": ("audio-classification", "audio"),
    "image-classification": ("image-classification", "image"),
    "tabular": ("tabular-classification", "tabular"),
}

# Format -> (demo file, asset directory, asset field)
DEMO_FILES: dict[str, tuple[str, str | None, str | None]] = {
    "text-classification": ("cyber_logs_classification.jsonl", None, None),
    "token-classification": ("security_ner.jsonl", None, None),
    "instruction": ("cyber_sft_instruction.jsonl", None, None),
    "messages": ("soc_triage_messages.jsonl", None, None),
    "sharegpt": ("incident_response_sharegpt.jsonl", None, None),
    "preference": ("soc_preference.jsonl", None, None),
    "raw-text": ("security_corpus_raw_text.jsonl", None, None),
    "embedding-triplet": ("cyber_embedding_triplets.jsonl", None, None),
    "rerank-pair": ("security_kb_rerank.jsonl", None, None),
    "asr-manifest": ("security_asr_manifest.jsonl", "audio", "audio_path"),
    "audio-classification": ("security_alert_audio.jsonl", "audio", "audio_path"),
    "image-classification": ("ui_screenshots.jsonl", "screenshots", "image_path"),
    "tabular": ("network_flows_tabular.jsonl", None, None),
}

# Statistics key the validator must produce for each format.
STAT_KEYS: dict[str, tuple[str, ...]] = {
    "text-classification": ("label_distribution", "char_length"),
    "token-classification": ("tag_distribution", "scheme", "entity_count"),
    "instruction": ("char_length", "with_input_ratio"),
    "messages": ("char_length", "turns"),
    "sharegpt": ("char_length", "turns"),
    "preference": ("chosen_length", "rejected_length", "mean_length_gap"),
    "raw-text": ("total_characters", "approx_tokens"),
    "embedding-triplet": ("char_length", "with_negative_ratio"),
    "rerank-pair": ("unique_queries", "positive_ratio"),
    "asr-manifest": ("total_duration_seconds", "sample_rate_distribution", "speaker_count"),
    "audio-classification": ("label_distribution", "total_duration_seconds"),
    "image-classification": ("label_distribution", "label_count"),
    "tabular": ("feature_count", "numeric_features", "label_distribution"),
}


# --- Helpers ------------------------------------------------------------


def short() -> str:
    return uuid.uuid4().hex[:6]


def jsonl(rows: list[dict[str, Any]]) -> bytes:
    return ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode("utf-8")


def make_dataset(
    api: Api,
    project_id: str,
    fmt: str,
    *,
    name: str | None = None,
    classification: str = "internal",
    **extra: Any,
) -> dict[str, Any]:
    task_type, modality = FORMAT_TASK[fmt]
    payload = {
        "project_id": project_id,
        "name": name or f"qa-{fmt}-{short()}",
        "task_type": task_type,
        "modality": modality,
        "dataset_format": fmt,
        "classification": classification,
        "license": "CC-BY-4.0",
        **extra,
    }
    return api.ok(api.post("/v1/datasets", json=payload), 201)


def upload(
    api: Api, version_id: str, content: bytes, filename: str = "data.jsonl", role: str = "raw"
) -> httpx.Response:
    return api.post(
        f"/v1/dataset-versions/{version_id}/files",
        files={"file": (filename, content, "application/octet-stream")},
        data={"role": role},
    )


def upload_ok(
    api: Api, version_id: str, content: bytes, filename: str = "data.jsonl", role: str = "raw"
) -> dict[str, Any]:
    return api.ok(upload(api, version_id, content, filename, role), 201)


def wait_version(api: Api, version_id: str, timeout: float = VALIDATION_TIMEOUT) -> dict[str, Any]:
    def probe() -> dict[str, Any] | None:
        body = api.ok(api.get(f"/v1/dataset-versions/{version_id}"))
        return body if body["status"] in TERMINAL_VERSION else None

    return wait_until(probe, timeout=timeout, interval=1.0, what=f"version {version_id}")


def validate(
    api: Api,
    version_id: str,
    *,
    split_config: dict[str, Any] | None = None,
    leakage_threshold: float | None = None,
    timeout: float = VALIDATION_TIMEOUT,
) -> dict[str, Any]:
    body: dict[str, Any] = {}
    if split_config is not None:
        body["split_config"] = split_config
    if leakage_threshold is not None:
        body["leakage_threshold"] = leakage_threshold
    started = api.ok(api.post(f"/v1/dataset-versions/{version_id}/validate", json=body))
    assert started["status"] == "validating"
    return wait_version(api, version_id, timeout=timeout)


def dataset_with_rows(
    api: Api,
    project_id: str,
    fmt: str,
    rows: list[dict[str, Any]],
    *,
    split_config: dict[str, Any] | None = None,
    filename: str = "data.jsonl",
    **extra: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Creates a dataset, uploads rows, validates; returns (dataset, version)."""
    dataset = make_dataset(api, project_id, fmt, **extra)
    version_id = dataset["latest_version"]["id"]
    upload_ok(api, version_id, jsonl(rows), filename)
    return dataset, validate(api, version_id, split_config=split_config)


def download(api: Api, version_id: str, file_id: str) -> bytes:
    info = api.ok(api.get(f"/v1/dataset-versions/{version_id}/files/{file_id}/download-url"))
    response = httpx.get(info["url"], timeout=120)
    assert response.status_code == 200, response.text[:300]
    return response.content


def manifest_of(api: Api, version: dict[str, Any]) -> list[dict[str, Any]]:
    manifest = next(f for f in version["files"] if f["role"] == "manifest")
    raw = download(api, version["id"], manifest["id"])
    return [json.loads(line) for line in raw.decode("utf-8").split("\n") if line.strip()]


def audit_items(admin: Api, **params: Any) -> list[dict[str, Any]]:
    body = admin.ok(admin.get("/v1/audit-logs", params={"limit": 100, **params}))
    return body["items"]


def row_key(row: dict[str, Any]) -> str:
    """Same key as the platform's `dataset_split.row_key`."""
    payload = {k: v for k, v in row.items() if not k.startswith("__")}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def record_metric(name: str, value: Any) -> None:
    """Records performance numbers for the report (if the environment variable is set)."""
    target = os.environ.get("AKORT_QA_METRICS")
    print(f"[metric] {name} = {value}")
    if not target:
        return
    path = Path(target)
    data: dict[str, Any] = {}
    if path.exists():
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            data = {}
    data[name] = value
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


# Word generator for distinguishable texts that do not resemble each other.
_SYLLABLES = [
    "ka", "le", "mi", "to", "ru", "sa", "ne", "po", "di", "fa", "gu", "he", "ji", "ko",
    "lu", "ma", "no", "pe", "qi", "ri", "se", "ta", "ve", "ya", "zo", "bi", "ce", "du",
]  # fmt: skip


def words(rng: random.Random, count: int) -> str:
    return " ".join(
        "".join(rng.choice(_SYLLABLES) for _ in range(rng.randint(2, 4))) for _ in range(count)
    )


def synthetic_row(fmt: str, index: int, rng: random.Random) -> dict[str, Any]:
    """A valid row for each format, clearly different from one another."""
    tag = f"k{index:05d}"
    if fmt == "text-classification":
        return {"text": f"{tag} {words(rng, 14)}", "label": "a" if index % 2 else "b"}
    if fmt == "token-classification":
        tokens = [tag, *words(rng, 7).split()]
        return {"tokens": tokens, "tags": ["B-ID"] + ["O"] * (len(tokens) - 1)}
    if fmt == "instruction":
        return {"instruction": f"{tag} {words(rng, 8)}", "input": None, "output": words(rng, 12)}
    if fmt == "messages":
        return {
            "messages": [
                {"role": "user", "content": f"{tag} {words(rng, 8)}"},
                {"role": "assistant", "content": words(rng, 12)},
            ]
        }
    if fmt == "sharegpt":
        return {
            "conversations": [
                {"from": "human", "value": f"{tag} {words(rng, 8)}"},
                {"from": "gpt", "value": words(rng, 12)},
            ]
        }
    if fmt == "preference":
        return {
            "prompt": f"{tag} {words(rng, 8)}",
            "chosen": words(rng, 10 + index % 3),
            "rejected": words(rng, 10 + (index + 1) % 3),
        }
    if fmt == "raw-text":
        return {"text": f"{tag} {words(rng, 30)}"}
    if fmt == "embedding-triplet":
        return {
            "anchor": f"{tag} {words(rng, 8)}",
            "positive": words(rng, 10),
            "negative": words(rng, 10),
        }
    if fmt == "rerank-pair":
        return {
            "query": f"{tag} {words(rng, 6)}",
            "document": words(rng, 14),
            "label": float(index % 2),
        }
    if fmt == "asr-manifest":
        return {
            "audio_path": f"{tag}.wav",
            "text": f"{tag} {words(rng, 8)}",
            "duration": 2.0 + (index % 5),
            "sample_rate": 16000,
            "language": "tr",
            "speaker_id": f"spk{index % 4}",
        }
    if fmt == "audio-classification":
        return {"audio_path": f"{tag}.wav", "label": "a" if index % 2 else "b", "duration": 2.5}
    if fmt == "image-classification":
        return {"image_path": f"{tag}.png", "label": "a" if index % 2 else "b"}
    if fmt == "tabular":
        return {
            "f_num": index * 1.5,
            "f_cat": rng.choice(["x", "y", "z"]),
            "f_id": tag,
            "label": "a" if index % 2 else "b",
        }
    raise AssertionError(fmt)


ASSET_FIELD = {
    "asr-manifest": "audio_path",
    "audio-classification": "audio_path",
    "image-classification": "image_path",
}


def upload_assets_for(api: Api, version_id: str, fmt: str, rows: list[dict[str, Any]]) -> None:
    """Uploads the asset files the manifest rows ask for (with fake content)."""
    field = ASSET_FIELD.get(fmt)
    if field is None:
        return
    for name in sorted({str(r[field]) for r in rows}):
        upload_ok(api, version_id, b"QA-fake-asset", name, role="asset")


# --- Fixtures ------------------------------------------------------------


@pytest.fixture(scope="module")
def project(
    qa_project: Callable[..., dict[str, Any]], researcher: Api, viewer: Api
) -> dict[str, Any]:
    """The researcher's project; the viewer is added as a MEMBER (for read tests)."""
    created = qa_project("datasets")
    researcher.ok(
        researcher.post(f"/v1/projects/{created['id']}/members", json={"email": viewer.email}),
        (200, 201),
    )
    return created


@pytest.fixture(scope="module")
def foreign_project(admin: Api) -> dict[str, Any]:
    """The admin's project: the researcher and the viewer are NOT MEMBERS."""
    return admin.ok(
        admin.post(
            "/v1/projects",
            json={
                "name": f"QA live datasets-foreign {short()}",
                "description": "Uyelik reddi testi (canli).",
                "domain": "general",
            },
        ),
        201,
    )


@pytest.fixture(scope="module")
def foreign_dataset(admin: Api, foreign_project: dict[str, Any]) -> dict[str, Any]:
    rng = random.Random(7)
    rows = [synthetic_row("text-classification", i, rng) for i in range(20)]
    dataset, version = dataset_with_rows(
        admin, foreign_project["id"], "text-classification", rows, name=f"gizli-{short()}"
    )
    assert version["status"] == "ready"
    return {**dataset, "version": version}


@pytest.fixture(scope="module")
def ready_tc(researcher: Api, project: dict[str, Any]) -> dict[str, Any]:
    """A small, ready text classification dataset (for read tests)."""
    rng = random.Random(11)
    rows = [synthetic_row("text-classification", i, rng) for i in range(40)]
    dataset, version = dataset_with_rows(researcher, project["id"], "text-classification", rows)
    assert version["status"] == "ready", version["validation_errors_json"]
    return {**dataset, "version": version, "rows": rows}


# --- 1. Each of the 13 formats ------------------------------------------------


@pytest.mark.parametrize("fmt", list(DEMO_FILES))
def test_demo_format_end_to_end(researcher: Api, project: dict[str, Any], fmt: str) -> None:
    """Demo file + media files (if any) -> ready version and consistent statistics."""
    filename, asset_dir, asset_field = DEMO_FILES[fmt]
    content = (DEMO / filename).read_bytes()
    lines = [json.loads(line) for line in content.decode("utf-8").split("\n") if line.strip()]

    dataset = make_dataset(researcher, project["id"], fmt)
    assert dataset["dataset_format"] == fmt
    assert dataset["version_count"] == 1
    version_id = dataset["latest_version"]["id"]
    assert dataset["latest_version"]["status"] == "uploading"

    data_file = upload_ok(researcher, version_id, content, filename)
    assert data_file["size_bytes"] == len(content)
    assert data_file["sha256"] == hashlib.sha256(content).hexdigest()

    if asset_dir:
        referenced = sorted({str(row[asset_field]) for row in lines})
        for name in referenced:
            upload_ok(researcher, version_id, (DEMO / asset_dir / name).read_bytes(), name, "asset")

    started = time.perf_counter()
    version = validate(researcher, version_id)
    record_metric(f"format_{fmt}_validation_seconds", round(time.perf_counter() - started, 2))
    assert version["status"] == "ready", version["validation_errors_json"][:5]
    assert version["row_count"] == len(lines)
    assert version["is_immutable"] is True
    assert len(version["content_hash"]) == 64
    assert len(version["split_hash"]) == 64

    stats = version["stats_json"]
    assert stats["format"] == fmt
    assert stats["row_count"] == len(lines)
    for key in STAT_KEYS[fmt]:
        assert key in stats["aggregate"], f"{fmt}: no '{key}' statistic"
    if "label_distribution" in stats["aggregate"]:
        assert sum(stats["aggregate"]["label_distribution"].values()) == len(lines)

    split = stats["split"]
    assert sum(split["counts"].values()) == len(lines)
    assert split["source"] == "deterministic"
    assert split["counts"]["train"] > split["counts"]["test"] > 0

    roles = Counter(f["role"] for f in version["files"])
    assert roles["manifest"] == 1
    raw = next(f for f in version["files"] if f["role"] == "raw")
    assert raw["row_count"] == len(lines)
    manifest = manifest_of(researcher, version)
    assert len(manifest) == len(lines)
    assert Counter(m["split"] for m in manifest) == Counter(split["counts"]) - Counter()

    if asset_dir:
        assert stats["assets"]["checked"] is True
        assert stats["assets"]["missing_count"] == 0
        assert stats["asset_count"] == len({str(row[asset_field]) for row in lines})
        assert roles["asset"] == stats["asset_count"]

    # The leakage scan runs and is reported for every format.
    assert stats["leakage"]["method"] in {"minhash-lsh", "exact-jaccard"}

    # Preview and card
    started = time.perf_counter()
    preview = researcher.ok(researcher.get(f"/v1/dataset-versions/{version_id}/preview?limit=5"))
    record_metric(f"format_{fmt}_preview_ms", round((time.perf_counter() - started) * 1000, 1))
    assert preview["format"] == fmt
    assert len(preview["rows"]) == 5
    assert preview["total"] == len(lines)
    card = researcher.ok(researcher.get(f"/v1/datasets/{dataset['id']}/card"))
    assert card["generated_markdown"].strip()


@pytest.mark.parametrize(
    "fmt",
    [
        "text-classification",
        "instruction",
        "messages",
        "sharegpt",
        "raw-text",
        "embedding-triplet",
        "asr-manifest",
        "audio-classification",
        "preference",
        "rerank-pair",
        "token-classification",
        "tabular",
        "image-classification",
    ],
)
def test_leakage_detects_train_test_duplicates(
    researcher: Api, project: dict[str, Any], fmt: str
) -> None:
    """The same rows are put into the train and test files ON PURPOSE; the scan must catch them.

    Also, for completely different rows the internal duplicate counter must be zero.
    """
    rng = random.Random(hash(fmt) & 0xFFFF)
    train_rows = [synthetic_row(fmt, i, rng) for i in range(30)]
    leaked = [dict(r) for r in train_rows[:5]]
    fresh = [synthetic_row(fmt, 100 + i, rng) for i in range(5)]
    # In media formats the same path is in two split files: the same sample on both sides.
    test_rows = leaked + fresh

    dataset = make_dataset(researcher, project["id"], fmt)
    version_id = dataset["latest_version"]["id"]
    upload_ok(researcher, version_id, jsonl(train_rows), "train.jsonl", "train")
    upload_ok(researcher, version_id, jsonl(test_rows), "test.jsonl", "test")
    upload_assets_for(researcher, version_id, fmt, train_rows + test_rows)
    version = validate(researcher, version_id)
    assert version["status"] == "ready", version["validation_errors_json"][:3]

    stats = version["stats_json"]
    assert stats["split"]["source"] == "explicit_files"
    assert stats["split"]["counts"] == {"train": 30, "validation": 0, "test": 10}
    leakage = stats["leakage"]
    assert leakage["leaked_eval_count"] >= 5, leakage
    assert leakage["pair_count"] >= 5
    assert any(w["code"] == "split_leakage" for w in stats["warnings"])
    # 30 + 10 rows contain 5 deliberate duplicates; anything more is a false alarm.
    assert stats["duplicates"]["exact_duplicate_count"] == 5, stats["duplicates"]


def test_leakage_near_duplicates_and_threshold(researcher: Api, project: dict[str, Any]) -> None:
    """Case and punctuation differences are normalized; a near duplicate is caught."""
    rng = random.Random(5)
    train_rows = [synthetic_row("text-classification", i, rng) for i in range(40)]
    near = []
    for row in train_rows[:4]:
        text = row["text"].upper().replace(" ", " , ", 2) + " !!"
        near.append({"text": text, "label": row["label"]})
    other = [synthetic_row("text-classification", 500 + i, rng) for i in range(6)]

    dataset = make_dataset(researcher, project["id"], "text-classification")
    version_id = dataset["latest_version"]["id"]
    upload_ok(researcher, version_id, jsonl(train_rows), "train.jsonl", "train")
    upload_ok(researcher, version_id, jsonl(near + other), "validation.jsonl", "validation")
    version = validate(researcher, version_id, leakage_threshold=0.9)
    leakage = version["stats_json"]["leakage"]
    assert leakage["threshold"] == 0.9
    assert leakage["leaked_eval_count"] == 4, leakage
    assert all(p["eval_split"] == "validation" for p in leakage["pairs"])
    assert all(p["similarity"] >= 0.9 for p in leakage["pairs"])


def test_class_distribution_and_stratified_split(researcher: Api, project: dict[str, Any]) -> None:
    """A known distribution is reported exactly; a stratified split keeps the class ratio."""
    rng = random.Random(3)
    rows = []
    for i in range(100):
        row = synthetic_row("text-classification", i, rng)
        row["label"] = "saldiri" if i < 10 else "normal"
        rows.append(row)
    rng.shuffle(rows)
    _, version = dataset_with_rows(
        researcher,
        project["id"],
        "text-classification",
        rows,
        split_config={
            "train_ratio": 0.8,
            "validation_ratio": 0.1,
            "test_ratio": 0.1,
            "seed": 42,
            "stratify_by": "label",
        },
    )
    aggregate = version["stats_json"]["aggregate"]
    assert aggregate["label_distribution"] == {"normal": 90, "saldiri": 10}
    assert aggregate["label_ratio"] == {"normal": 0.9, "saldiri": 0.1}
    assert aggregate["label_count"] == 2

    per_split: dict[str, Counter[str]] = {}
    for split in ("train", "validation", "test"):
        preview = researcher.ok(
            researcher.get(
                f"/v1/dataset-versions/{version['id']}/preview",
                params={"limit": 200, "split": split},
            )
        )
        assert all(r["split"] == split for r in preview["rows"])
        per_split[split] = Counter(r["data"]["label"] for r in preview["rows"])
    assert per_split["train"] == Counter({"normal": 72, "saldiri": 8})
    assert per_split["validation"] == Counter({"normal": 9, "saldiri": 1})
    assert per_split["test"] == Counter({"normal": 9, "saldiri": 1})


def test_split_is_deterministic_and_seed_sensitive(
    researcher: Api, project: dict[str, Any]
) -> None:
    rng = random.Random(9)
    rows = [synthetic_row("instruction", i, rng) for i in range(60)]
    _, first = dataset_with_rows(researcher, project["id"], "instruction", rows)
    shuffled = rows[:]
    random.Random(1).shuffle(shuffled)
    _, second = dataset_with_rows(researcher, project["id"], "instruction", shuffled)
    _, other_seed = dataset_with_rows(
        researcher,
        project["id"],
        "instruction",
        rows,
        split_config={"train_ratio": 0.8, "validation_ratio": 0.1, "test_ratio": 0.1, "seed": 7},
    )
    # Even if the row order changes, same content + same seed => same hashes.
    assert first["content_hash"] == second["content_hash"]
    assert first["split_hash"] == second["split_hash"]
    assert other_seed["content_hash"] == first["content_hash"]
    assert other_seed["split_hash"] != first["split_hash"]


SPLIT_BASE = {"train_ratio": 0.8, "validation_ratio": 0.1, "test_ratio": 0.1, "seed": 42}


def test_group_by_speaker_keeps_groups_together(researcher: Api, project: dict[str, Any]) -> None:
    """Documented usage: `group_by=speaker_id` for ASR (which the UI also sends)."""
    rng = random.Random(4)
    rows = []
    for i in range(30):
        row = synthetic_row("asr-manifest", i, rng)
        row["speaker_id"] = "yelda" if i % 2 else "murat"
        rows.append(row)
    dataset = make_dataset(researcher, project["id"], "asr-manifest")
    version_id = dataset["latest_version"]["id"]
    upload_ok(researcher, version_id, jsonl(rows))
    upload_assets_for(researcher, version_id, "asr-manifest", rows)
    grouped = validate(
        researcher, version_id, split_config={**SPLIT_BASE, "group_by": "speaker_id"}
    )
    assert grouped["status"] == "ready", grouped["validation_errors_json"]
    by_line = {m["line"]: m["split"] for m in manifest_of(researcher, grouped)}
    groups: dict[str, set[str]] = {}
    for line_no, row in enumerate(rows, start=1):
        groups.setdefault(row["speaker_id"], set()).add(by_line[line_no])
    assert all(len(splits) == 1 for splits in groups.values()), groups
    # Two groups cannot cover three splits: at least one requested split stays empty -> warning.
    warnings = {w["code"] for w in grouped["stats_json"]["warnings"]}
    assert "empty_split" in warnings


@pytest.mark.parametrize("option", ["group_by", "stratify_by"])
def test_unknown_split_field_is_explicit_error(
    researcher: Api, project: dict[str, Any], option: str
) -> None:
    """A field missing from the data: an explicit error instead of a silently wrong split."""
    rng = random.Random(6)
    rows = [synthetic_row("text-classification", i, rng) for i in range(12)]
    _, bad = dataset_with_rows(
        researcher,
        project["id"],
        "text-classification",
        rows,
        split_config={**SPLIT_BASE, option: "yok_alan"},
    )
    assert bad["status"] == "invalid"
    assert bad["validation_errors_json"][0]["code"] == "split_config_invalid"
    assert "yok_alan" in bad["validation_errors_json"][0]["message"]


@pytest.mark.parametrize("fmt", ["text-classification", "instruction", "messages"])
def test_group_by_metadata_field(researcher: Api, project: dict[str, Any], fmt: str) -> None:
    """The group field for preventing leakage (source document, user) EXISTS in the data but
    the validator drops it while normalizing the row; the error says 'not found in data'."""
    rng = random.Random(4)
    rows = []
    for i in range(30):
        row = synthetic_row(fmt, i, rng)
        row["kaynak_belge"] = f"doc{i % 6}"
        rows.append(row)
    _, grouped = dataset_with_rows(
        researcher,
        project["id"],
        fmt,
        rows,
        split_config={**SPLIT_BASE, "group_by": "kaynak_belge"},
    )
    assert grouped["status"] == "ready", grouped["validation_errors_json"]


def test_split_request_validation(researcher: Api, project: dict[str, Any]) -> None:
    dataset = make_dataset(researcher, project["id"], "text-classification")
    version_id = dataset["latest_version"]["id"]
    # Without the file, validation is refused.
    no_files = researcher.post(f"/v1/dataset-versions/{version_id}/validate", json={})
    assert no_files.status_code == 422 and no_files.json()["code"] == "no_files"

    upload_ok(researcher, version_id, jsonl([{"text": "merhaba dunya", "label": "a"}]))
    bad_sum = researcher.post(
        f"/v1/dataset-versions/{version_id}/validate",
        json={"split_config": {"train_ratio": 0.7, "validation_ratio": 0.1, "test_ratio": 0.1}},
    )
    assert bad_sum.status_code == 422
    bad_threshold = researcher.post(
        f"/v1/dataset-versions/{version_id}/validate", json={"leakage_threshold": 0.3}
    )
    assert bad_threshold.status_code == 422
    unknown_key = researcher.post(
        f"/v1/dataset-versions/{version_id}/validate",
        json={"split_config": {"train_ratio": 1.0, "validation_ratio": 0, "test_ratio": 0, "x": 1}},
    )
    assert unknown_key.status_code == 422


# --- Negative cases -------------------------------------------------------

NEGATIVE_CASES: list[tuple[str, dict[str, Any], str]] = [
    ("text-classification", {"text": "etiketsiz satir"}, "missing_label"),
    ("text-classification", {"text": "ab", "label": "a"}, "text_too_short"),
    ("token-classification", {"tokens": ["a", "b"], "tags": ["O"]}, "length_mismatch"),
    ("instruction", {"instruction": "yalniz soru"}, "missing_output"),
    (
        "messages",
        {"messages": [{"role": "user", "content": "soru"}]},
        "must_end_with_assistant",
    ),
    (
        "sharegpt",
        {"conversations": [{"from": "robot", "value": "x"}, {"from": "gpt", "value": "y"}]},
        "invalid_role",
    ),
    ("preference", {"prompt": "hangisi?", "chosen": "ayni", "rejected": "ayni"}, "identical_pair"),
    ("raw-text", {"text": "cok kisa"}, "text_too_short"),
    ("embedding-triplet", {"anchor": "a b c", "negative": "x"}, "missing_positive"),
    ("rerank-pair", {"query": "q", "document": "d", "label": 2}, "label_out_of_range"),
    (
        "asr-manifest",
        {
            "audio_path": "/etc/passwd",
            "text": "t",
            "duration": 1,
            "sample_rate": 16000,
            "language": "tr",
        },
        "unsafe_audio_path",
    ),
    (
        "audio-classification",
        {"audio_path": "a.wav", "label": "x", "duration": 0},
        "invalid_duration",
    ),
    ("image-classification", {"image_path": "../disari.png", "label": "x"}, "unsafe_image_path"),
    ("tabular", {"f1": 1.0, "f2": "x"}, "missing_label"),
]


@pytest.mark.parametrize(("fmt", "bad_row", "code"), NEGATIVE_CASES)
def test_missing_required_fields_reported_with_line(
    researcher: Api, project: dict[str, Any], fmt: str, bad_row: dict[str, Any], code: str
) -> None:
    """One broken row among valid rows: version invalid, row number correct."""
    rng = random.Random(21)
    good = [synthetic_row(fmt, i, rng) for i in range(6)]
    rows = [*good[:3], bad_row, *good[3:]]
    dataset = make_dataset(researcher, project["id"], fmt)
    version_id = dataset["latest_version"]["id"]
    upload_ok(researcher, version_id, jsonl(rows))
    upload_assets_for(researcher, version_id, fmt, good)
    version = validate(researcher, version_id)
    assert version["status"] == "invalid"
    errors = version["validation_errors_json"]
    assert errors, "the error list of an invalid version is empty"
    first = errors[0]
    assert first["code"] == code, errors
    assert first["line"] == 4
    assert first["message"]


def test_broken_jsonl_and_non_object_lines(researcher: Api, project: dict[str, Any]) -> None:
    good = jsonl([{"text": f"satir numara {i}", "label": "a"} for i in range(3)])
    content = (
        good
        + b'{"text": "kapanmamis", "label": "a"\n'
        + b"[1, 2, 3]\nnull\n\n"
        + b'{"text": "ok ok", "label": "b"}\n'
    )
    dataset = make_dataset(researcher, project["id"], "text-classification")
    version_id = dataset["latest_version"]["id"]
    upload_ok(researcher, version_id, content)
    version = validate(researcher, version_id)
    assert version["status"] == "invalid"
    by_line = {e["line"]: e["code"] for e in version["validation_errors_json"]}
    assert by_line == {4: "invalid_json", 5: "not_an_object", 6: "not_an_object"}
    report = version["stats_json"]["files"][0]
    assert report["row_count"] == 7  # 4 valid + 3 broken (the empty line is not counted)
    assert report["valid_row_count"] == 4


def test_error_list_is_capped_and_flagged(researcher: Api, project: dict[str, Any]) -> None:
    rows = [{"text": f"etiketsiz {i}"} for i in range(150)]
    dataset = make_dataset(researcher, project["id"], "text-classification")
    version_id = dataset["latest_version"]["id"]
    upload_ok(researcher, version_id, jsonl(rows))
    version = validate(researcher, version_id)
    assert version["status"] == "invalid"
    report = version["stats_json"]["files"][0]
    assert report["truncated_errors"] is True
    assert len(version["validation_errors_json"]) == 100


def test_utf8_bom_is_explained(researcher: Api, project: dict[str, Any]) -> None:
    """Windows tools write a BOM; at least the reason must be stated."""
    content = b"\xef\xbb\xbf" + jsonl([{"text": "bom ile baslar", "label": "a"}] * 2)
    dataset = make_dataset(researcher, project["id"], "text-classification")
    version_id = dataset["latest_version"]["id"]
    upload_ok(researcher, version_id, content)
    version = validate(researcher, version_id)
    if version["status"] == "invalid":
        error = version["validation_errors_json"][0]
        assert error["line"] == 1
        assert "BOM" in error["message"]


def test_wrong_encoding_is_rejected(researcher: Api, project: dict[str, Any]) -> None:
    """cp1254 (Windows Turkish) file: if validation passes, training dies on UnicodeDecodeError."""
    rows = [{"text": f"Şüpheli giriş denemesi ığü {i}", "label": "saldırı"} for i in range(6)]
    content = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows).encode("cp1254")
    dataset = make_dataset(researcher, project["id"], "text-classification")
    version_id = dataset["latest_version"]["id"]
    upload_ok(researcher, version_id, content)
    version = validate(researcher, version_id)
    assert version["status"] == "invalid", version["stats_json"]["aggregate"]
    assert "encoding" in json.dumps(version["validation_errors_json"]).lower() or any(
        e["code"] in {"invalid_encoding", "not_utf8"} for e in version["validation_errors_json"]
    )


def test_empty_file_gives_explicit_error(researcher: Api, project: dict[str, Any]) -> None:
    dataset = make_dataset(researcher, project["id"], "text-classification")
    version_id = dataset["latest_version"]["id"]
    empty = upload_ok(researcher, version_id, b"", "bos.jsonl")
    assert empty["size_bytes"] == 0
    version = validate(researcher, version_id)
    assert version["status"] == "invalid"
    assert version["validation_errors_json"], "the user cannot see the reason"


def test_empty_file_is_invalid(researcher: Api, project: dict[str, Any]) -> None:
    """An empty file must at least not be 'ready' (valid behaviour)."""
    dataset = make_dataset(researcher, project["id"], "text-classification")
    version_id = dataset["latest_version"]["id"]
    upload_ok(researcher, version_id, b"\n\n  \n", "bosluk.jsonl")
    version = validate(researcher, version_id)
    assert version["status"] == "invalid"
    assert version["row_count"] == 0


def test_very_large_field(researcher: Api, project: dict[str, Any]) -> None:
    """A single 2 MB field: validation finishes in reasonable time, no data is lost."""
    rng = random.Random(8)
    rows = [synthetic_row("raw-text", i, rng) for i in range(20)]
    huge = "buyuk alan " + ("veri " * 400_000)
    rows.append({"text": huge})
    dataset = make_dataset(researcher, project["id"], "raw-text")
    version_id = dataset["latest_version"]["id"]
    upload_ok(researcher, version_id, jsonl(rows))
    started = time.monotonic()
    version = validate(researcher, version_id, timeout=300)
    elapsed = time.monotonic() - started
    record_metric("large_field_2mb_validation_seconds", round(elapsed, 2))
    assert version["status"] == "ready"
    assert version["stats_json"]["aggregate"]["char_length"]["max"] == len(huge.strip())
    preview = researcher.get(f"/v1/dataset-versions/{version_id}/preview", params={"limit": 50})
    record_metric("large_field_preview_bytes", len(preview.content))


def test_deeply_nested_json_does_not_hang_version(researcher: Api, project: dict[str, Any]) -> None:
    depth = 100_000
    nested = "[" * depth + "]" * depth
    content = (
        jsonl([{"text": "normal satir bir", "label": "a"}])
        + ('{"text": "ic ice", "label": "b", "meta": ' + nested + "}\n").encode()
    )
    dataset = make_dataset(researcher, project["id"], "text-classification")
    version_id = dataset["latest_version"]["id"]
    upload_ok(researcher, version_id, content)
    researcher.ok(researcher.post(f"/v1/dataset-versions/{version_id}/validate", json={}))
    try:
        version = wait_version(researcher, version_id, timeout=90)
    except AssertionError:
        stuck = researcher.ok(researcher.get(f"/v1/dataset-versions/{version_id}"))
        # No recovery path either: revalidation is only for 'invalid'.
        retry = researcher.post(f"/v1/dataset-versions/{version_id}/revalidate")
        pytest.fail(f"version stuck in '{stuck['status']}'; revalidate -> {retry.status_code}")
    assert version["status"] == "invalid"


def test_reupload_same_filename_after_invalid(researcher: Api, project: dict[str, Any]) -> None:
    """Fixing an invalid file and uploading it under the same name is the natural fix path."""
    dataset = make_dataset(researcher, project["id"], "text-classification")
    version_id = dataset["latest_version"]["id"]
    upload_ok(researcher, version_id, jsonl([{"text": "etiketsiz satir"}]), "veri.jsonl")
    assert validate(researcher, version_id)["status"] == "invalid"
    fixed = [{"text": f"duzeltilmis satir {i}", "label": "a" if i % 2 else "b"} for i in range(10)]
    upload_ok(researcher, version_id, jsonl(fixed), "veri.jsonl")
    version = researcher.ok(researcher.post(f"/v1/dataset-versions/{version_id}/revalidate"))
    version = wait_version(researcher, version_id)
    assert version["status"] == "ready"
    assert version["row_count"] == 10, (
        f"{version['row_count']} rows; file count {len(version['files'])}"
    )


def test_reserved_manifest_filename(researcher: Api, project: dict[str, Any]) -> None:
    rows = [{"text": f"ozel ad satiri {i}", "label": "a" if i % 2 else "b"} for i in range(10)]
    content = jsonl(rows)
    dataset = make_dataset(researcher, project["id"], "text-classification")
    version_id = dataset["latest_version"]["id"]
    response = upload(researcher, version_id, content, "_splits.jsonl")
    if response.status_code in (409, 422):
        return  # reserved name refused: correct behaviour
    version = validate(researcher, version_id)
    raw = next(f for f in version["files"] if f["role"] == "raw")
    assert download(researcher, version_id, raw["id"]) == content


def test_non_jsonl_filename_is_flagged(researcher: Api, project: dict[str, Any]) -> None:
    """The UI accepts '.json'; `training/common/data.py` skips this file."""
    rows = [{"text": f"json uzantili {i}", "label": "a" if i % 2 else "b"} for i in range(10)]
    dataset = make_dataset(researcher, project["id"], "text-classification")
    version_id = dataset["latest_version"]["id"]
    response = upload(researcher, version_id, jsonl(rows), "veri.json")
    if response.status_code in (409, 422):
        return
    version = validate(researcher, version_id)
    flagged = version["status"] == "invalid" or any(
        "jsonl" in json.dumps(w) for w in version["stats_json"].get("warnings", [])
    )
    assert flagged, "a version that training will see as 0 rows is 'ready' and has no warning"


def test_corrupt_audio_asset_is_detected(researcher: Api, project: dict[str, Any]) -> None:
    rows = [
        {
            "audio_path": f"kirik_{i}.wav",
            "text": f"bozuk ses dosyasi {i}",
            "duration": 2.0,
            "sample_rate": 16000,
            "language": "tr",
        }
        for i in range(6)
    ]
    dataset = make_dataset(researcher, project["id"], "asr-manifest")
    version_id = dataset["latest_version"]["id"]
    upload_ok(researcher, version_id, jsonl(rows))
    upload_assets_for(researcher, version_id, "asr-manifest", rows)  # plain text, not WAV
    version = validate(researcher, version_id)

    def analysed() -> dict[str, Any] | None:
        body = researcher.ok(researcher.get(f"/v1/dataset-versions/{version_id}"))
        return body if "audio_analysis" in body["stats_json"] else None

    try:
        version = wait_until(analysed, timeout=60, interval=3, what="audio analysis")
    except AssertionError:
        pytest.fail(f"status={version['status']}; 6 broken WAVs were never noticed")
    assert version["stats_json"]["audio_analysis"]["broken_count"] == 6


def test_missing_asset_is_an_error(researcher: Api, project: dict[str, Any]) -> None:
    rng = random.Random(2)
    rows = [synthetic_row("image-classification", i, rng) for i in range(6)]
    dataset = make_dataset(researcher, project["id"], "image-classification")
    version_id = dataset["latest_version"]["id"]
    upload_ok(researcher, version_id, jsonl(rows))
    upload_assets_for(researcher, version_id, "image-classification", rows[:4])
    upload_ok(researcher, version_id, b"fazla", "kimse_istemiyor.png", "asset")
    version = validate(researcher, version_id)
    assert version["status"] == "invalid"
    codes = [e["code"] for e in version["validation_errors_json"]]
    assert codes.count("asset_not_found") == 2
    assert version["stats_json"]["assets"]["unused_count"] == 1


# --- Upload: single step and multipart --------------------------------------


def _big_jsonl(rows: int, rng: random.Random, words_per_row: int = 40) -> bytes:
    """Classification rows with long text (for large-file tests)."""
    return jsonl(
        [
            {"text": f"k{i:06d} {words(rng, words_per_row)}", "label": "a" if i % 2 else "b"}
            for i in range(rows)
        ]
    )


def test_multipart_upload_roundtrip(researcher: Api, project: dict[str, Any]) -> None:
    """A ~11 MiB file is uploaded in two chunks (in reverse order); the content is bit-identical."""
    rng = random.Random(12)
    content = _big_jsonl(36_000, rng)
    assert len(content) > 10 * 1024 * 1024, len(content)
    first_size = 6 * 1024 * 1024
    chunks = [content[:first_size], content[first_size:]]
    dataset = make_dataset(researcher, project["id"], "text-classification")
    version_id = dataset["latest_version"]["id"]
    base = f"/v1/dataset-versions/{version_id}/uploads"
    upload_rec = researcher.ok(
        researcher.post(
            base,
            json={"filename": "buyuk.jsonl", "total_chunks": 2, "total_size_bytes": len(content)},
        ),
        201,
    )
    uid = upload_rec["id"]

    def put_chunk(index: int, data: bytes) -> httpx.Response:
        return researcher.client.put(
            f"{base}/{uid}/chunks/{index}", files={"file": ("buyuk.jsonl", data)}
        )

    early = researcher.post(f"{base}/{uid}/complete")
    assert early.status_code == 409 and early.json()["code"] == "chunks_missing"
    assert early.json()["detail"]["missing"] == [1, 2]

    assert put_chunk(2, chunks[1]).status_code == 200  # last chunk first
    out_of_range = put_chunk(3, b"x")
    assert out_of_range.status_code == 422
    assert out_of_range.json()["code"] == "invalid_chunk_index"
    assert put_chunk(1, chunks[0]).status_code == 200
    again = put_chunk(1, chunks[0])
    assert again.status_code == 409 and again.json()["code"] == "chunk_already_received"

    file_row = researcher.ok(researcher.post(f"{base}/{uid}/complete"))
    assert file_row["size_bytes"] == len(content)
    assert file_row["sha256"] == hashlib.sha256(content).hexdigest()
    after = put_chunk(2, chunks[1])
    assert after.status_code == 409 and after.json()["code"] == "upload_completed"

    assert download(researcher, version_id, file_row["id"]) == content
    version = validate(researcher, version_id)
    assert version["status"] == "ready"
    assert version["row_count"] == 36_000
    assert version["size_bytes"] == len(content)


def test_multipart_small_chunk_and_abort(researcher: Api, project: dict[str, Any]) -> None:
    dataset = make_dataset(researcher, project["id"], "text-classification")
    version_id = dataset["latest_version"]["id"]
    base = f"/v1/dataset-versions/{version_id}/uploads"
    rec = researcher.ok(
        researcher.post(base, json={"filename": "kucuk.jsonl", "total_chunks": 3}), 201
    )
    small = researcher.client.put(
        f"{base}/{rec['id']}/chunks/1", files={"file": ("k.jsonl", b"x" * 1024)}
    )
    assert small.status_code == 422
    assert small.json()["code"] == "chunk_too_small"
    assert small.json()["detail"]["min_bytes"] == 5 * 1024 * 1024

    aborted = researcher.ok(researcher.delete(f"{base}/{rec['id']}"))
    assert "cancelled" in aborted["message"]
    late = researcher.client.put(
        f"{base}/{rec['id']}/chunks/3", files={"file": ("k.jsonl", b"son")}
    )
    assert late.status_code == 409 and late.json()["code"] == "upload_aborted"

    bad_name = researcher.post(base, json={"filename": ".gizli", "total_chunks": 1})
    assert bad_name.status_code == 422 and bad_name.json()["code"] == "invalid_filename"
    traversal = researcher.post(base, json={"filename": "../../etc/x.jsonl", "total_chunks": 1})
    assert traversal.status_code == 422

    # total_chunks == 1: single-chunk path (MinIO multipart is not used).
    single = researcher.ok(
        researcher.post(base, json={"filename": "tek.jsonl", "total_chunks": 1}), 201
    )
    payload = jsonl(
        [{"text": "tek parca yukleme", "label": "a"}, {"text": "ikinci satir", "label": "b"}]
    )
    researcher.client.put(
        f"{base}/{single['id']}/chunks/1", files={"file": ("tek.jsonl", payload)}
    ).raise_for_status()
    done = researcher.ok(researcher.post(f"{base}/{single['id']}/complete"))
    assert done["sha256"] == hashlib.sha256(payload).hexdigest()


def test_multipart_parallel_chunks(researcher: Api, project: dict[str, Any]) -> None:
    """API clients send chunks in parallel; no chunk may be lost."""
    rng = random.Random(13)
    content = _big_jsonl(42_000, rng)
    part = 5 * 1024 * 1024
    chunks = [content[i : i + part] for i in range(0, len(content), part)]
    assert len(chunks) >= 3
    dataset = make_dataset(researcher, project["id"], "text-classification")
    version_id = dataset["latest_version"]["id"]
    base = f"/v1/dataset-versions/{version_id}/uploads"
    rec = researcher.ok(
        researcher.post(base, json={"filename": "paralel.jsonl", "total_chunks": len(chunks)}),
        201,
    )
    token = researcher.client.headers["Authorization"]

    def put(index: int) -> int:
        with httpx.Client(base_url=str(researcher.client.base_url), timeout=120) as client:
            response = client.put(
                f"{base}/{rec['id']}/chunks/{index + 1}",
                files={"file": ("p.jsonl", chunks[index])},
                headers={"Authorization": token},
            )
            return response.status_code

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        statuses = list(pool.map(put, range(len(chunks))))
    assert all(s == 200 for s in statuses), statuses
    complete = researcher.post(f"{base}/{rec['id']}/complete")
    assert complete.status_code == 200, complete.text[:300]
    assert complete.json()["sha256"] == hashlib.sha256(content).hexdigest()


def test_upload_rules_on_version_state(researcher: Api, ready_tc: dict[str, Any]) -> None:
    version_id = ready_tc["version"]["id"]
    late = upload(researcher, version_id, jsonl([{"text": "gec kalan", "label": "a"}]))
    assert late.status_code == 409 and late.json()["code"] == "version_immutable"
    revalidate = researcher.post(f"/v1/dataset-versions/{version_id}/revalidate")
    assert revalidate.status_code == 409 and revalidate.json()["code"] == "not_invalid"
    again = researcher.post(f"/v1/dataset-versions/{version_id}/validate", json={})
    assert again.status_code == 409


# --- 2. Versioning --------------------------------------------------------


def test_versioning_preserves_old_version(researcher: Api, project: dict[str, Any]) -> None:
    rng = random.Random(31)
    v1_rows = [synthetic_row("text-classification", i, rng) for i in range(40)]
    dataset, v1 = dataset_with_rows(researcher, project["id"], "text-classification", v1_rows)
    v1_raw = next(f for f in v1["files"] if f["role"] == "raw")
    v1_bytes = download(researcher, v1["id"], v1_raw["id"])

    new = researcher.ok(
        researcher.post(f"/v1/datasets/{dataset['id']}/versions", json={"notes": "v2: +5 satir"}),
        201,
    )
    assert new["version_no"] == 2 and new["status"] == "uploading"
    assert new["notes"] == "v2: +5 satir"
    detail_v2 = researcher.ok(researcher.get(f"/v1/dataset-versions/{new['id']}"))
    assert detail_v2["files"] == [], "the new version must not carry the previous files"

    changed = dict(v1_rows[0], text=v1_rows[0]["text"] + " degisti")
    v2_rows = [
        changed,
        *v1_rows[1:],
        *[synthetic_row("text-classification", 900 + i, rng) for i in range(5)],
    ]
    upload_ok(researcher, new["id"], jsonl(v2_rows))
    v2 = validate(researcher, new["id"])
    assert v2["status"] == "ready" and v2["row_count"] == 45

    # The old version is kept: status, hash and file exactly the same.
    v1_again = researcher.ok(researcher.get(f"/v1/dataset-versions/{v1['id']}"))
    assert v1_again["status"] == "ready"
    assert v1_again["content_hash"] == v1["content_hash"]
    assert v1_again["split_hash"] == v1["split_hash"]
    assert download(researcher, v1["id"], v1_raw["id"]) == v1_bytes
    assert v2["content_hash"] != v1["content_hash"]

    listing = researcher.ok(researcher.get(f"/v1/datasets/{dataset['id']}/versions"))
    assert [v["version_no"] for v in listing] == [2, 1]
    detail = researcher.ok(researcher.get(f"/v1/datasets/{dataset['id']}"))
    assert detail["version_count"] == 2
    assert detail["latest_version"]["id"] == v2["id"]

    # Version diff: the platform has no endpoint; computed from the manifest keys.
    keys_v1 = {m["key"]: m["split"] for m in manifest_of(researcher, v1)}
    keys_v2 = {m["key"]: m["split"] for m in manifest_of(researcher, v2)}
    added = set(keys_v2) - set(keys_v1)
    removed = set(keys_v1) - set(keys_v2)
    assert len(added) == 6 and len(removed) == 1
    # The same row falls into the SAME split in both versions (same seed): eval is comparable.
    common = set(keys_v1) & set(keys_v2)
    assert len(common) == 39
    assert all(keys_v1[k] == keys_v2[k] for k in common)


def test_version_create_split_config_is_used(researcher: Api, project: dict[str, Any]) -> None:
    rng = random.Random(41)
    rows = [synthetic_row("text-classification", i, rng) for i in range(30)]
    dataset, _ = dataset_with_rows(researcher, project["id"], "text-classification", rows)
    wanted = {"train_ratio": 0.5, "validation_ratio": 0.25, "test_ratio": 0.25, "seed": 7}
    new = researcher.ok(
        researcher.post(
            f"/v1/datasets/{dataset['id']}/versions",
            json={"notes": "ozel split", "split_config": wanted},
        ),
        201,
    )
    upload_ok(researcher, new["id"], jsonl(rows))
    version = validate(researcher, new["id"])  # the client does not resend the split
    config = version["stats_json"]["split"]["config"]
    assert config["seed"] == 7 and config["train_ratio"] == 0.5, config


# --- 3. Classification, datasheet, card, download, archive, audit ------------


def test_classification_change_audit_and_download_ttl(
    researcher: Api, admin: Api, ready_tc: dict[str, Any]
) -> None:
    dataset_id = ready_tc["id"]
    version = ready_tc["version"]
    raw = next(f for f in version["files"] if f["role"] == "raw")
    url_path = f"/v1/dataset-versions/{version['id']}/files/{raw['id']}/download-url"

    normal = researcher.ok(researcher.get(url_path))
    assert normal["expires_in"] == 3600
    query = urllib.parse.parse_qs(urllib.parse.urlparse(normal["url"]).query)
    assert query["X-Amz-Expires"] == ["3600"]

    updated = researcher.ok(
        researcher.patch(f"/v1/datasets/{dataset_id}", json={"classification": "restricted"})
    )
    assert updated["classification"] == "restricted"
    restricted = researcher.ok(researcher.get(url_path))
    assert restricted["expires_in"] == 300
    query = urllib.parse.parse_qs(urllib.parse.urlparse(restricted["url"]).query)
    assert query["X-Amz-Expires"] == ["300"]

    body = httpx.get(restricted["url"], timeout=60)
    assert body.status_code == 200
    assert hashlib.sha256(body.content).hexdigest() == raw["sha256"] == restricted["sha256"]
    assert "attachment" in body.headers.get("content-disposition", "")

    # Is the signature really verified: a tampered URL must be refused.
    tampered = restricted["url"].replace("X-Amz-Signature=", "X-Amz-Signature=00")
    assert httpx.get(tampered, timeout=30).status_code == 403

    changes = audit_items(admin, action="dataset.classification_change", object_id=dataset_id)
    assert changes and changes[0]["detail"] == {"from": "internal", "to": "restricted"}
    downloads = audit_items(admin, action="dataset.download_url", object_id=raw["id"])
    assert len(downloads) >= 2
    assert {d["detail"]["ttl_seconds"] for d in downloads} >= {300, 3600}

    researcher.ok(
        researcher.patch(f"/v1/datasets/{dataset_id}", json={"classification": "internal"})
    )
    # Setting the same value again is not a change; no new record is written.
    researcher.ok(
        researcher.patch(f"/v1/datasets/{dataset_id}", json={"classification": "internal"})
    )
    after = audit_items(admin, action="dataset.classification_change", object_id=dataset_id)
    assert len(after) == 2


def test_download_url_non_ascii_filename(researcher: Api, project: dict[str, Any]) -> None:
    rows = [{"text": f"turkce dosya adi {i}", "label": "a"} for i in range(3)]
    dataset = make_dataset(researcher, project["id"], "text-classification")
    version_id = dataset["latest_version"]["id"]
    content = jsonl(rows)
    file_row = upload_ok(researcher, version_id, content, "veri_şeması_ığü.jsonl")
    assert download(researcher, version_id, file_row["id"]) == content


def test_restricted_preview_is_audited(
    researcher: Api, admin: Api, project: dict[str, Any]
) -> None:
    rows = [{"text": f"kisitli icerik {i}", "label": "a" if i % 2 else "b"} for i in range(10)]
    dataset, version = dataset_with_rows(
        researcher, project["id"], "text-classification", rows, classification="restricted"
    )
    researcher.ok(researcher.get(f"/v1/dataset-versions/{version['id']}/preview"))
    entries = audit_items(admin, project_id=project["id"], user_id=researcher.user["id"])
    touched = [
        e
        for e in entries
        if e["object_id"] in {dataset["id"], version["id"]} and "preview" in e["action"]
    ]
    assert touched, "guide: on restricted data 'every access is audited'"


def test_datasheet_get_put_rules(researcher: Api, admin: Api, ready_tc: dict[str, Any]) -> None:
    dataset_id = ready_tc["id"]
    sheet = researcher.ok(researcher.get(f"/v1/datasets/{dataset_id}/datasheet"))
    assert len(sheet["questions"]) == 14
    required = [q["key"] for q in sheet["questions"] if q["required"]]
    assert len(required) == 10
    assert sheet["completeness"]["required"] == 10
    assert sheet["version_id"] == ready_tc["version"]["id"]
    assert sheet["measured"], "the measured half is empty"
    assert "labeling" in sheet

    path = f"/v1/datasets/{dataset_id}/datasheet"
    unknown = researcher.put(path, json={"answers": {"uydurma": {"answer": "x"}}})
    assert unknown.status_code == 422 and unknown.json()["code"] == "unknown_questionnaire_field"
    no_reason = researcher.put(path, json={"answers": {required[0]: {"not_applicable": True}}})
    assert no_reason.status_code == 422
    assert no_reason.json()["code"] == "not_applicable_requires_reason"
    too_long = researcher.put(path, json={"answers": {required[0]: {"answer": "x" * 4001}}})
    assert too_long.status_code == 422

    answers = {key: {"answer": f"QA cevabi: {key}"} for key in required[:-1]}
    answers[required[-1]] = {
        "answer": "Sentetik veri; riza soz konusu degil.",
        "not_applicable": True,
    }
    done = researcher.ok(researcher.put(path, json={"answers": answers}))
    assert done["completeness"]["complete"] is True
    assert done["completeness"]["answered"] == 10
    na = next(q for q in done["questions"] if q["key"] == required[-1])
    assert na["not_applicable"] is True

    removed = researcher.ok(researcher.put(path, json={"answers": {required[0]: None}}))
    assert removed["completeness"]["missing"] == [required[0]]

    logged = audit_items(admin, action="dataset.datasheet_update", object_id=dataset_id)
    assert logged and sorted(logged[-1]["detail"]["keys"])


def test_card_edit(researcher: Api, viewer: Api, ready_tc: dict[str, Any]) -> None:
    path = f"/v1/datasets/{ready_tc['id']}/card"
    card = researcher.ok(researcher.get(path))
    assert card["generated_markdown"].strip()
    edited = researcher.ok(researcher.put(path, json={"edited_markdown": "# QA karti\nElle."}))
    assert edited["edited_markdown"].startswith("# QA karti")
    assert researcher.ok(researcher.get(path))["generated_markdown"] == card["generated_markdown"]
    assert viewer.put(path, json={"edited_markdown": "x"}).status_code == 403


def test_archive_requires_delete_right_and_exact_name(
    researcher: Api, contributor: Api, admin: Api, project: dict[str, Any]
) -> None:
    """Archiving requires `dataset:delete`: maintainer and owner have it, contributor does not.

    The researcher who created the project is the owner (RBAC, 0037); formerly only the admin
    could archive, and the test expected the researcher to be refused."""
    rows = [{"text": f"arsivlenecek {i}", "label": "a"} for i in range(4)]
    dataset, _ = dataset_with_rows(researcher, project["id"], "text-classification", rows)
    path = f"/v1/datasets/{dataset['id']}/archive"

    add_member(researcher, project["id"], contributor)
    denied = contributor.post(path, json={"confirm_name": dataset["name"]})
    assert denied.status_code == 403
    wrong = researcher.post(path, json={"confirm_name": dataset["name"].upper()})
    assert wrong.status_code == 422 and wrong.json()["code"] == "confirmation_mismatch"
    ok = researcher.ok(
        researcher.post(path, json={"confirm_name": dataset["name"], "reason": "QA temizligi"})
    )
    assert "archived" in ok["message"]

    listing = researcher.ok(
        researcher.get("/v1/datasets", params={"project_id": project["id"], "limit": 200})
    )
    assert dataset["id"] not in {d["id"] for d in listing["items"]}
    logged = audit_items(admin, action="dataset.delete", object_id=dataset["id"])
    assert logged and logged[0]["detail"]["reason"] == "QA temizligi"


def test_archived_name_lock_is_explained(
    researcher: Api, admin: Api, project: dict[str, Any]
) -> None:
    """BUG-datasets-11 (fixed): the name of an archived dataset was INVISIBLY locked.

    Design decision: an archived dataset keeps its name (so references to archived
    records do not become ambiguous). The fix is that the lock is explained plainly:
    409 `dataset_name_taken`, `detail.archived=true` and the reason/solution in the message.
    """
    name = f"yeniden-{short()}"
    dataset = make_dataset(researcher, project["id"], "text-classification", name=name)
    admin.ok(admin.post(f"/v1/datasets/{dataset['id']}/archive", json={"confirm_name": name}))
    again = researcher.post(
        "/v1/datasets",
        json={
            "project_id": project["id"],
            "name": name,
            "task_type": "text-classification",
            "dataset_format": "text-classification",
        },
    )
    assert again.status_code == 409, again.text[:200]
    body = again.json()
    assert body["code"] == "dataset_name_taken"
    assert body["detail"]["archived"] is True
    assert "ARCHIVED" in body["message"].upper()


def test_archived_dataset_is_read_only(
    researcher: Api, admin: Api, project: dict[str, Any]
) -> None:
    dataset = make_dataset(researcher, project["id"], "text-classification")
    admin.ok(
        admin.post(f"/v1/datasets/{dataset['id']}/archive", json={"confirm_name": dataset["name"]})
    )
    late = upload(
        researcher,
        dataset["latest_version"]["id"],
        jsonl([{"text": "arsivden sonra", "label": "a"}]),
    )
    assert late.status_code in (404, 409), late.status_code


def test_rename_to_existing_name_is_conflict(researcher: Api, project: dict[str, Any]) -> None:
    first = make_dataset(researcher, project["id"], "text-classification")
    second = make_dataset(researcher, project["id"], "text-classification")
    response = researcher.patch(f"/v1/datasets/{second['id']}", json={"name": first["name"]})
    assert response.status_code == 409, f"{response.status_code}: {response.text[:200]}"


def test_duplicate_name_and_modality_rules(researcher: Api, project: dict[str, Any]) -> None:
    dataset = make_dataset(researcher, project["id"], "text-classification")
    dup = researcher.post(
        "/v1/datasets",
        json={
            "project_id": project["id"],
            "name": dataset["name"],
            "task_type": "text-classification",
            "dataset_format": "text-classification",
        },
    )
    assert dup.status_code == 409 and dup.json()["code"] == "dataset_name_taken"
    mismatch = researcher.post(
        "/v1/datasets",
        json={
            "project_id": project["id"],
            "name": f"x-{short()}",
            "modality": "audio",
            "task_type": "asr",
            "dataset_format": "instruction",
        },
    )
    assert mismatch.status_code == 422


def test_create_and_upload_are_audited(
    researcher: Api, admin: Api, project: dict[str, Any]
) -> None:
    dataset = make_dataset(
        researcher, project["id"], "text-classification", classification="confidential"
    )
    version_id = dataset["latest_version"]["id"]
    upload_ok(
        researcher, version_id, jsonl([{"text": "denetim satiri", "label": "a"}]), "denetim.jsonl"
    )
    created = audit_items(admin, action="dataset.create", object_id=dataset["id"])
    assert created and created[0]["detail"]["classification"] == "confidential"
    assert created[0]["actor_email"] == researcher.email
    uploaded = audit_items(admin, action="dataset.upload", object_id=version_id)
    assert uploaded and uploaded[0]["detail"]["filename"] == "denetim.jsonl"


# --- Preview ----------------------------------------------------------------


def test_preview_limit_and_split_filter(researcher: Api, ready_tc: dict[str, Any]) -> None:
    version = ready_tc["version"]
    path = f"/v1/dataset-versions/{version['id']}/preview"
    preview = researcher.ok(researcher.get(path, params={"limit": 7}))
    assert len(preview["rows"]) == 7 and preview["total"] == 40
    manifest = {m["line"]: m["split"] for m in manifest_of(researcher, version)}
    for split in ("train", "validation", "test"):
        rows = researcher.ok(researcher.get(path, params={"limit": 200, "split": split}))["rows"]
        assert len(rows) == version["stats_json"]["split"]["counts"][split]
        assert all(manifest[r["line"]] == split for r in rows)
    assert researcher.get(path, params={"split": "hepsi"}).status_code == 422
    assert researcher.get(path, params={"limit": 500}).status_code == 422


def test_preview_split_with_multiple_files(researcher: Api, project: dict[str, Any]) -> None:
    rng = random.Random(51)
    first = [synthetic_row("text-classification", i, rng) for i in range(30)]
    second = [synthetic_row("text-classification", 100 + i, rng) for i in range(30)]
    dataset = make_dataset(researcher, project["id"], "text-classification")
    version_id = dataset["latest_version"]["id"]
    upload_ok(researcher, version_id, jsonl(first), "bir.jsonl")
    upload_ok(researcher, version_id, jsonl(second), "iki.jsonl")
    version = validate(researcher, version_id)
    split_by_key = {m["key"]: m["split"] for m in manifest_of(researcher, version)}
    wrong = 0
    for split in ("train", "validation", "test"):
        rows = researcher.ok(
            researcher.get(
                f"/v1/dataset-versions/{version_id}/preview", params={"limit": 200, "split": split}
            )
        )["rows"]
        for row in rows:
            data = {"text": row["data"]["text"].strip(), "label": str(row["data"]["label"])}
            if split_by_key[row_key(data)] != split:
                wrong += 1
    assert wrong == 0, f"{wrong} rows are shown in the preview with the wrong split label"


def test_preview_is_fast_with_many_assets(researcher: Api, project: dict[str, Any]) -> None:
    """Preview of an image dataset must be fast regardless of the asset count."""
    rng = random.Random(61)
    rows = [synthetic_row("image-classification", i, rng) for i in range(120)]
    dataset = make_dataset(researcher, project["id"], "image-classification")
    version_id = dataset["latest_version"]["id"]
    upload_ok(researcher, version_id, jsonl(rows))
    upload_assets_for(researcher, version_id, "image-classification", rows)
    assert validate(researcher, version_id)["status"] == "ready"
    started = time.perf_counter()
    preview = researcher.ok(researcher.get(f"/v1/dataset-versions/{version_id}/preview"))
    elapsed = time.perf_counter() - started
    record_metric("preview_120_assets_seconds", round(elapsed, 2))
    assert preview["total"] == 120
    assert elapsed < 2.0, f"preview {elapsed:.1f} s (120 asset files)"


# --- 7. Role and project membership ------------------------------------------------


def test_viewer_cannot_write(
    viewer: Api, ready_tc: dict[str, Any], project: dict[str, Any]
) -> None:
    version_id = ready_tc["version"]["id"]
    dataset_id = ready_tc["id"]
    # Read: the viewer is a project member and must be able to see.
    assert viewer.get(f"/v1/datasets/{dataset_id}").status_code == 200
    assert viewer.get(f"/v1/dataset-versions/{version_id}/preview").status_code == 200
    assert viewer.get(f"/v1/datasets/{dataset_id}/datasheet").status_code == 200

    writes = [
        viewer.post(
            "/v1/datasets",
            json={
                "project_id": project["id"],
                "name": f"viewer-{short()}",
                "task_type": "text-classification",
                "dataset_format": "text-classification",
            },
        ),
        upload(viewer, version_id, jsonl([{"text": "gozlemci", "label": "a"}])),
        viewer.post(f"/v1/dataset-versions/{version_id}/uploads", json={"filename": "v.jsonl"}),
        viewer.post(f"/v1/dataset-versions/{version_id}/validate", json={}),
        viewer.post(f"/v1/dataset-versions/{version_id}/revalidate"),
        viewer.patch(f"/v1/datasets/{dataset_id}", json={"classification": "public"}),
        viewer.post(f"/v1/datasets/{dataset_id}/versions", json={}),
        viewer.put(f"/v1/datasets/{dataset_id}/datasheet", json={"answers": {}}),
        viewer.post(f"/v1/datasets/{dataset_id}/archive", json={"confirm_name": ready_tc["name"]}),
    ]
    assert [r.status_code for r in writes] == [403] * len(writes)


def test_non_member_is_denied(
    researcher: Api,
    viewer: Api,
    admin: Api,
    foreign_dataset: dict[str, Any],
    foreign_project: dict[str, Any],
    project: dict[str, Any],
) -> None:
    dataset_id = foreign_dataset["id"]
    version = foreign_dataset["version"]
    raw = next(f for f in version["files"] if f["role"] == "raw")
    for api in (researcher, viewer):
        reads = [
            api.get(f"/v1/datasets/{dataset_id}"),
            api.get(f"/v1/datasets/{dataset_id}/versions"),
            api.get(f"/v1/datasets/{dataset_id}/card"),
            api.get(f"/v1/datasets/{dataset_id}/datasheet"),
            api.get(f"/v1/dataset-versions/{version['id']}"),
            api.get(f"/v1/dataset-versions/{version['id']}/preview"),
            api.get(f"/v1/dataset-versions/{version['id']}/files/{raw['id']}/download-url"),
            api.get("/v1/datasets", params={"project_id": foreign_project["id"]}),
        ]
        assert [r.status_code for r in reads] == [403] * len(reads), api.email
    writes = [
        researcher.post(
            "/v1/datasets",
            json={
                "project_id": foreign_project["id"],
                "name": f"sizma-{short()}",
                "task_type": "text-classification",
                "dataset_format": "text-classification",
            },
        ),
        researcher.patch(f"/v1/datasets/{dataset_id}", json={"classification": "public"}),
        researcher.post(f"/v1/datasets/{dataset_id}/versions", json={}),
        researcher.put(f"/v1/datasets/{dataset_id}/datasheet", json={"answers": {}}),
        researcher.put(f"/v1/datasets/{dataset_id}/card", json={"edited_markdown": "x"}),
    ]
    assert [r.status_code for r in writes] == [403] * len(writes)
    denied = audit_items(
        admin,
        action="project.access_denied",
        project_id=foreign_project["id"],
        user_id=researcher.user["id"],
    )
    assert denied and denied[0]["result"] == "denied"
    # The researcher's own project is not affected.
    assert researcher.get("/v1/datasets", params={"project_id": project["id"]}).status_code == 200


def test_dataset_list_hides_other_projects(
    researcher: Api, viewer: Api, foreign_dataset: dict[str, Any]
) -> None:
    for api in (researcher, viewer):
        body = api.ok(
            api.get("/v1/datasets", params={"limit": 200, "search": foreign_dataset["name"]})
        )
        names = {d["name"] for d in body["items"]}
        assert foreign_dataset["name"] not in names, (
            f"{api.email} sees a dataset they are not a member of"
        )


# --- 8. Performance ------------------------------------------------------------


def _timed(call: Callable[[], httpx.Response], repeat: int = 5) -> tuple[float, httpx.Response]:
    durations = []
    response: httpx.Response | None = None
    for _ in range(repeat):
        started = time.perf_counter()
        response = call()
        durations.append(time.perf_counter() - started)
        assert response.status_code == 200, response.text[:300]
    assert response is not None
    return round(statistics.median(durations) * 1000, 1), response


@pytest.fixture(scope="module")
def big_dataset(
    researcher: Api, project: dict[str, Any], tmp_path_factory: pytest.TempPathFactory
) -> Iterator[dict[str, Any]]:
    """50,000-row JSONL is generated in a temp directory, uploaded in 8 MiB chunks like the UI."""
    path = tmp_path_factory.mktemp("perf") / "buyuk_50k.jsonl"
    rng = random.Random(99)
    with path.open("w", encoding="utf-8") as handle:
        for i in range(50_000):
            row = {
                "text": f"olay{i:06d} {words(rng, 28)}",
                "label": ["normal", "tarama", "kaba_kuvvet", "sizma"][i % 4],
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    content = path.read_bytes()
    record_metric("perf_50k_file_bytes", len(content))

    dataset = make_dataset(
        researcher, project["id"], "text-classification", name=f"perf-50k-{short()}"
    )
    version_id = dataset["latest_version"]["id"]
    chunk = 8 * 1024 * 1024
    parts = [content[i : i + chunk] for i in range(0, len(content), chunk)]
    started = time.perf_counter()
    base = f"/v1/dataset-versions/{version_id}/uploads"
    rec = researcher.ok(
        researcher.post(base, json={"filename": path.name, "total_chunks": len(parts)}), 201
    )
    for index, data in enumerate(parts, start=1):
        researcher.client.put(
            f"{base}/{rec['id']}/chunks/{index}", files={"file": (path.name, data)}
        ).raise_for_status()
    researcher.ok(researcher.post(f"{base}/{rec['id']}/complete"))
    upload_seconds = time.perf_counter() - started
    record_metric("perf_50k_upload_seconds", round(upload_seconds, 2))
    record_metric("perf_50k_chunks", len(parts))

    started = time.perf_counter()
    version = validate(
        researcher,
        version_id,
        split_config={
            "train_ratio": 0.8,
            "validation_ratio": 0.1,
            "test_ratio": 0.1,
            "seed": 42,
            "stratify_by": "label",
        },
    )
    record_metric("perf_50k_validation_seconds", round(time.perf_counter() - started, 2))
    yield {**dataset, "version": version}


def test_performance_50k(
    researcher: Api, project: dict[str, Any], big_dataset: dict[str, Any]
) -> None:
    version = big_dataset["version"]
    assert version["status"] == "ready"
    assert version["row_count"] == 50_000
    assert version["stats_json"]["aggregate"]["label_distribution"] == {
        "normal": 12_500,
        "tarama": 12_500,
        "kaba_kuvvet": 12_500,
        "sizma": 12_500,
    }

    ms, detail = _timed(lambda: researcher.get(f"/v1/dataset-versions/{version['id']}"))
    record_metric("perf_version_detail_ms", ms)
    record_metric("perf_version_detail_bytes", len(detail.content))
    ms, preview = _timed(
        lambda: researcher.get(
            f"/v1/dataset-versions/{version['id']}/preview", params={"limit": 20}
        )
    )
    record_metric("perf_preview_50k_ms", ms)
    ms, _ = _timed(
        lambda: researcher.get(
            f"/v1/dataset-versions/{version['id']}/preview", params={"limit": 20, "split": "test"}
        )
    )
    record_metric("perf_preview_50k_test_split_ms", ms)
    ms, listing = _timed(lambda: researcher.get("/v1/datasets", params={"limit": 50}))
    record_metric("perf_list_datasets_ms", ms)
    ms, _ = _timed(
        lambda: researcher.get("/v1/datasets", params={"project_id": project["id"], "limit": 50})
    )
    record_metric("perf_list_project_datasets_ms", ms)
    ms, _ = _timed(lambda: researcher.get(f"/v1/datasets/{big_dataset['id']}/versions"))
    record_metric("perf_list_versions_ms", ms)
    ms, _ = _timed(lambda: researcher.get(f"/v1/datasets/{big_dataset['id']}/datasheet"))
    record_metric("perf_datasheet_ms", ms)

    # Pagination is server-side: limit=1 gives one record, the total is separate.
    page = researcher.ok(
        researcher.get("/v1/datasets", params={"project_id": project["id"], "limit": 1})
    )
    assert len(page["items"]) == 1 and page["total"] > 1
    second = researcher.ok(
        researcher.get(
            "/v1/datasets", params={"project_id": project["id"], "limit": 1, "offset": 1}
        )
    )
    assert second["items"][0]["id"] != page["items"][0]["id"]
    assert researcher.get("/v1/datasets", params={"limit": 500}).status_code == 422
    assert listing.json()["limit"] == 50
    assert preview.json()["total"] == 50_000
