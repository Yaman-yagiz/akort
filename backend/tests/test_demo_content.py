"""The demo content: English, reproducible, and safe to re-seed on older installs.

The demo project is what a new install shows first (and what the README screenshots
are taken from), so its content is English and globally neutral. ONE dataset is
Turkish on purpose, to show multilingual support, and its name says so.

Installs seeded before the content (or a dataset name) changed keep what they were
seeded with: the seed finds demo rows by their current OR earlier names and never
creates a second copy or renames a row.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from .conftest import requires_docker

REPO = Path(__file__).resolve().parents[2]
DEMO = REPO / "scripts" / "demo_data"
FIXTURE = REPO / "training" / "fixtures" / "llm-sft-lora.jsonl"

WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

# Common words of the earlier Turkish demo content (ASCII-folded, as it was written).
TURKISH_MARKERS = {
    "adim",
    "adresinden",
    "bilgi",
    "bir",
    "cozuldu",
    "degil",
    "dosyasi",
    "egitim",
    "gibi",
    "guvenlik",
    "hesabi",
    "icin",
    "ile",
    "kritik",
    "kullanici",
    "nasil",
    "olarak",
    "olay",
    "ornek",
    "saldiri",
    "sunucu",
    "sunucusunda",
    "uyari",
    "ve",
    "yanit",
    "zafiyet",
}
TURKISH_LETTERS = set("çğıöşüÇĞİÖŞÜ")

# The one deliberate exception.
TURKISH_SAMPLE_FILE = "security_asr_manifest.jsonl"


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _turkish_hits(text: str) -> set[str]:
    words = {word.lower() for word in WORD_RE.findall(text)}
    return (words & TURKISH_MARKERS) | (set(text) & TURKISH_LETTERS)


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", REPO / "scripts" / name)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def _demo_specs() -> list[dict[str, Any]]:
    from app.seed.demo import DEMO_DATASETS

    return DEMO_DATASETS


# --- Content ----------------------------------------------------------------


@pytest.mark.parametrize(
    "filename",
    sorted(p.name for p in DEMO.glob("*.jsonl") if p.name != TURKISH_SAMPLE_FILE),
)
def test_demo_files_are_english(filename: str) -> None:
    hits: set[str] = set()
    for row in _rows(DEMO / filename):
        for text in _strings(row):
            hits |= _turkish_hits(text)
    assert not hits, f"{filename} still has Turkish words: {sorted(hits)}"


def test_exactly_one_dataset_is_turkish_and_its_name_says_so() -> None:
    turkish = [spec for spec in _demo_specs() if "turkish" in spec.get("tags", [])]
    assert [spec["file"] for spec in turkish] == [TURKISH_SAMPLE_FILE]
    assert turkish[0]["name"].startswith("Turkish ")
    assert "sample" in turkish[0]["name"]
    assert {row["language"] for row in _rows(DEMO / TURKISH_SAMPLE_FILE)} == {"tr"}
    for spec in _demo_specs():
        if spec is not turkish[0]:
            assert not _turkish_hits(spec["name"] + " " + spec["description"]), spec["name"]


def test_alert_audio_is_english_and_complete() -> None:
    rows = _rows(DEMO / "security_alert_audio.jsonl")
    assert {row["label"] for row in rows} == {"critical", "warning", "info", "resolved"}
    referenced = {row["audio_path"] for row in rows}
    on_disk = {path.name for path in (DEMO / "audio").glob("alert_*.wav")}
    # No files of the earlier (Turkish) labels are left behind to be uploaded.
    assert referenced == on_disk
    assert len(rows) == 48


def test_generators_reproduce_the_committed_files(tmp_path: Path) -> None:
    """The committed demo data is exactly what the (English) generators write."""
    v1 = _load_script("generate_demo_datasets.py")
    v2 = _load_script("generate_demo_datasets_v2.py")
    expected: dict[str, list[dict[str, Any]]] = {
        "cyber_logs_classification.jsonl": v1.generate_classification(),
        "cyber_sft_instruction.jsonl": v1.generate_sft(),
        "cyber_embedding_triplets.jsonl": v1.generate_embedding(),
        "soc_preference.jsonl": v2.generate_preference(),
        "security_corpus_raw_text.jsonl": v2.generate_raw_text(),
        "security_ner.jsonl": v2.generate_token_classification(),
        "security_kb_rerank.jsonl": v2.generate_rerank(),
        "ui_screenshots.jsonl": v2.generate_images(tmp_path),
        "network_flows_tabular.jsonl": v2.generate_tabular(),
        "soc_triage_messages.jsonl": v2.generate_messages(),
        "incident_response_sharegpt.jsonl": v2.generate_sharegpt(),
    }
    for filename, rows in expected.items():
        assert _rows(DEMO / filename) == rows, f"{filename} is out of date; rerun the generator"
    for png in (tmp_path / "screenshots").glob("*.png"):
        assert png.read_bytes() == (DEMO / "screenshots" / png.name).read_bytes(), png.name


def test_preference_data_has_no_length_bias() -> None:
    rows = _rows(DEMO / "soc_preference.jsonl")
    longer = sum(len(row["chosen"]) > len(row["rejected"]) for row in rows) / len(rows)
    # The validator warns outside 20-80%; the demo data is balanced on purpose.
    assert 0.4 <= longer <= 0.6


def test_the_recorded_mock_run_is_english() -> None:
    events = _rows(FIXTURE)
    texts = [e["message"] for e in events if e["type"] == "log"]
    samples = [s for e in events if e["type"] == "sample_generation" for s in e["samples"]]
    texts += [s["prompt"] for s in samples] + [s["output"] for s in samples]
    assert texts
    for text in texts:
        assert not _turkish_hits(text), text
    # The sample prompts are the demo SFT instructions as the recorder tokenizes them.
    instructions = {
        " ".join(WORD_RE.findall(row["instruction"].lower()))
        for row in _rows(DEMO / "cyber_sft_instruction.jsonl")
    }
    assert {s["prompt"] for s in samples} <= instructions


def test_default_sample_prompts_are_english() -> None:
    from app.templates.llm_sft_lora import DEFAULT_SAMPLE_PROMPTS

    for prompt in DEFAULT_SAMPLE_PROMPTS:
        assert not _turkish_hits(prompt), prompt


# --- Seed specs ---------------------------------------------------------------


def test_demo_specs_are_consistent() -> None:
    from app.seed.demo import GOLD_SUITE_DATASET_FILE, MOCK_RUN_DATASET_FILE

    specs = _demo_specs()
    names = [spec["name"] for spec in specs]
    every_name = names + [name for spec in specs for name in spec["legacy_names"]]
    # A name (current or earlier) belongs to one spec only; otherwise one existing
    # row could satisfy two specs and a dataset would silently go missing.
    assert len(every_name) == len(set(every_name))
    for spec in specs:
        assert (DEMO / spec["file"]).is_file(), spec["file"]
        assert spec["name"] not in spec["legacy_names"]
    by_file = {spec["file"]: spec for spec in specs}
    # The mock run replays a recording made on instruction data; the gold set scores
    # the log classifier.
    assert str(by_file[MOCK_RUN_DATASET_FILE]["dataset_format"]) == "instruction"
    assert str(by_file[GOLD_SUITE_DATASET_FILE]["dataset_format"]) == "text-classification"


# --- Re-seeding an older install ------------------------------------------------


@pytest.mark.integration
@requires_docker
async def test_reseeding_keeps_older_demo_rows_and_creates_no_duplicates(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.db.session import session_scope
    from app.models.dataset import Dataset, DatasetVersion
    from app.models.enums import DataClassification
    from app.models.evaluation import EvaluationSuite
    from app.models.identity import Organization, Project, User
    from app.models.training import TrainingJob
    from app.schemas.dataset import DatasetCreate
    from app.seed import demo
    from app.services.datasets import create_dataset
    from sqlalchemy import func, select

    by_file = {spec["file"]: spec for spec in demo.DEMO_DATASETS}
    # A small subset keeps the test fast: the gold set's and the mock run's datasets,
    # and the Turkish sample, whose name changed.
    monkeypatch.setattr(
        demo,
        "DEMO_DATASETS",
        [
            by_file["cyber_logs_classification.jsonl"],
            by_file["cyber_sft_instruction.jsonl"],
            by_file["security_asr_manifest.jsonl"],
        ],
    )
    # Earlier names, as an install seeded before the renames has them.
    older = {
        "cyber_logs_classification.jsonl": "Siber Guvenlik Log Siniflandirma",
        "security_asr_manifest.jsonl": "Security Spoken Reports (ASR)",
    }

    async with session_scope() as session:
        admin = await session.get(User, seeded["admin_id"])
        org = (await session.execute(select(Organization).limit(1))).scalar_one()
        suffix = uuid.uuid4().hex[:8]
        project = Project(
            org_id=org.id,
            name=f"Older demo {suffix}",
            slug=f"older-demo-{suffix}",
            domain="cybersecurity",
            created_by_id=admin.id,
        )
        session.add(project)
        await session.flush()
        project_id = project.id
        older_versions: dict[str, uuid.UUID] = {}
        for filename, name in older.items():
            spec = by_file[filename]
            _dataset, version = await create_dataset(
                session,
                DatasetCreate(
                    project_id=project.id,
                    name=name,
                    modality=spec.get("modality", "text"),
                    task_type=spec["task_type"],
                    dataset_format=spec["dataset_format"],
                    classification=DataClassification.INTERNAL,
                ),
                user_id=admin.id,
            )
            older_versions[filename] = version.id

    async def counts() -> dict[str, Any]:
        async with session_scope() as session:
            datasets = sorted(
                (
                    await session.execute(
                        select(Dataset.name).where(Dataset.project_id == project_id)
                    )
                ).scalars()
            )
            suites = list(
                (
                    await session.execute(
                        select(EvaluationSuite).where(EvaluationSuite.project_id == project_id)
                    )
                ).scalars()
            )
            jobs = list(
                (
                    await session.execute(
                        select(TrainingJob).where(TrainingJob.project_id == project_id)
                    )
                ).scalars()
            )
            versions = await session.scalar(
                select(func.count(DatasetVersion.id))
                .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
                .where(Dataset.project_id == project_id)
            )
            return {"datasets": datasets, "suites": suites, "jobs": jobs, "versions": versions}

    for _ in range(2):  # the seed runs on every start
        async with session_scope() as session:
            project = await session.get(Project, project_id)
            admin = await session.get(User, seeded["admin_id"])
            await demo.seed_demo_data(session, project=project, admin=admin)

        state = await counts()
        # The older rows keep their names; only the missing dataset is created, in English.
        assert state["datasets"] == sorted(
            [*older.values(), by_file["cyber_sft_instruction.jsonl"]["name"]]
        )
        assert state["versions"] == 3
        assert [s.name for s in state["suites"]] == [demo.GOLD_SUITE_NAME]
        assert (
            state["suites"][0].dataset_version_id
            == older_versions["cyber_logs_classification.jsonl"]
        )
        assert [j.name for j in state["jobs"]] == [demo.DEMO_RUN_NAME]

    async with session_scope() as session:
        sft_dataset = (
            await session.execute(
                select(Dataset).where(
                    Dataset.project_id == project_id,
                    Dataset.name == by_file["cyber_sft_instruction.jsonl"]["name"],
                )
            )
        ).scalar_one()
        job = state["jobs"][0]
        version = await session.get(DatasetVersion, job.dataset_version_id)
        # The DEMO run points at the instruction data it was recorded on.
        assert version is not None and version.dataset_id == sft_dataset.id
