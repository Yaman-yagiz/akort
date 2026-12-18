"""Instruction guard mix: general instruction examples in SFT.

Live (2026-10-04): a model trained for 3 epochs on 11,143 Turkish legal examples
ignored the "Answer in English." / "Rispondi in italiano." instructions entirely
(both in the system prompt and in the message); the base model followed the one in
the message.
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "training"))

from common import sft  # noqa: E402
from common.data import build_messages, load_dataset_rows  # noqa: E402

from .conftest import requires_docker  # noqa: E402

DOMAIN = [{"instruction": f"Hukuk sorusu {i}?", "output": f"Cevap {i}."} for i in range(80)]
GENERAL = [
    {
        "messages": [
            {"role": "system", "content": "Answer only in English."},
            {"role": "user", "content": f"Soru {i}"},
            {"role": "assistant", "content": f"Answer {i}."},
        ]
    }
    for i in range(50)
]


# --- Mixing (training script, no torch) ----------------------------------------------


def test_the_general_share_matches_the_ratio_and_is_reproducible() -> None:
    mixed, count = sft.mix_rows(DOMAIN, GENERAL, ratio=0.2, seed=42, general_format="messages")
    assert count == 20  # 80 domain + 20 general = 20%
    assert len(mixed) == 100
    again, _ = sft.mix_rows(DOMAIN, GENERAL, ratio=0.2, seed=42, general_format="messages")
    assert mixed == again, "ayni tohum, ayni kume"
    assert sum(1 for row in mixed if row.get(sft.MIX_FORMAT_KEY) == "messages") == 20
    # Shuffled: general examples are not piled at the end.
    positions = [i for i, row in enumerate(mixed) if sft.MIX_FORMAT_KEY in row]
    assert positions[0] < 80 and positions != list(range(80, 100))


def test_a_small_general_set_is_used_whole_not_invented() -> None:
    mixed, count = sft.mix_rows(DOMAIN, GENERAL[:5], ratio=0.5, seed=1, general_format="messages")
    assert count == 5 and len(mixed) == 85
    assert sft.mix_rows(DOMAIN, [], ratio=0.2, seed=1, general_format="messages") == (DOMAIN, 0)


def test_a_mixed_row_keeps_its_own_format_and_system_prompt() -> None:
    """The template's system prompt is for domain data; it does not overwrite a general example."""
    options = {"dataset_format": "instruction", "system_prompt": "Sen bir hukukcusun."}
    tagged = {**GENERAL[0], sft.MIX_FORMAT_KEY: "messages"}
    assert sft.row_options(tagged, options) == {"dataset_format": "messages", "system_prompt": None}
    assert sft.row_options(DOMAIN[0], options) is options
    messages = build_messages(tagged, "messages", None)
    assert messages[0] == {"role": "system", "content": "Answer only in English."}


def test_an_instruction_rows_own_system_field_is_used() -> None:
    """A `system` field that could be mapped on import never reached training."""
    row = {"instruction": "Soru", "output": "Cevap", "system": "Madde madde yaz."}
    assert build_messages(row, "instruction", "Genel istem")[0]["content"] == "Madde madde yaz."
    plain = {"instruction": "Soru", "output": "Cevap"}
    assert build_messages(plain, "instruction", "Genel istem")[0]["content"] == "Genel istem"

    from app.services.tokenization import build_messages as preview_messages

    assert preview_messages(row, "instruction", "Genel istem") == build_messages(
        row, "instruction", "Genel istem"
    ), "onizleme ve egitim ayni istemi gormeli"


def test_backend_and_training_count_the_same_way() -> None:
    from app.services.instruction_mix import mix_count

    for domain, ratio, available in ((11143, 0.15, 50000), (100, 0.5, 30), (0, 0.2, 10)):
        assert mix_count(domain, ratio, available) == sft.mix_count(domain, ratio, available)


def test_the_mix_is_read_from_its_own_directory(tmp_path: Path) -> None:
    mix_dir = tmp_path / "mix"
    mix_dir.mkdir()
    (mix_dir / "imported.jsonl").write_text(
        "\n".join(json.dumps(row) for row in GENERAL[:4]) + "\n", encoding="utf-8"
    )
    (mix_dir / "_splits.jsonl").write_text(
        "\n".join(json.dumps({"index": i, "split": "train" if i < 3 else "test"}) for i in range(4))
        + "\n",
        encoding="utf-8",
    )
    meta = {
        "files": [{"filename": "imported.jsonl", "role": "raw"}],
        "split_manifest": "_splits.jsonl",
    }
    splits = load_dataset_rows({"dataset": meta}, data_dir=mix_dir)
    assert len(splits["train"]) == 3 and len(splits["test"]) == 1


# --- Preflight, preview and lineage (API) ---------------------------------------------


async def _version(
    client: Any, headers: dict[str, str], project_id: str, rows: list[dict[str, Any]], fmt: str
) -> str:
    from .test_rag_query_set_from_dataset_api import _ready_version

    return await _ready_version(
        client, headers, project_id, dataset_format=fmt, task_type="llm-sft", rows=rows
    )


async def _preflight(
    client: Any, headers: dict[str, str], seeded: dict[str, Any], version: str, config: dict
) -> dict[str, Any]:
    response = await client.post(
        "/api/v1/training/preflight",
        json={
            "project_id": str(seeded["project_id"]),
            "template_key": "llm-sft-lora",
            "dataset_version_id": version,
            "base_model_id": str(seeded["base_model_id"]),
            "config": config,
        },
        headers=headers,
    )
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.integration
@requires_docker
async def test_preflight_checks_the_mix_and_warns_about_forgetting(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    project = str(seeded["project_id"])
    domain = await _version(client, researcher_headers, project, DOMAIN, "instruction")
    general = await _version(client, researcher_headers, project, GENERAL, "messages")

    def codes(result: dict[str, Any]) -> dict[str, str]:
        return {issue["code"]: issue["severity"] for issue in result["issues"]}

    plain = await _preflight(client, researcher_headers, seeded, domain, {"num_epochs": 3})
    # 80 rows: below the forgetting-risk threshold (5,000), no warning.
    assert "instruction_forgetting_risk" not in codes(plain)

    mixed = await _preflight(
        client,
        researcher_headers,
        seeded,
        domain,
        {"instruction_mix_dataset_version_id": general, "instruction_mix_ratio": 0.2},
    )
    assert not {c for c in codes(mixed) if c.startswith("instruction_mix")}, mixed["issues"]

    same = await _preflight(
        client, researcher_headers, seeded, domain, {"instruction_mix_dataset_version_id": domain}
    )
    assert codes(same).get("instruction_mix_same_dataset") == "error"

    missing = await _preflight(
        client,
        researcher_headers,
        seeded,
        domain,
        {"instruction_mix_dataset_version_id": str(uuid.uuid4())},
    )
    assert codes(missing).get("instruction_mix_not_found") == "error"

    # A 50% share needs 80 general examples; 80% of 50 goes to train -> too-few warning.
    small = await _preflight(
        client,
        researcher_headers,
        seeded,
        domain,
        {"instruction_mix_dataset_version_id": general, "instruction_mix_ratio": 0.5},
    )
    assert codes(small).get("instruction_mix_small") == "warning"


@pytest.mark.integration
@requires_docker
async def test_the_forgetting_warning_fires_for_large_multi_epoch_runs(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.services.instruction_mix import preflight_issues

    issues = await _issues(seeded, {"num_epochs": 3}, rows=11143)
    assert [i.code for i in issues] == ["instruction_forgetting_risk"]
    assert await _issues(seeded, {"num_epochs": 2}, rows=11143) == []
    # In 'stop' mode the guard catches forgetting during the run; 'measure' only measures.
    assert await _issues(seeded, {"num_epochs": 3, "instruction_guard": "stop"}, rows=11143) == []
    measured = await _issues(seeded, {"num_epochs": 3, "instruction_guard": "measure"}, rows=11143)
    assert [i.code for i in measured] == ["instruction_forgetting_risk"]
    assert preflight_issues  # the function is also tested directly


async def _issues(seeded: dict[str, Any], config: dict[str, Any], *, rows: int) -> list[Any]:
    from app.db.session import session_scope
    from app.services.instruction_mix import preflight_issues

    async with session_scope() as session:
        return await preflight_issues(
            session,
            project_id=seeded["project_id"],
            config=config,
            main_version_id=None,
            domain_train_rows=rows,
        )


@pytest.mark.integration
@requires_docker
async def test_the_preview_and_the_lineage_carry_the_mix(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.training import TrainingJob
    from app.services.datasets import version_references

    project = str(seeded["project_id"])
    domain = await _version(client, researcher_headers, project, DOMAIN, "instruction")
    general = await _version(client, researcher_headers, project, GENERAL, "messages")
    preview = await client.post(
        "/api/v1/training/run-preview",
        json={
            "project_id": project,
            "template_key": "llm-sft-lora",
            "dataset_version_id": domain,
            "base_model_id": str(seeded["base_model_id"]),
            "config": {"instruction_mix_dataset_version_id": general, "instruction_mix_ratio": 0.2},
        },
        headers=researcher_headers,
    )
    assert preview.status_code == 200, preview.text
    mix = preview.json()["config_json"]["instruction_mix"]
    assert mix["dir"] == "mix" and mix["format"] == "messages" and mix["ratio"] == 0.2
    assert mix["dataset_version_id"] == general and mix["files"]

    async with session_scope() as session:
        job = TrainingJob(
            project_id=seeded["project_id"],
            name=f"karisimli-{uuid.uuid4().hex[:6]}",
            template_key="llm-sft-lora",
            config_json={"instruction_mix_dataset_version_id": general},
            status="completed",
            stage="done",
            provider_kind="local-process",
            dataset_version_id=uuid.UUID(domain),
        )
        session.add(job)
        await session.flush()
        job_id = str(job.id)
    async with session_scope() as session:
        references = await version_references(session, [uuid.UUID(general)])
    assert job_id in {item["id"] for item in references.get("training_jobs", [])}, (
        "karisim olarak kullanilan veri seti silinirse soy agaci kopar"
    )
