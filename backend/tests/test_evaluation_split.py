"""An evaluation STATES what it measured: split, run configuration, judge, loss.

BUG-evalexp-14: if the suite's split was missing from the dataset, the runner
SILENTLY fell back to validation (or TRAIN if that was missing too) and the
evidence line looked "complete".
BUG-evalexp-21: `EvaluationRunCreate.config` was accepted and dropped.
BUG-evalexp-11 / 22: the judge block and the loss name on the end-to-end scoring path.
"""

from __future__ import annotations

import ast
import json
import uuid
from pathlib import Path
from typing import Any

import pytest

from .conftest import requires_docker

EVALUATOR = Path(__file__).resolve().parents[2] / "training/evaluation/evaluate.py"


def _evaluator_namespace(*names: str) -> dict[str, Any]:
    """Runs only the requested functions and constants from `evaluate.py`.

    The module imports `torch`; there is no torch in the backend tests. The
    functions are picked from the AST and compiled on their own - the source is
    not copied.
    """
    tree = ast.parse(EVALUATOR.read_text(encoding="utf-8"))
    constants = {"IGNORE_INDEX", "LOSS_SCOPE_COMPLETION"}
    body = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in names)
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in constants for t in node.targets)
        )
    ]
    namespace: dict[str, Any] = {"Any": Any}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(EVALUATOR), "exec"), namespace)  # noqa: S102
    return namespace


# --- Runner: split selection -------------------------------------------------


def test_the_evaluator_never_substitutes_another_split() -> None:
    select_split = _evaluator_namespace("select_split")["select_split"]
    splits = {"train": [{"x": 1}] * 8, "validation": [{"x": 2}] * 2, "test": []}
    assert select_split(splits, "validation") == [{"x": 2}] * 2
    with pytest.raises(ValueError, match="The 'holdout' split"):
        select_split(splits, "holdout")
    # An empty test split follows the same rule: it does NOT FALL BACK to train.
    with pytest.raises(ValueError, match=r"train \(8\), validation \(2\)"):
        select_split(splits, "test")


# --- Runner: loss only on response tokens ------------------------------------


class _CharTokenizer:
    """Every character is a token; the chat template uses plain-text tags."""

    def apply_chat_template(
        self, messages: list[dict[str, str]], *, tokenize: bool, add_generation_prompt: bool
    ) -> str:
        text = "".join(f"<{m['role']}>{m['content']}</>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        return {"input_ids": [ord(c) for c in text]}


def test_loss_labels_mask_everything_but_the_answer() -> None:
    namespace = _evaluator_namespace("completion_labels")
    ignore = namespace["IGNORE_INDEX"]
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "soru"},
        {"role": "assistant", "content": "cevap"},
    ]
    ids, labels = namespace["completion_labels"](_CharTokenizer(), messages)
    kept = "".join(chr(t) for t, label in zip(ids, labels, strict=True) if label != ignore)
    # Only the assistant content (and the template's closing tag) becomes a label;
    # system and user text do not enter the loss.
    assert kept == "cevap</>"
    assert "soru" not in kept


def test_a_multi_turn_prompt_keeps_the_earlier_answers() -> None:
    """The prompt is the conversation up to the last assistant reply; the reference is that reply.

    All assistant messages used to be dropped from the prompt: the model saw two
    user messages in a row and not its own previous reply.
    """
    split = _evaluator_namespace("prompt_and_reference")["prompt_and_reference"]
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "ilk soru"},
        {"role": "assistant", "content": "ara yanit"},
        {"role": "user", "content": "ek bilgi"},
        {"role": "assistant", "content": "son yanit"},
    ]
    prompt, reference = split(messages)
    assert [m["content"] for m in prompt] == ["S", "ilk soru", "ara yanit", "ek bilgi"]
    assert reference == "son yanit"
    single, answer = split(messages[:3])
    assert [m["role"] for m in single] == ["system", "user"] and answer == "ara yanit"
    assert split(messages[:2]) == (messages[:2], "")


def test_whisper_is_told_the_language_and_task_of_each_row() -> None:
    kwargs = _evaluator_namespace("whisper_generation_kwargs")["whisper_generation_kwargs"]
    assert kwargs({"language": "tr"}) == {"language": "tr", "task": "transcribe"}
    assert kwargs({"language": " "}) == {} and kwargs({}) == {}


def test_the_asr_evaluation_runs_on_the_gpu_when_there_is_one() -> None:
    """Live (2026-10-09): the container took the GPU but Whisper generated on the CPU."""
    tree = ast.parse(EVALUATOR.read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "evaluate_asr"
    )
    moves = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", None) == "to"
        and getattr(getattr(node.func, "value", None), "id", None) == "model"
    ]
    assert moves, "evaluate_asr must move the model to the device"


LOOPING_EVALUATORS = (
    "evaluate_llm",
    "evaluate_llm_remote",
    # The judge's calls are in the `_complete_all` loop (cancel check per chunk);
    # run_judge only builds the prompts and reads the results.
    "_complete_all",
    "evaluate_classification",
    "evaluate_asr",
)


def test_every_prediction_loop_stops_when_the_platform_cancels() -> None:
    """Live (2026-10-09): SIGTERM was caught but the loops did not check the flag.

    A cancelled measurement ran to the end and exited with 0; with a model stuck
    in a loop the GPU would be held until the stop timeout ran out and SIGKILL came.
    """
    tree = ast.parse(EVALUATOR.read_text(encoding="utf-8"))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for name in LOOPING_EVALUATORS:
        loops = [node for node in ast.walk(functions[name]) if isinstance(node, ast.For)]
        assert loops, name
        first = loops[0].body[0]
        assert (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Call)
            and getattr(first.value.func, "id", None) == "stop_if_cancelled"
        ), f"{name}: cancel must be checked before every sample"
    judge = ast.get_source_segment(EVALUATOR.read_text(encoding="utf-8"), functions["run_judge"])
    assert judge is not None and judge.count("_complete_all(") == 3, (
        "score, reference probe and position swap must go through the same cancel-checked loop"
    )


def test_a_cancelled_evaluation_exits_with_the_cancel_code() -> None:
    tree = ast.parse(EVALUATOR.read_text(encoding="utf-8"))
    wanted = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef | ast.FunctionDef)
        and node.name in {"EvaluationCancelled", "stop_if_cancelled"}
    ]
    namespace: dict[str, Any] = {"Reporter": object}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(EVALUATOR), "exec"), namespace)  # noqa: S102

    class _Reporter:
        def __init__(self, stop: bool) -> None:
            self.stop = stop

        def should_stop(self) -> bool:
            return self.stop

    namespace["stop_if_cancelled"](_Reporter(False))
    with pytest.raises(namespace["EvaluationCancelled"]):
        namespace["stop_if_cancelled"](_Reporter(True))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    handlers = [
        handler
        for node in ast.walk(main)
        if isinstance(node, ast.Try)
        for handler in node.handlers
        if getattr(handler.type, "id", None) == "EvaluationCancelled"
    ]
    assert handlers and any(
        isinstance(stmt, ast.Return) and getattr(stmt.value, "id", None) == "EXIT_CANCELLED"
        for stmt in handlers[0].body
    )


# --- Service/API: split and run configuration --------------------------------


async def _dataset_version(
    project_id: Any, counts: dict[str, int] | None, *, task_type: str = "text-classification"
) -> uuid.UUID:
    from app.db.session import session_scope
    from app.models.dataset import Dataset, DatasetVersion

    async with session_scope() as session:
        dataset = Dataset(
            project_id=project_id,
            name=f"split-ds-{uuid.uuid4().hex[:6]}",
            modality="text",
            task_type=task_type,
            dataset_format="instruction" if task_type == "llm-sft" else "text-classification",
            classification="internal",
        )
        session.add(dataset)
        await session.flush()
        version = DatasetVersion(
            dataset_id=dataset.id,
            version_no=1,
            status="ready",
            row_count=sum((counts or {}).values()) or 10,
            stats_json={"split": {"counts": counts}} if counts is not None else {},
            split_hash="split-hash-test",
        )
        session.add(version)
        await session.flush()
        return version.id


@requires_docker
async def test_suite_creation_rejects_a_missing_split(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    version_id = await _dataset_version(
        seeded["project_id"], {"train": 8, "validation": 2, "test": 0}
    )
    body = {
        "project_id": str(seeded["project_id"]),
        "task_type": "text-classification",
        "dataset_version_id": str(version_id),
    }
    for split in ("holdout", "test"):
        response = await client.post(
            "/api/v1/evaluation-suites",
            json={
                **body,
                "name": f"split-{split}-{uuid.uuid4().hex[:4]}",
                "metric_config": {"split": split},
            },
            headers=researcher_headers,
        )
        assert response.status_code == 422, response.text
        error = response.json()
        assert error["code"] == "split_not_found"
        assert "validation (2)" in error["message"]

    ok = await client.post(
        "/api/v1/evaluation-suites",
        json={
            **body,
            "name": f"split-ok-{uuid.uuid4().hex[:4]}",
            "metric_config": {"split": "validation"},
        },
        headers=researcher_headers,
    )
    assert ok.status_code == 201, ok.text


@requires_docker
async def test_unknown_split_counts_do_not_block_suite_creation(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """If the counts are unknown, the runner applies the same rule; it is not blocked here."""
    version_id = await _dataset_version(seeded["project_id"], None)
    response = await client.post(
        "/api/v1/evaluation-suites",
        json={
            "project_id": str(seeded["project_id"]),
            "name": f"split-unknown-{uuid.uuid4().hex[:4]}",
            "task_type": "text-classification",
            "dataset_version_id": str(version_id),
            "metric_config": {"split": "holdout"},
        },
        headers=researcher_headers,
    )
    assert response.status_code == 201, response.text


@requires_docker
async def test_run_level_config_is_rejected_not_silently_dropped(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    response = await client.post(
        "/api/v1/evaluation-runs",
        json={"suite_id": str(uuid.uuid4()), "config": {"max_samples": 5}},
        headers=researcher_headers,
    )
    assert response.status_code == 422, response.text
    assert response.json()["code"] == "run_config_not_supported"


# --- End-to-end scoring: split in the evidence, judge in the report ---------


async def _queued_llm_run(project_id: Any, split: str) -> uuid.UUID:
    from app.db.session import session_scope
    from app.models.enums import EvaluationStatus
    from app.models.evaluation import EvaluationRun, EvaluationSuite

    version_id = await _dataset_version(
        project_id, {"train": 20, "validation": 4, "test": 6}, task_type="llm-sft"
    )
    async with session_scope() as session:
        suite = EvaluationSuite(
            project_id=project_id,
            name=f"split-llm-{uuid.uuid4().hex[:6]}",
            modality="text",
            task_type="llm-sft",
            dataset_version_id=version_id,
            metric_config_json={"split": split},
        )
        session.add(suite)
        await session.flush()
        run = EvaluationRun(
            suite_id=suite.id,
            project_id=project_id,
            status=str(EvaluationStatus.RUNNING),
            baseline_kind="none",
        )
        session.add(run)
        await session.flush()
        return run.id


async def _upload(
    run_id: uuid.UUID, rows: list[dict[str, Any]], judge_meta: dict[str, Any]
) -> None:
    from app.core.config import settings
    from app.services import evaluation as service
    from app.services import storage

    await storage.put_bytes(
        settings.s3_bucket_artifacts,
        service.predictions_key(run_id),
        ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode(),
        content_type="application/x-ndjson",
    )
    await storage.put_bytes(
        settings.s3_bucket_artifacts,
        service.judge_metadata_key(run_id),
        json.dumps(judge_meta).encode(),
        content_type="application/json",
    )


@requires_docker
async def test_scoring_records_the_split_and_keeps_an_unreadable_judge(
    seeded: dict[str, Any],
) -> None:
    from app.db.session import session_scope
    from app.models.evaluation import EvaluationMetric, EvaluationRun
    from app.services import evaluation as service
    from sqlalchemy import select

    run_id = await _queued_llm_run(seeded["project_id"], "test")
    rows = [
        {
            "id": i,
            "y_true": "altin",
            "y_pred": "model",
            "loss": 1.5,
            "loss_tokens": 4,
            "loss_scope": "completion",
            "judge_scores": {},
            "judge_unparsed": ["dogruluk", "aciklik"],
        }
        for i in range(6)
    ]
    await _upload(
        run_id,
        rows,
        {
            "model_ref": "Qwen/Qwen2.5-0.5B-Instruct",
            "fingerprint": "abc",
            "scale": [7, 9],
            "criteria": ["dogruluk", "aciklik"],
            "parse_failure_rate": 1.0,
            "position_probe": {"criterion": "dogruluk", "skipped_identical": 0, "pairs": []},
        },
    )
    async with session_scope() as session:
        run = (
            await session.execute(select(EvaluationRun).where(EvaluationRun.id == run_id))
        ).scalar_one()
        results = await service.score_evaluation_run(session, run)

    context = results["evidence"]["context"]
    assert context["split"] == "test"
    assert context["split_row_count"] == 6
    assert context["evaluated_count"] == 6
    # The judge was used and NO score could be read: the block stays in the report.
    block = results["judge"]
    assert block["model_ref"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert block["parse_failure_rate"] == 1.0
    assert block["validity"]["verdict"] == "untrusted"
    assert "judge_score" not in results
    assert results["eval_loss"] == 1.5
    async with session_scope() as session:
        keys = set(
            (
                await session.execute(
                    select(EvaluationMetric.key).where(EvaluationMetric.eval_run_id == run_id)
                )
            ).scalars()
        )
    assert "judge_score" not in keys and "eval_loss" in keys


@requires_docker
async def test_suite_list_is_bounded_and_pages_newest_first(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """BUG-perf-2: the set list was unbounded. limit/offset, newest first, no overlap."""
    project_id = str(seeded["project_id"])
    version_id = await _dataset_version(seeded["project_id"], None)
    for index in range(3):
        created = await client.post(
            "/api/v1/evaluation-suites",
            json={
                "project_id": project_id,
                "name": f"sayfa-{index}-{uuid.uuid4().hex[:4]}",
                "task_type": "text-classification",
                "dataset_version_id": str(version_id),
            },
            headers=researcher_headers,
        )
        assert created.status_code == 201, created.text

    everything = (
        await client.get(
            "/api/v1/evaluation-suites",
            params={"project_id": project_id, "limit": 500},
            headers=researcher_headers,
        )
    ).json()
    first = (
        await client.get(
            "/api/v1/evaluation-suites",
            params={"project_id": project_id, "limit": 2},
            headers=researcher_headers,
        )
    ).json()
    second = (
        await client.get(
            "/api/v1/evaluation-suites",
            params={"project_id": project_id, "limit": 2, "offset": 2},
            headers=researcher_headers,
        )
    ).json()
    assert len(first) == 2
    assert [s["id"] for s in first + second] == [s["id"] for s in everything[: len(first + second)]]
    too_many = await client.get(
        "/api/v1/evaluation-suites",
        params={"project_id": project_id, "limit": 501},
        headers=researcher_headers,
    )
    assert too_many.status_code == 422


@requires_docker
async def test_an_invalid_run_setting_is_refused_at_suite_creation(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """The `evaluation-only` schema used to be never read: batch 0 would blow up in the run."""
    version_id = await _dataset_version(seeded["project_id"], None)
    response = await client.post(
        "/api/v1/evaluation-suites",
        json={
            "project_id": str(seeded["project_id"]),
            "name": f"batch-0-{uuid.uuid4().hex[:4]}",
            "task_type": "text-classification",
            "dataset_version_id": str(version_id),
            "metric_config": {"per_device_batch_size": 0},
        },
        headers=researcher_headers,
    )
    assert response.status_code == 422, response.text
    assert response.json()["code"] == "metric_config_invalid"
    assert response.json()["detail"]["field"] == "per_device_batch_size"
