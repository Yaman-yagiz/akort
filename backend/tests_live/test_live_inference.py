"""Live inference tests: session, chat, streaming, limits, capacity measurement,
evaluation against a session, RAG end to end, report, stop and stop-on-archive.

A small model (Qwen2.5-0.5B-Instruct) is opened. The engine is transformers on Mac
and vLLM on NVIDIA (local-docker). The numbers come from the engine's real answers.
Tests run IN FILE ORDER and use the same session.

    cd backend && .venv/bin/python -m pytest tests_live/test_live_inference.py -q
"""

from __future__ import annotations

import io
import json
import time
import uuid
import zipfile
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from tests_live.conftest import Api, wait_until

BASE_KEY = "qwen2.5-0.5b-instruct"
VLLM_ONLY_KEY = "qwen3.6-35b-a3b-nvfp4"
SESSION_NAME = "qa cikarim"
READY_TIMEOUT = 1200

SFT_ROWS = [
    {"instruction": "Türkiye'nin başkenti neresidir?", "input": None, "output": "Ankara"},
    {"instruction": "Bir haftada kaç gün vardır?", "input": None, "output": "Yedi gün"},
    {"instruction": "Suyun kimyasal formülü nedir?", "input": None, "output": "H2O"},
    {"instruction": "İstanbul hangi iki kıtadadır?", "input": None, "output": "Avrupa ve Asya"},
    {"instruction": "Bir yılda kaç ay vardır?", "input": None, "output": "On iki ay"},
    {"instruction": "En büyük gezegen hangisidir?", "input": None, "output": "Jüpiter"},
    {"instruction": "SSH varsayılan portu nedir?", "input": None, "output": "22"},
    {"instruction": "HTTPS varsayılan portu nedir?", "input": None, "output": "443"},
    {"instruction": "DNS hangi portu kullanır?", "input": None, "output": "53"},
    {"instruction": "Bir dakikada kaç saniye vardır?", "input": None, "output": "Altmış"},
]

DOCS = [
    "SSH kaba kuvvet saldırısı, aynı kaynaktan kısa sürede gelen çok sayıda başarısız oturum "
    "açma denemesiyle anlaşılır.",
    "Fidye yazılımı dosyaları şifreler; yedekler çevrim dışı tutulmalıdır.",
    "Kimlik avı e-postaları sahte bağlantılarla parola çalmaya çalışır.",
    "SQL enjeksiyonu, parametreli sorgular kullanılarak önlenir.",
]

QUERIES = [
    {
        "query": "SSH kaba kuvvet saldırısı nasıl anlaşılır?",
        "relevant_chunk_ordinals": [0],
        "reference_answer": "Aynı kaynaktan çok sayıda başarısız oturum açma denemesiyle.",
    },
    {
        "query": "SQL enjeksiyonu nasıl önlenir?",
        "relevant_chunk_ordinals": [3],
        "reference_answer": "Parametreli sorgular kullanılarak.",
    },
    # Query without a reference: the answer is stored but not scored.
    {"query": "Kimlik avı ne yapmaya çalışır?", "relevant_chunk_ordinals": [2]},
]


def _jsonl(rows: list[dict[str, Any]]) -> bytes:
    return ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode()


def _dataset(api: Api, project_id: str, rows: list[dict[str, Any]], **payload: Any) -> str:
    split = payload.pop("split", None)
    created = api.ok(api.post("/v1/datasets", json={"project_id": project_id, **payload}), 201)
    version_id = created["latest_version"]["id"]
    api.ok(
        api.post(
            f"/v1/dataset-versions/{version_id}/files",
            files={"file": ("data.jsonl", _jsonl(rows), "application/x-ndjson")},
            data={"role": "raw"},
        ),
        201,
    )
    api.ok(
        api.post(
            f"/v1/dataset-versions/{version_id}/validate",
            json={"split_config": split} if split else {},
        )
    )

    def probe() -> dict[str, Any] | None:
        version = api.ok(api.get(f"/v1/dataset-versions/{version_id}"))
        assert version["status"] != "invalid", version.get("validation_errors_json")
        return version if version["status"] == "ready" else None

    wait_until(probe, timeout=600, interval=2, what="dataset")
    return version_id


def _base_model(api: Api, key: str) -> dict[str, Any]:
    items = api.ok(api.get("/v1/base-models", params={"limit": 200}))["items"]
    match = next((m for m in items if m["key"] == key), None)
    assert match is not None, f"not in the catalog: {key}"
    return match


def _open_session(api: Api, project_id: str, name: str) -> dict[str, Any]:
    created = api.ok(
        api.post(
            "/v1/inference/sessions",
            json={
                "project_id": project_id,
                "name": name,
                "base_model_id": _base_model(api, BASE_KEY)["id"],
                "config": {"max_model_len": 2048, "gpu_memory_utilization": 0.3},
                "ttl_minutes": 30,
            },
        ),
        201,
    )
    return _wait_status(api, created["id"], {"ready"})


def _wait_status(api: Api, session_id: str, wanted: set[str]) -> dict[str, Any]:
    def probe() -> dict[str, Any] | None:
        row = api.ok(api.get(f"/v1/inference/sessions/{session_id}"))
        if row["status"] == "failed" and "failed" not in wanted:
            raise AssertionError(f"session failed: {row['error_code']} {row['error_message']}")
        return row if row["status"] in wanted else None

    return wait_until(probe, timeout=READY_TIMEOUT, interval=2, what=f"session {wanted}")


@pytest.fixture(scope="module")
def options(researcher: Api) -> dict[str, Any]:
    body = researcher.ok(researcher.get("/v1/inference/options"))
    if not body["supported"]:
        pytest.skip(f"no inference on this install: {body['reason']}")
    return body


@pytest.fixture(scope="module")
def project(
    qa_project: Callable[..., dict[str, Any]], admin: Api, viewer: Api, options: dict[str, Any]
) -> dict[str, Any]:
    created = qa_project("inference")
    # The viewer sees the project, so the role limit is not mixed up with missing access.
    added = admin.post(f"/v1/projects/{created['id']}/members", json={"email": viewer.email})
    assert added.status_code in (200, 201, 409), added.text
    return created


@pytest.fixture(scope="module")
def session(researcher: Api, project: dict[str, Any]) -> Iterator[dict[str, Any]]:
    row = _open_session(researcher, project["id"], SESSION_NAME)
    yield row
    # Even if the test stops halfway, do not hold the memory until the TTL.
    researcher.post(f"/v1/inference/sessions/{row['id']}/stop")


def _base(session: dict[str, Any]) -> str:
    return f"/v1/inference/sessions/{session['id']}/v1"


def test_options_describe_this_installation(options: dict[str, Any]) -> None:
    assert options["engine"] in {"vllm", "transformers"}
    assert {"llm-sft", "inference"} <= set(options["servable_tasks"])
    assert 0 < options["memory_fraction_cap"] <= 0.9
    keys = {preset["key"] for preset in options["presets"]}
    assert {"default", "spark-qwen36-nvfp4"} <= keys


def test_a_vllm_only_model_is_refused_by_transformers(
    researcher: Api, project: dict[str, Any], options: dict[str, Any]
) -> None:
    if options["engine"] == "vllm":
        pytest.skip("this install's engine is vLLM")
    refused = researcher.post(
        "/v1/inference/sessions",
        json={
            "project_id": project["id"],
            "name": "nvfp4 mac",
            "base_model_id": _base_model(researcher, VLLM_ONLY_KEY)["id"],
        },
    )
    assert refused.status_code == 422, refused.text
    assert refused.json()["code"] == "inference_engine_mismatch"


def test_the_session_becomes_ready_and_lists_its_model(
    researcher: Api, session: dict[str, Any]
) -> None:
    assert session["status"] == "ready"
    assert session["expires_at"] and session["load_seconds"] is not None
    assert session["base_path"] == f"/api{_base(session)}"
    models = researcher.ok(researcher.get(f"{_base(session)}/models"))
    assert models["data"][0]["id"] == session["served_model_name"]
    assert models["data"][0]["max_model_len"] == 2048


def test_chat_pins_the_model_and_reports_usage(researcher: Api, session: dict[str, Any]) -> None:
    reply = researcher.ok(
        researcher.post(
            f"{_base(session)}/chat/completions",
            json={
                "model": "baska-bir-model",
                "messages": [{"role": "user", "content": "Bir haftada kaç gün var?"}],
                "max_tokens": 16,
                "temperature": 0,
            },
        )
    )
    assert reply["model"] == session["served_model_name"]
    assert reply["choices"][0]["message"]["content"].strip()
    usage = reply["usage"]
    assert usage["prompt_tokens"] > 0 and 0 < usage["completion_tokens"] <= 16


def test_streaming_relays_server_sent_events(researcher: Api, session: dict[str, Any]) -> None:
    pieces: list[str] = []
    usage: dict[str, Any] | None = None
    started = time.monotonic()
    first: float | None = None
    with researcher.client.stream(
        "POST",
        f"{_base(session)}/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Merhaba!"}],
            "max_tokens": 12,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    ) as stream:
        assert stream.status_code == 200
        assert stream.headers["content-type"].startswith("text/event-stream")
        for line in stream.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                piece = (choice.get("delta") or {}).get("content") or ""
                if piece and first is None:
                    first = time.monotonic() - started
                pieces.append(piece)
    assert "".join(pieces).strip()
    assert usage is not None and usage["completion_tokens"] > 0
    assert first is not None


def test_limits_and_roles(researcher: Api, viewer: Api, session: dict[str, Any]) -> None:
    too_long = researcher.post(
        f"{_base(session)}/chat/completions",
        json={"messages": [{"role": "user", "content": "x"}], "max_tokens": 999_999},
    )
    assert too_long.status_code == 422
    assert too_long.json()["code"] == "inference_bad_max_tokens"
    # A viewer can see but cannot generate (shared GPU).
    assert viewer.get(f"{_base(session)}/models").status_code == 200
    denied = viewer.post(
        f"{_base(session)}/chat/completions",
        json={"messages": [{"role": "user", "content": "x"}], "max_tokens": 4},
    )
    assert denied.status_code == 403


def test_the_capacity_benchmark_measures_every_level(
    researcher: Api, session: dict[str, Any]
) -> None:
    created = researcher.ok(
        researcher.post(
            f"/v1/inference/sessions/{session['id']}/benchmarks",
            json={
                "concurrency_levels": [1, 2],
                "requests_per_level": 3,
                "input_tokens": 96,
                "output_tokens": 16,
            },
        ),
        201,
    )

    def done() -> dict[str, Any] | None:
        row = researcher.ok(researcher.get(f"/v1/inference/benchmarks/{created['id']}"))
        return row if row["status"] in {"completed", "failed"} else None

    bench = wait_until(done, timeout=900, interval=3, what="capacity measurement")
    assert bench["status"] == "completed", bench.get("error_message")
    levels = bench["results_json"]["levels"]
    assert [level["concurrency"] for level in levels] == [1, 2]
    for level in levels:
        assert level["succeeded"] == 3 and level["failed"] == 0
        # ignore_eos: every request generates exactly as many tokens as asked.
        assert level["completion_tokens_mean"] == 16
        assert level["output_tok_s_total"] > 0 and level["ttft_ms"]["p50"] > 0
    assert levels[0]["speedup_vs_1"] == 1.0


def test_an_evaluation_runs_against_the_session(
    researcher: Api, project: dict[str, Any], session: dict[str, Any]
) -> None:
    version_id = _dataset(
        researcher,
        project["id"],
        SFT_ROWS,
        name=f"qa-sft-tr-{uuid.uuid4().hex[:6]}",
        task_type="llm-sft",
        modality="text",
        dataset_format="instruction",
        classification="internal",
        split={"train_ratio": 0.6, "validation_ratio": 0.2, "test_ratio": 0.2, "seed": 7},
    )
    suite = researcher.ok(
        researcher.post(
            "/v1/evaluation-suites",
            json={
                "project_id": project["id"],
                "name": f"tr-altin-{uuid.uuid4().hex[:6]}",
                "task_type": "llm-sft",
                "dataset_version_id": version_id,
                "metric_config": {"split": "test", "generation_max_new_tokens": 16},
            },
        ),
        201,
    )
    run = researcher.ok(
        researcher.post(
            "/v1/evaluation-runs",
            json={"suite_id": suite["id"], "inference_session_id": session["id"]},
        ),
        201,
    )
    assert run["target_json"]["kind"] == "inference_session"

    def done() -> dict[str, Any] | None:
        row = researcher.ok(researcher.get(f"/v1/evaluation-runs/{run['id']}"))
        return row if row["status"] in {"completed", "failed"} else None

    final = wait_until(done, timeout=1200, interval=3, what="evaluation against a session")
    assert final["status"] == "completed", final.get("error_message")
    results = final["results_json"]
    assert results["support"] >= 1
    assert 0.0 <= results["rouge_l"] <= 1.0
    # The endpoint returns no logits: loss is not measured on this path.
    assert "eval_loss" not in results
    listed = researcher.ok(
        researcher.get("/v1/evaluation-runs", params={"project_id": project["id"]})
    )
    names = {row["id"]: row["model_name"] for row in listed["items"]}
    assert names[run["id"]].startswith(SESSION_NAME)


def test_rag_end_to_end_scores_reference_answers(
    researcher: Api, project: dict[str, Any], session: dict[str, Any]
) -> None:
    version_id = _dataset(
        researcher,
        project["id"],
        [{"text": text} for text in DOCS],
        name=f"qa-rag-docs-{uuid.uuid4().hex[:6]}",
        task_type="llm-pretrain",
        modality="text",
        dataset_format="raw-text",
    )
    corpus = researcher.ok(
        researcher.post(
            "/v1/rag/corpora",
            json={
                "project_id": project["id"],
                "name": f"qa-guvenlik-{uuid.uuid4().hex[:6]}",
                "dataset_version_id": version_id,
                "chunk_size": 512,
                "chunk_overlap": 0,
            },
        ),
        201,
    )
    assert corpus["chunk_count"] == len(DOCS)
    index = researcher.ok(
        researcher.post(
            f"/v1/rag/corpora/{corpus['id']}/indexes",
            json={
                "label": "minilm",
                "model_ref": "sentence-transformers/all-MiniLM-L6-v2",
                "normalized": True,
            },
        ),
        201,
    )

    def index_ready() -> dict[str, Any] | None:
        for row in researcher.ok(researcher.get(f"/v1/rag/corpora/{corpus['id']}/indexes")):
            if row["id"] == index["id"] and row["status"] in {"ready", "failed"}:
                return row
        return None

    index = wait_until(index_ready, timeout=1200, interval=3, what="index")
    assert index["status"] == "ready", index.get("error_message")
    query_set = researcher.ok(
        researcher.post(
            f"/v1/rag/corpora/{corpus['id']}/query-sets",
            json={"name": f"qa-sorgular-{uuid.uuid4().hex[:6]}", "queries": QUERIES},
        ),
        201,
    )
    created = researcher.ok(
        researcher.post(
            "/v1/rag/evaluations",
            json={
                "index_id": index["id"],
                "query_set_id": query_set["id"],
                "top_k": 2,
                "retrieval_mode": "hybrid",
                "inference_session_id": session["id"],
                "generation": {"context_top_n": 2, "max_tokens": 48},
            },
        ),
        201,
    )

    def done() -> dict[str, Any] | None:
        row = researcher.ok(researcher.get(f"/v1/rag/evaluations/{created['id']}"))
        return row if row["status"] in {"completed", "failed"} else None

    final = wait_until(done, timeout=1200, interval=3, what="RAG end to end")
    assert final["status"] == "completed", final.get("error_message")
    answers = final["results_json"]["answers"]
    # The two queries with a reference are scored; the answer of the one without is stored.
    assert answers["queries"] == 3 and answers["scored"] == 2
    assert answers["answered"] + answers["failed"] == 3
    for key in ("answer_rouge_l", "answer_rouge_l_normalized"):
        assert 0.0 <= answers[key] <= 1.0
    by_query = {row["query"]: row for row in final["per_query_json"]}
    unscored = by_query["Kimlik avı ne yapmaya çalışır?"]
    assert unscored.get("answer") is not None and "answer_rouge_l" not in unscored


def test_the_report_carries_the_command_and_no_secrets(
    researcher: Api, session: dict[str, Any]
) -> None:
    response = researcher.client.get(f"/v1/inference/sessions/{session['id']}/report")
    assert response.status_code == 200
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    assert set(archive.namelist()) == {
        "README.md",
        "manifest.json",
        "serve-command.txt",
        "benchmarks.json",
        "evaluations.json",
    }
    command = archive.read("serve-command.txt").decode().strip().splitlines()[-1]
    assert command.startswith("vllm serve ") and "--served-model-name" in command
    assert len(json.loads(archive.read("benchmarks.json"))) >= 1
    assert len(json.loads(archive.read("evaluations.json"))) >= 1
    text = "\n".join(archive.read(n).decode("utf-8", "replace") for n in archive.namelist())
    for marker in ("password", "secret_key", "aws_secret", "hf_token", "redis_password"):
        assert marker not in text.lower(), marker


def test_stopping_and_deleting_the_session(researcher: Api, session: dict[str, Any]) -> None:
    active = researcher.delete(
        f"/v1/inference/sessions/{session['id']}", json={"confirm_name": SESSION_NAME}
    )
    assert active.status_code == 409
    researcher.ok(researcher.post(f"/v1/inference/sessions/{session['id']}/stop"))
    final = _wait_status(researcher, session["id"], {"stopped", "failed"})
    assert final["status"] == "stopped" and final["error_code"] == "user"
    gone = researcher.delete(
        f"/v1/inference/sessions/{session['id']}", json={"confirm_name": SESSION_NAME}
    )
    assert gone.status_code == 200, gone.text


def test_archiving_the_project_stops_its_sessions(
    researcher: Api, admin: Api, qa_project: Callable[..., dict[str, Any]], options: Any
) -> None:
    project = qa_project("inference-archive")
    row = _open_session(researcher, project["id"], "arsiv oturumu")
    archived = admin.post(
        f"/v1/projects/{project['id']}/archive",
        json={"confirm_name": project["name"], "reason": "QA"},
    )
    assert archived.status_code == 200, archived.text
    final = _wait_status(admin, row["id"], {"stopped", "failed"})
    assert final["status"] == "stopped", final.get("error_message")
