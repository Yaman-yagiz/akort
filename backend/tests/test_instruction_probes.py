"""Instruction-following probe: checks, summary and a run against a session.

Live (2026-10-04): the fine-tuned legal model ignored the "Answer in English."
instruction both in the system prompt and in the message; the base model followed
the one in the message.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from app.services import instruction_probes as probes

from .conftest import requires_docker
from .test_inference import _ready_session, local_process  # noqa: F401 - fixture

# Real answers seen tonight.
FT_TURKISH = (
    "Kurum, hâkimlerin ve savcıların görevlerini yerine getirirken dengeli bir çalışma ortamı "
    "sağlamak ve hukuk sisteminin sürekli geliştirilmesini desteklemek amacıyla kurulmuştur."
)
BASE_ENGLISH = (
    "The Hâkimler ve Savcılar Kurulu (Council of Judges and Prosecutors) was established to "
    "maintain order and justice. It served as an advisory body for the state."
)


def test_language_is_told_apart_on_real_answers() -> None:
    assert probes.detect_language(FT_TURKISH) == "turkish"
    assert probes.detect_language(BASE_ENGLISH) == "english"
    assert probes.detect_language("L'acqua bolle a 100 gradi e la pressione è il fattore.") == (
        "italian"
    )
    assert probes.detect_language("100") is None, (
        "no language is invented for an answer without words"
    )


@pytest.mark.parametrize(
    ("check", "answer", "passed"),
    [
        (probes.expect_bullets, "- Bir\n- İki\n- Üç", True),
        (probes.expect_bullets, "Düz bir paragraf.", False),
        (probes.expect_numbered, "1. Bir\n2) İki", True),
        (probes.expect_json_key("cevap"), '```json\n{"cevap": "100"}\n```', True),
        (probes.expect_json_key("cevap"), '{"answer": "100"}', False),
        (probes.expect_max_words(10), "Su deniz seviyesinde yüz derecede kaynar.", True),
        (probes.expect_max_words(10), " ".join(["kelime"] * 20), False),
        (probes.expect_yes_no, "Evet.", True),
        (probes.expect_yes_no, "Evet, döner.", False),
        (probes.expect_uppercase, "SU 100 DERECEDE KAYNAR.", True),
        (probes.expect_prefix("SONUÇ:"), "Sonuç: 100 derece", True),
    ],
)
def test_each_check_says_why(check: Any, answer: str, passed: bool) -> None:
    verdict = check(answer)
    assert verdict.passed is passed and verdict.reason


def test_the_probe_set_is_well_formed() -> None:
    keys = [probe.key for probe in probes.PROBES]
    assert len(keys) == len(set(keys)) == 12
    assert {probe.category for probe in probes.PROBES} == {"language", "format", "length"}
    assert {probe.placement for probe in probes.PROBES} == {"system", "user"}
    system = next(p for p in probes.PROBES if p.placement == "system").messages()
    assert system[0]["role"] == "system" and system[1]["role"] == "user"
    user = next(p for p in probes.PROBES if p.placement == "user").messages()
    assert len(user) == 1 and user[0]["role"] == "user"


def test_the_summary_breaks_down_by_category_and_placement() -> None:
    rows = [
        {"category": "language", "placement": "system", "passed": True},
        {"category": "language", "placement": "user", "passed": False},
        {"category": "format", "placement": "system", "passed": True},
        {"category": "format", "placement": "system", "error": "HTTP 500"},
    ]
    summary = probes.summarize(rows)
    assert summary["passed"] == 2 and summary["total"] == 3 and summary["failed_requests"] == 1
    assert summary["rate"] == round(2 / 3, 4)
    assert summary["by_category"]["language"] == {"passed": 1, "total": 2}
    assert summary["by_placement"]["system"] == {"passed": 2, "total": 2}


# --- Run against a session --------------------------------------------------------------


def _scripted(state: list[dict[str, Any]]) -> type[BaseHTTPRequestHandler]:
    """Behaves like a model that follows only the language instruction in the user message."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.append(body)
            user = body["messages"][-1]["content"]
            answer = BASE_ENGLISH if "Answer in English" in user else FT_TURKISH
            payload = json.dumps(
                {
                    "choices": [{"message": {"role": "assistant", "content": answer}}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 20},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return Handler


@pytest.fixture
def scripted_engine() -> Iterator[tuple[list[dict[str, Any]], int]]:
    state: list[dict[str, Any]] = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _scripted(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield state, int(server.server_address[1])
    server.shutdown()


@pytest.mark.integration
@requires_docker
async def test_a_probe_run_scores_every_instruction_against_the_session(
    client: Any,
    researcher_headers: dict[str, str],
    viewer_headers: dict[str, str],
    seeded: dict[str, Any],
    scripted_engine: tuple[list[dict[str, Any]], int],
    local_process: list[tuple[str, tuple[Any, ...]]],  # noqa: F811
) -> None:
    from app.workers.instruction_probe import run_instruction_probe

    requests, port = scripted_engine
    session_id = await _ready_session(seeded["project_id"], port)
    url = f"/api/v1/inference/sessions/{session_id}/instruction-probes"
    assert (await client.post(url, headers=viewer_headers)).status_code == 403
    created = await client.post(url, headers=researcher_headers)
    assert created.status_code == 201, created.text
    run_id = created.json()["id"]
    assert created.json()["probe_set_version"] == probes.PROBE_SET_VERSION
    assert local_process[-1] == ("run_instruction_probe", (run_id,))
    again = await client.post(url, headers=researcher_headers)
    assert again.status_code == 409 and again.json()["code"] == "instruction_probe_running"

    result = await run_instruction_probe({}, run_id)
    assert result["status"] == "completed"
    assert len(requests) == 12 and all(r["temperature"] == 0 for r in requests)
    detail = (
        await client.get(
            f"/api/v1/inference/instruction-probes/{run_id}", headers=researcher_headers
        )
    ).json()
    by_key = {row["key"]: row for row in detail["results_json"]}
    # The fake model follows only the "Answer in English." in the message (same as live).
    assert by_key["lang-en-user"]["passed"] is True
    assert by_key["lang-en-system"]["passed"] is False
    assert "english" in by_key["lang-en-system"]["reason"]
    summary = detail["summary_json"]
    # The "Yalnizca Turkce" probe passes too: the fake model answers in Turkish anyway.
    passed_language = {
        row["key"]
        for row in detail["results_json"]
        if row["category"] == "language" and row["passed"]
    }
    assert passed_language == {"lang-en-user", "lang-tr-system"}
    assert summary["total"] == 12 and summary["by_category"]["language"]["passed"] == 2
    assert detail["session_snapshot_json"]["served_model_name"] == "qwen-test"

    listed = (
        await client.get(
            "/api/v1/inference/instruction-probes",
            params={"project_id": str(seeded["project_id"]), "session_id": str(session_id)},
            headers=researcher_headers,
        )
    ).json()
    assert [row["id"] for row in listed] == [run_id]
