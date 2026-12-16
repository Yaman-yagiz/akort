"""Gelistirme amacli cikarim: oturumlar, vekil, kapasite olcumu, olcumlerle baglanti.

Motorun kendisi (vLLM / transformers) burada yuklenmez: vekil ve isciler bir
OpenAI uyumlu TEST SUNUCUSUNA (asagida, gercek HTTP) baglanir. transformers
motoru gercek modelle canli dogrulanir (tests_live/test_live_inference.py); vLLM yolu argumanlari
ve bayrak listesiyle burada, motorun kendisiyle NVIDIA donanimda.
"""

from __future__ import annotations

import ast
import asyncio
import io
import json
import threading
import uuid
import zipfile
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from app.compute.base import ComputeProvider, LaunchResult, RunSpec, Workload

from .conftest import requires_docker

REPO = Path(__file__).resolve().parents[2]


# --- Test sunucusu (OpenAI uyumlu alt kume) -------------------------------------------


class _Engine:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.healthy = True


def _handler(engine: _Engine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            return

        def _json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health" and engine.healthy:
                self._json(200, {"status": "ok"})
            else:
                self._json(503, {"status": "down"})

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            engine.requests.append({"path": self.path, "body": body})
            tokens = int(body.get("max_tokens") or 8)
            usage = {"prompt_tokens": 40, "completion_tokens": tokens, "total_tokens": 40 + tokens}
            if not body.get("stream"):
                self._json(
                    200,
                    {
                        "id": "x",
                        "object": "chat.completion",
                        "model": body.get("model"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "yanit metni"},
                                "finish_reason": "length",
                            }
                        ],
                        "usage": usage,
                    },
                )
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for index in range(tokens):
                chunk = {"choices": [{"index": 0, "delta": {"content": f"t{index} "}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
            if (body.get("stream_options") or {}).get("include_usage"):
                self.wfile.write(
                    f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n".encode()
                )
            self.wfile.write(b"data: [DONE]\n\n")

    return Handler


@pytest.fixture
def engine() -> Iterator[tuple[_Engine, int]]:
    state = _Engine()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield state, int(server.server_address[1])
    server.shutdown()


# --- Birim: ayarlar ve bayraklar --------------------------------------------------


def test_the_spark_preset_is_the_runbook_command() -> None:
    """DGX Spark kilavuzu Faz 8: ayni bayraklar, kabuk yok."""
    from app.services import inference

    preset = next(
        p for p in inference.presets(unified_memory=True) if p.key == inference.SPARK_QWEN_PRESET
    )
    args = inference.vllm_args(preset.config)
    joined = " ".join(args)
    for expected in (
        "--max-model-len 32768",
        "--gpu-memory-utilization 0.4",
        "--max-num-seqs 4",
        "--max-num-batched-tokens 8192",
        "--kv-cache-dtype fp8",
        "--attention-backend flashinfer",
        "--moe-backend marlin",
        "--load-format fastsafetensors",
        "--reasoning-parser qwen3",
        "--tool-call-parser qwen3_xml",
    ):
        assert expected in joined, expected
    for flag in (
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
        "--async-scheduling",
        "--language-model-only",
        "--trust-remote-code",
        "--enable-auto-tool-choice",
    ):
        assert flag in args, flag
    spec = json.loads(args[args.index("--speculative-config") + 1])
    assert spec == {"method": "mtp", "num_speculative_tokens": 3, "moe_backend": "triton"}
    assert preset.base_model_hf_id == "nvidia/Qwen3.6-35B-A3B-NVFP4"


def test_the_report_command_is_one_quoted_shell_line() -> None:
    """Rapordaki komut kopyalanip kabukta calisir; JSON degeri tek arguman kalir."""
    import shlex

    from app.models.inference import InferenceSession
    from app.services import inference

    preset = next(
        p for p in inference.presets(unified_memory=True) if p.key == inference.SPARK_QWEN_PRESET
    )
    record = InferenceSession(
        name="spark",
        source_json={
            "kind": "model_version",
            "label": "soc v2",
            "base_model_ref": "nvidia/Qwen3.6-35B-A3B-NVFP4",
            "checkpoint_prefix": "runs/r1/checkpoints/step-100",
        },
        engine="vllm",
        config_json=preset.config.model_dump(),
        served_model_name="soc-v2",
    )
    lines = inference.serve_command(record).strip().splitlines()
    assert lines[0] == "# Checkpoint: runs/r1/checkpoints/step-100 (yerel dizine indirin)"
    argv = shlex.split(lines[1])
    assert argv[:3] == ["vllm", "serve", "nvidia/Qwen3.6-35B-A3B-NVFP4"]
    assert argv[argv.index("--lora-modules") + 1] == "soc-v2=./checkpoint"
    spec = json.loads(argv[argv.index("--speculative-config") + 1])
    assert spec["num_speculative_tokens"] == 3


def test_session_config_takes_no_free_form_flags() -> None:
    """Kullanicidan komut dizesi alinmaz: bilinmeyen alan 422."""
    from app.schemas.inference import SessionConfig
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        SessionConfig.model_validate({"extra_args": "--host 0.0.0.0; rm -rf /"})
    with pytest.raises(ValidationError):
        SessionConfig.model_validate({"attention_backend": "flashinfer --x"})
    with pytest.raises(ValidationError, match="tool_call_parser"):
        SessionConfig.model_validate({"enable_auto_tool_choice": True})


def _serve_flags() -> set[str]:
    """training/inference/serve.py'deki bayrak listesi (ice aktarmadan, kaynaktan)."""
    tree = ast.parse((REPO / "training" / "inference" / "serve.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "VLLM_FLAGS":
            call = node.value
            assert isinstance(call, ast.Call)
            return {elt.value for elt in call.args[0].elts}  # type: ignore[attr-defined]
    raise AssertionError("VLLM_FLAGS bulunamadi")


def test_platform_and_container_agree_on_the_vllm_flags() -> None:
    from app.services import inference

    assert _serve_flags() == set(inference.VLLM_FLAGS)


def _serve_module() -> Any:
    import importlib.util
    import sys

    sys.path.insert(0, str(REPO / "training"))
    try:
        spec = importlib.util.spec_from_file_location(
            "akort_serve", REPO / "training" / "inference" / "serve.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(REPO / "training"))


def test_the_container_refuses_a_flag_outside_the_list(tmp_path: Path) -> None:
    serve = _serve_module()
    base = {"served_model_name": "m", "host": "0.0.0.0", "port": 8000}
    with pytest.raises(RuntimeError, match="Izin verilmeyen"):
        serve.vllm_argv({**base, "vllm_args": ["--host", "1.2.3.4"]}, "model", None)
    argv = serve.vllm_argv({**base, "vllm_args": ["--max-model-len", "4096"]}, "org/model", None)
    assert argv[1:3] == ["-m", "vllm.entrypoints.openai.api_server"]
    assert argv[argv.index("--served-model-name") + 1] == "m"

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 12}), encoding="utf-8")
    argv = serve.vllm_argv({**base, "vllm_args": []}, "org/base", adapter)
    # Istemcinin `model` adi adapter'i secer; taban ayri adla yayinlanir.
    assert argv[argv.index("--served-model-name") + 1] == "m-base"
    assert argv[argv.index("--lora-modules") + 1] == f"m={adapter}"
    assert argv[argv.index("--max-lora-rank") + 1] == "16"


def test_a_resident_session_lowers_the_cap_of_later_jobs() -> None:
    """ "Cikarim + bir is": oturumun payi sonraki isin tavanindan duser."""
    from app.core.errors import ConflictError
    from app.services import inference

    assert inference.job_memory_cap(0.75, 0.0, unified_memory=True) == 0.75
    assert inference.job_memory_cap(0.0, 0.0, unified_memory=False) is None
    assert inference.job_memory_cap(0.75, 0.4, unified_memory=True) == pytest.approx(0.55)
    assert inference.job_memory_cap(0.0, 0.4, unified_memory=True) == pytest.approx(0.55)
    with pytest.raises(ConflictError) as raised:
        inference.job_memory_cap(0.75, 0.85, unified_memory=True)
    assert raised.value.code == "inference_memory_reserved"
    # Birlesik bellekte oturumlarin toplami vLLM tarifinin tavanini asamaz.
    assert inference.session_fraction_cap(unified_memory=True) <= 0.5


def test_engines_are_reached_without_publishing_a_port() -> None:
    from app.models.inference import InferenceSession
    from app.services import inference

    record = InferenceSession(id=uuid.uuid4(), provider_kind="local-docker", endpoint_port=8000)
    assert inference.api_base_url(record) == f"http://akort-run-{record.id}:8000"
    assert inference.job_base_url(record) == inference.api_base_url(record)
    host = InferenceSession(id=uuid.uuid4(), provider_kind="local-process", endpoint_port=41234)
    assert inference.job_base_url(host) == "http://127.0.0.1:41234"
    assert inference.api_base_url(host).endswith(":41234")


# --- Birim: kapasite olcumu ve RAG yanitlari -----------------------------------------


def test_benchmark_statistics() -> None:
    from app.workers.inference_benchmark import (
        percentile,
        prompt_text,
        summarize_level,
        with_speedup,
    )

    assert percentile([], 0.5) is None
    assert percentile([10.0, 20.0, 30.0, 40.0], 0.5) == 20.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 0.95) == 40.0
    # Paylasilan on-ek yoksa her istek en bastan farklidir.
    assert prompt_text(1, 64, shared_prefix=False, salt="s") != prompt_text(
        2, 64, shared_prefix=False, salt="s"
    )
    assert prompt_text(1, 64, shared_prefix=True, salt="s") == prompt_text(
        2, 64, shared_prefix=True, salt="s"
    )
    outcome = {
        "ok": True,
        "ttft_ms": 100.0,
        "latency_ms": 1100.0,
        "prompt_tokens": 50,
        "completion_tokens": 101,
        "decode_tok_s": 100.0,
    }
    one = summarize_level(1, [outcome, outcome], wall_seconds=2.0)
    four = summarize_level(4, [outcome] * 4 + [{"ok": False, "error": "HTTP 500"}], 2.0)
    levels = with_speedup([one, four])
    assert one["output_tok_s_total"] == 101.0
    assert four["failed"] == 1 and four["errors"] == ["HTTP 500"]
    assert levels[1]["speedup_vs_1"] == 2.0


def test_rag_answer_metrics_score_only_queries_with_a_reference() -> None:
    from app.services import rag_answers

    messages = rag_answers.build_messages("Soru?", ["birinci", "ikinci"], "sistem")
    assert messages[0] == {"role": "system", "content": "sistem"}
    assert "[1] birinci" in messages[1]["content"] and "[2] ikinci" in messages[1]["content"]
    rows = [
        {"answer": "parola en az 12 karakter", "reference_answer": "parola en az 12 karakter"},
        {"answer": "bilmiyorum", "reference_answer": "oturum 15 dakikada kapanir"},
        {"answer": "referanssiz yanit", "reference_answer": None, "latency_ms": 10.0},
        {"answer": None, "error": "HTTP 500"},
    ]
    rag_answers.score_rows(rows)
    metrics = rag_answers.answer_metrics(rows)
    assert metrics["queries"] == 4 and metrics["answered"] == 3 and metrics["failed"] == 1
    assert metrics["scored"] == 2
    assert metrics["answer_exact_match"] == 0.5
    assert rows[0]["answer_rouge_l"] == 1.0
    assert "answer_rouge_l" not in rows[2]


def test_normalized_answer_scores_ignore_case_and_punctuation() -> None:
    """Canli kosuda bulundu: neredeyse ayni yanit ham ROUGE-L'de 0,22 aliyordu."""
    from app.services import rag_answers

    rows = [
        {
            "answer": "SQL enjeksiyonu, parametreli sorgular kullanılarak önlenir.",
            "reference_answer": "Parametreli sorgular kullanılarak.",
        },
        {"answer": "İSTANBUL", "reference_answer": "istanbul"},
        {"answer": "It is OK", "reference_answer": "it is ok"},
    ]
    rag_answers.score_rows(rows)
    metrics = rag_answers.answer_metrics(rows)
    assert rows[0]["answer_rouge_l"] < 0.25
    assert rows[0]["answer_rouge_l_normalized"] == pytest.approx(2 * 0.5 * 1 / 1.5, abs=1e-4)
    # Turkce I ve Ingilizce I ayni kurala uyar.
    assert rows[1]["answer_rouge_l_normalized"] == 1.0
    assert rows[2]["answer_rouge_l_normalized"] == 1.0
    assert metrics["answer_exact_match"] == 0.0
    assert metrics["answer_exact_match_normalized"] == pytest.approx(0.6667, abs=1e-4)
    assert rag_answers.normalize_answer("  Ilık   SU! ") == "ilik su"


# --- API ------------------------------------------------------------------------------


async def _base_model_id(key: str = "qwen2.5-0.5b-instruct") -> uuid.UUID:
    from app.db.session import session_scope
    from app.models.model import BaseModelCatalog
    from sqlalchemy import select

    async with session_scope() as session:
        return (
            await session.execute(select(BaseModelCatalog.id).where(BaseModelCatalog.key == key))
        ).scalar_one()


@pytest.fixture
def local_process(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, tuple[Any, ...]]]:
    """Mac kurulumu: transformers motoru; kuyruk cagrilari kaydedilir."""
    from app.api.v1 import inference as api
    from app.core.config import settings

    monkeypatch.setattr(settings, "compute_provider", "local-process")
    calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fake_enqueue(function: str, *args: Any, **kwargs: Any) -> str:
        calls.append((function, args))
        return "test"

    monkeypatch.setattr(api, "enqueue", fake_enqueue)
    return calls


async def _ready_session(
    project_id: uuid.UUID, port: int, *, name: str = "deneme", engine: str = "transformers"
) -> uuid.UUID:
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.inference import InferenceSession
    from app.schemas.inference import SessionConfig

    async with session_scope() as session:
        record = InferenceSession(
            project_id=project_id,
            name=name,
            source_json={"kind": "base_model", "label": "Qwen2.5 0.5B", "base_model_ref": "q"},
            engine=engine,
            provider_kind="local-process",
            config_json=SessionConfig(max_model_len=2048).model_dump(),
            served_model_name="qwen-test",
            status="ready",
            ttl_minutes=60,
            ready_at=utcnow(),
            endpoint_port=port,
            container_id=f"process-{port}",
        )
        session.add(record)
        await session.flush()
        return record.id


@pytest.mark.integration
@requires_docker
async def test_the_demo_provider_cannot_open_a_session(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    options = await client.get("/api/v1/inference/options", headers=researcher_headers)
    assert options.status_code == 200
    assert options.json()["supported"] is False
    created = await client.post(
        "/api/v1/inference/sessions",
        json={
            "project_id": str(seeded["project_id"]),
            "name": "deneme",
            "base_model_id": str(await _base_model_id()),
        },
        headers=researcher_headers,
    )
    assert created.status_code == 422
    assert created.json()["code"] == "inference_not_supported"


@pytest.mark.integration
@requires_docker
async def test_a_session_is_queued_with_a_validated_config(
    client: Any,
    researcher_headers: dict[str, str],
    viewer_headers: dict[str, str],
    seeded: dict[str, Any],
    local_process: list[tuple[str, tuple[Any, ...]]],
) -> None:
    payload = {
        "project_id": str(seeded["project_id"]),
        "name": "qwen deneme",
        "base_model_id": str(await _base_model_id()),
        "ttl_minutes": 30,
    }
    # Izleyici oturum acamaz.
    denied = await client.post("/api/v1/inference/sessions", json=payload, headers=viewer_headers)
    assert denied.status_code == 403
    created = await client.post(
        "/api/v1/inference/sessions", json=payload, headers=researcher_headers
    )
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["status"] == "queued" and body["engine"] == "transformers"
    assert body["base_path"] == f"/api/v1/inference/sessions/{body['id']}/v1"
    # transformers motoru bellek payi ayirmaz (MPS'te CUDA tavani yok).
    assert body["memory_fraction"] == 0.0
    assert local_process[-1] == ("start_inference_session", (body["id"],))

    # Yalnizca cikarim icin kataloglanmis NVFP4 modeli Mac'te acilmaz.
    nvfp4 = await client.post(
        "/api/v1/inference/sessions",
        json={**payload, "base_model_id": str(await _base_model_id("qwen3.6-35b-a3b-nvfp4"))},
        headers=researcher_headers,
    )
    assert nvfp4.status_code == 422 and nvfp4.json()["code"] == "inference_engine_mismatch"
    # Ne metin ureten ne gomme/yeniden siralama yapan model sunulmaz (siniflandirici).
    classifier = await client.post(
        "/api/v1/inference/sessions",
        json={**payload, "base_model_id": str(await _base_model_id("deberta-v3-base"))},
        headers=researcher_headers,
    )
    assert classifier.status_code == 422
    assert classifier.json()["code"] == "inference_model_not_servable"
    # Gomme modeli artik gomme oturumu olarak acilir (Belgelerle sohbet, ADR-0016).
    embed = await client.post(
        "/api/v1/inference/sessions",
        json={**payload, "base_model_id": str(await _base_model_id("bge-m3"))},
        headers=researcher_headers,
    )
    assert embed.status_code == 201 and embed.json()["engine"] == "pooling"
    # Iki kaynak birden ya da hic kaynak: 422.
    both = await client.post(
        "/api/v1/inference/sessions",
        json={**payload, "model_version_id": str(uuid.uuid4())},
        headers=researcher_headers,
    )
    assert both.status_code == 422
    too_long = await client.post(
        "/api/v1/inference/sessions",
        json={**payload, "ttl_minutes": 10_000},
        headers=researcher_headers,
    )
    assert too_long.status_code == 422 and too_long.json()["code"] == "inference_ttl_too_long"


@pytest.mark.integration
@requires_docker
async def test_vllm_sessions_cannot_overbook_unified_memory(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api.v1 import inference as api
    from app.core.config import settings
    from app.services import inference

    monkeypatch.setattr(settings, "compute_provider", "local-docker")

    async def unified(_session: Any) -> bool:
        return True

    async def fake_enqueue(*args: Any, **kwargs: Any) -> str:
        return "test"

    monkeypatch.setattr(inference, "unified_memory", unified)
    monkeypatch.setattr(api, "enqueue", fake_enqueue)
    payload = {
        "project_id": str(seeded["project_id"]),
        "name": "spark oturumu",
        "base_model_id": str(await _base_model_id("qwen3.6-35b-a3b-nvfp4")),
        "preset": "spark-qwen36-nvfp4",
    }
    first = await client.post(
        "/api/v1/inference/sessions", json=payload, headers=researcher_headers
    )
    assert first.status_code == 201, first.text
    assert first.json()["memory_fraction"] == 0.4
    assert first.json()["config_json"]["moe_backend"] == "marlin"
    # Ikinci 0.4: toplam 0.8 > 0.5 (birlesik bellekte vLLM tavani).
    second = await client.post(
        "/api/v1/inference/sessions", json=payload, headers=researcher_headers
    )
    assert second.status_code == 409 and second.json()["code"] == "inference_memory_cap"


@pytest.mark.integration
@requires_docker
async def test_the_proxy_pins_the_model_and_relays_streams(
    client: Any,
    researcher_headers: dict[str, str],
    viewer_headers: dict[str, str],
    seeded: dict[str, Any],
    engine: tuple[_Engine, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import settings

    # API testte host'tadir: motor host'ta 127.0.0.1'de.
    monkeypatch.setattr(settings, "inference_host_alias", "127.0.0.1")
    state, port = engine
    session_id = await _ready_session(seeded["project_id"], port)
    base = f"/api/v1/inference/sessions/{session_id}/v1"

    # Uretim paylasilan GPU'yu kullanir: izleyici (viewer) uretemez, listeyi gorur.
    viewer_reply = await client.post(
        f"{base}/chat/completions",
        json={"messages": [{"role": "user", "content": "x"}], "max_tokens": 4},
        headers=viewer_headers,
    )
    assert viewer_reply.status_code == 403
    assert (await client.get(f"{base}/models", headers=viewer_headers)).status_code == 200

    reply = await client.post(
        f"{base}/chat/completions",
        json={"model": "baska-model", "messages": [{"role": "user", "content": "selam"}]},
        headers=researcher_headers,
    )
    assert reply.status_code == 200, reply.text
    assert reply.json()["choices"][0]["message"]["content"] == "yanit metni"
    # Istemci baska bir model adi yazsa da oturumun modeli kullanilir.
    assert state.requests[-1]["body"]["model"] == "qwen-test"

    async with client.stream(
        "POST",
        f"{base}/chat/completions",
        json={"messages": [{"role": "user", "content": "x"}], "max_tokens": 3, "stream": True},
        headers=researcher_headers,
    ) as stream:
        assert stream.status_code == 200
        assert stream.headers["content-type"].startswith("text/event-stream")
        text = (await stream.aread()).decode()
    assert text.count("data:") == 4 and text.strip().endswith("[DONE]")

    models = await client.get(f"{base}/models", headers=researcher_headers)
    assert models.json()["data"][0]["id"] == "qwen-test"

    too_long = await client.post(
        f"{base}/chat/completions",
        json={"messages": [{"role": "user", "content": "x"}], "max_tokens": 999_999},
        headers=researcher_headers,
    )
    assert too_long.status_code == 422 and too_long.json()["code"] == "inference_bad_max_tokens"


@pytest.mark.integration
@requires_docker
async def _stop_all_sessions() -> None:
    """Pay tavanini baska oturumlar doldurmasin (kuyruktaki oturum durdurulunca hemen kapanmaz)."""
    from app.db.session import session_scope
    from app.models.inference import InferenceSession
    from app.services import inference
    from sqlalchemy import update

    async with session_scope() as session:
        await session.execute(
            update(InferenceSession)
            .where(InferenceSession.status.in_(inference.ACTIVE))
            .values(status="stopped")
        )


async def test_a_thinking_template_gets_the_reasoning_parser_by_default(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qwen3 ince ayari ayristiricisiz sohbette `<think></think>` gosteriyordu (Spark)."""
    from app.api.v1 import inference as api
    from app.core.config import settings
    from app.services import inference

    monkeypatch.setattr(settings, "compute_provider", "local-docker")

    async def discrete(_session: Any) -> bool:
        return False

    async def fake_enqueue(*args: Any, **kwargs: Any) -> str:
        return "test"

    monkeypatch.setattr(inference, "unified_memory", discrete)
    monkeypatch.setattr(api, "enqueue", fake_enqueue)

    async def open_session(key: str, **extra: Any) -> dict[str, Any]:
        response = await client.post(
            "/api/v1/inference/sessions",
            json={
                "project_id": str(seeded["project_id"]),
                "name": f"ayristirici {key}",
                "base_model_id": str(await _base_model_id(key)),
                **extra,
            },
            headers=researcher_headers,
        )
        assert response.status_code == 201, response.text
        await _stop_all_sessions()
        return response.json()

    await _stop_all_sessions()

    hybrid = await open_session("qwen3-1.7b")
    assert hybrid["config_json"]["reasoning_parser"] == "qwen3"
    assert hybrid["source_json"]["reasoning_parser_from"] == "chat_template"
    # Sablonu dusunme blogu yazmayan model: ayristirici cevabi bosaltirdi.
    plain = await open_session("qwen3-4b-instruct-2507")
    assert plain["config_json"]["reasoning_parser"] is None
    # Kullanici ayari acikca bos birakti: dokunulmaz.
    explicit = await open_session("qwen3-1.7b", config={"reasoning_parser": None})
    assert explicit["config_json"]["reasoning_parser"] is None
    assert "reasoning_parser_from" not in explicit["source_json"]


async def test_an_unreachable_or_unready_session_fails_clearly(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.inference import InferenceSession

    monkeypatch.setattr(settings, "inference_host_alias", "127.0.0.1")
    session_id = await _ready_session(seeded["project_id"], 1)  # kimse dinlemiyor
    url = f"/api/v1/inference/sessions/{session_id}/v1/chat/completions"
    body = {"messages": [{"role": "user", "content": "x"}]}
    down = await client.post(url, json=body, headers=researcher_headers)
    assert down.status_code == 502 and down.json()["code"] == "inference_unreachable"
    async with session_scope() as session:
        record = await session.get(InferenceSession, session_id)
        assert record is not None
        record.status = "starting"
    early = await client.post(url, json=body, headers=researcher_headers)
    assert early.status_code == 409 and early.json()["code"] == "inference_not_ready"


@pytest.mark.integration
@requires_docker
async def test_a_benchmark_measures_every_level_against_the_engine(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    engine: tuple[_Engine, int],
    local_process: list[tuple[str, tuple[Any, ...]]],
) -> None:
    from app.workers.inference_benchmark import run_inference_benchmark

    _state, port = engine
    session_id = await _ready_session(seeded["project_id"], port)
    created = await client.post(
        f"/api/v1/inference/sessions/{session_id}/benchmarks",
        json={
            "concurrency_levels": [4, 1],
            "requests_per_level": 4,
            "input_tokens": 64,
            "output_tokens": 6,
        },
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    benchmark_id = created.json()["id"]
    assert created.json()["config_json"]["concurrency_levels"] == [1, 4]
    assert local_process[-1] == ("run_inference_benchmark", (benchmark_id,))
    # Suren olcum varken ikincisi reddedilir (ayni motoru paylasirlardi).
    again = await client.post(
        f"/api/v1/inference/sessions/{session_id}/benchmarks",
        json={"concurrency_levels": [1]},
        headers=researcher_headers,
    )
    assert again.status_code == 409

    result = await run_inference_benchmark({}, benchmark_id)
    assert result["status"] == "completed"
    detail = (
        await client.get(f"/api/v1/inference/benchmarks/{benchmark_id}", headers=researcher_headers)
    ).json()
    levels = detail["results_json"]["levels"]
    assert [level["concurrency"] for level in levels] == [1, 4]
    for level in levels:
        assert level["succeeded"] == 4 and level["failed"] == 0
        assert level["completion_tokens_mean"] == 6.0
        assert level["prompt_tokens_mean"] == 40.0
        assert level["ttft_ms"]["p50"] is not None
    assert levels[0]["speedup_vs_1"] == 1.0
    assert detail["session_snapshot_json"]["served_model_name"] == "qwen-test"

    too_long = await client.post(
        f"/api/v1/inference/sessions/{session_id}/benchmarks",
        json={"input_tokens": 4000, "output_tokens": 128},
        headers=researcher_headers,
    )
    assert too_long.status_code == 422


@pytest.mark.integration
@requires_docker
async def test_the_report_and_deletion(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    local_process: list[tuple[str, tuple[Any, ...]]],
) -> None:
    from app.db.session import session_scope
    from app.models.inference import InferenceSession

    session_id = await _ready_session(seeded["project_id"], 1, name="rapor oturumu")
    report = await client.get(
        f"/api/v1/inference/sessions/{session_id}/report", headers=researcher_headers
    )
    assert report.status_code == 200
    archive = zipfile.ZipFile(io.BytesIO(report.content))
    assert set(archive.namelist()) == {
        "README.md",
        "manifest.json",
        "serve-command.txt",
        "benchmarks.json",
        "evaluations.json",
    }
    manifest = json.loads(archive.read("manifest.json"))
    assert manifest["session"]["served_model_name"] == "qwen-test"
    # Tek satirlik, kabukta calisan vLLM karsiligi (transformers oturumunda da).
    command = archive.read("serve-command.txt").decode().strip().splitlines()
    assert command[0].startswith("# Bu oturum transformers")
    assert command[-1].startswith("vllm serve q --host 127.0.0.1 --port 8000")
    assert "--served-model-name qwen-test" in command[-1]

    # Acik oturum silinmez; durdurma istegi kuyruga gider.
    active = await client.request(
        "DELETE",
        f"/api/v1/inference/sessions/{session_id}",
        json={"confirm_name": "rapor oturumu"},
        headers=researcher_headers,
    )
    assert active.status_code == 409
    stopped = await client.post(
        f"/api/v1/inference/sessions/{session_id}/stop", headers=researcher_headers
    )
    assert stopped.status_code == 200 and stopped.json()["stop_requested_at"]
    assert local_process[-1] == ("stop_inference_session", (str(session_id),))
    async with session_scope() as session:
        record = await session.get(InferenceSession, session_id)
        assert record is not None
        record.status = "stopped"
    wrong = await client.request(
        "DELETE",
        f"/api/v1/inference/sessions/{session_id}",
        json={"confirm_name": "yanlis"},
        headers=researcher_headers,
    )
    assert wrong.status_code == 422
    deleted = await client.request(
        "DELETE",
        f"/api/v1/inference/sessions/{session_id}",
        json={"confirm_name": "rapor oturumu"},
        headers=researcher_headers,
    )
    assert deleted.status_code == 200


# --- Isciler: baslatma, canli tutma ---------------------------------------------------


class _ProcessProvider(ComputeProvider):
    """Gercek HTTP motoru baslatan saglayici (motor = test sunucusu)."""

    kind = "local-process"

    def __init__(self, *, healthy: bool = True) -> None:
        self.state = _Engine()
        self.state.healthy = healthy
        self.server: ThreadingHTTPServer | None = None
        self.handle = ""
        self.terminated: list[str] = []
        self.spec: RunSpec | None = None

    async def launch(self, spec: RunSpec) -> LaunchResult:
        self.spec = spec
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", int(spec.config["port"])), _handler(self.state)
        )
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.handle = f"process-{spec.config['port']}"
        return LaunchResult(container_id=self.handle, started=True)

    async def list_workloads(self) -> list[Workload]:
        if self.server is None:
            return []
        return [Workload(self.handle, None, None, "inference-transformers", True, None)]

    async def terminate(self, handle: str, *, grace_seconds: int) -> None:
        # Onceki testlerden kalan oturumlarin tutamaclari bu motoru kapatmaz.
        if handle != self.handle:
            return
        self.terminated.append(handle)
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None

    async def tail_logs(self, handle: str, *, lines: int = 200) -> str:
        return "[serve] Dinleniyor"

    async def describe_node(self) -> Any:  # pragma: no cover
        raise NotImplementedError

    async def stream_logs(self, container_id: str) -> Any:  # pragma: no cover
        raise NotImplementedError

    async def wait(self, container_id: str) -> Any:  # pragma: no cover
        raise NotImplementedError

    async def cancel(self, container_id: str, *, grace_seconds: int) -> None:  # pragma: no cover
        return None

    async def cleanup(self, container_id: str) -> None:  # pragma: no cover
        return None

    async def sample_gpu(self, device_index: int | None = None) -> Any:  # pragma: no cover
        return None

    async def image_fingerprint(self, image_ref: str) -> dict[str, Any]:  # pragma: no cover
        return {}


async def _queued_session(project_id: uuid.UUID, base_model_ref: str = "q") -> uuid.UUID:
    from app.db.session import session_scope
    from app.models.inference import InferenceSession
    from app.schemas.inference import SessionConfig

    async with session_scope() as session:
        record = InferenceSession(
            project_id=project_id,
            name="baslatma",
            source_json={"kind": "base_model", "label": "Qwen", "base_model_ref": base_model_ref},
            engine="transformers",
            provider_kind="local-process",
            config_json=SessionConfig().model_dump(),
            served_model_name="qwen-test",
            status="queued",
            ttl_minutes=30,
        )
        session.add(record)
        await session.flush()
        return record.id


@pytest.mark.integration
@requires_docker
async def test_the_starter_waits_for_health_then_hands_the_lease_over(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.inference import InferenceSession
    from app.services.queue import get_redis
    from app.workers import inference_runner, supervision

    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    monkeypatch.setattr(settings, "s3_credential_mode", "root")
    provider = _ProcessProvider()
    monkeypatch.setattr(inference_runner, "get_provider", lambda: provider)
    monkeypatch.setattr(inference_runner, "HEALTH_POLL_SECONDS", 0.05)
    session_id = await _queued_session(seeded["project_id"])

    result = await inference_runner.start_inference_session({}, str(session_id))
    assert result == {"status": "ready"}
    assert provider.spec is not None
    assert provider.spec.template_key == "inference-transformers"
    assert provider.spec.log_file and provider.spec.log_file.endswith("engine.log")
    # P8: herkese acik/yerel modelli oturuma HF token'i verilmez.
    assert provider.spec.hf_access == "none"
    # Motor yalnizca bu makineye baglanir.
    assert provider.spec.config["host"] == "127.0.0.1"
    async with session_scope() as session:
        record = await session.get(InferenceSession, session_id)
        assert record is not None
        assert record.status == "ready" and record.expires_at is not None
        assert record.load_seconds is not None and record.container_id == provider.handle
    redis = await get_redis()
    # Kira devredildi: gorev bitti ama motor sahipsiz sayilmaz.
    assert await redis.exists(supervision.lease_key(provider.handle))

    # Canli tutma: saglikli -> kira yenilenir.
    kept = await inference_runner.keep_inference_sessions({})
    assert kept["kept"] >= 1

    # Suresi dolan oturum durdurulur ve kira birakilir.
    async with session_scope() as session:
        record = await session.get(InferenceSession, session_id)
        assert record is not None
        record.expires_at = record.ready_at
    await inference_runner.keep_inference_sessions({})
    async with session_scope() as session:
        record = await session.get(InferenceSession, session_id)
        assert record is not None
        assert record.status == "stopped" and record.error_code == "ttl_expired"
    assert provider.terminated == [provider.handle]
    assert not await redis.exists(supervision.lease_key(provider.handle))
    await asyncio.sleep(0)


@pytest.mark.integration
@requires_docker
async def test_an_engine_that_dies_while_loading_fails_the_session(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.inference import InferenceSession
    from app.workers import inference_runner

    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    monkeypatch.setattr(settings, "s3_credential_mode", "root")
    provider = _ProcessProvider(healthy=False)

    async def dead(_provider: Any, _handle: Any) -> bool:
        return False

    monkeypatch.setattr(inference_runner, "get_provider", lambda: provider)
    monkeypatch.setattr(inference_runner, "_alive", dead)
    monkeypatch.setattr(inference_runner, "HEALTH_POLL_SECONDS", 0.05)
    session_id = await _queued_session(seeded["project_id"])
    result = await inference_runner.start_inference_session({}, str(session_id))
    assert result["status"] == "failed"
    async with session_scope() as session:
        record = await session.get(InferenceSession, session_id)
        assert record is not None
        assert record.status == "failed" and record.error_code == "exited"
        assert "--- son cikti ---" in (record.error_message or "")
    from app.services import failure_text

    found = failure_text.describe(failure_text.INFERENCE, record.error_message, record.error_code)
    assert found is not None and found["code"] == "inference_exited"


@pytest.mark.integration
@requires_docker
async def test_an_unsupervised_session_is_closed_by_the_reaper(seeded: dict[str, Any]) -> None:
    from app.db.session import session_scope
    from app.models.inference import InferenceSession
    from app.workers import supervision

    session_id = await _ready_session(seeded["project_id"], 1)
    await supervision.mark_interrupted(
        Workload("process-1", str(session_id), str(session_id), "inference-vllm", True, None),
        supervision.REASON_UNSUPERVISED,
    )
    async with session_scope() as session:
        record = await session.get(InferenceSession, session_id)
        assert record is not None
        assert record.status == "failed" and record.error_code == "interrupted"


# --- Olcumlerle baglanti --------------------------------------------------------------


@pytest.mark.integration
@requires_docker
async def test_an_evaluation_can_target_a_session(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tahminler oturumun ucundan uretilir; hedefin kimligi kayitta kalir."""
    from app.api.v1 import evaluations as evaluations_api
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.evaluation import EvaluationRun
    from app.workers.evaluation_runner import _build_spec

    from .test_evaluation_split import _dataset_version

    monkeypatch.setattr(settings, "compute_provider", "local-process")
    calls: list[Any] = []

    async def fake_enqueue(*args: Any, **kwargs: Any) -> str:
        calls.append(args)
        return "test"

    monkeypatch.setattr(evaluations_api, "enqueue", fake_enqueue)
    version_id = await _dataset_version(
        seeded["project_id"], {"train": 8, "validation": 2, "test": 2}, task_type="llm-sft"
    )
    suite = await client.post(
        "/api/v1/evaluation-suites",
        json={
            "project_id": str(seeded["project_id"]),
            "name": f"oturum-{uuid.uuid4().hex[:4]}",
            "task_type": "llm-sft",
            "dataset_version_id": str(version_id),
            "metric_config": {"split": "validation"},
        },
        headers=researcher_headers,
    )
    assert suite.status_code == 201, suite.text
    suite_id = suite.json()["id"]
    session_id = await _ready_session(seeded["project_id"], 45678)
    created = await client.post(
        "/api/v1/evaluation-runs",
        json={"suite_id": suite_id, "inference_session_id": str(session_id)},
        headers=researcher_headers,
    )
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["inference_session_id"] == str(session_id)
    assert body["target_json"]["kind"] == "inference_session"
    async with session_scope() as session:
        run = await session.get(EvaluationRun, uuid.UUID(body["id"]))
        assert run is not None
        spec = await _build_spec(session, run)
    assert spec["endpoint"] == {"base_url": "http://127.0.0.1:45678", "model": "qwen-test"}
    assert spec["checkpoint_prefix"] is None

    listed = await client.get(
        "/api/v1/evaluation-runs",
        params={"project_id": str(seeded["project_id"])},
        headers=researcher_headers,
    )
    names = {item["id"]: item["model_name"] for item in listed.json()["items"]}
    assert names[body["id"]] == "deneme · Qwen2.5 0.5B"

    ambiguous = await client.post(
        "/api/v1/evaluation-runs",
        json={
            "suite_id": suite_id,
            "inference_session_id": str(session_id),
            "model_version_id": str(uuid.uuid4()),
        },
        headers=researcher_headers,
    )
    assert ambiguous.status_code == 422


@pytest.mark.integration
@requires_docker
async def test_archiving_a_project_stops_its_sessions(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Arsivlenen projenin oturumu TTL'e kadar bellek tutmaz."""
    from app.api.v1 import projects as projects_api
    from app.db.session import session_scope
    from app.models.inference import InferenceSession

    calls: list[tuple[Any, ...]] = []

    async def fake_enqueue(*args: Any, **kwargs: Any) -> str:
        calls.append(args)
        return "test"

    monkeypatch.setattr(projects_api, "enqueue", fake_enqueue)
    name = f"arsiv-{uuid.uuid4().hex[:6]}"
    project = await client.post(
        "/api/v1/projects", json={"name": name, "domain": "general"}, headers=admin_headers
    )
    assert project.status_code == 201, project.text
    project_id = uuid.UUID(project.json()["id"])
    ready = await _ready_session(project_id, 45999)
    queued = await _queued_session(project_id)

    archived = await client.post(
        f"/api/v1/projects/{project_id}/archive",
        json={"confirm_name": name},
        headers=admin_headers,
    )
    assert archived.status_code == 200, archived.text
    assert sorted(args[1] for args in calls) == sorted([str(ready), str(queued)])
    assert all(args[0] == "stop_inference_session" for args in calls)
    async with session_scope() as session:
        for session_id in (ready, queued):
            record = await session.get(InferenceSession, session_id)
            assert record is not None and record.stop_requested_at is not None


@pytest.mark.integration
@requires_docker
async def test_a_gated_session_gets_the_download_token_only(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P8: kapali taban modelli oturum indirme token'ini alir (yayin token'ini degil)."""
    from app.core.config import settings
    from app.workers import inference_runner

    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    monkeypatch.setattr(settings, "s3_credential_mode", "root")
    provider = _ProcessProvider()
    monkeypatch.setattr(inference_runner, "get_provider", lambda: provider)
    monkeypatch.setattr(inference_runner, "HEALTH_POLL_SECONDS", 0.05)
    session_id = await _queued_session(
        seeded["project_id"], base_model_ref="meta-llama/Llama-3.2-1B-Instruct"
    )
    await inference_runner.start_inference_session({}, str(session_id))
    assert provider.spec is not None and provider.spec.hf_access == "download"
    await provider.terminate(provider.handle, grace_seconds=0)


def test_closed_book_baseline_asks_the_bare_question() -> None:
    """`context_top_n=0`: ayni sorgu ve puanlamayla RAG'siz taban cizgisi.

    Hukuk: ince ayarli model baglamsiz egitildi; "RAG ne kazandiriyor"u ayni
    olcumle gormek icin soru, egitimdeki gibi yalin sorulur.
    """
    from app.services import rag_answers

    assert rag_answers.build_messages("Soru?", [], None, closed_book=True) == [
        {"role": "user", "content": "Soru?"}
    ]
    explicit = rag_answers.build_messages("Soru?", [], "Hukukcu gibi yanitla.", closed_book=True)
    assert explicit[0] == {"role": "system", "content": "Hukukcu gibi yanitla."}
    # Getirme bos dondu: kapali kitap DEGIL, model bos baglamla sorulur.
    empty = rag_answers.build_messages("Soru?", [], None)
    assert empty[0] == {"role": "system", "content": rag_answers.DEFAULT_SYSTEM_PROMPT}
    assert empty[1]["content"].startswith("Bağlam:")


async def test_zero_context_is_not_silently_turned_into_five(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib

    from app.services import rag_answers
    from app.workers import rag_runner

    sent: list[list[dict[str, str]]] = []

    async def fake_generate(
        _client: Any, _url: str, _model: str, messages: list[dict[str, str]], **_: Any
    ) -> dict[str, Any]:
        sent.append(messages)
        return {"answer": "cevap", "latency_ms": 1.0}

    @contextlib.asynccontextmanager
    async def no_db() -> Any:
        class _Session:
            async def execute(self, *_a: Any, **_k: Any) -> Any:
                return SimpleNamespace(all=lambda: [(3, "Kanun metni")])

        yield _Session()

    monkeypatch.setattr(rag_answers, "generate", fake_generate)
    monkeypatch.setattr(rag_runner, "session_scope", no_db)
    queries = [{"query": "TCK'nin amaci?", "reference_answer": "cevap"}]
    per_query: list[dict[str, Any]] = [{}]
    result = await rag_runner._answer_queries(
        ("http://motor", "hukuk"),
        queries,
        {0: [(3, 0.9)]},
        per_query,
        uuid.uuid4(),
        {"context_top_n": 0},
    )
    assert sent == [[{"role": "user", "content": "TCK'nin amaci?"}]]
    assert result["context_top_n"] == 0 and result["closed_book"] is True

    sent.clear()
    await rag_runner._answer_queries(
        ("http://motor", "hukuk"), queries, {0: [(3, 0.9)]}, [{}], uuid.uuid4(), {}
    )
    assert "[1] Kanun metni" in sent[0][1]["content"], "varsayilan hala 5 parca"


def test_served_model_names_fold_turkish_letters() -> None:
    """Canli: "hukuk veri seti egitim v1" -> "hukuk-veri-seti-e-itim-v1" oluyordu."""
    from app.services.inference import _safe_name

    assert _safe_name("hukuk veri seti eğitim v1") == "hukuk-veri-seti-egitim-v1"
    assert _safe_name("Şirket İçi Çağrı Özeti") == "sirket-ici-cagri-ozeti"
    assert _safe_name("Qwen/Qwen2.5-1.5B-Instruct") == "qwen-qwen2.5-1.5b-instruct"
    assert _safe_name("ğğğ") == "ggg" and _safe_name("!!!") == "model"


def _model_version_record(**source: Any) -> Any:
    from app.models.inference import InferenceSession

    return InferenceSession(
        name="soc",
        source_json={
            "kind": "model_version",
            "label": "soc v2",
            "base_model_ref": "Qwen/Qwen2.5-0.5B-Instruct",
            "checkpoint_prefix": "runs/r1/checkpoints/step-100",
            **source,
        },
        engine="vllm",
        config_json={},
        served_model_name="soc-v2",
    )


def test_a_full_weight_version_is_served_without_lora_flags() -> None:
    """Tam agirlikli versiyonda da `--enable-lora` yaziyordu; komut calismazdi."""
    import shlex

    from app.services import inference

    argv = shlex.split(
        inference.serve_command(_model_version_record(weights="full")).splitlines()[-1]
    )
    assert argv[:3] == ["vllm", "serve", "./checkpoint"]
    assert "--enable-lora" not in argv and "--lora-modules" not in argv
    assert argv[argv.index("--served-model-name") + 1] == "soc-v2"


@pytest.mark.parametrize(("rank", "expected"), [(64, "64"), (24, "32"), (None, None)])
def test_a_lora_version_names_its_rank(rank: int | None, expected: str | None) -> None:
    """vLLM varsayilani 16; daha buyuk rank'li adapter `--max-lora-rank` olmadan yuklenmez."""
    import shlex

    from app.services import inference

    source = {"weights": "lora", **({"lora_rank": rank} if rank else {})}
    argv = shlex.split(inference.serve_command(_model_version_record(**source)).splitlines()[-1])
    assert argv[argv.index("--lora-modules") + 1] == "soc-v2=./checkpoint"
    if expected is None:
        assert "--max-lora-rank" not in argv
    else:
        assert argv[argv.index("--max-lora-rank") + 1] == expected


@pytest.mark.parametrize(
    ("files", "weights"),
    [
        (["adapter_config.json", "adapter_model.safetensors", "tokenizer.json"], "lora"),
        (["config.json", "model.safetensors"], "full"),
        (["sub/adapter_config.json", "config.json"], "lora"),
        ([], None),
    ],
)
def test_the_checkpoint_manifest_tells_the_weight_kind(
    files: list[str], weights: str | None
) -> None:
    from app.services import inference

    assert inference.checkpoint_weights({"files": files}) == weights
    assert inference.checkpoint_weights(None) is None


def test_the_report_rounds_ranks_like_the_serving_script() -> None:
    """Rapor ile konteyner ayni rank listesini kullanmali."""
    from app.services import inference

    tree = ast.parse((REPO / "training" / "inference" / "serve.py").read_text(encoding="utf-8"))
    ranks = next(
        ast.literal_eval(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "LORA_RANKS"
    )
    assert tuple(ranks) == inference.VLLM_LORA_RANKS


async def _version_with_checkpoint(project_id: Any, files: list[str], lora_r: int) -> Any:
    from app.db.session import session_scope
    from app.models.model import FineTunedModel, ModelVersion
    from app.models.outputs import Checkpoint
    from app.models.training import TrainingJob, TrainingRun

    async with session_scope() as session:
        job = TrainingJob(
            project_id=project_id,
            name=f"serve-{uuid.uuid4().hex[:6]}",
            template_key="llm-sft-lora",
            config_json={"lora_r": lora_r},
            status="completed",
            stage="done",
            provider_kind="mock",
        )
        session.add(job)
        await session.flush()
        run = TrainingRun(job_id=job.id, project_id=project_id, seed=42)
        session.add(run)
        await session.flush()
        checkpoint = Checkpoint(
            run_id=run.id,
            step=20,
            s3_prefix=f"runs/{run.id}/checkpoints/step-20",
            size_bytes=2048,
            manifest_json={"files": files},
        )
        model = FineTunedModel(
            project_id=project_id,
            name=f"serve-{uuid.uuid4().hex[:6]}",
            task_type="llm-sft",
            modality="text",
        )
        session.add_all([checkpoint, model])
        await session.flush()
        version = ModelVersion(
            fine_tuned_model_id=model.id,
            version_no=1,
            source_run_id=run.id,
            source_checkpoint_id=checkpoint.id,
            status="draft",
        )
        session.add(version)
        await session.flush()
        return version.id


@pytest.mark.integration
@requires_docker
@pytest.mark.parametrize(
    ("files", "expected"),
    [
        (
            ["adapter_config.json", "adapter_model.safetensors"],
            {"weights": "lora", "lora_rank": 64},
        ),
        (["config.json", "model.safetensors"], {"weights": "full"}),
        ([], {}),
    ],
)
async def test_the_session_source_records_the_weight_kind(
    seeded: dict[str, Any], files: list[str], expected: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.schemas.inference import SessionCreate
    from app.services import inference

    version_id = await _version_with_checkpoint(seeded["project_id"], files, lora_r=64)
    async with session_scope() as session:
        source, _ = await inference.resolve_source(
            session,
            SessionCreate(
                project_id=seeded["project_id"], name="kaynak", model_version_id=version_id
            ),
        )
    assert {key: source[key] for key in ("weights", "lora_rank") if key in source} == expected


# --- Birlestirilmis disa aktarimdan oturum ------------------------------------------


async def _merged_export(version_id: Any, project_id: Any, *, target: str) -> tuple[str, str]:
    """Versiyona tamamlanmis bir birlestirilmis disa aktarim ekler: (kimlik, onek)."""
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.outputs import Artifact, ExportJob

    async with session_scope() as session:
        job = ExportJob(
            project_id=project_id,
            model_version_id=version_id,
            target=target,
            status="completed",
            finished_at=utcnow(),
        )
        session.add(job)
        await session.flush()
        prefix = f"exports/{version_id}/{target}/{job.id}/merged"
        session.add(
            Artifact(
                export_job_id=job.id,
                model_version_id=version_id,
                type="merged-model",
                name="merged",
                s3_key=f"{prefix}/_manifest.json",
                bucket="exports",
            )
        )
        return str(job.id), prefix


async def _resolve(project_id: Any, version_id: Any, weights: str) -> dict[str, Any]:
    from app.db.session import session_scope
    from app.schemas.inference import SessionCreate
    from app.services import inference

    async with session_scope() as session:
        source, _ = await inference.resolve_source(
            session,
            SessionCreate(
                project_id=project_id,
                name="kaynak",
                model_version_id=version_id,
                weights=weights,  # type: ignore[arg-type]
            ),
        )
    return source


LORA_FILES = ["adapter_config.json", "adapter_model.safetensors"]


@pytest.mark.integration
@requires_docker
async def test_a_lora_version_is_served_from_its_merged_export(seeded: dict[str, Any]) -> None:
    """`auto`: tamamlanmis birlestirilmis disa aktarim varsa LoRA'siz sunulur; en yenisi."""
    project_id = seeded["project_id"]
    version_id = await _version_with_checkpoint(project_id, LORA_FILES, lora_r=16)

    plain = await _resolve(project_id, version_id, "auto")
    assert plain["weights"] == "lora" and "merged_prefix" not in plain

    await _merged_export(version_id, project_id, target="merged-safetensors")
    export_id, prefix = await _merged_export(version_id, project_id, target="vllm-ready")
    merged = await _resolve(project_id, version_id, "auto")
    assert merged["weights"] == "merged"
    assert merged["merged_export_id"] == export_id
    assert merged["merged_prefix"] == prefix and merged["merged_bucket"] == "exports"
    assert "lora_rank" not in merged and merged["weights_requested"] == "auto"
    # Kaynagin izi: versiyonun checkpoint'i kayitta kalir.
    assert merged["checkpoint_prefix"].startswith("runs/")

    forced = await _resolve(project_id, version_id, "adapter")
    assert forced["weights"] == "lora" and forced["lora_rank"] == 16
    assert "merged_prefix" not in forced


@pytest.mark.integration
@requires_docker
async def test_an_unmet_weights_choice_is_refused(seeded: dict[str, Any]) -> None:
    from app.core.errors import ValidationError

    project_id = seeded["project_id"]
    lora = await _version_with_checkpoint(project_id, LORA_FILES, lora_r=16)
    with pytest.raises(ValidationError) as missing:
        await _resolve(project_id, lora, "merged")
    assert missing.value.code == "inference_no_merged_export"

    full = await _version_with_checkpoint(project_id, ["config.json", "model.safetensors"], 16)
    assert (await _resolve(project_id, full, "auto"))["weights"] == "full"
    for choice in ("adapter", "merged"):
        with pytest.raises(ValidationError) as wrong:
            await _resolve(project_id, full, choice)
        assert wrong.value.code == "inference_weights_not_applicable"


def test_a_base_model_session_takes_no_weights_choice() -> None:
    from app.schemas.inference import SessionCreate

    with pytest.raises(ValueError, match="Agirlik secimi"):
        SessionCreate(
            project_id=uuid.uuid4(), name="taban", base_model_id=uuid.uuid4(), weights="merged"
        )


def test_the_report_serves_the_merged_directory() -> None:
    import shlex

    from app.services import inference

    record = _model_version_record(
        weights="merged", merged_prefix="exports/v/vllm-ready/e/merged", lora_rank=16
    )
    lines = inference.serve_command(record).splitlines()
    argv = shlex.split(lines[-1])
    assert argv[:3] == ["vllm", "serve", "./merged"]
    assert "--enable-lora" not in argv and "--max-lora-rank" not in argv
    assert any("exports/v/vllm-ready/e/merged" in line for line in lines[:-1])


@pytest.mark.integration
@requires_docker
async def test_a_merged_export_being_loaded_cannot_be_deleted(seeded: dict[str, Any]) -> None:
    from app.core.errors import ConflictError
    from app.db.session import session_scope
    from app.models.inference import InferenceSession
    from app.models.outputs import ExportJob
    from app.services import exports

    project_id = seeded["project_id"]
    version_id = await _version_with_checkpoint(project_id, LORA_FILES, lora_r=16)
    export_id, prefix = await _merged_export(version_id, project_id, target="merged-safetensors")
    async with session_scope() as session:
        record = InferenceSession(
            project_id=project_id,
            name="yukleniyor",
            source_json={
                "kind": "model_version",
                "weights": "merged",
                "merged_export_id": export_id,
            },
            engine="vllm",
            provider_kind="local-docker",
            config_json={},
            served_model_name="m",
            status="starting",
            ttl_minutes=30,
        )
        session.add(record)
        await session.flush()
        record_id = record.id
    async with session_scope() as session:
        job = await session.get(ExportJob, uuid.UUID(export_id))
        assert job is not None
        with pytest.raises(ConflictError) as busy:
            await exports.assert_export_not_in_use(session, job)
        assert busy.value.code == "export_in_use"
    async with session_scope() as session:
        loaded = await session.get(InferenceSession, record_id)
        assert loaded is not None
        loaded.status = "ready"
    async with session_scope() as session:
        job = await session.get(ExportJob, uuid.UUID(export_id))
        assert job is not None
        # Hazir oturum agirligi bellege almistir: silme serbest.
        await exports.assert_export_not_in_use(session, job)


@pytest.mark.integration
@requires_docker
async def test_the_starter_downloads_the_merged_directory_without_hub_access(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Birlestirilmis model disa aktarim kovasindan iner; kapali tabanin token'i verilmez."""
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.inference import InferenceSession
    from app.workers import inference_runner

    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    monkeypatch.setattr(settings, "s3_credential_mode", "root")
    provider = _ProcessProvider()
    monkeypatch.setattr(inference_runner, "get_provider", lambda: provider)
    monkeypatch.setattr(inference_runner, "HEALTH_POLL_SECONDS", 0.05)
    session_id = await _queued_session(
        seeded["project_id"], base_model_ref="meta-llama/Llama-3.2-1B-Instruct"
    )
    async with session_scope() as session:
        record = await session.get(InferenceSession, session_id)
        assert record is not None
        record.source_json = {
            **record.source_json,
            "kind": "model_version",
            "checkpoint_prefix": "runs/r/checkpoints/step-9",
            "weights": "merged",
            "merged_prefix": "exports/v/merged-safetensors/e/merged",
            "merged_bucket": settings.s3_bucket_exports,
        }
    await inference_runner.start_inference_session({}, str(session_id))
    assert provider.spec is not None
    assert provider.spec.config["checkpoint_prefix"] == "exports/v/merged-safetensors/e/merged"
    assert provider.spec.config["weights_bucket"] == settings.s3_bucket_exports
    assert provider.spec.hf_access == "none"
    await provider.terminate(provider.handle, grace_seconds=0)


def test_the_container_downloads_weights_from_the_given_bucket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve = _serve_module()
    calls: list[tuple[str, str | None]] = []

    def fake_download(prefix: str, target: Path, *, bucket: str | None = None) -> int:
        calls.append((prefix, bucket))
        (target / "merged").mkdir(parents=True)
        (target / "merged" / "config.json").write_text("{}", encoding="utf-8")
        return 1

    monkeypatch.setattr(serve, "WORKSPACE", tmp_path)
    monkeypatch.setattr(serve, "download_prefix", fake_download)
    base, adapter, full = serve.resolve_weights(
        {
            "base_model_ref": "org/base",
            "checkpoint_prefix": "exports/v/merged-safetensors/e/merged",
            "weights_bucket": "exports",
        }
    )
    assert calls == [("exports/v/merged-safetensors/e/merged", "exports")]
    assert adapter is None and full == tmp_path / "model" / "merged"
    assert base == str(full)


class _OomChildProvider(_ProcessProvider):
    """Motor ayakta ama bir sureci cgroup sinirinda olduruldu (TensorRT-LLM MPI iscisi)."""

    async def list_workloads(self) -> list[Workload]:
        if self.server is None:
            return []
        return [
            Workload(
                self.handle,
                None,
                None,
                "inference-tensorrt-llm",
                True,
                None,
                oom_killed=True,
                memory_limit_mb=4126,
            )
        ]


@pytest.mark.integration
@requires_docker
async def test_a_child_process_killed_at_the_limit_fails_the_session_at_once(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Canli (2026-10-13): MPI iscisi OOMKilled, sunucu ayakta; oturum 30 dk bekleyecekti."""
    from app.compute.base import HOST_OOM_LIMIT_MESSAGE
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.inference import InferenceSession
    from app.workers import inference_runner

    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    monkeypatch.setattr(settings, "s3_credential_mode", "root")
    provider = _OomChildProvider(healthy=False)
    monkeypatch.setattr(inference_runner, "get_provider", lambda: provider)
    monkeypatch.setattr(inference_runner, "HEALTH_POLL_SECONDS", 0.05)
    session_id = await _queued_session(seeded["project_id"])
    result = await inference_runner.start_inference_session({}, str(session_id))
    assert result == {"status": "failed", "reason": "host_oom"}
    assert provider.terminated == [provider.handle]
    async with session_scope() as session:
        record = await session.get(InferenceSession, session_id)
        assert record is not None
        assert record.status == "failed" and record.error_code == "host_oom"
        assert (record.error_message or "").startswith(HOST_OOM_LIMIT_MESSAGE.format(limit_mb=4126))

    # Hazir oturumda da: canli tutma gorevi kapatir.
    ready_provider = _ProcessProvider()
    monkeypatch.setattr(inference_runner, "get_provider", lambda: ready_provider)
    ready_id = await _queued_session(seeded["project_id"])
    assert (await inference_runner.start_inference_session({}, str(ready_id)))["status"] == (
        "ready"
    )
    real_child_oom = inference_runner._child_oom

    async def oom_here(provider: Any, handle: Any) -> str | None:
        if handle == ready_provider.handle:
            return HOST_OOM_LIMIT_MESSAGE.format(limit_mb=4126)
        return await real_child_oom(provider, handle)

    monkeypatch.setattr(inference_runner, "_child_oom", oom_here)
    kept = await inference_runner.keep_inference_sessions({})
    assert kept["failed"] >= 1
    async with session_scope() as session:
        record = await session.get(InferenceSession, ready_id)
        assert record is not None
        assert record.status == "failed" and record.error_code == "host_oom"
    assert ready_provider.handle in ready_provider.terminated
