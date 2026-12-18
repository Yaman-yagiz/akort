"""OpenTelemetry: off by default, when on logs are linked to traces, no secret leaks."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]


def test_tracing_is_off_by_default_and_costs_nothing() -> None:
    from app.core import telemetry
    from app.core.config import Settings

    assert Settings.model_fields["otel_exporter_otlp_endpoint"].default == ""
    assert telemetry.setup() is False
    assert telemetry.add_trace_context(None, "info", {"event": "x"}) == {"event": "x"}


def test_worker_tasks_keep_their_names_for_arq() -> None:
    """arq registers a task BY NAME; if the wrapper broke the name, the queue
    could not find the `deliver_webhook` job."""
    from app.workers.cpu_worker import WorkerSettings as Cpu
    from app.workers.gpu_worker import WorkerSettings as Gpu

    names = {f.__name__ for f in Cpu.functions} | {f.__name__ for f in Gpu.functions}
    assert {"deliver_webhook", "purge_audit_logs", "run_training_job", "run_export_job"} <= names


def _run(script: str) -> dict[str, object]:
    """The global tracer provider is set up ONCE per process; the test runs in its own process."""
    env = {
        **os.environ,
        "OTEL_EXPORTER_OTLP_ENDPOINT": "http://127.0.0.1:9",
        "LOG_FORMAT": "json",
    }
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        cwd=BACKEND,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_a_job_log_line_carries_the_trace_of_its_span() -> None:
    result = _run(
        """
        import asyncio, io, json, logging
        from opentelemetry import trace
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from app.core import telemetry
        from app.core.logging import configure_logging, get_logger

        assert telemetry.setup(service_name="akort-test")
        exporter = InMemorySpanExporter()
        trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(exporter))
        configure_logging()
        buffer = io.StringIO()
        logging.getLogger().handlers[0].stream = buffer

        @telemetry.traced
        async def deliver_webhook(ctx, delivery_id):
            get_logger("t").info("inside", delivery_id=delivery_id)
            return "ok"

        assert deliver_webhook.__name__ == "deliver_webhook"
        assert asyncio.run(deliver_webhook({"job_id": "j1", "job_try": 1}, "d1")) == "ok"
        span = exporter.get_finished_spans()[0]
        line = json.loads(buffer.getvalue().strip().splitlines()[-1])
        print(json.dumps({
            "span": span.name,
            "job_id": span.attributes.get("arq.job_id"),
            "service": span.resource.attributes.get("service.name"),
            "span_trace": format(span.context.trace_id, "032x"),
            "log_trace": line.get("trace_id"),
        }))
        """
    )
    assert result["span"] == "job deliver_webhook"
    assert result["job_id"] == "j1"
    assert result["service"] == "akort-test"
    # It must be possible to go straight from a log line to the trace.
    assert result["log_trace"] == result["span_trace"]


def test_sql_spans_carry_the_statement_but_never_the_parameters() -> None:
    """The login query carries the email and token resolution carries the token digest
    as parameters. Parameters must not reach the tracing backend."""
    result = _run(
        """
        import asyncio, json
        from opentelemetry import trace
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from sqlalchemy import text
        from sqlalchemy.ext.asyncio import create_async_engine
        from app.core import telemetry

        assert telemetry.setup(service_name="akort-test")
        exporter = InMemorySpanExporter()
        trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(exporter))

        async def main():
            engine = create_async_engine("sqlite+aiosqlite:///:memory:")
            telemetry.instrument_engine(engine)
            async with engine.connect() as conn:
                await conn.execute(text("select :secret as x"), {"secret": "cok-gizli-parametre"})
            await engine.dispose()

        asyncio.run(main())
        spans = [s for s in exporter.get_finished_spans() if "select" in s.name.lower()
                 or "select" in str(s.attributes.get("db.statement", "")).lower()]
        dump = json.dumps([{"name": s.name, "attrs": dict(s.attributes)} for s in spans], default=str)
        print(json.dumps({"count": len(spans), "leaked": "cok-gizli-parametre" in dump,
                          "has_statement": "select" in dump.lower()}))
        """
    )
    assert result["count"] >= 1
    assert result["has_statement"] is True
    assert result["leaked"] is False


def test_a_webhook_trace_never_carries_the_secret_url_path() -> None:
    """The automatic HTTP trace wrote the full URL; the path of Slack/Teams URLs is a
    secret. In live Jaeger verification `hook-yolu-gizli` showed up in the trace."""
    result = _run(
        """
        import asyncio, json, threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from opentelemetry import trace
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from app.core import telemetry
        from app.services import webhooks

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200); self.end_headers()
            def log_message(self, *a): pass

        server = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        assert telemetry.setup(service_name="akort-test")
        exporter = InMemorySpanExporter()
        trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(exporter))

        url = f"http://127.0.0.1:{server.server_port}/services/T0/B0/yol-icindeki-sir"
        target = webhooks.Target(url=url, host_header="hooks.example.com", sni_hostname=None)
        response = asyncio.run(
            webhooks._post(target, {}, b"{}", hint=webhooks.url_hint(url))
        )
        dump = json.dumps([dict(s.attributes) for s in exporter.get_finished_spans()])
        print(json.dumps({"status": response.status_code,
                          "spans": [s.name for s in exporter.get_finished_spans()],
                          "leaked": "yol-icindeki-sir" in dump}))
        """
    )
    assert result["status"] == 200
    assert result["spans"] == ["webhook POST"]
    assert result["leaked"] is False


def test_a_request_has_one_server_span_named_by_its_full_route_template() -> None:
    """FastAPI 0.137+ includes routers lazily, and FastAPI 0.142+ has its own tracing.

    The instrumentation must still name the span by the full template (not the raw
    ID, not the template without `/api/v1`), and FastAPI's native tracing must stay
    off next to it: two server spans per request would double every trace.
    """
    result = _run(
        """
        import asyncio, json, logging, uuid
        import httpx
        from opentelemetry import trace
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from app.core import telemetry

        assert telemetry.setup(service_name="akort-test")
        exporter = InMemorySpanExporter()
        trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(exporter))
        from app.main import create_app

        app = create_app()
        # create_app sends logs to stdout; the failed OTLP export at exit (no
        # collector) must not print after the result line.
        logging.getLogger("opentelemetry").setLevel(logging.CRITICAL)
        run_id = str(uuid.uuid4())

        async def main():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return (await client.get(f"/api/v1/runs/{run_id}")).status_code

        status = asyncio.run(main())
        spans = exporter.get_finished_spans()
        servers = [s for s in spans if s.kind == trace.SpanKind.SERVER]
        print(json.dumps({
            "status": status,
            "servers": [[s.name, s.attributes.get("http.route")] for s in servers],
            "leaked": any(run_id in s.name for s in spans),
        }))
        """
    )
    assert result["status"] == 401
    assert result["servers"] == [["GET /api/v1/runs/{run_id}", "/api/v1/runs/{run_id}"]]
    assert result["leaked"] is False
