"""OpenTelemetry: varsayilan kapali, acikken loglar ize baglanir, sir sizmaz."""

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
    """arq gorevi ADINA gore kaydeder; sarmalayici adi bozsaydi kuyruk
    `deliver_webhook` isini bulamazdi."""
    from app.workers.cpu_worker import WorkerSettings as Cpu
    from app.workers.gpu_worker import WorkerSettings as Gpu

    names = {f.__name__ for f in Cpu.functions} | {f.__name__ for f in Gpu.functions}
    assert {"deliver_webhook", "purge_audit_logs", "run_training_job", "run_export_job"} <= names


def _run(script: str) -> dict[str, object]:
    """Global izleme saglayicisi surec basina BIR kez kurulur; test ayri surecte."""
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
    # Log satirindan dogrudan ize gidilebilmeli.
    assert result["log_trace"] == result["span_trace"]


def test_sql_spans_carry_the_statement_but_never_the_parameters() -> None:
    """Giris sorgusu e-postayi, token cozumu token ozetini parametre olarak
    tasir. Parametreler iz arka ucuna gitmemeli."""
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
    """Otomatik HTTP izi tam URL'yi yaziyordu; Slack/Teams URL'lerinin yolu
    sirdir. Canli Jaeger dogrulamasinda `hook-yolu-gizli` izde gorundu."""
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
