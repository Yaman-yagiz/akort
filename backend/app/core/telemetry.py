"""OpenTelemetry traces (optional).

Why this module exists
----------------------
Prometheus metrics answer "how much"; they do not answer "why did this request
take 4 seconds". A promotion request reads the gate, the compliance file and
the evaluation results; which one is slow can only be understood by seeing the
steps inside the request (SQL queries, external HTTP calls).

Design
------
- **Off by default.** If `OTEL_EXPORTER_OTLP_ENDPOINT` is empty nothing is set
  up and no connection is opened; an install that runs without tracing does
  not notice this module.
- **Standard protocol.** OTLP/HTTP: Jaeger, Tempo, Honeycomb and the Datadog
  agent speak the same endpoint. Not tied to a specific vendor.
- **Linked to logs.** While a trace is active, every log line carries `trace_id`
  and `span_id`; from an error log you go straight to the related trace.
- **No secret leaks.** SQL traces have no parameter VALUES (only the query
  text); HTTP traces have no request/response body. Health and metrics
  endpoints are not traced: a trace every 10 seconds is noise.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

from app.core.config import settings
from app.core.logging import get_logger

log = get_logger("telemetry")

_configured = False
# Health/metrics: noise. Stream: long-lived connection. OIDC callback: carries
# the authorization code in the query string; the server trace records the full URL.
EXCLUDED_URLS = "/health,/api/health,/metrics,/api/v1/stream,/api/v1/auth/oidc/callback"


def enabled() -> bool:
    return bool(settings.otel_exporter_otlp_endpoint.strip())


def setup(*, service_name: str | None = None, app: Any = None) -> bool:
    """Set up tracing. If disabled, return False and do nothing.

    Can be called more than once (tests, worker restart): the provider is set
    up once, the application is instrumented on every call.
    """
    global _configured
    if not enabled():
        return False

    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    if not _configured:
        endpoint = settings.otel_exporter_otlp_endpoint.rstrip("/")
        provider = TracerProvider(
            resource=Resource.create(
                {
                    "service.name": service_name or settings.otel_service_name,
                    "deployment.environment": settings.environment,
                }
            )
        )
        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces"))
        )
        trace.set_tracer_provider(provider)

        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

        HTTPXClientInstrumentor().instrument()
        _configured = True
        log.info(
            "telemetry.enabled",
            endpoint=endpoint,
            service=service_name or settings.otel_service_name,
        )

    if app is not None:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app, excluded_urls=EXCLUDED_URLS)
    return True


_engines: set[int] = set()


def instrument_engine(engine: Any) -> None:
    """Trace an engine. Engines are created per event loop (`db.session`).

    `SQLAlchemyInstrumentor().instrument(engine=...)` does nothing on the second
    call (one-time instrumentation); the second loop's engine would silently
    stay untraced. So each engine is attached directly.
    Parameter VALUES are not written to the span; only the query text.
    """
    if not _configured:
        return
    sync_engine = getattr(engine, "sync_engine", engine)
    if id(sync_engine) in _engines:
        return
    from opentelemetry import metrics, trace
    from opentelemetry.instrumentation.sqlalchemy.engine import EngineTracer

    usage = metrics.get_meter("akort.sqlalchemy").create_up_down_counter(
        "db.client.connections.usage", unit="connections"
    )
    EngineTracer(trace.get_tracer("akort.sqlalchemy"), sync_engine, usage)
    _engines.add(id(sync_engine))


def shutdown() -> None:
    """Flush queued spans, so the traces of the last jobs are not lost when the worker stops."""
    if not _configured:
        return
    from opentelemetry import trace

    provider = trace.get_tracer_provider()
    if hasattr(provider, "shutdown"):
        provider.shutdown()


def untrace_client(client: Any) -> None:
    """Exclude this httpx client from automatic tracing (calls whose URL carries a secret)."""
    if not _configured:
        return
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

    HTTPXClientInstrumentor.uninstrument_client(client)


def add_trace_context(
    _logger: Any, _name: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """structlog processor: if a trace is active, adds its ids to the log line."""
    if not _configured:
        return event_dict
    from opentelemetry import trace

    context = trace.get_current_span().get_span_context()
    if context.is_valid:
        event_dict.setdefault("trace_id", format(context.trace_id, "032x"))
        event_dict.setdefault("span_id", format(context.span_id, "016x"))
    return event_dict


def job_span(name: str, **attributes: Any) -> Any:
    """Root span for worker jobs. An empty context if tracing is off."""
    import contextlib

    if not _configured:
        return contextlib.nullcontext()
    from opentelemetry import trace

    tracer = trace.get_tracer("akort.worker")
    return tracer.start_as_current_span(
        name, attributes={k: str(v) for k, v in attributes.items() if v is not None}
    )


def traced(function: Any) -> Any:
    """Wrap an arq task in a root span; the name is kept (arq registers by name).

    Without a root span every SQL query of a task would be a SEPARATE trace, and
    the question "why is this webhook delivery slow" would stay in pieces.
    """
    import functools

    @functools.wraps(function)
    async def wrapper(ctx: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        with job_span(
            f"job {function.__name__}",
            **{"arq.job_id": ctx.get("job_id"), "arq.job_try": ctx.get("job_try")},
        ):
            return await function(ctx, *args, **kwargs)

    return wrapper
