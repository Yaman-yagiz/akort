"""OpenTelemetry izleri (istege bagli).

Neden bu modul var
------------------
Prometheus metrikleri "ne kadar" sorusunu yanitlar; "bu istek neden 4
saniye surdu" sorusunu yanitlamaz. Bir terfi istegi kapiyi, uyum
dosyasini, degerlendirme sonuclarini okur; hangisinin yavas oldugu ancak
istek icindeki adimlari (SQL sorgulari, dis HTTP cagrilari) gorerek
anlasilir.

Tasarim
-------
- **Varsayilan kapali.** `OTEL_EXPORTER_OTLP_ENDPOINT` bossa hicbir sey
  kurulmaz, hicbir baglanti acilmaz; izleme olmadan calisan bir kurulum
  bu modulun varligini hissetmez.
- **Standart protokol.** OTLP/HTTP: Jaeger, Tempo, Honeycomb, Datadog
  agent'i ayni ucu konusur. Belirli bir saticiya baglanmaz.
- **Loglarla bag.** Etkin bir iz varken her log satiri `trace_id` ve
  `span_id` tasir; bir hata logundan dogrudan ilgili ize gidilir.
- **Sir sizmaz.** SQL izlerinde parametre DEGERLERI yoktur (yalnizca
  sorgu metni); HTTP izlerinde istek/yanit govdesi yoktur. Saglik ve
  metrik uclari izlenmez: her 10 saniyede bir iz, gurultudur.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

from app.core.config import settings
from app.core.logging import get_logger

log = get_logger("telemetry")

_configured = False
# Saglik/metrik: gurultu. Akis: uzun omurlu baglanti. OIDC geri donusu:
# sorgu dizesinde yetkilendirme kodu tasir; sunucu izi tam URL'yi yazar.
EXCLUDED_URLS = "/health,/api/health,/metrics,/api/v1/stream,/api/v1/auth/oidc/callback"


def enabled() -> bool:
    return bool(settings.otel_exporter_otlp_endpoint.strip())


def setup(*, service_name: str | None = None, app: Any = None) -> bool:
    """Izlemeyi kurar. Kapaliysa False doner ve hicbir sey yapmaz.

    Birden fazla kez cagrilabilir (testler, worker yeniden baslatmasi):
    saglayici bir kez kurulur, uygulama her cagrida enstrumante edilir.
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
    """Bir motoru izler. Motorlar olay dongusu basina olusur (`db.session`).

    `SQLAlchemyInstrumentor().instrument(engine=...)` ikinci cagrida hicbir
    sey yapmaz (tek seferlik enstrumantasyon); ikinci dongunun motoru
    sessizce izsiz kalirdi. Bu yuzden her motor dogrudan baglanir.
    Parametre DEGERLERI span'e yazilmaz; yalnizca sorgu metni.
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
    """Kuyruktaki span'leri gonderir; worker kapanirken son islerin izi kaybolmasin."""
    if not _configured:
        return
    from opentelemetry import trace

    provider = trace.get_tracer_provider()
    if hasattr(provider, "shutdown"):
        provider.shutdown()


def untrace_client(client: Any) -> None:
    """Bu httpx istemcisini otomatik izden cikarir (URL'si sir tasiyan cagrilar)."""
    if not _configured:
        return
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

    HTTPXClientInstrumentor.uninstrument_client(client)


def add_trace_context(
    _logger: Any, _name: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """structlog islemcisi: etkin iz varsa log satirina kimliklerini ekler."""
    if not _configured:
        return event_dict
    from opentelemetry import trace

    context = trace.get_current_span().get_span_context()
    if context.is_valid:
        event_dict.setdefault("trace_id", format(context.trace_id, "032x"))
        event_dict.setdefault("span_id", format(context.span_id, "016x"))
    return event_dict


def job_span(name: str, **attributes: Any) -> Any:
    """Worker isleri icin kok span. Izleme kapaliysa bos bir baglam."""
    import contextlib

    if not _configured:
        return contextlib.nullcontext()
    from opentelemetry import trace

    tracer = trace.get_tracer("akort.worker")
    return tracer.start_as_current_span(
        name, attributes={k: str(v) for k, v in attributes.items() if v is not None}
    )


def traced(function: Any) -> Any:
    """arq gorevini kok span ile sarar; ad korunur (arq kaydi ada gore yapar).

    Kok span olmadan bir gorevin her SQL sorgusu AYRI bir iz olurdu ve
    "bu webhook gonderimi neden yavas" sorusu parca parca kalirdi.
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
