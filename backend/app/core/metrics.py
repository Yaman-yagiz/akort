"""Prometheus metrikleri (Bolum 15.2).

`/metrics` varsayilan olarak kimliksiz aciktir (onceki davranis). Kurumsal
kurulumda `METRICS_TOKEN` (Bearer) ve/veya `METRICS_ALLOWED_NETWORKS`
(CIDR listesi) ile kapatilir; bkz. `require_metrics_access`.
"""

from __future__ import annotations

import hmac
import ipaddress
from functools import lru_cache

from prometheus_client import Counter, Gauge, Histogram
from starlette.requests import Request

from app.core.config import settings
from app.core.errors import AuthenticationError, ForbiddenError
from app.core.logging import get_logger

log = get_logger(__name__)

# Route'a eslesmeyen isteklerin (404 taramasi) TEK etiketi. Ham yol etiket
# olsaydi rastgele URL taramasi sinirsiz zaman serisi (bellek) uretirdi.
UNMATCHED_PATH_LABEL = "unmatched"

http_requests_total = Counter(
    "akort_http_requests_total",
    "HTTP istek sayisi",
    ["method", "path", "status"],
)

http_request_duration_seconds = Histogram(
    "akort_http_request_duration_seconds",
    "HTTP istek suresi",
    ["method", "path"],
    buckets=(0.005, 0.025, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

queue_length_gauge = Gauge(
    "akort_queue_length",
    "Kuyruktaki is sayisi",
    ["queue"],
)

jobs_total = Counter(
    "akort_jobs_total",
    "Sonuclanan job sayisi",
    ["template_key", "status"],
)

job_duration_seconds = Histogram(
    "akort_job_duration_seconds",
    "Job suresi (saniye)",
    ["template_key"],
    buckets=(30, 120, 300, 900, 1800, 3600, 7200, 21600),
)

# `jobs_total` ve `job_duration_seconds` WORKER surecinde artar; Prometheus
# yalnizca API'yi toplar ve o sayaclari hic gormez. Asagidaki iki gauge ayni
# bilgiyi veritabanindan turetir, boylece worker konteynerde de host'ta da
# calissa pano dolar. (GPU telemetrisi de ayni desenle yansitilir.)
jobs_by_outcome = Gauge(
    "akort_jobs_by_outcome",
    "Sonuclanan job sayisi (veritabanindan)",
    ["template_key", "status"],
)

job_duration_p90_seconds = Gauge(
    "akort_job_duration_p90_seconds",
    "Tamamlanan job suresinin 90. yuzdeligi (saniye)",
    ["template_key"],
)

gpu_vram_used_mb = Gauge("akort_gpu_vram_used_mb", "Kullanilan VRAM (MB)", ["node"])
gpu_vram_total_mb = Gauge("akort_gpu_vram_total_mb", "Toplam VRAM (MB)", ["node"])
gpu_utilization_percent = Gauge("akort_gpu_utilization_percent", "GPU kullanimi", ["node"])
gpu_temperature_celsius = Gauge("akort_gpu_temperature_celsius", "GPU sicakligi", ["node"])

disk_usage_percent = Gauge("akort_disk_usage_percent", "Disk doluluk orani")
checkpoint_bytes = Gauge("akort_checkpoint_bytes", "Checkpoint'lerin kapladigi alan")

active_runs = Gauge("akort_active_runs", "Calisan run sayisi")
sse_connections = Gauge("akort_sse_connections", "Acik SSE baglantisi sayisi")


@lru_cache(maxsize=8)
def _parse_networks(raw: str) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] | None:
    """CIDR listesi. Gecersiz bir deger varsa None: erisim KAPALI (fail-closed)."""
    networks = []
    for part in (item.strip() for item in raw.split(",")):
        if not part:
            continue
        try:
            networks.append(ipaddress.ip_network(part, strict=False))
        except ValueError:
            log.error("metrics.invalid_allowed_network", value=part)
            return None
    return tuple(networks)


async def require_metrics_access(request: Request) -> None:
    """`/metrics` erisim denetimi (ayarlar bossa acik: onceki davranis).

    Metrikler yol sablonlarini, kuyruk ve disk durumunu, dugum adlarini
    gosterir; kurum aginda herkese acik olmamali. Ag kisiti TCP esine
    bakar: /metrics nginx uzerinden yayinlanmaz, Prometheus API'yi
    dogrudan kazir.
    """
    raw_networks = settings.metrics_allowed_networks.strip()
    if raw_networks:
        networks = _parse_networks(raw_networks)
        peer = request.client.host if request.client else ""
        try:
            address = ipaddress.ip_address(peer)
        except ValueError:
            address = None
        if not networks or address is None or not any(address in net for net in networks):
            raise ForbiddenError("Metriklere bu agdan erisilemez.", code="metrics_forbidden")

    token = settings.metrics_token.get_secret_value() if settings.metrics_token else ""
    if token:
        header = request.headers.get("authorization") or ""
        supplied = header.split(" ", 1)[1].strip() if header.lower().startswith("bearer ") else ""
        if not hmac.compare_digest(supplied.encode(), token.encode()):
            raise AuthenticationError(
                "Metrikler icin gecerli bir token gerekir.", code="metrics_unauthorized"
            )
