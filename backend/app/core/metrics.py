"""Prometheus metrics (Section 15.2).

By default `/metrics` is open without authentication (previous behaviour). In
an enterprise install it is closed with `METRICS_TOKEN` (Bearer) and/or
`METRICS_ALLOWED_NETWORKS` (CIDR list); see `require_metrics_access`.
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

# The SINGLE label for requests that match no route (404 scans). If the raw path
# were the label, random URL scans would create unbounded time series (memory).
UNMATCHED_PATH_LABEL = "unmatched"

http_requests_total = Counter(
    "akort_http_requests_total",
    "Number of HTTP requests",
    ["method", "path", "status"],
)

http_request_duration_seconds = Histogram(
    "akort_http_request_duration_seconds",
    "HTTP request duration",
    ["method", "path"],
    buckets=(0.005, 0.025, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

queue_length_gauge = Gauge(
    "akort_queue_length",
    "Number of queued jobs",
    ["queue"],
)

jobs_total = Counter(
    "akort_jobs_total",
    "Number of finished jobs",
    ["template_key", "status"],
)

job_duration_seconds = Histogram(
    "akort_job_duration_seconds",
    "Job duration (seconds)",
    ["template_key"],
    buckets=(30, 120, 300, 900, 1800, 3600, 7200, 21600),
)

# `jobs_total` and `job_duration_seconds` increase in the WORKER process;
# Prometheus scrapes only the API and never sees those counters. The two gauges
# below derive the same data from the database, so the dashboard fills whether
# the worker runs in a container or on the host. (GPU telemetry is mirrored the same way.)
jobs_by_outcome = Gauge(
    "akort_jobs_by_outcome",
    "Number of finished jobs (from the database)",
    ["template_key", "status"],
)

job_duration_p90_seconds = Gauge(
    "akort_job_duration_p90_seconds",
    "90th percentile of completed job duration (seconds)",
    ["template_key"],
)

gpu_vram_used_mb = Gauge("akort_gpu_vram_used_mb", "Used VRAM (MB)", ["node"])
gpu_vram_total_mb = Gauge("akort_gpu_vram_total_mb", "Total VRAM (MB)", ["node"])
gpu_utilization_percent = Gauge("akort_gpu_utilization_percent", "GPU utilization", ["node"])
gpu_temperature_celsius = Gauge("akort_gpu_temperature_celsius", "GPU temperature", ["node"])

disk_usage_percent = Gauge("akort_disk_usage_percent", "Disk usage ratio")
checkpoint_bytes = Gauge("akort_checkpoint_bytes", "Space used by checkpoints")

active_runs = Gauge("akort_active_runs", "Number of running runs")
sse_connections = Gauge("akort_sse_connections", "Number of open SSE connections")


@lru_cache(maxsize=8)
def _parse_networks(raw: str) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] | None:
    """CIDR list. If any value is invalid, None: access CLOSED (fail-closed)."""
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
    """Access control for `/metrics` (open if the settings are empty: previous behaviour).

    Metrics show path templates, queue and disk state, and node names; they
    should not be open to everyone on the organization network. The network
    restriction checks the TCP peer: /metrics is not published through nginx,
    Prometheus scrapes the API directly.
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
            raise ForbiddenError(
                "Metrics cannot be reached from this network.", code="metrics_forbidden"
            )

    token = settings.metrics_token.get_secret_value() if settings.metrics_token else ""
    if token:
        header = request.headers.get("authorization") or ""
        supplied = header.split(" ", 1)[1].strip() if header.lower().startswith("bearer ") else ""
        if not hmac.compare_digest(supplied.encode(), token.encode()):
            raise AuthenticationError(
                "A valid token is required for metrics.", code="metrics_unauthorized"
            )
