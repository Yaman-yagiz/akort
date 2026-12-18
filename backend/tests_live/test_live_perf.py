"""Latency budget, pagination contract and measurement accuracy on the live stack.

Why: without a per-endpoint latency budget, slowdowns arrive silently as the
data grows; an unpaginated list endpoint returns 20 rows today and 200,000
rows tomorrow. This file pins three things:

1. **Latency budget** - list/detail endpoints p95 < 500 ms; endpoints polled
   every 10-15 seconds on each page p95 < 150 ms (5 samples, 1 warm-up).
2. **Pagination contract** - every endpoint that takes `limit`/`offset`: `limit`
   caps the page size, `total` is consistent, pages do not overlap, an out-of-range
   `limit` returns 422. Array endpoints that grow with data must have a `limit`.
3. **Measurement accuracy** - direction of the "best" metric on the dashboard, project
   scope, the telemetry window containing the newest samples.

IDs are taken READ-ONLY from the demo project ("Cybersecurity Demo", or "Siber
Guvenlik Demo" on installs seeded before the English translation); measurements
that need writes (image dataset preview) are done in the test user's OWN
project. Known bugs are marked with `xfail(strict=True)`: once the fix is
deployed the test gives XPASS and the marker is removed.

Run:
    cd backend && .venv/bin/python -m pytest tests_live/test_live_perf.py -q
For a table of all GET endpoints: scripts/e2e/api_latency.py
"""

from __future__ import annotations

import base64
import json
import statistics
import threading
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests_live.conftest import API_URL, Api

# The demo project's name on new installs (DEMO_PROJECT_NAME in app/seed/core.py) and,
# as a fallback, its earlier Turkish name, which installs seeded before the English
# translation keep.
DEMO_PROJECT_NAMES = ("Cybersecurity Demo", "Siber Guvenlik Demo")
SAMPLES = 5
WARMUP = 1

# Budgets (ms). List/detail: a single request, the user waits. Polled endpoints
# are called every 10-15 s in each open tab; the server cost multiplies with the
# number of tabs, so their budgets are tighter.
LIST_BUDGET_MS = 500.0
DETAIL_BUDGET_MS = 500.0
POLLED_BUDGET_MS = 150.0
# Event loop stall: under concurrent load /health must not exceed this time.
EVENT_LOOP_STALL_MS = 300.0

# Catalogs that do NOT GROW with data: no pagination needed (code/config constant).
BOUNDED_CATALOGS = {
    "/api/v1/hardware/profiles",
    "/api/v1/hardware/quantizations/training",
    "/api/v1/hardware/quantizations/export",
    "/api/v1/hardware/cloud-options",
    "/api/v1/templates",
    # Dataset format catalog (fixed list defined in code).
    "/api/v1/dataset-formats",
    "/api/v1/exports/targets",
    "/api/v1/credentials",
    # The retention policy caps the number of checkpoints per run.
    "/api/v1/runs/{run_id}/checkpoints",
    # The query has a fixed LIMIT 50 / 200.
    "/api/v1/training/init-from-candidates",
    "/api/v1/approval-requests",
    # RBAC: the permission catalog is in code; roles are the built-in roles + a few custom
    # roles created by the admin (does not grow with data).
    "/api/v1/roles",
    "/api/v1/roles/permissions",
}

# Array endpoints that take no `limit` today and grow with data (known debt).
# A new endpoint must not be added to this list SILENTLY: the guard test catches it.
KNOWN_UNBOUNDED = {
    "/api/v1/projects/{project_id}/members",
    "/api/v1/datasets/{dataset_id}/versions",
    "/api/v1/models/{model_id}/versions",
    "/api/v1/evaluation-suites",
    "/api/v1/labeling/projects",
    "/api/v1/labeling/projects/{label_project_id}/export/label-studio",
    "/api/v1/rag/corpora/{corpus_id}/indexes",
    "/api/v1/rag/corpora/{corpus_id}/query-sets",
    "/api/v1/saved-views",
    "/api/v1/api-tokens",
    "/api/v1/webhooks",
}

# Those that grow fastest: they MUST be paginated/sampled.
MUST_BE_BOUNDED = (
    "/api/v1/runs/{run_id}/metrics",
    "/api/v1/datasets/{dataset_id}/versions",
    "/api/v1/models/{model_id}/versions",
    "/api/v1/labeling/projects",
    "/api/v1/evaluation-suites",
    "/api/v1/infrastructure/orphans",
)


# --- Helpers ---------------------------------------------------------------


def percentile(values: list[float], q: float) -> float:
    """Percentile with linear interpolation (same as the numpy default)."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def timed(
    api: Api, path: str, params: dict[str, Any] | None = None
) -> tuple[float, float, httpx.Response]:
    """(p50, p95, last response). The warm-up call is not counted."""
    samples: list[float] = []
    response: httpx.Response | None = None
    for index in range(WARMUP + SAMPLES):
        started = time.perf_counter()
        response = api.get(path, params=params)
        elapsed = (time.perf_counter() - started) * 1000
        if index >= WARMUP:
            samples.append(elapsed)
    assert response is not None
    return statistics.median(samples), percentile(samples, 0.95), response


def within_budget(
    api: Api, path: str, params: dict[str, Any] | None, budget_ms: float
) -> tuple[bool, str, httpx.Response]:
    """Budget check; if the first window exceeds it, it is measured ONCE more.

    The stack is shared with other agents: a single load spike from outside
    can push the 5-sample p95 (in effect the worst sample) over the budget. A
    lasting slowdown shows in both windows; a transient spike does not.
    """
    notes = []
    response: httpx.Response | None = None
    for _ in range(2):
        p50, p95, response = timed(api, path, params)
        notes.append(f"p50={p50:.0f} p95={p95:.0f}")
        if p95 < budget_ms:
            return True, "; ".join(notes), response
    assert response is not None
    return False, "; ".join(notes), response


def items_of(body: Any) -> list[dict[str, Any]]:
    if isinstance(body, dict) and isinstance(body.get("items"), list):
        return body["items"]
    return body if isinstance(body, list) else []


@pytest.fixture(scope="module")
def spec() -> dict[str, Any]:
    """The live schema; if docs are off in prod (404), the snapshot in the repo.

    The install is built from the repo's commit, so the snapshot is the same schema
    (`make openapi-check` pins this in CI).
    """
    response = httpx.get(f"{API_URL}/openapi.json", timeout=30)
    if response.status_code == 404:
        snapshot = Path(__file__).resolve().parents[2] / "docs" / "api" / "openapi.json"
        return dict(json.loads(snapshot.read_text(encoding="utf-8")))
    response.raise_for_status()
    return response.json()


@pytest.fixture(scope="module")
def demo(admin: Api) -> dict[str, str]:
    """Existing IDs of the demo project (READ-ONLY)."""
    project = None
    for name in DEMO_PROJECT_NAMES:
        projects = items_of(admin.ok(admin.get("/v1/projects", params={"search": name})))
        project = next((p for p in projects if p["name"] == name), None)
        if project is not None:
            break
    if project is None:
        pytest.skip(f"no demo project ({' / '.join(DEMO_PROJECT_NAMES)})")
    pid = project["id"]
    ids = {"project_id": pid}

    runs = items_of(admin.ok(admin.get("/v1/runs", params={"project_id": pid, "limit": 200})))
    if runs:
        heaviest = max(runs, key=lambda r: r.get("current_step") or 0)
        ids["run_id"], ids["job_id"] = heaviest["id"], heaviest["job_id"]
    jobs = items_of(
        admin.ok(admin.get("/v1/training/jobs", params={"project_id": pid, "limit": 200}))
    )
    done = [j for j in jobs if j["status"] == "completed"]
    if len(done) >= 2:
        ids["compare_jobs"] = f"{done[0]['id']},{done[1]['id']}"
    datasets = items_of(admin.ok(admin.get("/v1/datasets", params={"project_id": pid})))
    if datasets:
        ids["dataset_id"] = datasets[0]["id"]
    versions = items_of(
        admin.ok(admin.get("/v1/model-versions", params={"project_id": pid, "limit": 50}))
    )
    if versions:
        ids["model_version_id"] = versions[0]["id"]
    evals = items_of(
        admin.ok(admin.get("/v1/evaluation-runs", params={"project_id": pid, "limit": 5}))
    )
    if evals:
        ids["eval_run_id"] = evals[0]["id"]
    corpora = items_of(admin.ok(admin.get("/v1/rag/corpora", params={"project_id": pid})))
    if corpora:
        ids["corpus_id"] = corpora[0]["id"]
    labels = admin.ok(admin.get("/v1/labeling/projects", params={"project_id": pid}))
    if labels:
        ids["label_project_id"] = labels[0]["id"]
    return ids


def fill(path: str, ids: dict[str, str]) -> str:
    for key, value in ids.items():
        path = path.replace("{" + key + "}", value)
    if "{" in path:
        pytest.skip(f"no id in the demo project: {path}")
    return path


# --- 1) Latency budgets -------------------------------------------------------

LIST_ENDPOINTS: list[tuple[str, dict[str, Any]]] = [
    ("/v1/projects", {}),
    ("/v1/users", {}),
    ("/v1/datasets", {"project_id": "{project_id}"}),
    ("/v1/base-models", {}),
    ("/v1/training/jobs", {"project_id": "{project_id}"}),
    ("/v1/training/jobs", {}),
    ("/v1/runs", {"project_id": "{project_id}"}),
    ("/v1/models", {"project_id": "{project_id}"}),
    ("/v1/model-versions", {"project_id": "{project_id}"}),
    ("/v1/exports", {"project_id": "{project_id}"}),
    ("/v1/evaluation-suites", {"project_id": "{project_id}"}),
    ("/v1/evaluation-runs", {"project_id": "{project_id}"}),
    ("/v1/labeling/projects", {"project_id": "{project_id}"}),
    ("/v1/rag/corpora", {"project_id": "{project_id}"}),
    ("/v1/rag/evaluations", {"project_id": "{project_id}"}),
    ("/v1/approval-requests", {"project_id": "{project_id}"}),
    ("/v1/audit-logs", {}),
    ("/v1/audit-logs", {"project_id": "{project_id}"}),
    ("/v1/audit-logs/facets", {}),
    ("/v1/infrastructure/telemetry", {"minutes": 60}),
]

DETAIL_ENDPOINTS: list[tuple[str, dict[str, Any]]] = [
    ("/v1/projects/{project_id}", {}),
    ("/v1/projects/{project_id}/quota", {}),
    ("/v1/training/jobs/{job_id}", {}),
    ("/v1/runs/{run_id}", {}),
    ("/v1/runs/{run_id}/metrics", {}),
    ("/v1/runs/{run_id}/logs", {}),
    ("/v1/runs/{run_id}/events", {}),
    ("/v1/runs/{run_id}/report", {}),
    ("/v1/runs/{run_id}/evidence", {}),
    ("/v1/runs/compare", {"jobs": "{compare_jobs}"}),
    ("/v1/datasets/{dataset_id}/datasheet", {}),
    ("/v1/model-versions/{model_version_id}", {}),
    ("/v1/model-versions/{model_version_id}/card", {}),
    ("/v1/model-versions/{model_version_id}/dossier", {}),
    ("/v1/model-versions/{model_version_id}/promote-gate", {}),
    ("/v1/evaluation-runs/{eval_run_id}", {}),
    ("/v1/rag/corpora/{corpus_id}/chunks", {"limit": 50}),
    ("/v1/labeling/projects/{label_project_id}/tasks", {"limit": 50}),
]


def _resolve_params(params: dict[str, Any], ids: dict[str, str]) -> dict[str, Any]:
    out = {}
    for key, value in params.items():
        out[key] = fill(value, ids) if isinstance(value, str) else value
    return out


@pytest.mark.parametrize(
    ("path", "params"), LIST_ENDPOINTS, ids=[f"{p}{q or ''}" for p, q in LIST_ENDPOINTS]
)
def test_list_endpoint_latency_budget(
    admin: Api, demo: dict[str, str], path: str, params: dict[str, Any]
) -> None:
    ok, detail, response = within_budget(
        admin, fill(path, demo), _resolve_params(params, demo), LIST_BUDGET_MS
    )
    admin.ok(response, 200)
    assert ok, f"{path} (ms): {detail}"


@pytest.mark.parametrize(("path", "params"), DETAIL_ENDPOINTS, ids=[p for p, _ in DETAIL_ENDPOINTS])
def test_detail_endpoint_latency_budget(
    admin: Api, demo: dict[str, str], path: str, params: dict[str, Any]
) -> None:
    ok, detail, response = within_budget(
        admin, fill(path, demo), _resolve_params(params, demo), DETAIL_BUDGET_MS
    )
    admin.ok(response, 200)
    assert ok, f"{path} (ms): {detail}"


@pytest.fixture(scope="module")
def host_agent_active(admin: Api) -> bool:
    metrics = admin.ok(admin.get("/v1/hardware/metrics"))
    return metrics.get("source") == "host-agent"


@pytest.mark.parametrize(
    "path",
    [
        "/v1/infrastructure",
        "/v1/dashboard",
        "/v1/dashboard/pulse",
        "/v1/queue",
        "/v1/hardware/metrics",
    ],
)
def test_polled_endpoint_latency_budget(admin: Api, host_agent_active: bool, path: str) -> None:
    """The UI polls these endpoints every 10-20 s on each page (SystemPulse, dashboard).

    BUG-perf-1 (fixed): every request went synchronously to the host agent (the agent
    waits 200 ms with `cpu_percent(interval=0.2)`; /infrastructure did this twice).
    The measurement is now shared in-process as a single flight and refreshed with
    stale-while-revalidate; the warm-up call absorbs the cold measurement.
    """
    if not host_agent_active:
        pytest.skip("no host agent; the measurement comes from the container and is fast")
    ok, detail, response = within_budget(admin, path, None, POLLED_BUDGET_MS)
    admin.ok(response, 200)
    assert ok, f"{path} (ms): {detail}"


# --- 2) Pagination contract ---------------------------------------------------


def _paged_endpoints(spec: dict[str, Any]) -> list[tuple[str, int, set[str], set[str]]]:
    """GET endpoints without path parameters that take `limit`+`offset`.

    Returns: (path, limit upper bound, required parameters, accepted parameters).
    """
    out = []
    for path, operations in spec["paths"].items():
        operation = operations.get("get")
        if not operation or "{" in path or not path.startswith("/api/v1/"):
            continue
        params = {p["name"]: p for p in operation.get("parameters", []) if p["in"] == "query"}
        if "limit" not in params or "offset" not in params:
            continue
        maximum = params["limit"].get("schema", {}).get("maximum")
        required = {name for name, p in params.items() if p.get("required")}
        out.append((path.removeprefix("/api"), int(maximum or 0), required, set(params)))
    return out


def _page_beyond_total_is_empty(admin: Api, path: str, base: dict[str, Any], total: int) -> bool:
    """`offset=total` must return an empty page.

    A concurrent insert can grow `total` in between; in that case it is retried
    once with the new `total`. If both attempts return a non-empty page, the
    contract is broken.
    """
    for _ in range(2):
        beyond = admin.ok(admin.get(path, params={**base, "limit": 2, "offset": total}))
        if not items_of(beyond):
            return True
        fresh = admin.ok(admin.get(path, params={**base, "limit": 1, "offset": 0}))
        if fresh.get("total") == total:
            return False
        total = fresh["total"]
    return False


def test_paged_endpoints_honour_limit_offset_and_total(
    admin: Api, demo: dict[str, str], spec: dict[str, Any]
) -> None:
    """`limit` caps the page size, `total` is consistent, `offset=total` is an empty page."""
    checked = 0
    problems: list[str] = []
    for path, maximum, required, accepts in _paged_endpoints(spec):
        base: dict[str, Any] = {}
        # Narrow to the demo project if possible: in global lists that other agents
        # write to concurrently, `total` can change in the middle of the test.
        if "project_id" in accepts:
            base["project_id"] = demo["project_id"]
        elif required:
            continue
        if "until" in accepts:
            base["until"] = datetime.now(UTC).isoformat()
        first = admin.get(path, params={**base, "limit": 2, "offset": 0})
        if first.status_code != 200:
            problems.append(f"{path}: limit=2 -> {first.status_code}")
            continue
        body = first.json()
        items = items_of(body)
        if len(items) > 2:
            problems.append(f"{path}: {len(items)} items with limit=2")
        if isinstance(body, dict):
            if body.get("limit") != 2 or body.get("offset") != 0:
                problems.append(f"{path}: limit/offset not echoed back: {body.get('limit')}")
            total = body.get("total")
            if not isinstance(total, int) or total < len(items):
                problems.append(f"{path}: total={total} < items {len(items)}")
            elif total > 0 and _page_beyond_total_is_empty(admin, path, base, total) is False:
                problems.append(f"{path}: non-empty page with offset=total")
        for bad in (0, (maximum or 10_000) + 1):
            status = admin.get(path, params={**base, "limit": bad}).status_code
            if status != 422:
                problems.append(f"{path}: limit={bad} -> {status} (422 expected)")
        checked += 1
    assert checked >= 8, f"only {checked} paginated endpoints found"
    assert not problems, "\n".join(problems)


def test_job_pages_are_disjoint_and_complete(admin: Api, demo: dict[str, str]) -> None:
    """Pages do not overlap and their union equals `total` (stable ordering)."""
    params = {"project_id": demo["project_id"], "limit": 7}
    first = admin.ok(admin.get("/v1/training/jobs", params={**params, "offset": 0}))
    total = first["total"]
    seen: list[str] = []
    for offset in range(0, total, 7):
        page = admin.ok(admin.get("/v1/training/jobs", params={**params, "offset": offset}))
        seen.extend(item["id"] for item in page["items"])
    assert len(seen) == total
    assert len(set(seen)) == total, "a job repeats across pages"


def _unbounded_array_endpoints(spec: dict[str, Any]) -> set[str]:
    found = set()
    for path, operations in spec["paths"].items():
        operation = operations.get("get")
        if not operation:
            continue
        schema = (
            operation.get("responses", {})
            .get("200", {})
            .get("content", {})
            .get("application/json", {})
            .get("schema", {})
        )
        is_array = schema.get("type") == "array"
        is_page = schema.get("$ref", "").rsplit("/", 1)[-1].startswith("Page_")
        query = {p["name"] for p in operation.get("parameters", []) if p["in"] == "query"}
        # `max_points`: time-series endpoints are not paginated but downsampled (same limit).
        if (is_array or is_page) and not query & {"limit", "max_points"}:
            found.add(path)
    return found


def test_no_new_unbounded_list_endpoints(spec: dict[str, Any]) -> None:
    """A new array endpoint that grows with data must not be added without `limit`."""
    unexpected = _unbounded_array_endpoints(spec) - BOUNDED_CATALOGS - KNOWN_UNBOUNDED
    assert not unexpected, f"new list endpoints without a limit parameter: {sorted(unexpected)}"


def test_fast_growing_lists_are_bounded(spec: dict[str, Any]) -> None:
    """BUG-perf-2 (fixed): fast-growing lists take limit/offset."""
    unbounded = _unbounded_array_endpoints(spec)
    assert not [path for path in MUST_BE_BOUNDED if path in unbounded]


def test_run_metrics_supports_downsampling(spec: dict[str, Any]) -> None:
    """BUG-perf-3 (fixed): the number of points was unbounded; now max_points + after_step."""
    operation = spec["paths"]["/api/v1/runs/{run_id}/metrics"]["get"]
    query = {p["name"] for p in operation.get("parameters", []) if p["in"] == "query"}
    assert query & {"max_points", "limit", "after_step"}, f"parameters: {sorted(query)}"


# --- 3) Measurement accuracy --------------------------------------------------


def test_telemetry_window_includes_newest_samples(admin: Api) -> None:
    """BUG-perf-4 (fixed): LIMIT in ascending order dropped the NEWEST samples."""
    full = admin.ok(
        admin.get("/v1/infrastructure/telemetry", params={"minutes": 1440, "limit": 5000})
    )
    if len(full) <= 5:
        pytest.skip("hardly any telemetry samples in the last 24 hours")
    capped = admin.ok(
        admin.get("/v1/infrastructure/telemetry", params={"minutes": 1440, "limit": 5})
    )
    newest = max(row["ts"] for row in full)
    assert max(row["ts"] for row in capped) == newest


def test_telemetry_rejects_invalid_run_id_with_422(viewer: Api) -> None:
    """BUG-perf-5 (fixed): an invalid run_id returned 500."""
    response = viewer.get("/v1/infrastructure/telemetry", params={"run_id": "invalid"})
    assert response.status_code == 422, response.text[:200]


def test_dashboard_promoted_count_is_project_scoped(admin: Api, demo: dict[str, str]) -> None:
    pid = demo["project_id"]
    dashboard = admin.ok(admin.get("/v1/dashboard", params={"project_id": pid}))
    promoted = admin.ok(
        admin.get(
            "/v1/model-versions",
            params={"project_id": pid, "status": "promoted", "include_mock": True, "limit": 1},
        )
    )
    assert dashboard["counts"]["promoted_versions"] == promoted["total"]


LOWER_IS_BETTER_MARKERS = ("loss", "perplexity", "wer", "cer", "brier")


def test_dashboard_best_metrics_respect_direction(admin: Api, demo: dict[str, str]) -> None:
    """For lower-is-better metrics the dashboard's "best" value must be the window's LOWEST.

    Two response shapes are supported: the old one (key = metric name) and the one
    after 136f3ba (key = template, value `{"key", "value"}`); in the second, only
    that template's runs are compared.
    """
    pid = demo["project_id"]
    dashboard = admin.ok(admin.get("/v1/dashboard", params={"project_id": pid}))
    runs = items_of(admin.ok(admin.get("/v1/runs", params={"project_id": pid, "limit": 200})))
    jobs = items_of(
        admin.ok(admin.get("/v1/training/jobs", params={"project_id": pid, "limit": 200}))
    )
    template_of = {job["id"]: job["template_key"] for job in jobs}
    # The dashboard says "last 30 days". So that a run at the boundary does not cause a
    # race, the window is computed in two ways, +-1 hour; one of them must match.
    edge = datetime.now(UTC) - timedelta(days=30)

    def lowest(key: str, since: datetime, template: str | None) -> float | None:
        values = [
            float(r["final_metrics_json"][key])
            for r in runs
            if datetime.fromisoformat(r["created_at"]) >= since
            and (template is None or template_of.get(r["job_id"]) == template)
            and isinstance((r.get("final_metrics_json") or {}).get(key), int | float)
        ]
        return min(values) if values else None

    checked = []
    for name, best in dashboard["best_metrics"].items():
        key = str(best.get("key") or name)
        template = name if best.get("key") else None
        if not any(marker in key for marker in LOWER_IS_BETTER_MARKERS):
            continue
        candidates = {
            lowest(key, edge + timedelta(hours=1), template),
            lowest(key, edge - timedelta(hours=1), template),
        }
        candidates.discard(None)
        if candidates:
            checked.append((key, best["value"], sorted(candidates)))
    if not checked:
        pytest.skip("no lower-is-better metric in the demo project")
    wrong = [(key, shown, expected) for key, shown, expected in checked if shown not in expected]
    assert not wrong, f"(key, shown, expected): {wrong}"


# --- 4) Robustness: event loop, rate limit, preview ---------------------------


@pytest.fixture(scope="module")
def login_flood() -> dict[str, Any]:
    """24 concurrent failed logins (a NONEXISTENT email: no real account gets locked).

    /health is polled at the same time; if password verification runs synchronously
    on the event loop, /health waits.
    """
    email = f"qa-perf-{uuid.uuid4().hex[:6]}@example.com"
    statuses: list[int] = []
    health: list[float] = []
    stop = threading.Event()

    def probe() -> None:
        with httpx.Client(timeout=30) as client:
            while not stop.is_set():
                started = time.perf_counter()
                client.get(API_URL.removesuffix("/api") + "/health")
                health.append((time.perf_counter() - started) * 1000)
                time.sleep(0.02)

    def attempt() -> None:
        with httpx.Client(timeout=60) as client:
            response = client.post(
                f"{API_URL}/v1/auth/login", json={"email": email, "password": "wrong-password"}
            )
            statuses.append(response.status_code)

    prober = threading.Thread(target=probe)
    prober.start()
    time.sleep(0.2)
    workers = [threading.Thread(target=attempt) for _ in range(24)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    stop.set()
    prober.join()
    return {"statuses": statuses, "health_max_ms": max(health), "health": health}


def test_concurrent_logins_do_not_stall_event_loop(login_flood: dict[str, Any]) -> None:
    assert login_flood["health_max_ms"] < EVENT_LOOP_STALL_MS, (
        f"/health worst {login_flood['health_max_ms']:.0f} ms"
    )


def test_login_brute_force_is_rate_limited(login_flood: dict[str, Any]) -> None:
    assert 429 in login_flood["statuses"], sorted(set(login_flood["statuses"]))


def test_dataset_preview_cost_does_not_scale_with_assets(
    researcher: Api, qa_project: Callable[[str], dict[str, Any]]
) -> None:
    project = qa_project("perf")
    dataset = researcher.ok(
        researcher.post(
            "/v1/datasets",
            json={
                "project_id": project["id"],
                "name": f"onizleme-gorsel-{uuid.uuid4().hex[:4]}",
                "modality": "image",
                "task_type": "image-classification",
                "dataset_format": "image-classification",
            },
        ),
        201,
    )
    version_id = dataset["latest_version"]["id"]
    count = 30
    manifest = "".join(
        json.dumps({"image": f"g_{i}.png", "label": "a" if i % 2 else "b"}) + "\n"
        for i in range(count)
    ).encode()
    researcher.ok(
        researcher.post(
            f"/v1/dataset-versions/{version_id}/files",
            files={"file": ("manifest.jsonl", manifest)},
            data={"role": "raw"},
        ),
        201,
    )
    # 1x1 PNG: ~2 KB in total; no effect on the disk budget.
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    )
    for i in range(count):
        researcher.ok(
            researcher.post(
                f"/v1/dataset-versions/{version_id}/files",
                files={"file": (f"g_{i}.png", png)},
                data={"role": "asset"},
            ),
            201,
        )
    ok, detail, response = within_budget(
        researcher, f"/v1/dataset-versions/{version_id}/preview", {"limit": 5}, DETAIL_BUDGET_MS
    )
    researcher.ok(response, 200)
    assert ok, f"preview with {count} images (ms): {detail}"


def test_unknown_paths_do_not_create_metric_series() -> None:
    base = API_URL.removesuffix("/api")
    marker = f"qa-perf-card-{uuid.uuid4().hex[:8]}"
    httpx.get(f"{base}/{marker}", timeout=10)
    exposed = httpx.get(f"{base}/metrics", timeout=30).text
    assert marker not in exposed
