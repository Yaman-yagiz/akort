#!/usr/bin/env python3
"""Latency scan of all GET endpoints (read-only).

Calls every GET endpoint in the OpenAPI spec N times, filling path parameters
with EXISTING IDs from a project, and prints p50/p95 latency, response size
and item count as a table. It creates and changes nothing.

Why: without a per-endpoint latency budget, slowdowns arrive silently as the
data grows. This script answers "which endpoint is slowest, how much data
does it return" with one command; `backend/tests_live/test_live_perf.py` turns
the same measurement into a budget test.

GET endpoints with side effects (download URLs that write an audit record,
endpoints that create a card if missing) are SKIPPED BY DEFAULT;
`--allow-side-effects` must only be used with YOUR OWN project.

Usage (from the repo root):
    backend/.venv/bin/python scripts/e2e/api_latency.py
    backend/.venv/bin/python scripts/e2e/api_latency.py --repeat 10 --top 20
    backend/.venv/bin/python scripts/e2e/api_latency.py --project "QA perf ab12cd" \\
        --allow-side-effects --json /tmp/latency.json
    backend/.venv/bin/python scripts/e2e/api_latency.py --id run_id=<uuid> --only /runs/

Environment:
    AKORT_API_URL  (default http://localhost:8000/api)
    AKORT_ADMIN    (default SEED_ADMIN_* from .env; otherwise admin@example.com:akort123!.)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPEC = ROOT / "docs" / "api" / "openapi.json"
DEFAULT_PROJECT = "Siber Guvenlik Demo"

# Streaming or browser/worker-only endpoints: measuring latency is meaningless.
SKIP_ALWAYS: dict[str, str] = {
    "/api/v1/runs/{run_id}/stream": "SSE akisi (surekli baglanti)",
    "/api/v1/system/stream": "SSE akisi (surekli baglanti)",
    "/api/v1/auth/oidc/login": "SSO yonlendirmesi",
    "/api/v1/auth/oidc/callback": "SSO geri donusu (audit yazar)",
    "/internal/runs/{run_id}/control": "ic uc (worker token'i ister)",
}

# Endpoints that write although they are GET. Source: GET handlers in
# backend/app/api/v1/*.py that call `record_audit` / `get_or_create`.
SIDE_EFFECTS: dict[str, str] = {
    "/api/v1/audit-logs/export": "audit kaydi yazar",
    "/api/v1/dataset-versions/{version_id}/files/{file_id}/download-url": "audit kaydi yazar",
    "/api/v1/model-versions/{version_id}/download-url": "audit kaydi yazar",
    "/api/v1/model-versions/{version_id}/dossier.md": "audit kaydi yazar",
    "/api/v1/runs/{run_id}/repro-url": "audit kaydi yazar",
    "/api/v1/labeling/projects/{label_project_id}/export/label-studio": "audit kaydi yazar",
    "/api/v1/datasets/{dataset_id}/card": "kart yoksa olusturur (get_or_create)",
}


@dataclass
class Result:
    path: str
    url: str = ""
    status: int | None = None
    samples_ms: list[float] = field(default_factory=list)
    p50_ms: float | None = None
    p95_ms: float | None = None
    max_ms: float | None = None
    size_bytes: int | None = None
    items: int | None = None
    total: int | None = None
    skipped: str | None = None
    error: str | None = None


def percentile(values: list[float], q: float) -> float:
    """Percentile with linear interpolation (same as the numpy default)."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def login(api_url: str, credentials: str, timeout: float) -> httpx.Client:
    email, _, password = credentials.partition(":")
    client = httpx.Client(base_url=api_url, timeout=timeout)
    response = client.post("/v1/auth/login", json={"email": email, "password": password})
    response.raise_for_status()
    client.headers["Authorization"] = f"Bearer {response.json()['access_token']}"
    return client


def _items(body: Any) -> list[dict[str, Any]]:
    if isinstance(body, dict) and isinstance(body.get("items"), list):
        return body["items"]
    return body if isinstance(body, list) else []


def _get(client: httpx.Client, path: str, **params: Any) -> Any:
    response = client.get(path, params=params)
    if response.status_code != 200:
        return None
    return response.json()


def discover(client: httpx.Client, project_name: str) -> dict[str, str]:
    """Collects existing IDs in the project for path parameters, READ-ONLY.

    With several candidates it picks the "heaviest" one (for example the run
    with the most steps): the latency scan aims to see the worst realistic case.
    """
    ids: dict[str, str] = {}
    projects = _items(_get(client, "/v1/projects", limit=200, search=project_name))
    project = next((p for p in projects if p["name"] == project_name), None)
    if project is None:
        raise SystemExit(f"Proje bulunamadi: {project_name!r}")
    pid = project["id"]
    ids["project_id"] = pid

    # Datasets: the first dataset that has a version and a file.
    for dataset in _items(_get(client, "/v1/datasets", project_id=pid, limit=200)):
        versions = _items(_get(client, f"/v1/datasets/{dataset['id']}/versions"))
        if not versions:
            continue
        ids.setdefault("dataset_id", dataset["id"])
        detail = _get(client, f"/v1/dataset-versions/{versions[0]['id']}") or {}
        files = detail.get("files") or []
        if files:
            ids["dataset_id"] = dataset["id"]
            ids["dataset_version_id"] = versions[0]["id"]
            ids["file_id"] = files[0]["id"]
            break
        ids.setdefault("dataset_version_id", versions[0]["id"])

    base_models = _items(_get(client, "/v1/base-models", limit=1))
    if base_models:
        ids["base_model_id"] = base_models[0]["id"]

    # Runs: the run with the most steps (the candidate with most metrics/logs/events).
    runs = _items(_get(client, "/v1/runs", project_id=pid, limit=200))
    if runs:
        heaviest = max(runs, key=lambda r: (r.get("current_step") or 0, r["created_at"]))
        ids["run_id"] = heaviest["id"]
        ids["job_id"] = heaviest["job_id"]
    jobs = _items(_get(client, "/v1/training/jobs", project_id=pid, limit=200))
    completed = [j for j in jobs if j["status"] == "completed"]
    if ids.get("job_id"):
        anchor = next((j for j in jobs if j["id"] == ids["job_id"]), None)
        peers = [
            j
            for j in completed
            if anchor and j["template_key"] == anchor["template_key"] and j["id"] != anchor["id"]
        ]
        if anchor and peers:
            ids["compare_jobs"] = f"{anchor['id']},{peers[0]['id']}"
            ids["template_key"] = anchor["template_key"]
    if "compare_jobs" not in ids and len(completed) >= 2:
        ids["compare_jobs"] = f"{completed[0]['id']},{completed[1]['id']}"
    chainable = [j for j in jobs if "sft" in j["template_key"] or "dpo" in j["template_key"]]
    ids["init_template_key"] = chainable[0]["template_key"] if chainable else "causal-lm-sft"

    sweeps = _get(client, "/v1/training/sweeps", project_id=pid) or []
    if sweeps:
        ids["sweep_id"] = sweeps[0]["id"]

    models = _items(_get(client, "/v1/models", project_id=pid, limit=200))
    if models:
        ids["model_id"] = models[0]["id"]
    versions = _items(_get(client, "/v1/model-versions", project_id=pid, limit=200))
    if versions:
        promoted = [v for v in versions if v.get("status") == "promoted"]
        ids["model_version_id"] = (promoted or versions)[0]["id"]

    exports = _items(_get(client, "/v1/exports", project_id=pid, limit=1))
    if exports:
        ids["export_id"] = exports[0]["id"]

    evals = _items(_get(client, "/v1/evaluation-runs", project_id=pid, limit=200))
    done = [e for e in evals if e.get("status") == "completed"]
    for run in done:
        peers = [e for e in done if e["suite_id"] == run["suite_id"] and e["id"] != run["id"]]
        if peers:
            ids["eval_run_id"] = run["id"]
            ids["eval_against"] = peers[0]["id"]
            ids["suite_id"] = run["suite_id"]
            break
    if "eval_run_id" not in ids and done:
        ids["eval_run_id"] = done[0]["id"]
        ids["suite_id"] = done[0]["suite_id"]

    label_projects = _get(client, "/v1/labeling/projects", project_id=pid) or []
    if label_projects:
        ids["label_project_id"] = label_projects[0]["id"]
        for label_project in label_projects:
            tasks = _items(
                _get(client, f"/v1/labeling/projects/{label_project['id']}/tasks", limit=5)
            )
            audio = [t for t in tasks if (t.get("payload_json") or {}).get("audio_path")]
            if audio:
                ids["task_id"] = audio[0]["id"]
                break

    corpora = _items(_get(client, "/v1/rag/corpora", project_id=pid, limit=200))
    if corpora:
        ids["corpus_id"] = max(corpora, key=lambda c: c.get("chunk_count") or 0)["id"]
    rag_evals = _get(client, "/v1/rag/evaluations", project_id=pid) or []
    if rag_evals:
        ids["evaluation_id"] = rag_evals[0]["id"]

    webhooks = _get(client, "/v1/webhooks", project_id=pid) or []
    if webhooks:
        ids["webhook_id"] = webhooks[0]["id"]

    # For resources the project does not have at all (sweep, webhook, audio task),
    # other projects are looked at READ-ONLY, so no endpoint is left unmeasured.
    others = [p["id"] for p in _items(_get(client, "/v1/projects", limit=200)) if p["id"] != pid]
    for other in others:
        if "sweep_id" not in ids:
            found = _get(client, "/v1/training/sweeps", project_id=other) or []
            if found:
                ids["sweep_id"] = found[0]["id"]
        if "webhook_id" not in ids:
            found = _get(client, "/v1/webhooks", project_id=other) or []
            if found:
                ids["webhook_id"] = found[0]["id"]
        if "task_id" not in ids:
            for label_project in _get(client, "/v1/labeling/projects", project_id=other) or []:
                tasks = _items(
                    _get(client, f"/v1/labeling/projects/{label_project['id']}/tasks", limit=5)
                )
                audio = [t for t in tasks if (t.get("payload_json") or {}).get("audio_path")]
                if audio:
                    ids["task_id"] = audio[0]["id"]
                    break
    return ids


def resolve(path: str, spec_op: dict[str, Any], ids: dict[str, str]) -> tuple[str, dict, str]:
    """Fills the path and required query parameters; returns the reason if any is missing."""
    param_map = {
        "project_id": "project_id",
        "dataset_id": "dataset_id",
        "file_id": "file_id",
        "base_model_id": "base_model_id",
        "job_id": "job_id",
        "run_id": "run_id",
        "sweep_id": "sweep_id",
        "model_id": "model_id",
        "export_id": "export_id",
        "suite_id": "suite_id",
        "eval_run_id": "eval_run_id",
        "label_project_id": "label_project_id",
        "task_id": "task_id",
        "corpus_id": "corpus_id",
        "evaluation_id": "evaluation_id",
        "webhook_id": "webhook_id",
    }
    url = path.removeprefix("/api")
    for name in re.findall(r"{(\w+)}", path):
        key = param_map.get(name)
        if name == "version_id":
            key = "dataset_version_id" if "/dataset-versions/" in path else "model_version_id"
        value = ids.get(key or "")
        if not value:
            return url, {}, f"kimlik yok: {name}"
        url = url.replace("{" + name + "}", value)

    params: dict[str, Any] = {}
    for param in spec_op.get("parameters", []):
        if param.get("in") != "query":
            continue
        name = param["name"]
        if name == "project_id":
            # Call list endpoints scoped to the project, as in realistic use.
            params[name] = ids["project_id"]
        elif not param.get("required"):
            continue
        elif name == "jobs":
            if "compare_jobs" not in ids:
                return url, {}, "karsilastirilacak iki is yok"
            params[name] = ids["compare_jobs"]
        elif name == "against":
            if "eval_against" not in ids:
                return url, {}, "karsilastirilacak ikinci eval yok"
            params[name] = ids["eval_against"]
        elif name == "template_key":
            params[name] = ids.get("init_template_key", "causal-lm-sft")
        elif name == "page":
            params[name] = "runs"
        elif name == "path":
            return url, {}, "dosya yolu gerekli (yan etkili uc)"
        else:
            return url, {}, f"zorunlu sorgu parametresi cozulemedi: {name}"
    return url, params, ""


def measure(
    client: httpx.Client, url: str, params: dict[str, Any], repeat: int, warmup: int
) -> Result:
    result = Result(path="", url=url)
    for i in range(warmup + repeat):
        started = time.perf_counter()
        response = client.get(url, params=params)
        elapsed = (time.perf_counter() - started) * 1000
        result.status = response.status_code
        if i >= warmup:
            result.samples_ms.append(round(elapsed, 2))
        if i == warmup + repeat - 1:
            result.size_bytes = len(response.content)
            if response.headers.get("content-type", "").startswith("application/json"):
                try:
                    body = response.json()
                except ValueError:
                    body = None
                if isinstance(body, dict) and "total" in body and "items" in body:
                    result.items = len(body["items"])
                    result.total = body["total"]
                elif isinstance(body, list):
                    result.items = len(body)
            if response.status_code >= 400:
                result.error = response.text[:160]
    result.p50_ms = round(statistics.median(result.samples_ms), 1)
    result.p95_ms = round(percentile(result.samples_ms, 0.95), 1)
    result.max_ms = round(max(result.samples_ms), 1)
    return result


def scan(args: argparse.Namespace) -> list[Result]:
    spec = json.loads(Path(args.spec).read_text())
    client = login(args.api_url, args.credentials, args.timeout)
    ids = discover(client, args.project)
    for override in args.id:
        key, _, value = override.partition("=")
        ids[key] = value
    if args.verbose:
        print("kimlikler:", json.dumps(ids, indent=1), file=sys.stderr)

    results: list[Result] = []
    for path, operations in spec["paths"].items():
        operation = operations.get("get")
        if operation is None:
            continue
        if args.only and not any(fragment in path for fragment in args.only):
            continue
        if path in SKIP_ALWAYS:
            results.append(Result(path=path, skipped=SKIP_ALWAYS[path]))
            continue
        if path in SIDE_EFFECTS and not args.allow_side_effects:
            results.append(Result(path=path, skipped=f"yan etkili: {SIDE_EFFECTS[path]}"))
            continue
        if not path.startswith("/api/"):
            # /health, /health/ready: outside the API prefix.
            url = args.api_url.removesuffix("/api") + path
            result = measure(client, url, {}, args.repeat, args.warmup)
        else:
            url, params, reason = resolve(path, operation, ids)
            if reason:
                results.append(Result(path=path, skipped=reason))
                continue
            result = measure(client, url, params, args.repeat, args.warmup)
        result.path = path
        results.append(result)
    return results


def render(results: list[Result], top: int) -> str:
    measured = [r for r in results if r.skipped is None]
    measured.sort(key=lambda r: r.p95_ms or 0, reverse=True)
    lines = [
        f"{'#':>3} {'p50 ms':>8} {'p95 ms':>8} {'max ms':>8} {'bayt':>9} {'oge':>6} "
        f"{'toplam':>7} {'kod':>4}  uc",
    ]
    for index, r in enumerate(measured[:top] if top else measured, start=1):
        lines.append(
            f"{index:>3} {r.p50_ms:>8.1f} {r.p95_ms:>8.1f} {r.max_ms:>8.1f} "
            f"{r.size_bytes or 0:>9} {'' if r.items is None else r.items:>6} "
            f"{'' if r.total is None else r.total:>7} {r.status:>4}  {r.path}"
        )
    failing = [r for r in measured if (r.status or 0) >= 400]
    skipped = [r for r in results if r.skipped]
    all_p95 = [r.p95_ms for r in measured if r.p95_ms is not None]
    lines.append("")
    lines.append(
        f"olculen {len(measured)} uc, atlanan {len(skipped)}, 4xx/5xx {len(failing)}; "
        f"p95 medyani {statistics.median(all_p95):.1f} ms"
        if all_p95
        else "olculen yok"
    )
    for r in failing:
        lines.append(f"  HATA {r.status} {r.path}: {r.error}")
    for r in skipped:
        lines.append(f"  ATLANDI {r.path}: {r.skipped}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--api-url", default=os.environ.get("AKORT_API_URL", "http://localhost:8000/api")
    )
    parser.add_argument(
        "--credentials", default=os.environ.get("AKORT_ADMIN", "admin@example.com:akort123!.")
    )
    parser.add_argument("--spec", default=str(DEFAULT_SPEC), help="OpenAPI JSON dosyasi")
    parser.add_argument("--project", default=DEFAULT_PROJECT, help="kimliklerin alinacagi proje")
    parser.add_argument("--repeat", type=int, default=5, help="olculen cagri sayisi")
    parser.add_argument("--warmup", type=int, default=1, help="sayilmayan isinma cagrisi")
    parser.add_argument("--top", type=int, default=15, help="tabloda gosterilecek uc (0=hepsi)")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--only", action="append", default=[], help="yol parcasi filtresi")
    parser.add_argument("--id", action="append", default=[], help="kimlik ez: run_id=<uuid>")
    parser.add_argument(
        "--allow-side-effects",
        action="store_true",
        help="audit yazan GET uclarini da cagir (YALNIZCA kendi projenizle)",
    )
    parser.add_argument("--json", help="ham sonuclari bu dosyaya yaz")
    parser.add_argument("--verbose", action="store_true")
    parsed = parser.parse_args(argv)
    parsed.api_url = parsed.api_url.rstrip("/")
    return parsed


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results = scan(args)
    print(render(results, args.top))
    if args.json:
        Path(args.json).write_text(
            json.dumps([asdict(r) for r in results], indent=1, ensure_ascii=False)
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
