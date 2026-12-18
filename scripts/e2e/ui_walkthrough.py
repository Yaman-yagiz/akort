#!/usr/bin/env python3
"""End-to-end walkthrough of the Akort web UI (headless Chrome + Chrome DevTools Protocol).

What it does
- Visits every route (frontend/src/App.tsx), each page's tabs (primary, and secondary under
  "Ayrintilar"), the main dialogs and the command palette (Cmd/Ctrl+K).
- At each step: screenshot, console errors (Runtime.exceptionThrown, console.error,
  Log.entryAdded), failed requests (Network.loadingFailed), 4xx/5xx responses, page load
  time (DCL, load, FCP, LCP, CLS), request count, API wait time, repeated requests.
- Checks: raw i18n key, text left in the other language, raw status value, "undefined/NaN",
  horizontal overflow, clipped text, WCAG contrast, too-small text, control without an
  accessible name, focus ring (with Tab), dialog focus trap + Esc, write button for a viewer.
- Combinations: role (admin/researcher/viewer) x theme (dark/light) x language (tr/en) x width
  (1440/390). `--profile` picks a ready-made matrix; `--roles/--themes/--langs/--widths` build
  a Cartesian product.
- Optional write flow (`--write`): opens its own "QA ui <id>" project, uploads a dataset,
  takes the training wizard up to preflight (`--train` starts the smallest real training and
  deletes its checkpoints when done), creates and deletes a token and a webhook, tries
  governance + the two-person rule + the approval flow. It does NOT WRITE to other projects;
  it only reads the demo data.

Usage
    backend/.venv/bin/python scripts/e2e/ui_walkthrough.py --out /tmp/akort-ui
    backend/.venv/bin/python scripts/e2e/ui_walkthrough.py --profile quick
    backend/.venv/bin/python scripts/e2e/ui_walkthrough.py --profile standard --write --train
    backend/.venv/bin/python scripts/e2e/ui_walkthrough.py --roles viewer --langs en --widths 390

Requirements: Python 3.11+, `websockets` (present in backend/.venv), Google Chrome, node and
frontend/node_modules (the i18n dictionary is read with esbuild). Environment: AKORT_WEB_URL,
AKORT_API_URL, AKORT_ADMIN / AKORT_RESEARCHER / AKORT_VIEWER ("email:password").
Without Chrome or node (Arch): CHROME_BIN=scripts/e2e/chrome_docker.sh, AKORT_NODE (node
wrapper) and AKORT_NODE_MODULES (node_modules outside the repo). Install signed by an
in-house CA (Spark): --ca-file volumes/tls/ca/ca.crt (or AKORT_CA_FILE).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import dataclasses
import gzip
import itertools
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import websockets

REPO = Path(__file__).resolve().parents[2]
FRONTEND = REPO / "frontend"
DEMO_DATA = REPO / "scripts" / "demo_data"
DEFAULT_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DEFAULT_CREDENTIALS = {
    "admin": "admin@example.com:akort123!.",
    "researcher": "researcher@example.com:researcher12345",
    "viewer": "viewer@example.com:viewer12345",
}
TERMINAL = {"completed", "failed", "cancelled", "orphaned"}
# i18n keys of actions that need write permission: a viewer MUST NOT SEE them.
WRITE_KEYS = [
    "projects.create",
    "datasets.create",
    "datasets.import.start",
    "datasets.revalidate",
    "labeling.create",
    "training.newRun",
    "training.submit",
    "training.cancel",
    "training.resume",
    "sweeps.create",
    "evaluations.createSuite",
    "exports.create",
    "exports.publish.title",
    "models.promote",
    "rag.createCorpus",
    "settings.createUser",
    "enterprise.webhooks.create",
    "hardware.import.addToCatalog",
    "localModels.button",
]
RAW_STATUS = [
    "completed",
    "failed",
    "running",
    "queued",
    "cancelled",
    "pending",
    "draft",
    "promoted",
    "archived",
    "ready",
    "invalid",
    "validating",
    "orphaned",
    "succeeded",
    "revoked",
    "active",
]


# ----------------------------------------------------------------------------------------------
# Helper JS injected into the page (runs in every new document, BEFORE the app scripts)
# ----------------------------------------------------------------------------------------------

QA_JS = (Path(__file__).with_name("ui_walkthrough_helpers.js")).read_text()


# ----------------------------------------------------------------------------------------------
# Helpers: API, i18n, Chrome, CDP
# ----------------------------------------------------------------------------------------------


class ApiError(Exception):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status = status
        self.body = body


class Api:
    """Small stdlib HTTP client (paths `/v1/...`)."""

    def __init__(self, base: str, email: str, password: str) -> None:
        self.base = base.rstrip("/")
        self.token = ""
        body = self.call("POST", "/v1/auth/login", {"email": email, "password": password})
        self.session = body
        self.user = body["user"]
        self.token = body["access_token"]

    def call(
        self, method: str, path: str, body: Any = None, params: dict[str, Any] | None = None
    ) -> Any:
        url = self.base + path
        if params:
            clean = {k: v for k, v in params.items() if v is not None}
            url += "?" + urllib.parse.urlencode(clean)
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(url, data=data, method=method)
        request.add_header("Content-Type", "application/json")
        if self.token:
            request.add_header("Authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                raw = response.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as exc:
            raise ApiError(exc.code, exc.read().decode(errors="replace")) from None

    def get(self, path: str, **params: Any) -> Any:
        return self.call("GET", path, params=params)

    def post(self, path: str, body: Any = None) -> Any:
        return self.call("POST", path, body)

    def put(self, path: str, body: Any = None) -> Any:
        return self.call("PUT", path, body)

    def patch(self, path: str, body: Any = None) -> Any:
        return self.call("PATCH", path, body)


def items(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        return list(payload.get("items") or [])
    return list(payload or [])


# The demo project's name on new installs (DEMO_PROJECT_NAME in backend/app/seed/core.py)
# and, as a fallback, its earlier Turkish name, which installs seeded before the English
# translation keep.
DEMO_PROJECT_NAMES = ("Cybersecurity Demo", "Siber Guvenlik Demo")


def find_project(projects: list[dict[str, Any]], project_name: str | None) -> dict[str, Any] | None:
    """The project named `project_name`; without a name, the demo project under either name."""
    for name in (project_name,) if project_name else DEMO_PROJECT_NAMES:
        project = next((p for p in projects if p["name"] == name), None)
        if project is not None:
            return project
    return None


def api_alive(base: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base.rstrip('/')}/v1/auth/oidc/config", timeout=5):
            return True
    except (OSError, ValueError):
        return False


def _dotenv_admin() -> str | None:
    """Admin account from the .env at the repo root (same source as the live tests)."""
    env_file = REPO / ".env"
    if not env_file.is_file():
        return None
    values: dict[str, str] = {}
    for line in env_file.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and not key.lstrip().startswith("#"):
            values[key.strip()] = value.strip().strip("'\"")
    if not values.get("SEED_ADMIN_PASSWORD"):
        return None
    return (
        f"{values.get('SEED_ADMIN_EMAIL') or 'admin@example.com'}:{values['SEED_ADMIN_PASSWORD']}"
    )


def credentials(role: str) -> tuple[str, str]:
    default = DEFAULT_CREDENTIALS[role]
    if role == "admin":
        default = _dotenv_admin() or default
    raw = os.environ.get(f"AKORT_{role.upper()}", default)
    email, _, password = raw.partition(":")
    return email, password


# Role of the temporary account in the demo project being read. Without membership the
# walkthrough got 403 on every project request and tested "a user without access" instead
# of the role's behaviour (Mac, 2026-10-25: 87 menu probes got 403 as viewer, 44 as researcher).
QA_PROJECT_ROLES = {"researcher": "contributor", "viewer": "viewer"}


def provision_qa_accounts(api_base: str, project_name: str | None) -> dict[str, list[Any]]:
    """Temporary researcher and viewer when demo accounts are off (as in the live tests).

    The password is random on every run and is written only to this process's
    environment; it is stored nowhere. The accounts become members of the demo
    project being read, with their roles; at the end of the run the accounts are
    deactivated and the memberships this run added are removed.
    """
    import secrets

    admin = Api(api_base, *credentials("admin"))
    domain = admin.user["email"].partition("@")[2] or "example.com"
    existing = {user["email"]: user for user in items(admin.get("/v1/users", limit=200))}
    project = find_project(items(admin.get("/v1/projects", limit=200)), project_name)
    temporary: list[str] = []
    memberships: list[tuple[str, str, str]] = []
    for role in ("researcher", "viewer"):
        email = f"qa-ui-{role}@{domain}"
        password = secrets.token_urlsafe(24)
        if email in existing:
            user = admin.patch(
                f"/v1/users/{existing[email]['id']}",
                {"password": password, "is_active": True, "roles": [role]},
            )
        else:
            user = admin.post(
                "/v1/users",
                {
                    "email": email,
                    "password": password,
                    "display_name": f"QA UI {role}",
                    "roles": [role],
                },
            )
        temporary.append(user["id"])
        os.environ[f"AKORT_{role.upper()}"] = f"{email}:{password}"
        if project is not None:
            member = admin.post(
                f"/v1/projects/{project['id']}/members",
                {"email": email, "role": QA_PROJECT_ROLES[role]},
            )
            if member.get("added"):
                memberships.append((project["id"], user["id"], email))
    return {"users": temporary, "memberships": memberships}


def retire_qa_accounts(api_base: str, provisioned: dict[str, list[Any]]) -> None:
    admin = Api(api_base, *credentials("admin"))
    for project_id, user_id, email in provisioned["memberships"]:
        with contextlib.suppress(ApiError):
            admin.post(
                f"/v1/projects/{project_id}/members/{user_id}/remove",
                {"confirm_name": email, "reason": "UI walkthrough finished"},
            )
    for user_id in provisioned["users"]:
        admin.patch(f"/v1/users/{user_id}", {"is_active": False})


def flatten(tree: dict[str, Any], prefix: str = "") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for key, value in tree.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            out.extend(flatten(value, path))
        else:
            out.append((path, str(value)))
    return out


def load_i18n(cache: Path) -> dict[str, dict[str, str]]:
    """frontend/src/i18n/{en,tr}.ts -> flat dictionary (bundled with esbuild, read with node).

    On a machine without node (Arch), AKORT_NODE can be a wrapper (e.g. node in
    Docker) and AKORT_NODE_MODULES a node_modules outside the repo; creating
    node_modules in the repo would trigger the editor's indexing.
    """
    modules = Path(os.environ.get("AKORT_NODE_MODULES") or FRONTEND / "node_modules")
    esbuild = modules / ".bin" / "esbuild"
    node = os.environ.get("AKORT_NODE") or shutil.which("node")
    if not esbuild.exists() or not node:
        raise SystemExit(
            "could not read i18n: node and frontend/node_modules (esbuild) are required "
            "(or AKORT_NODE / AKORT_NODE_MODULES)"
        )
    cache.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict[str, str]] = {}
    for lang in ("en", "tr"):
        target = cache / f"i18n-{lang}.cjs"
        subprocess.run(
            [
                str(esbuild),
                str(FRONTEND / "src" / "i18n" / f"{lang}.ts"),
                "--bundle",
                "--format=cjs",
                "--platform=node",
                "--log-level=error",
                f"--outfile={target}",
            ],
            check=True,
        )
        script = f"process.stdout.write(JSON.stringify(require({json.dumps(str(target))}).{lang}))"
        raw = subprocess.run([node, "-e", script], check=True, capture_output=True, text=True)
        out[lang] = dict(flatten(json.loads(raw.stdout)))
    return out


def build_qa_js(i18n: dict[str, dict[str, str]]) -> str:
    en, tr = i18n["en"], i18n["tr"]
    en_values, tr_values = set(en.values()), set(tr.values())

    def only(src: dict[str, str], dst: dict[str, str], dst_values: set[str]) -> list[str]:
        return sorted(
            {
                v.strip()
                for k, v in src.items()
                if dst.get(k) != v
                and v.strip() not in dst_values
                and "{{" not in v
                and len(v.strip()) >= 4
                and re.search(r"[A-Za-z]{3}", v)
            }
        )

    replacements = {
        "__KEYS__": json.dumps(sorted(en)),
        "__NS__": json.dumps(sorted({k.split(".")[0] for k in en})),
        "__EN_ONLY__": json.dumps(only(en, tr, tr_values)),
        "__TR_ONLY__": json.dumps(only(tr, en, en_values)),
        "__RAW__": json.dumps(RAW_STATUS),
    }
    script = QA_JS
    for marker, value in replacements.items():
        script = script.replace(marker, value)
    return script


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# Install signed by an in-house CA (DGX Spark, `--ca-file`): Chrome does not accept a CA
# file unless it is added to the OS trust store, so it ignores certificate errors. The
# same server's certificate is verified against the CA on the Python side (main).
CHROME_EXTRA_ARGS: list[str] = []


class Chrome:
    def __init__(self, binary: str, profile: Path, headful: bool) -> None:
        self.port = free_port()
        self.profile = profile
        shutil.rmtree(profile, ignore_errors=True)
        args = [
            binary,
            f"--remote-debugging-port={self.port}",
            f"--user-data-dir={profile}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-component-update",
            "--disable-sync",
            "--disable-features=Translate,MediaRouter",
            "--mute-audio",
            "--window-size=1440,1000",
            *CHROME_EXTRA_ARGS,
            "about:blank",
        ]
        if not headful:
            args.insert(1, "--headless=new")
        self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def endpoint(self, path: str) -> Any:
        url = f"http://127.0.0.1:{self.port}{path}"
        for _ in range(150):
            try:
                with urllib.request.urlopen(url, timeout=2) as response:
                    return json.load(response)
            except (OSError, ValueError):
                time.sleep(0.2)
        raise SystemExit("could not connect to Chrome")

    def page_ws(self) -> str:
        for _ in range(50):
            pages = [p for p in self.endpoint("/json/list") if p.get("type") == "page"]
            if pages:
                return pages[0]["webSocketDebuggerUrl"]
            time.sleep(0.2)
        raise SystemExit("Chrome tab not found")

    def open_tab(self, request: urllib.request.Request) -> dict[str, Any]:
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.load(response)

    def close(self) -> None:
        self.proc.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.proc.wait(timeout=10)
        shutil.rmtree(self.profile, ignore_errors=True)


class CdpError(Exception):
    pass


class Cdp:
    """Single-tab CDP client: responses via Futures, events go to the listeners."""

    def __init__(self, ws: Any) -> None:
        self.ws = ws
        self.seq = 0
        self.pending: dict[int, asyncio.Future[Any]] = {}
        self.listeners: list[Callable[[dict[str, Any]], None]] = []
        self.reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        try:
            async for raw in self.ws:
                message = json.loads(raw)
                if "id" in message:
                    future = self.pending.pop(message["id"], None)
                    if future and not future.done():
                        future.set_result(message)
                    continue
                for listener in self.listeners:
                    try:
                        listener(message)
                    except Exception as exc:
                        print(f"  ! listener error: {exc}")
        except websockets.ConnectionClosed:
            pass
        finally:
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(CdpError("connection closed"))

    async def send(self, method: str, _timeout: float = 45.0, **params: Any) -> dict[str, Any]:
        self.seq += 1
        ident = self.seq
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self.pending[ident] = future
        await self.ws.send(json.dumps({"id": ident, "method": method, "params": params}))
        message = await asyncio.wait_for(future, _timeout)
        if "error" in message:
            raise CdpError(f"{method}: {message['error']}")
        return message.get("result", {})

    async def js(self, expression: str, _timeout: float = 45.0) -> Any:
        result = await self.send(
            "Runtime.evaluate",
            _timeout=_timeout,
            expression=expression,
            returnByValue=True,
            awaitPromise=True,
        )
        if "exceptionDetails" in result:
            details = result["exceptionDetails"]
            text = details.get("exception", {}).get("description") or details.get("text")
            raise CdpError(f"JS error: {str(text)[:300]}")
        return result.get("result", {}).get("value")


class Recorder:
    """Collects network, console and page events in order; steps are sliced with `mark()`."""

    def __init__(self) -> None:
        self.counter = itertools.count(1)
        self.requests: dict[str, dict[str, Any]] = {}
        self.console: list[dict[str, Any]] = []
        self.load_events = 0
        self.lcp: list[float] = []

    def mark(self) -> int:
        return next(self.counter)

    def __call__(self, message: dict[str, Any]) -> None:
        method = message.get("method")
        params = message.get("params", {})
        if method == "Network.requestWillBeSent":
            rid = params["requestId"]
            previous = self.requests.get(rid)
            if previous and params.get("redirectResponse"):
                previous["end"] = params["timestamp"]
                previous["status"] = params["redirectResponse"].get("status")
                rid = f"{rid}-r{next(self.counter)}"
                self.requests[rid] = previous
                rid = params["requestId"]
            self.requests[rid] = {
                "seq": next(self.counter),
                "url": params["request"]["url"],
                "method": params["request"]["method"],
                "type": params.get("type"),
                "start": params["timestamp"],
                "end": None,
                "status": None,
                "failed": None,
                "canceled": False,
                "bytes": 0,
                "cached": False,
            }
        elif method == "Network.responseReceived":
            record = self.requests.get(params["requestId"])
            if record:
                response = params["response"]
                record["status"] = response.get("status")
                record["cached"] = bool(
                    response.get("fromDiskCache") or response.get("fromPrefetchCache")
                )
        elif method == "Network.requestServedFromCache":
            record = self.requests.get(params["requestId"])
            if record:
                record["cached"] = True
        elif method == "Network.loadingFinished":
            record = self.requests.get(params["requestId"])
            if record:
                record["end"] = params["timestamp"]
                record["bytes"] = params.get("encodedDataLength", 0)
        elif method == "Network.loadingFailed":
            record = self.requests.get(params["requestId"])
            if record:
                record["end"] = params["timestamp"]
                record["failed"] = params.get("errorText")
                record["canceled"] = bool(params.get("canceled"))
        elif method == "Runtime.consoleAPICalled" and params.get("type") in ("error", "warning"):
            text = " ".join(
                str(arg.get("value", arg.get("description", "")))[:300]
                for arg in params.get("args", [])
            )
            self.console.append(
                {"seq": next(self.counter), "kind": f"console.{params['type']}", "text": text}
            )
        elif method == "Runtime.exceptionThrown":
            details = params.get("exceptionDetails", {})
            text = details.get("exception", {}).get("description") or details.get("text", "")
            self.console.append(
                {"seq": next(self.counter), "kind": "exception", "text": str(text)[:500]}
            )
        elif method == "Log.entryAdded":
            entry = params.get("entry", {})
            if entry.get("level") in ("error", "warning"):
                self.console.append(
                    {
                        "seq": next(self.counter),
                        "kind": f"log.{entry.get('level')}",
                        "text": str(entry.get("text", ""))[:300],
                        "url": entry.get("url"),
                    }
                )
        elif method == "Page.loadEventFired":
            self.load_events += 1
        elif method == "PerformanceTimeline.timelineEventAdded":
            event = params.get("event", {})
            if event.get("type") == "largest-contentful-paint":
                details = event.get("lcpDetails", {})
                self.lcp.append(details.get("renderTime") or details.get("loadTime") or 0)

    def inflight(self) -> list[dict[str, Any]]:
        return [
            r
            for r in self.requests.values()
            if r["end"] is None
            and r["type"] not in ("EventSource", "WebSocket", "Ping")
            and "/stream" not in r["url"]
        ]

    def since(self, mark: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        requests = [r for r in self.requests.values() if r["seq"] > mark]
        console = [c for c in self.console if c["seq"] > mark]
        return requests, console


def summarize_requests(requests: list[dict[str, Any]], web: str) -> dict[str, Any]:
    """Builds a step's network summary (API count, wait, errors, repeats)."""
    api = [r for r in requests if "/api/" in r["url"]]
    finished = [r for r in api if r["end"] is not None]
    durations = [(r["end"] - r["start"]) * 1000 for r in finished]
    keys = Counter(f"{r['method']} {mask(r['url'], web)}" for r in api)
    shapes = Counter(f"{r['method']} {short_url(r['url'], web).split('?')[0]}" for r in api)
    failed = [
        {"url": short_url(r["url"], web), "error": r["failed"], "type": r["type"]}
        for r in requests
        if r["failed"] and not r["canceled"]
    ]
    canceled = [short_url(r["url"], web) for r in requests if r["canceled"]]
    http_errors = [
        {"url": short_url(r["url"], web), "method": r["method"], "status": r["status"]}
        for r in requests
        if r["status"] and r["status"] >= 400
    ]
    scripts = [short_url(r["url"], web) for r in requests if r["type"] == "Script"]
    return {
        "total": len(requests),
        "api": len(api),
        "api_wait_ms_total": round(sum(durations)),
        "api_max_ms": round(max(durations)) if durations else 0,
        "api_slowest": sorted(
            (
                {"url": short_url(r["url"], web), "ms": round((r["end"] - r["start"]) * 1000)}
                for r in finished
            ),
            key=lambda item: -item["ms"],
        )[:3],
        "bytes": sum(r["bytes"] for r in requests),
        "scripts": scripts,
        "failed": failed,
        "canceled": canceled,
        "http_errors": http_errors,
        "duplicates": {k: n for k, n in keys.items() if n > 1},
        "fan_out": {k: n for k, n in shapes.items() if n >= 5},
        "endpoints": dict(shapes),
    }


def mask(url: str, web: str) -> str:
    if url.startswith(web):
        url = url[len(web) :]
    return re.sub(r"token=[^&]+", "token=***", url)


SECRET_RE = re.compile(r"(dvt_|hf_)[A-Za-z0-9_\-]{6,}")


def redact(text: str) -> str:
    """No token/secret value is written to the report file."""
    return SECRET_RE.sub(lambda m: m.group(1) + "***", text)


def short_url(url: str, web: str) -> str:
    if url.startswith(web):
        url = url[len(web) :]
    url = re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "{id}", url)
    return re.sub(r"token=[^&]+", "token=***", url)


# ----------------------------------------------------------------------------------------------
# Combination and page definitions
# ----------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Combo:
    role: str
    theme: str
    lang: str
    width: int
    level: str = "pages"  # pages | tabs | full

    @property
    def mobile(self) -> bool:
        return self.width < 768

    @property
    def slug(self) -> str:
        return f"{self.role}-{self.theme}-{self.lang}-{self.width}"


PROFILES: dict[str, list[Combo]] = {
    "quick": [Combo("admin", "dark", "tr", 1440, "tabs")],
    "standard": [
        Combo("admin", "dark", "tr", 1440, "full"),
        Combo("admin", "light", "en", 1440, "tabs"),
        Combo("researcher", "dark", "tr", 1440, "tabs"),
        Combo("viewer", "dark", "tr", 1440, "tabs"),
        Combo("viewer", "light", "en", 390, "pages"),
        Combo("admin", "dark", "tr", 390, "tabs"),
        Combo("admin", "light", "en", 390, "pages"),
    ],
}


@dataclasses.dataclass
class DialogSpec:
    name: str
    opener: str  # JS expression: returns the result of __qa.pick(...)
    need: str = "write"  # any | write | admin
    checks: list[tuple[str, str]] = dataclasses.field(default_factory=list)  # (name, JS)


@dataclasses.dataclass
class PageSpec:
    name: str
    path: str
    need: str = "any"  # any | admin
    dialogs: list[DialogSpec] = dataclasses.field(default_factory=list)
    actions: list[str] = dataclasses.field(default_factory=list)
    expect: str | None = None  # not_found | landing | unauthorized
    project: str | None = None
    tabs: bool = True


def app_routes() -> list[str]:
    """Route patterns in frontend/src/App.tsx (for the coverage check when the menu changes)."""
    source = (FRONTEND / "src" / "App.tsx").read_text()
    routes = []
    for path in re.findall(r'<Route\s+[^>]*?path="([^"]+)"', source, flags=re.S):
        if path in ("*",):
            continue
        routes.append(path if path.startswith("/") else f"/app/{path}")
    return routes


def route_coverage(specs: list[PageSpec]) -> dict[str, Any]:
    """How much of the App.tsx routes the defined page steps cover."""
    visited = [spec.path.split("?")[0] for spec in specs] + ["/", "/login"]
    uncovered = []
    for route in app_routes():
        pattern = "^" + re.sub(r":[A-Za-z]+", "[^/]+", route) + "$"
        if not any(re.match(pattern, path) for path in visited):
            uncovered.append(route)
    return {"routes": app_routes(), "uncovered": uncovered}


def js_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


class Labels:
    def __init__(self, i18n: dict[str, dict[str, str]], lang: str) -> None:
        self.table = i18n[lang]

    def __call__(self, key: str, **values: Any) -> str:
        text = self.table.get(key, key)
        for name, value in values.items():
            text = text.replace("{{" + name + "}}", str(value))
        return text


def by_text(label: str, **opts: Any) -> str:
    return f"__qa.pick(__qa.find({js_str(label)}, {json.dumps(opts)}))"


def by_aria(label: str) -> str:
    return f"__qa.pick(__qa.find({js_str(label)}, {{aria: true, sel: 'button,a'}}))"


def page_specs(ids: dict[str, Any], lbl: Labels) -> list[PageSpec]:
    """All routes. IDs are discovered from live data (demo project, read-only)."""
    missing = str(uuid.UUID(int=0x5EED))
    create_disabled = (
        "create-disabled-when-empty",
        f"__qa.buttonState({js_str(lbl('app.create'))}, 'dialog')",
    )
    pages = [
        PageSpec("dashboard", "/app", actions=["shell_controls"]),
        PageSpec(
            "projects",
            "/app/projects",
            dialogs=[
                DialogSpec(
                    "project-create", by_text(lbl("projects.create")), checks=[create_disabled]
                ),
                DialogSpec("project-governance", by_aria(lbl("enterprise.governance.open")), "any"),
            ],
        ),
        PageSpec(
            "datasets",
            "/app/datasets",
            dialogs=[DialogSpec("dataset-import", by_text(lbl("datasets.import.start")))],
            actions=["row_click"],
        ),
        PageSpec("dataset-create", "/app/datasets/new", actions=["dataset_form_validation"]),
        PageSpec("dataset-detail", f"/app/datasets/{ids['dataset']}"),
    ]
    if ids.get("dataset_invalid"):
        pages.append(PageSpec("dataset-detail-invalid", f"/app/datasets/{ids['dataset_invalid']}"))
    pages += [
        PageSpec(
            "labeling",
            "/app/labeling",
            dialogs=[DialogSpec("labeling-create", by_text(lbl("labeling.create")))],
        ),
    ]
    if ids.get("label_project"):
        pages.append(PageSpec("labeling-workspace", f"/app/labeling/{ids['label_project']}"))
    pages += [
        PageSpec("runs", "/app/runs", actions=["runs_pagination", "runs_compare_select"]),
        PageSpec("run-new", "/app/runs/new", actions=["wizard_readonly"]),
    ]
    if ids.get("compare"):
        pages.append(PageSpec("run-compare", f"/app/runs/compare?jobs={','.join(ids['compare'])}"))
    pages.append(PageSpec("run-compare-empty", "/app/runs/compare"))
    for key in ("job_done", "job_llm", "job_failed"):
        if ids.get(key):
            pages.append(PageSpec(f"run-detail-{key[4:]}", f"/app/runs/{ids[key]}"))
    pages.append(
        PageSpec(
            "sweeps",
            "/app/sweeps",
            # "Yeni tarama" is no longer a dialog but the /app/sweeps/new page (separate step).
        )
    )
    if ids.get("sweep_project"):
        pages.append(
            PageSpec("sweeps-with-data", "/app/sweeps", project=ids["sweep_project"], tabs=False)
        )
    # Not visited before (route coverage warned): sweep wizard, inference
    # sessions and the in-app guide.
    pages.append(PageSpec("sweep-new", "/app/sweeps/new"))
    pages.append(
        PageSpec(
            "evaluations",
            "/app/evaluations",
            dialogs=[
                DialogSpec("evaluation-suite-create", by_text(lbl("evaluations.createSuite")))
            ],
        )
    )
    for key in ("eval_cm", "eval_judge", "eval_failed"):
        if ids.get(key):
            pages.append(PageSpec(f"evaluation-{key[5:]}", f"/app/evaluations/{ids[key]}"))
    pages += [
        PageSpec("rag", "/app/rag"),
        PageSpec("inference", "/app/inference"),
        PageSpec("models", "/app/models"),
        PageSpec("registry", "/app/registry"),
    ]
    if ids.get("inference_session"):
        pages.append(PageSpec("inference-session", f"/app/inference/{ids['inference_session']}"))
    if ids.get("version_draft"):
        pages.append(
            PageSpec(
                "model-version-draft",
                f"/app/models/versions/{ids['version_draft']}",
                dialogs=[
                    DialogSpec("export", by_text(lbl("exports.create"))),
                    DialogSpec("publish-hub", by_text(lbl("exports.publish.title"))),
                    DialogSpec("promote-gate", by_text(lbl("models.promote"), exact=True)),
                ],
            )
        )
    if ids.get("version_promoted"):
        pages.append(
            PageSpec("model-version-promoted", f"/app/models/versions/{ids['version_promoted']}")
        )
    pages += [
        PageSpec("approvals", "/app/approvals", actions=["approvals_filter"]),
        PageSpec("exports", "/app/exports", actions=["row_click"]),
        PageSpec(
            "hardware",
            "/app/hardware",
            dialogs=[
                DialogSpec(
                    "hub-model-import", by_text(lbl("hardware.import.addToCatalog")), "admin"
                ),
                # Local models (GitHub #4): three tabs (walk_tabs walks them inside the dialog).
                DialogSpec("local-models", by_text(lbl("localModels.button")), "admin"),
            ],
        ),
        PageSpec("infrastructure", "/app/infrastructure"),
        PageSpec("docs", "/app/docs"),
        PageSpec("docs-chapter", "/app/docs/egitim-nasil-calisir"),
        PageSpec("audit", "/app/audit", need="admin", actions=["audit_filter"]),
        PageSpec(
            "settings",
            "/app/settings",
            dialogs=[
                DialogSpec(
                    "change-password",
                    by_text(lbl("auth.changePassword")),
                    "any",
                    checks=[
                        (
                            "save-disabled-when-empty",
                            f"__qa.buttonState({js_str(lbl('app.save'))}, 'dialog')",
                        )
                    ],
                ),
                DialogSpec(
                    "user-create",
                    by_text(lbl("settings.createUser")),
                    "admin",
                    checks=[create_disabled],
                ),
                DialogSpec(
                    "user-delete-confirm",
                    by_aria(lbl("settings.deleteUser")),
                    "admin",
                    checks=[("name-mismatch", "__qa_confirm_mismatch()")],
                ),
                DialogSpec(
                    "token-create",
                    by_text(lbl("enterprise.tokens.create")),
                    "any",
                    checks=[create_disabled],
                ),
                DialogSpec(
                    "webhook-create",
                    by_text(lbl("enterprise.webhooks.create")),
                    "admin",
                    checks=[create_disabled],
                ),
            ],
        ),
        # Missing IDs: the page must say "bulunamadi" (not found), not stay empty or keep loading.
        PageSpec("nf-dataset", f"/app/datasets/{missing}", expect="not_found", tabs=False),
        PageSpec("nf-run", f"/app/runs/{missing}", expect="not_found", tabs=False),
        PageSpec("nf-evaluation", f"/app/evaluations/{missing}", expect="not_found", tabs=False),
        PageSpec("nf-version", f"/app/models/versions/{missing}", expect="not_found", tabs=False),
        PageSpec("nf-labeling", f"/app/labeling/{missing}", expect="not_found", tabs=False),
        PageSpec("nf-bad-id", "/app/runs/not-a-uuid", expect="not_found", tabs=False),
        PageSpec("nf-unknown-route", "/app/does-not-exist", expect="not_found", tabs=False),
    ]
    return pages


# In the confirm dialog the confirm button must stay disabled when a wrong name is typed.
# Selectors for an icon button in a table row and for the dialog's last (confirm) button.
LAST_FOOTER_BUTTON = (
    "__qa.pick([...__qa.root().querySelectorAll('footer button')].filter(__qa.visible).pop())"
)


def row_button(row_text: str, aria_label: str, row_selector: str = "tbody tr") -> str:
    return (
        f"__qa.pick((() => {{ const row = [...document.querySelectorAll('{row_selector}')]"
        f".find(r => r.innerText.includes({js_str(row_text)}));"
        f" return row && row.querySelector('button[aria-label={js_str(aria_label)}]'); }})())"
    )


# ----------------------------------------------------------------------------------------------
# Browser driver
# ----------------------------------------------------------------------------------------------

KEY_CODES = {
    "Tab": ("Tab", 9, None),
    "Escape": ("Escape", 27, None),
    "Enter": ("Enter", 13, "\r"),
    "ArrowDown": ("ArrowDown", 40, None),
    "ArrowUp": ("ArrowUp", 38, None),
    "k": ("KeyK", 75, None),
}
MOD_META, MOD_CTRL, MOD_SHIFT = 4, 2, 8


class Driver:
    def __init__(self, cdp: Cdp, rec: Recorder, args: argparse.Namespace, shots: Path) -> None:
        self.cdp = cdp
        self.rec = rec
        self.args = args
        self.web = args.web.rstrip("/")
        self.shots = shots
        self.combo: Combo | None = None
        self.counter = 0
        self.viewport = (1440, 1000, 1, False)
        self.browser_version = ""

    async def setup(self, qa_js: str) -> None:
        for domain in ("Page", "Runtime", "Network", "Log", "Performance", "DOM"):
            await self.cdp.send(f"{domain}.enable")
        await self.cdp.send("Network.setCacheDisabled", cacheDisabled=False)
        with contextlib.suppress(CdpError):
            await self.cdp.send(
                "PerformanceTimeline.enable", eventTypes=["largest-contentful-paint"]
            )
        # Note: Emulation.setFocusEmulationEnabled is NOT USED. In headless Chrome it was seen
        # to lock up the renderer together with Tab cycling inside a dialog (an artificial bug).
        await self.cdp.send("Page.addScriptToEvaluateOnNewDocument", source=qa_js)

    async def js(self, expression: str, limit: float = 45.0) -> Any:
        return await self.cdp.js(expression, _timeout=limit)

    async def set_viewport(self, width: int, mobile: bool) -> None:
        height, scale = (844, 2) if mobile else (1000, 1)
        self.viewport = (width, height, scale, mobile)
        await self.cdp.send(
            "Emulation.setDeviceMetricsOverride",
            width=width,
            height=height,
            deviceScaleFactor=scale,
            mobile=mobile,
        )

    async def seed_storage(
        self, session: dict[str, Any] | None, theme: str, lang: str, project_id: str | None
    ) -> None:
        """Prepares localStorage on a same-origin URL that has NO app script."""
        await self.cdp.send("Page.navigate", url=f"{self.web}/favicon.svg")
        await asyncio.sleep(0.4)
        ui = {
            "state": {
                "theme": theme,
                "sidebarCollapsed": False,
                "activeProjectId": project_id,
                "logAutoScroll": True,
                "density": "comfortable",
            },
            "version": 0,
        }
        script = ["localStorage.clear()", "sessionStorage.clear()"]
        if session:
            script += [
                f"localStorage.setItem('akort.access_token', {js_str(session['access_token'])})",
                f"localStorage.setItem('akort.refresh_token', {js_str(session['refresh_token'])})",
                "localStorage.setItem('akort.auth', "
                + js_str(json.dumps({"state": {"user": session["user"]}, "version": 0}))
                + ")",
            ]
        script += [
            f"localStorage.setItem('akort.ui', {js_str(json.dumps(ui))})",
            f"localStorage.setItem('akort.language', {js_str(lang)})",
        ]
        await self.js(";".join(script))

    async def set_active_project(self, project_id: str | None) -> None:
        await self.js(
            "(() => { const raw = JSON.parse(localStorage.getItem('akort.ui') || '{}');"
            " raw.state = raw.state || {};"
            f" raw.state.activeProjectId = {json.dumps(project_id)};"
            " localStorage.setItem('akort.ui', JSON.stringify(raw)); })()"
        )

    async def goto(self, path: str) -> dict[str, Any]:
        loads_before = self.rec.load_events
        lcp_before = len(self.rec.lcp)
        started = time.monotonic()
        await self.cdp.send("Page.navigate", url=f"{self.web}{path}")
        deadline = time.monotonic() + 20
        while self.rec.load_events == loads_before and time.monotonic() < deadline:  # noqa: ASYNC110
            await asyncio.sleep(0.05)
        settle = await self.settle()
        timing = await self.js(
            "(() => { const n = performance.getEntriesByType('navigation')[0] || {};"
            " const p = performance.getEntriesByName('first-contentful-paint')[0];"
            " return { dcl: Math.round(n.domContentLoadedEventEnd || 0),"
            " load: Math.round(n.loadEventEnd || 0), ttfb: Math.round(n.responseStart || 0),"
            " fcp: p ? Math.round(p.startTime) : null,"
            " lcp: window.__qaPerf && window.__qaPerf.lcp ? Math.round(window.__qaPerf.lcp) : null,"
            " cls: window.__qaPerf ? Math.round(window.__qaPerf.cls * 1000) / 1000 : null,"
            " longTasks: window.__qaPerf ? window.__qaPerf.longTasks : null,"
            " longTaskMs: window.__qaPerf ? Math.round(window.__qaPerf.longTaskMs) : null }; })()"
        )
        timing["settled_ms"] = round((time.monotonic() - started) * 1000)
        timing.update(settle)
        if timing.get("lcp") is None and len(self.rec.lcp) > lcp_before:
            origin = await self.js("performance.timeOrigin")
            value = self.rec.lcp[-1] * 1000 - origin
            timing["lcp"] = round(value) if 0 < value < 120_000 else None
            timing["lcp_source"] = "cdp"
        return timing

    async def settle(
        self, quiet_ms: int = 500, max_ms: int | None = None, min_ms: int = 250
    ) -> dict[str, Any]:
        """Waits until the network is quiet and the loading indicators are gone."""
        max_ms = max_ms or self.args.settle_max_ms
        started = time.monotonic()
        quiet_since: float | None = None
        busy = 0
        await asyncio.sleep(min_ms / 1000)
        while (time.monotonic() - started) * 1000 < max_ms:
            try:
                busy = await self.js(
                    "(() => window.__qa ? [...document.querySelectorAll('[aria-busy=true]')]"
                    ".filter(__qa.visible).length : 0)()",
                    limit=10,
                )
            except CdpError:
                busy = 0
            if not self.rec.inflight() and not busy:
                quiet_since = quiet_since or time.monotonic()
                if (time.monotonic() - quiet_since) * 1000 >= quiet_ms:
                    return {"timed_out": False}
            else:
                quiet_since = None
            await asyncio.sleep(0.1)
        pending = [short_url(r["url"], self.web) for r in self.rec.inflight()][:5]
        return {"timed_out": True, "pending": pending, "busy": busy}

    async def perf_metrics(self) -> dict[str, Any]:
        wanted = {
            "JSHeapUsedSize",
            "Nodes",
            "LayoutCount",
            "RecalcStyleCount",
            "ScriptDuration",
            "TaskDuration",
            "JSEventListeners",
        }
        metrics = (await self.cdp.send("Performance.getMetrics")).get("metrics", [])
        out = {}
        for metric in metrics:
            if metric["name"] in wanted:
                value = metric["value"]
                if metric["name"] == "JSHeapUsedSize":
                    value = round(value / 1024 / 1024, 1)
                elif metric["name"].endswith("Duration"):
                    value = round(value * 1000)
                out[metric["name"]] = value
        return out

    async def click_js(self, picker: str) -> dict[str, Any] | None:
        target = await self.js(picker)
        if not target:
            return None
        if target.get("disabled"):
            return target
        x, y = target["x"], target["y"]
        for event in ("mouseMoved", "mousePressed", "mouseReleased"):
            extra = {"button": "left", "clickCount": 1} if event != "mouseMoved" else {}
            await self.cdp.send("Input.dispatchMouseEvent", type=event, x=x, y=y, **extra)
        return target

    async def click_text(self, label: str, **opts: Any) -> dict[str, Any] | None:
        return await self.click_js(by_text(label, **opts))

    async def press(self, key: str, modifiers: int = 0) -> None:
        code, vk, text = KEY_CODES[key]
        event = {
            "key": key,
            "code": code,
            "windowsVirtualKeyCode": vk,
            "nativeVirtualKeyCode": vk,
            "modifiers": modifiers,
        }
        down = dict(event, type="keyDown" if text and not modifiers else "rawKeyDown")
        if text and not modifiers:
            down["text"] = text
        await self.cdp.send("Input.dispatchKeyEvent", **down)
        await self.cdp.send("Input.dispatchKeyEvent", **dict(event, type="keyUp"))

    async def type_text(self, text: str) -> None:
        await self.cdp.send("Input.insertText", text=text)

    async def fill(self, label: str, value: str, within: str | None = None) -> bool:
        return bool(
            await self.js(
                f"__qa.setValue(__qa.control({js_str(label)}, {json.dumps(within)}), "
                f"{js_str(value)})"
            )
        )

    async def choose(self, label: str, option: str, within: str | None = None) -> str | None:
        opened = await self.click_js(
            f"__qa.pick(__qa.control({js_str(label)}, {json.dumps(within)}))"
        )
        if not opened:
            return None
        await asyncio.sleep(0.35)
        chosen = await self.click_js(f"__qa.pick(__qa.option({js_str(option)}))")
        if not chosen:
            options = await self.js("__qa.optionTexts()")
            await self.press("Escape")
            return f"no such option; available: {options[:8]}"
        await asyncio.sleep(0.2)
        return chosen["desc"]

    async def screenshot(self, name: str, full: bool = True) -> str:
        self.counter += 1
        assert self.combo is not None
        folder = self.shots / self.combo.slug
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.counter:03d}-{re.sub(r'[^a-zA-Z0-9_.-]+', '-', name)}.png"
        width, height, scale, mobile = self.viewport
        expanded = False
        if full:
            try:
                wanted = int(await self.js("__qa.fullHeight()"))
            except (CdpError, TypeError, ValueError):
                wanted = height
            wanted = min(wanted, self.args.max_shot_height)
            if wanted > height + 4:
                expanded = True
                await self.cdp.send(
                    "Emulation.setDeviceMetricsOverride",
                    width=width,
                    height=wanted,
                    deviceScaleFactor=scale,
                    mobile=mobile,
                )
                await asyncio.sleep(0.35)
        with contextlib.suppress(CdpError):
            await self.js("window.__qa && __qa.maskSecrets()")
        # A background tab is not painted: in Chromium in Docker (Arch) the capture
        # timed out (multi-tab step). The tab is brought to the front before capturing.
        with contextlib.suppress(CdpError):
            await self.cdp.send("Page.bringToFront")
        data = await self.cdp.send("Page.captureScreenshot", format="png", _timeout=60)
        path.write_bytes(base64.b64decode(data["data"]))
        if expanded:
            await self.cdp.send(
                "Emulation.setDeviceMetricsOverride",
                width=width,
                height=height,
                deviceScaleFactor=scale,
                mobile=mobile,
            )
            await asyncio.sleep(0.15)
        return str(path)

    async def wait_for(self, expression: str, seconds: float = 4.0) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            with contextlib.suppress(CdpError):
                if await self.js(expression):
                    return True
            await asyncio.sleep(0.12)
        return False


# ----------------------------------------------------------------------------------------------
# Walkthrough
# ----------------------------------------------------------------------------------------------


class Walker:
    def __init__(
        self,
        driver: Driver,
        args: argparse.Namespace,
        i18n: dict[str, dict[str, str]],
        sessions: dict[str, dict[str, Any]],
        ids: dict[str, Any],
        handle: BrowserHandle | None = None,
    ) -> None:
        self.d = driver
        self.handle = handle
        self.args = args
        self.i18n = i18n
        self.sessions = sessions
        self.ids = ids
        self.combo: Combo | None = None
        self.L = Labels(i18n, "tr")
        self.steps: list[dict[str, Any]] = []

    # --- shared step record ---

    async def record(
        self,
        name: str,
        mark: int,
        *,
        kind: str,
        timing: dict[str, Any] | None = None,
        scope: str = "page",
        extra: dict[str, Any] | None = None,
        shot: bool = True,
        full: bool = True,
        lang: str | None = None,
    ) -> dict[str, Any]:
        assert self.combo is not None
        lang = lang or self.combo.lang
        started = time.monotonic()
        write_labels = [self.L(k) for k in WRITE_KEYS] if self.combo.role == "viewer" else []
        contrast = self.combo.level == "full" or self.args.contrast_everywhere
        try:
            audit = await self.d.js(
                "__qa.audit("
                + json.dumps(
                    {
                        "scope": scope,
                        "lang": lang,
                        "writeLabels": write_labels,
                        "contrast": contrast,
                        "textLimit": 600,
                        "userName": self.sessions.get(self.combo.role, {})
                        .get("user", {})
                        .get("display_name"),
                    },
                    ensure_ascii=False,
                )
                + ")",
                limit=60,
            )
        except CdpError as exc:
            audit = {"error": str(exc)}
        audit_ms = round((time.monotonic() - started) * 1000)
        screenshot = await self.d.screenshot(name, full=full) if shot else None
        shot_ms = round((time.monotonic() - started) * 1000) - audit_ms
        requests, console = self.d.rec.since(mark)
        step = {
            "name": name,
            "kind": kind,
            "combo": self.combo.slug,
            "url": audit.get("path") if isinstance(audit, dict) else None,
            "screenshot": screenshot,
            "timing": timing,
            "network": summarize_requests(requests, self.d.web),
            "console": list(console),
            "audit": audit,
            "cost_ms": {"audit": audit_ms, "screenshot": shot_ms},
        }
        if kind == "page":
            step["perf"] = await self.d.perf_metrics()
        if extra:
            step.update(extra)
        step["issues"] = derive_issues(step, self.combo)
        self.steps.append(step)
        status = "!" if step["issues"] else "."
        print(
            f"  {status} {self.combo.slug:<26} {kind:<7} {name:<40} "
            f"api={step['network']['api']:<3} err={len(step['network']['http_errors'])} "
            f"con={len(console)} issues={len(step['issues'])}"
        )
        return step

    # --- combination ---

    async def run_combo(self, combo: Combo, pages: list[PageSpec]) -> None:
        self.combo = combo
        self.d.combo = combo
        self.L = Labels(self.i18n, combo.lang)
        print(f"\n== {combo.slug} ({combo.level})")
        await self.d.set_viewport(combo.width, combo.mobile)
        # Pages without a session
        await self.d.seed_storage(None, combo.theme, combo.lang, None)
        for name, path in (("landing", "/"), ("login", "/login")):
            mark = self.d.rec.mark()
            timing = await self.d.goto(path)
            await self.record(name, mark, kind="page", timing=timing)
        if combo.level == "full":
            await self.guard("login-form", self.login_form(combo.role))
        await self.fresh_session()
        for spec in pages:
            if self.args.only and not re.search(self.args.only, spec.name):
                continue
            await self.guard(spec.name, self.visit(spec))
        if combo.level == "full" and not self.args.only:
            await self.guard("command-palette", self.command_palette())
            await self.guard("spa-navigation", self.spa_navigation())
        if combo.mobile and not self.args.only:
            await self.guard("mobile-drawer", self.mobile_drawer())

    async def fresh_session(self) -> None:
        """Each combination opens ITS OWN session.

        Refresh tokens are single-use and reuse revokes all sessions; parallel tabs that
        share the same refresh token log each other out.
        """
        assert self.combo is not None
        api = Api(self.args.api, *credentials(self.combo.role))
        self.sessions[self.combo.role] = api.session
        await self.d.seed_storage(
            api.session, self.combo.theme, self.combo.lang, self.ids["project"]
        )

    async def guard(self, name: str, work: Awaitable[Any]) -> None:
        """A failing step must not stop the whole run; the error is reported as a step."""
        try:
            await work
        except Exception as exc:
            assert self.combo is not None
            print(f"  ! {self.combo.slug} {name}: {exc!r}"[:200])
            hung = isinstance(exc, TimeoutError | CdpError | websockets.ConnectionClosed)
            if hung and self.handle is not None:
                # The page (renderer) locked up: restart the browser and refresh the session.
                api_ok = await asyncio.to_thread(api_alive, self.args.api)
                print(f"  ! restarting the browser (API up: {api_ok})")
                self.d = await self.handle.restart()
                await self.d.set_viewport(self.combo.width, self.combo.mobile)
                with contextlib.suppress(Exception):
                    await self.fresh_session()
                exc = RuntimeError(f"{exc!r}; browser restarted; API up={api_ok}")
            self.steps.append(
                {
                    "name": f"{name}!error",
                    "kind": "error",
                    "combo": self.combo.slug,
                    "network": summarize_requests([], self.d.web),
                    "console": [],
                    "audit": {},
                    "issues": [f"script step failed: {exc!r}"[:300]],
                }
            )

    async def login_form(self, role: str) -> None:
        """Really uses the login form: first a wrong password, then the right one."""
        email, password = credentials(role)
        await self.d.goto("/login")
        await self.d.fill(self.L("auth.email"), email)
        await self.d.fill(self.L("auth.password"), "wrong-password-qa")
        mark = self.d.rec.mark()
        await self.d.click_text(self.L("auth.submit"), sel="button", exact=True)
        await self.d.settle()
        await self.record("login-wrong-password", mark, kind="action")
        await self.d.fill(self.L("auth.password"), password)
        mark = self.d.rec.mark()
        await self.d.click_text(self.L("auth.submit"), sel="button", exact=True)
        await self.d.wait_for("location.pathname.startsWith('/app')", 8)
        timing = await self.d.settle()
        await self.record("login-success", mark, kind="action", timing=timing)

    async def visit(self, spec: PageSpec) -> None:
        assert self.combo is not None
        role = self.combo.role
        if spec.project:
            await self.d.set_active_project(spec.project)
        mark = self.d.rec.mark()
        timing = await self.d.goto(spec.path)
        if spec.path.startswith("/app") and await self.d.js(
            "location.pathname.startsWith('/login')"
        ):
            print(f"  ! {role}: session dropped, reopening ({spec.name})")
            await self.fresh_session()
            if spec.project:
                await self.d.set_active_project(spec.project)
            mark = self.d.rec.mark()
            timing = await self.d.goto(spec.path)
            timing["session_reopened"] = True
        extra: dict[str, Any] = {"expect": spec.expect}
        if spec.need == "admin" and role != "admin":
            extra["expect"] = "unauthorized"
        step = await self.record(spec.name, mark, kind="page", timing=timing, extra=extra)
        if spec.project:
            await self.d.set_active_project(self.ids["project"])
        if spec.expect or (spec.need == "admin" and role != "admin"):
            return
        if self.combo.level in ("tabs", "full") and spec.tabs:
            await self.walk_tabs(spec.name)
        write_capable = role in ("admin", "researcher")
        for dialog in spec.dialogs:
            allowed = (
                dialog.need == "any"
                or (dialog.need == "write" and write_capable)
                or (dialog.need == "admin" and role == "admin")
            )
            if not allowed:
                # An unauthorized role MUST NOT SEE the opener button.
                visible = bool(await self.d.js("!!" + dialog.opener.replace("__qa.pick(", "(")))
                step.setdefault("role_checks", []).append(
                    {"dialog": dialog.name, "opener_visible": visible, "expected": False}
                )
                if visible:
                    step["issues"].append(
                        f"unauthorized role ({role}) sees the '{dialog.name}' opener"
                    )
                continue
            if self.combo.level in ("tabs", "full"):
                await self.open_dialog(spec, dialog)
        if self.combo.level in ("tabs", "full"):
            for action in spec.actions:
                handler = getattr(self, f"act_{action}", None)
                if handler:
                    try:
                        await handler(spec)
                    except (CdpError, TimeoutError) as exc:
                        print(f"  ! action {action} error: {exc}")
        if self.combo.level == "full" and self.args.focus:
            await self.focus_walk(spec)

    async def walk_tabs(self, page: str, in_dialog: bool = False) -> None:
        info = await self.d.js(f"__qa.tabsInfo({json.dumps(in_dialog)})")
        if not info:
            return
        if info.get("more") and not info["more"]["expanded"]:
            mark = self.d.rec.mark()
            await self.d.click_js(f"__qa.pick(__qa.moreEl({json.dumps(in_dialog)}))")
            await self.d.settle(quiet_ms=300)
            await self.record(
                f"{page}~more",
                mark,
                kind="tab",
                scope="dialog" if in_dialog else "page",
                full=not in_dialog,
            )
            info = await self.d.js(f"__qa.tabsInfo({json.dumps(in_dialog)})")
        labels = [tab["label"] for tab in info["tabs"]]
        for label in labels:
            mark = self.d.rec.mark()
            picker = f"__qa.pick(__qa.tabEl({js_str(label)}, {json.dumps(in_dialog)}))"
            clicked = await self.d.click_js(picker)
            if not clicked:
                more = await self.d.click_js(f"__qa.pick(__qa.moreEl({json.dumps(in_dialog)}))")
                clicked = more and await self.d.click_js(picker)
            timing = await self.d.settle()
            selected = await self.d.js(
                f"(() => {{ const t = __qa.tabEl({js_str(label)}, {json.dumps(in_dialog)});"
                " return t ? t.getAttribute('aria-selected') === 'true' : false; })()"
            )
            panel = await self.d.js("__qa.tabPanelText()") if not in_dialog else None
            await self.record(
                f"{page}#{label}",
                mark,
                kind="tab",
                timing=timing,
                scope="dialog" if in_dialog else "page",
                extra={"tab": label, "selected": selected, "panel_text_len": panel},
                full=not in_dialog,
            )

    async def open_dialog(self, spec: PageSpec, dialog: DialogSpec) -> None:
        mark = self.d.rec.mark()
        before = await self.d.js("__qa.active()")
        target = await self.d.click_js(dialog.opener)
        if not target:
            await self.record(
                f"{spec.name}>{dialog.name}",
                mark,
                kind="dialog",
                shot=False,
                extra={"status": "SKIP", "reason": "opener not found"},
            )
            return
        if target.get("disabled"):
            await self.record(
                f"{spec.name}>{dialog.name}",
                mark,
                kind="dialog",
                extra={"status": "SKIP", "reason": "opener disabled", "opener": target["desc"]},
            )
            return
        opened = await self.d.wait_for("__qa.dialogOpen()", 4)
        timing = await self.d.settle()
        info: dict[str, Any] = {"opened": opened, "opener": target["desc"]}
        if opened:
            info["focus_on_open"] = await self.d.js(
                "(() => ({ inside: !!document.activeElement.closest('[role=dialog]'),"
                " el: __qa.active() }))()"
            )
            checks = {}
            for check_name, expression in dialog.checks:
                with contextlib.suppress(CdpError):
                    checks[check_name] = await self.d.js(expression)
            info["checks"] = checks
            if await self.d.js("!!__qa.tabsInfo(true)"):
                await self.walk_tabs(f"{spec.name}>{dialog.name}", in_dialog=True)
        step = await self.record(
            f"{spec.name}>{dialog.name}",
            mark,
            kind="dialog",
            timing=timing,
            scope="dialog",
            extra=info,
            full=False,
        )
        if not opened:
            step["issues"].append("dialog did not open")
            return
        # Focus trap: Tab must not move focus out of the dialog.
        escaped = 0
        for _ in range(14):
            await self.d.press("Tab")
            inside = await self.d.js("!!document.activeElement.closest('[role=dialog]')")
            escaped += 0 if inside else 1
        await self.d.press("Escape")
        closed = await self.d.wait_for("!__qa.dialogOpen()", 2.5)
        after = await self.d.js("__qa.active()")
        step["keyboard"] = {
            "tab_escaped_dialog": escaped,
            "esc_closes": closed,
            "focus_before": before,
            "focus_after_close": after,
        }
        if escaped:
            step["issues"].append(
                f"no focus trap: focus left the dialog on {escaped} of 14 Tab presses"
            )
        if not closed:
            step["issues"].append("Esc did not close the dialog")
            await self.d.goto(spec.path)
        if not info.get("focus_on_open", {}).get("inside"):
            step["issues"].append("focus does not move into the dialog on open")

    async def focus_walk(self, spec: PageSpec, presses: int = 40) -> None:
        """Tab navigation: focus indicator and presses needed to reach the main content."""
        await self.d.goto(spec.path)
        await self.d.js("document.activeElement && document.activeElement.blur()")
        seen: list[dict[str, Any]] = []
        for _ in range(presses):
            await self.d.press("Tab")
            seen.append(await self.d.js("__qa.focusState()"))
        first_main = next((i + 1 for i, s in enumerate(seen) if s["region"] == "main"), None)
        no_indicator = sorted({s["el"] for s in seen if s["el"] != "body" and not s["indicator"]})
        result = {
            "presses": presses,
            "first_main_content_at": first_main,
            "skip_link": bool(seen and "skip" in seen[0]["el"].lower()),
            "without_indicator": no_indicator[:12],
            "regions": Counter(s["region"] for s in seen),
        }
        for step in reversed(self.steps):
            if step["name"] == spec.name and step["kind"] == "page":
                step["focus"] = result
                if no_indicator:
                    step["issues"].append(f"{len(no_indicator)} elements without a focus indicator")
                break

    # --- page actions ---

    async def act_shell_controls(self, spec: PageSpec) -> None:
        """Sidebar: theme, language and collapse buttons (UI preferences, not data)."""
        assert self.combo is not None
        if self.combo.mobile:
            return
        lbl = self.L
        other_theme = "light" if self.combo.theme == "dark" else "dark"
        mark = self.d.rec.mark()
        await self.d.click_js(by_aria(lbl(f"app.theme.{other_theme}")))
        await asyncio.sleep(0.4)
        html_class = await self.d.js("document.documentElement.className")
        await self.record(
            "shell-theme-toggle",
            mark,
            kind="action",
            full=False,
            extra={"html_class": html_class, "expected": other_theme},
        )
        await self.d.click_js(by_aria(lbl(f"app.theme.{self.combo.theme}")))
        mark = self.d.rec.mark()
        await self.d.click_js(by_aria("Menuyu daralt"))
        await asyncio.sleep(0.4)
        await self.record("shell-sidebar-collapsed", mark, kind="action", full=False)
        await self.d.click_js(by_aria("Menuyu genislet"))
        other_lang = "en" if self.combo.lang == "tr" else "tr"
        label = f"{lbl('settings.language')}: {'English' if other_lang == 'en' else 'Türkçe'}"
        mark = self.d.rec.mark()
        await self.d.click_js(by_aria(label))
        await asyncio.sleep(0.5)
        lang = await self.d.js("document.documentElement.lang")
        await self.record(
            "shell-language-switch",
            mark,
            kind="action",
            full=False,
            lang=other_lang,
            extra={"html_lang": lang, "expected": other_lang},
        )
        await self.d.js(f"localStorage.setItem('akort.language', {js_str(self.combo.lang)})")
        await self.d.goto(spec.path)

    async def act_row_click(self, spec: PageSpec) -> None:
        mark = self.d.rec.mark()
        before = await self.d.js("location.pathname")
        clicked = await self.d.click_js(
            "__qa.pick([...document.querySelectorAll('tbody tr')].find(__qa.visible))"
        )
        await self.d.settle()
        after = await self.d.js("location.pathname")
        await self.record(
            f"{spec.name}-row-click",
            mark,
            kind="action",
            extra={"clicked": bool(clicked), "from": before, "to": after},
        )

    async def act_runs_pagination(self, spec: PageSpec) -> None:
        mark = self.d.rec.mark()
        clicked = await self.d.click_js(
            "__qa.pick([...document.querySelectorAll('nav button[aria-label]')]"
            f".filter(b => b.getAttribute('aria-label') === {js_str(self.L('app.next'))}"
            " && __qa.visible(b))[0])"
        )
        await self.d.settle()
        page_text = await self.d.js(
            "(() => [...document.querySelectorAll('main nav[aria-label] span')]"
            ".map(n => __qa.norm(n.innerText)).join(' | '))()"
        )
        await self.record(
            "runs-next-page",
            mark,
            kind="action",
            extra={"clicked": bool(clicked), "page_indicator": page_text},
        )
        await self.d.goto(spec.path)

    async def act_runs_compare_select(self, spec: PageSpec) -> None:
        mark = self.d.rec.mark()
        for index in (0, 1):
            await self.d.click_js(
                "__qa.pick([...document.querySelectorAll('tbody tr [role=switch]')]"
                f".filter(__qa.visible)[{index}])"
            )
            await asyncio.sleep(0.2)
        compare = self.L("training.compare")
        link = await self.d.js(
            "(() => { const a = [...document.querySelectorAll('a[href*=\"/app/runs/compare\"]')]"
            ".find(__qa.visible); return a ? a.getAttribute('href') : null; })()"
        )
        await self.record(
            "runs-select-two",
            mark,
            kind="action",
            full=False,
            extra={"compare_link": link, "compare_label": compare},
        )
        if link:
            mark = self.d.rec.mark()
            timing = await self.d.goto(link)
            await self.record("runs-compare-from-selection", mark, kind="page", timing=timing)

    async def act_approvals_filter(self, spec: PageSpec) -> None:
        radios = await self.d.js(
            "[...document.querySelectorAll('[role=radiogroup] [role=radio]')]"
            ".filter(__qa.visible).map(r => __qa.norm(r.innerText))"
        )
        for label in radios or []:
            mark = self.d.rec.mark()
            await self.d.click_js(by_text(label, sel="[role=radio]", exact=True))
            await self.d.settle()
            await self.record(f"approvals-filter-{label}", mark, kind="action", full=False)

    async def act_audit_filter(self, spec: PageSpec) -> None:
        mark = self.d.rec.mark()
        await self.d.click_js(
            f"__qa.pick(document.querySelector('[aria-label={js_str(self.L('audit.result'))}]'))"
        )
        await asyncio.sleep(0.3)
        await self.d.click_js(
            "__qa.pick([...document.querySelectorAll('[role=listbox] [role=option]')]"
            ".filter(__qa.visible)[1])"
        )
        await self.d.settle()
        await self.record("audit-filter-result", mark, kind="action")

    async def act_dataset_form_validation(self, spec: PageSpec) -> None:
        lbl = self.L
        mark = self.d.rec.mark()
        submit = lbl("datasets.validate")
        empty_state = await self.d.js(f"__qa.buttonState({js_str(submit)})")
        await self.d.fill(lbl("datasets.trainRatio"), "0.95")
        await asyncio.sleep(0.3)
        ratio_error = await self.d.js(f"__qa.textPresent({js_str(lbl('validation.splitSum'))})")
        formats = []
        if await self.d.click_js(f"__qa.pick(__qa.control({js_str(lbl('datasets.format'))}))"):
            await asyncio.sleep(0.3)
            formats = await self.d.js("__qa.optionTexts()")
            await self.d.press("Escape")
        await self.record(
            "dataset-form-validation",
            mark,
            kind="action",
            extra={
                "submit_disabled_when_empty": empty_state,
                "ratio_error_shown": ratio_error,
                "format_options": formats,
            },
        )

    async def act_wizard_readonly(self, spec: PageSpec) -> None:
        """Training wizard: template list and preflight panel (NO submit)."""
        lbl = self.L
        mark = self.d.rec.mark()
        templates: list[str] = []
        if await self.d.click_js(f"__qa.pick(__qa.control({js_str(lbl('training.template'))}))"):
            await asyncio.sleep(0.3)
            templates = await self.d.js("__qa.optionTexts()")
            await self.d.press("Escape")
        submit = await self.d.js(f"__qa.buttonState({js_str(lbl('training.submit'))})")
        await self.d.js(
            f"(() => {{ const s = __qa.find({js_str(lbl('training.advanced'))}, "
            "{sel: 'label,[role=switch]'}); s && s.click(); })()"
        )
        await asyncio.sleep(0.4)
        await self.d.settle()
        await self.record(
            "run-new-advanced",
            mark,
            kind="action",
            extra={"templates": templates, "submit_state_empty": submit},
        )

    # --- command palette, SPA navigation, mobile drawer ---

    async def command_palette(self) -> None:
        lbl = self.L
        await self.d.goto("/app")
        results: dict[str, Any] = {}
        for label, modifier in (("meta", MOD_META), ("ctrl", MOD_CTRL)):
            await self.d.js("document.activeElement && document.activeElement.blur()")
            await self.d.press("k", modifier)
            results[f"{label}_k_opens"] = await self.d.wait_for("__qa.dialogOpen()", 2)
            if results[f"{label}_k_opens"]:
                results[f"{label}_focus_in_input"] = await self.d.js(
                    "document.activeElement && document.activeElement.getAttribute('role')"
                    " === 'combobox'"
                )
                await self.d.press("Escape")
                results[f"{label}_esc_closes"] = await self.d.wait_for("!__qa.dialogOpen()", 2)
        mark = self.d.rec.mark()
        await self.d.press("k", MOD_META)
        await self.d.wait_for("__qa.dialogOpen()", 2)
        await self.record("palette-open", mark, kind="dialog", scope="dialog", full=False)
        mark = self.d.rec.mark()
        # The start of the demo project's name: "Cyber" on new installs, "Siber" on older ones.
        await self.d.type_text(self.ids["project_name"][:5])
        await asyncio.sleep(0.6)
        await self.d.settle()
        options = await self.d.js("__qa.optionTexts()")
        await self.record(
            "palette-search",
            mark,
            kind="dialog",
            scope="dialog",
            full=False,
            extra={"options": options[:20]},
        )
        mark = self.d.rec.mark()
        await self.d.js(
            "(() => { const i = document.activeElement; if (i && 'value' in i)"
            " __qa.setValue(i, ''); })()"
        )
        await self.d.type_text(lbl("nav.settings")[:5])
        await asyncio.sleep(0.4)
        await self.d.press("ArrowDown")
        await self.d.press("ArrowUp")
        await self.d.press("Enter")
        await self.d.settle()
        path = await self.d.js("location.pathname")
        results["enter_navigates_to"] = path
        await self.record("palette-enter-navigates", mark, kind="action", extra=results)

    async def spa_navigation(self) -> None:
        """Client-side transitions through sidebar clicks: the cost of real use."""
        await self.d.goto("/app")
        links = await self.d.js(
            "[...document.querySelectorAll('aside nav a')].map(a => a.getAttribute('href'))"
        )
        for href in links or []:
            mark = self.d.rec.mark()
            started = time.monotonic()
            await self.d.click_js(
                f"__qa.pick(document.querySelector('aside nav a[href=\"{href}\"]'))"
            )
            timing = await self.d.settle()
            timing["transition_ms"] = round((time.monotonic() - started) * 1000)
            await self.record(f"spa{href}", mark, kind="spa", timing=timing, shot=False)

    async def mobile_drawer(self) -> None:
        await self.d.goto("/app")
        mark = self.d.rec.mark()
        await self.d.click_js(
            "__qa.pick([...document.querySelectorAll('main > header button[aria-expanded]')]"
            ".find(__qa.visible))"
        )
        await asyncio.sleep(0.5)
        state = await self.d.js(
            "(() => { const a = document.querySelector('aside');"
            " const r = a.getBoundingClientRect();"
            " return { left: Math.round(r.left), width: Math.round(r.width) }; })()"
        )
        await self.record("mobile-drawer-open", mark, kind="action", full=False, extra=state)
        mark = self.d.rec.mark()
        await self.d.click_js(
            "__qa.pick(document.querySelector('aside nav a[href=\"/app/runs\"]'))"
        )
        await self.d.settle()
        state = await self.d.js(
            "(() => { const r = document.querySelector('aside').getBoundingClientRect();"
            " return { path: location.pathname, drawer_left: Math.round(r.left) }; })()"
        )
        await self.record("mobile-drawer-navigate", mark, kind="action", full=False, extra=state)


def derive_issues(step: dict[str, Any], combo: Combo) -> list[str]:
    """Builds a readable issue list from raw measurements (verified separately by screenshots)."""
    issues: list[str] = []
    audit = step.get("audit") or {}
    network = step["network"]
    # The in-app guide is deliberately Turkish only and describes status codes (`failed`,
    # `queued`) and page links ("Yeni egitim") as text: the language, raw status and
    # write-control checks gave false alarms there.
    if urllib.parse.urlparse(str(step.get("url") or "")).path.startswith("/app/docs"):
        audit = {
            key: value
            for key, value in audit.items()
            if key not in ("otherLang", "langHints", "rawStatus", "writeControls")
        }
    if audit.get("error"):
        issues.append(f"audit did not run: {audit['error'][:120]}")
        return issues
    for entry in step["console"]:
        if entry["kind"] in ("exception", "console.error"):
            issues.append(f"{entry['kind']}: {entry['text'][:160]}")
    for failure in network["failed"]:
        issues.append(f"request failed: {failure['url']} ({failure['error']})")
    for error in network["http_errors"]:
        expected = step.get("expect") in ("not_found", "unauthorized") and error["status"] in (
            401,
            403,
            404,
            422,
        )
        if not expected:
            issues.append(f"HTTP {error['status']}: {error['method']} {error['url']}")
    for dup, count in network["duplicates"].items():
        if count >= 3 or (count >= 2 and step["kind"] == "page"):
            issues.append(f"repeated request x{count}: {dup}")
    for shape, count in network.get("fan_out", {}).items():
        issues.append(f"N+1 request pattern x{count}: {shape}")
    if audit.get("rawKeys"):
        keys = sorted({k["key"] for k in audit["rawKeys"]})
        issues.append(f"raw i18n key: {keys[:5]}")
    if audit.get("otherLang"):
        texts = sorted({t["text"] for t in audit["otherLang"]})
        issues.append(f"text in the other language ({combo.lang}): {texts[:5]}")
    if audit.get("langHints"):
        texts = sorted({t["text"] for t in audit["langHints"]})
        issues.append(f"language leak (heuristic): {texts[:4]}")
    attr = list(audit.get("attrIssues", []))
    if attr:
        issues.append(f"attribute translation issue: {sorted({a['value'] for a in attr})[:5]}")
    if audit.get("rawStatus"):
        issues.append(f"raw status value: {sorted({t['text'] for t in audit['rawStatus']})}")
    if audit.get("suspicious"):
        issues.append(f"suspicious text: {[s['text'] for s in audit['suspicious']][:3]}")
    if audit.get("docOverflowPx", 0) > 1:
        issues.append(
            f"horizontal overflow {audit['docOverflowPx']}px: {audit.get('overflow', [])[:2]}"
        )
    elif audit.get("overflow"):
        issues.append(f"element overflowing the viewport: {audit['overflow'][:2]}")
    if audit.get("unnamed"):
        issues.append(f"{len(audit['unnamed'])} controls without an accessible name")
    if audit.get("writeControls"):
        issues.append(f"viewer sees write controls: {sorted(set(audit['writeControls']))}")
    contrast = audit.get("contrast")
    if contrast and contrast.get("failing"):
        issues.append(
            f"contrast < AA: {contrast['failing']}/{contrast['checked']} texts "
            f"(worst {contrast['samples'][0]['ratio'] if contrast['samples'] else '-'})"
        )
    timing = step.get("timing") or {}
    if timing.get("timed_out"):
        issues.append(f"page did not settle (loading not finished): {timing.get('pending')}")
    if audit.get("skeletons"):
        issues.append(f"skeleton/loading still visible ({audit['skeletons']})")
    expect = step.get("expect")
    text = (audit.get("text") or "").lower()
    if expect == "not_found":
        words = ("bulunamadi", "not found", "404", "bulunamad")
        if not any(w in text for w in words):
            issues.append("a missing id/route does not say 'not found'")
    if expect == "unauthorized" and not any(
        w in text for w in ("yetki", "unauthor", "permission", "erisim", "access")
    ):
        issues.append("unauthorized page shows no permission message")
    if step["kind"] == "tab" and step.get("selected") is False:
        issues.append("tab not selected after a click")
    if step["kind"] == "page" and not audit.get("h1") and step["name"] not in ("landing",):
        issues.append("no h1 on the page")
    return issues


# ----------------------------------------------------------------------------------------------
# Data discovery (demo project, READ-ONLY)
# ----------------------------------------------------------------------------------------------


def discover(api: Api, project_name: str | None) -> dict[str, Any]:
    projects = items(api.get("/v1/projects", limit=200))
    project = find_project(projects, project_name)
    if project is None:
        wanted = project_name or " / ".join(DEMO_PROJECT_NAMES)
        raise SystemExit(f"project '{wanted}' not found")
    pid = project["id"]
    ids: dict[str, Any] = {"project": pid, "project_name": project["name"]}

    datasets = items(api.get("/v1/datasets", project_id=pid, limit=100))
    preferred = [d for d in datasets if "Log" in d["name"]] or datasets
    ids["dataset"] = preferred[0]["id"] if preferred else None
    for dataset in datasets:
        with contextlib.suppress(ApiError):
            detail = api.get(f"/v1/datasets/{dataset['id']}")
            latest = detail.get("latest_version") or {}
            if latest.get("status") == "invalid":
                ids["dataset_invalid"] = dataset["id"]
                break

    jobs = items(api.get("/v1/training/jobs", project_id=pid, limit=100))
    done = [j for j in jobs if j["status"] == "completed"]
    ids["job_done"] = next(
        (j["id"] for j in done if j["name"] == "Faz4 uzun kosu"), done[0]["id"] if done else None
    )
    ids["job_llm"] = next((j["id"] for j in done if j["template_key"].startswith("llm-")), None)
    ids["job_failed"] = next((j["id"] for j in jobs if j["status"] == "failed"), None)
    by_template: dict[str, list[str]] = {}
    for job in done:
        by_template.setdefault(job["template_key"], []).append(job["id"])
    pair = next((v[:2] for v in by_template.values() if len(v) >= 2), None)
    ids["compare"] = pair

    evals = items(api.get("/v1/evaluation-runs", project_id=pid, limit=100))
    for run in evals:
        if run["status"] == "failed":
            ids.setdefault("eval_failed", run["id"])
            continue
        if run["status"] != "completed":
            continue
        with contextlib.suppress(ApiError):
            detail = api.get(f"/v1/evaluation-runs/{run['id']}")
            results = detail.get("results_json") or detail.get("results") or {}
            if results.get("judge"):
                ids.setdefault("eval_judge", run["id"])
            elif results.get("confusion_matrix"):
                ids.setdefault("eval_cm", run["id"])

    versions = items(api.get("/v1/model-versions", project_id=pid, limit=100))
    ids["version_promoted"] = next((v["id"] for v in versions if v["status"] == "promoted"), None)
    ids["version_draft"] = next(
        (v["id"] for v in versions if v["status"] == "draft" and not v.get("is_mock")), None
    )
    labels = items(api.get("/v1/labeling/projects", project_id=pid))
    ids["label_project"] = labels[0]["id"] if labels else None
    sessions: list[dict[str, Any]] = []
    with contextlib.suppress(ApiError):
        sessions = items(api.get("/v1/inference/sessions", project_id=pid, limit=20))
    ids["inference_session"] = sessions[0]["id"] if sessions else None
    for other in projects:
        with contextlib.suppress(ApiError):
            if items(api.get("/v1/training/sweeps", project_id=other["id"])):
                ids["sweep_project"] = other["id"]
                break
    return ids


# ----------------------------------------------------------------------------------------------
# Measurements: cold load, polling, build sizes
# ----------------------------------------------------------------------------------------------


async def cold_load(driver: Driver, session: dict[str, Any], ids: dict[str, Any]) -> dict[str, Any]:
    """First load with the cache off: which JS chunks are downloaded, and how fast."""
    out: dict[str, Any] = {}
    await driver.cdp.send("Network.setCacheDisabled", cacheDisabled=True)
    try:
        for name, path, logged_in in (("login", "/login", False), ("dashboard", "/app", True)):
            await driver.seed_storage(session if logged_in else None, "dark", "tr", ids["project"])
            await driver.cdp.send("Network.clearBrowserCache")
            mark = driver.rec.mark()
            timing = await driver.goto(path)
            requests, console = driver.rec.since(mark)
            scripts = [r for r in requests if r["type"] in ("Script", "Stylesheet", "Document")]
            out[name] = {
                "timing": timing,
                "perf": await driver.perf_metrics(),
                "requests": len(requests),
                "api": len([r for r in requests if "/api/" in r["url"]]),
                "transfer_kb": round(sum(r["bytes"] for r in requests) / 1024, 1),
                "assets": [
                    {"url": short_url(r["url"], driver.web), "kb": round(r["bytes"] / 1024, 1)}
                    for r in scripts
                ],
                "console": console,
            }
    finally:
        await driver.cdp.send("Network.setCacheDisabled", cacheDisabled=False)
    return out


async def polling_probe(
    driver: Driver, pages: list[tuple[str, str]], seconds: float
) -> list[dict[str, Any]]:
    """Which endpoints a page calls while idle, and how often (per minute)."""
    out = []
    for name, path in pages:
        # After a long walkthrough the tab may count as in the background; react-query does
        # not poll in the background. The tab is brought to the front for the measurement.
        with contextlib.suppress(CdpError):
            await driver.cdp.send("Page.bringToFront")
        await driver.goto(path)
        await asyncio.sleep(2.0)
        mark = driver.rec.mark()
        started = time.monotonic()
        await asyncio.sleep(seconds)
        elapsed = time.monotonic() - started
        requests, _ = driver.rec.since(mark)
        where = await driver.js("location.pathname + ' ' + document.visibilityState")
        counter = Counter(
            f"{r['method']} {short_url(r['url'], driver.web).split('?')[0]}"
            for r in requests
            if "/api/" in r["url"]
        )
        per_minute = {k: round(v * 60 / elapsed, 1) for k, v in counter.most_common()}
        out.append(
            {
                "page": name,
                "path": where,
                "seconds": round(elapsed, 1),
                "api_requests": sum(counter.values()),
                "per_minute": per_minute,
                "total_per_minute": round(sum(counter.values()) * 60 / elapsed, 1),
            }
        )
        print(f"  poll {name:<22} {out[-1]['total_per_minute']:>5}/dk {per_minute}")
    return out


async def multi_tab_refresh(args: argparse.Namespace, out: Path, qa_js: str) -> dict[str, Any]:
    """Two tabs of the same user open at the same time with an expired access token.

    The refresh token is single-use and reuse detection revokes ALL sessions; the client's
    deduplication (`refreshPromise`) only works within one tab. Expected: both tabs stay
    logged in. Control: the same scenario in a single tab.
    Note: the viewer account is used; reuse detection may revoke the viewer's refresh
    tokens (access tokens stay valid until they expire).
    """
    result: dict[str, Any] = {}
    chrome = Chrome(args.chrome, out / ".chrome-tabs", args.headful)
    try:
        first_ws = chrome.page_ws()
        request = urllib.request.Request(
            f"http://127.0.0.1:{chrome.port}/json/new?about:blank", method="PUT"
        )
        second_ws = (await asyncio.to_thread(chrome.open_tab, request))["webSocketDebuggerUrl"]
        async with (
            websockets.connect(first_ws, max_size=50_000_000) as ws_a,
            websockets.connect(second_ws, max_size=50_000_000) as ws_b,
        ):
            drivers = []
            for ws in (ws_a, ws_b):
                cdp = Cdp(ws)
                rec = Recorder()
                cdp.listeners.append(rec)
                driver = Driver(cdp, rec, args, out / "shots")
                await driver.setup(qa_js)
                await driver.set_viewport(1440, False)
                drivers.append(driver)
            tab_a, tab_b = drivers

            async def scenario(tabs: list[Driver]) -> dict[str, Any]:
                # Tabs load with a valid session first, then the access token is broken and both
                # tabs refresh data AT ONCE (visibility change -> react-query refetch).
                session = Api(args.api, *credentials("viewer")).session
                await tab_a.seed_storage(session, "dark", "tr", None)
                targets = ["/app/runs", "/app/datasets"]
                for i, tab in enumerate(tabs):
                    await tab.goto(targets[i])
                await tab_a.js("localStorage.setItem('akort.access_token', 'suresi.dolmus.token')")
                marks = [t.rec.mark() for t in tabs]
                # Simultaneous client-side navigation to routes not in the cache: each tab
                # sends a new request at once, gets 401 and tries a refresh.
                fresh_routes = ["/app/models", "/app/registry"]
                await asyncio.gather(
                    *(
                        t.js(
                            f"history.pushState({{}}, '', {js_str(fresh_routes[i])});"
                            " window.dispatchEvent(new PopStateEvent('popstate')); true"
                        )
                        for i, t in enumerate(tabs)
                    )
                )
                await asyncio.sleep(5)
                out_tabs = []
                for tab, mark in zip(tabs, marks, strict=True):
                    requests, _ = tab.rec.since(mark)
                    refresh = [r["status"] for r in requests if "/auth/refresh" in r["url"]]
                    unauthorized = sum(1 for r in requests if r["status"] == 401)
                    out_tabs.append(
                        {
                            "path": await tab.js("location.pathname"),
                            "refresh_status": refresh,
                            "http_401": unauthorized,
                        }
                    )
                # Second round: the token is broken again and one tab refreshes. If reuse
                # detection revoked all sessions during the race, this round logs out.
                await tab_a.js("localStorage.setItem('akort.access_token', 'suresi.dolmus.token')")
                mark = tab_a.rec.mark()
                await tab_a.js(
                    "history.pushState({}, '', '/app/exports');"
                    " window.dispatchEvent(new PopStateEvent('popstate')); true"
                )
                await asyncio.sleep(4)
                requests, _ = tab_a.rec.since(mark)
                second_round = {
                    "refresh_status": [
                        r["status"] for r in requests if "/auth/refresh" in r["url"]
                    ],
                    "paths": [await t.js("location.pathname") for t in tabs],
                }
                return {
                    "tabs": out_tabs,
                    "all_logged_in": all(t["path"].startswith("/app") for t in out_tabs),
                    "second_round": second_round,
                    "logged_out_after": any(
                        not path.startswith("/app") for path in second_round["paths"]
                    ),
                }

            result["single_tab"] = await scenario([tab_a])
            result["two_tabs"] = await scenario([tab_a, tab_b])
            tab_b.combo = tab_a.combo = Combo("multitab", "dark", "tr", 1440)
            result["screenshots"] = [
                await tab_a.screenshot("multitab-a", full=False),
                await tab_b.screenshot("multitab-b", full=False),
            ]
    finally:
        chrome.close()
    print(f"  multi-tab: {json.dumps(result, ensure_ascii=False)[:300]}")
    return result


def build_stats(out_dir: Path) -> dict[str, Any]:
    """Builds Vite into a temp directory and lists the largest chunks with their gzip size."""
    dist = out_dir / "build-dist"
    started = time.monotonic()
    result = subprocess.run(
        ["npx", "vite", "build", "--outDir", str(dist), "--emptyOutDir"],
        cwd=FRONTEND,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return {"error": result.stderr[-2000:]}
    chunks = []
    for path in sorted((dist / "assets").iterdir()):
        raw = path.read_bytes()
        chunks.append(
            {
                "file": path.name,
                "kb": round(len(raw) / 1024, 2),
                "gzip_kb": round(len(gzip.compress(raw, 9)) / 1024, 2),
            }
        )
    chunks.sort(key=lambda c: -c["gzip_kb"])
    index = (dist / "index.html").read_text()
    preloads = re.findall(r'(?:src|href)="/assets/([^"]+)"', index)
    initial = [c for c in chunks if c["file"] in preloads]
    return {
        "seconds": round(time.monotonic() - started, 1),
        "top10": chunks[:10],
        "total_js_gzip_kb": round(
            sum(c["gzip_kb"] for c in chunks if c["file"].endswith(".js")), 1
        ),
        "initial_assets": initial,
        "initial_gzip_kb": round(sum(c["gzip_kb"] for c in initial), 1),
    }


# ----------------------------------------------------------------------------------------------
# Write flow (only in its own QA project)
# ----------------------------------------------------------------------------------------------


class WriteFlow:
    """Create/delete flows in its own project. Does not touch the demo project."""

    def __init__(self, walker: Walker, apis: dict[str, Api], args: argparse.Namespace) -> None:
        self.w = walker
        self.d = walker.d
        self.apis = apis
        self.args = args
        self.sid = uuid.uuid4().hex[:6]
        self.result: dict[str, Any] = {"sid": self.sid, "steps": [], "created": {}}

    def log(self, name: str, status: str, detail: Any = None) -> None:
        self.result["steps"].append({"name": name, "status": status, "detail": detail})
        print(f"  [{status}] {name}: {str(detail)[:160] if detail is not None else ''}")

    async def as_role(self, role: str, lang: str = "tr") -> None:
        combo = Combo(role, "dark", lang, 1440, "full")
        self.w.combo = combo
        self.d.combo = Combo(f"write-{role}", "dark", lang, 1440, "full")
        self.w.L = Labels(self.w.i18n, lang)
        await self.d.set_viewport(1440, False)
        session = Api(self.args.api, *credentials(role)).session
        self.w.sessions[role] = session
        await self.d.seed_storage(session, "dark", lang, self.result["created"].get("project"))

    async def run(self) -> dict[str, Any]:
        steps: list[Callable[[], Awaitable[None]]] = [
            self.create_project,
            self.upload_dataset,
            self.training_wizard,
            self.tokens,
            self.webhook,
            self.governance_and_approval,
        ]
        wanted = set(filter(None, (self.args.write_only or "").split(",")))
        for step in steps:
            if wanted and step.__name__ not in wanted | {"create_project", "upload_dataset"}:
                continue
            try:
                await step()
            except Exception as exc:
                self.log(step.__name__, "ERROR", repr(exc)[:300])
        await self.cleanup()
        return self.result

    async def create_project(self) -> None:
        if self.args.qa_project:
            api = self.apis["researcher"]
            found = next(
                (
                    p
                    for p in items(api.get("/v1/projects", limit=200))
                    if self.args.qa_project in (p["id"], p["name"]) and p["name"].startswith("QA ")
                ),
                None,
            )
            if not found:
                raise SystemExit(
                    "--qa-project not found (its name must start with 'QA '): "
                    f"{self.args.qa_project}"
                )
            self.result["created"]["project"] = found["id"]
            self.sid = found["name"].split()[-1]
            self.result["sid"] = self.sid
            self.log("create project", "SKIP", f"reused: {found['name']}")
            return
        await self.as_role("researcher")
        lbl = self.w.L
        await self.d.goto("/app/projects")
        name = f"QA ui {self.sid}"
        await self.d.click_text(lbl("projects.create"))
        await self.d.wait_for("__qa.dialogOpen()")
        empty = await self.d.js(f"__qa.buttonState({js_str(lbl('app.create'))}, 'dialog')")
        await self.d.fill(lbl("projects.name"), name, "dialog")
        await self.d.choose(lbl("projects.domain"), lbl("projects.domains.general"), "dialog")
        await self.d.fill(lbl("projects.description"), "UI QA walkthrough (automatic).", "dialog")
        mark = self.d.rec.mark()
        await self.d.click_text(lbl("app.create"), within="dialog", sel="button", exact=True)
        await self.d.wait_for("!__qa.dialogOpen()", 6)
        await self.d.settle()
        await self.w.record("write-project-created", mark, kind="action")
        api = self.apis["researcher"]
        project = next(
            (p for p in items(api.get("/v1/projects", limit=200)) if p["name"] == name), None
        )
        self.result["created"]["project"] = project["id"] if project else None
        self.log(
            "create project (dialog)",
            "PASS" if project and empty.get("disabled") else "FAIL",
            {"empty_create_disabled": empty.get("disabled"), "project": bool(project)},
        )

    async def upload_dataset(self) -> None:
        project = self.result["created"].get("project")
        if not project:
            self.log("upload dataset", "SKIP", "no project")
            return
        api = self.apis["researcher"]
        for existing in items(api.get("/v1/datasets", project_id=project, limit=50)):
            latest = api.get(f"/v1/datasets/{existing['id']}").get("latest_version") or {}
            if existing["name"].startswith("qa-ui-logs-") and latest.get("status") == "ready":
                self.result["created"]["dataset"] = existing["id"]
                self.result["created"]["dataset_name"] = existing["name"]
                self.log("upload dataset", "SKIP", f"reused: {existing['name']}")
                return
        await self.as_role("researcher")
        lbl = self.w.L
        await self.d.goto("/app/datasets/new")
        name = f"qa-ui-logs-{self.sid}"
        await self.d.fill(lbl("datasets.name"), name)
        await self.d.fill(lbl("datasets.description"), "UI QA: cyber log classification example")
        document = await self.d.cdp.send("DOM.getDocument", depth=1)
        node = await self.d.cdp.send(
            "DOM.querySelector", nodeId=document["root"]["nodeId"], selector="input[type=file]"
        )
        source = DEMO_DATA / "cyber_logs_classification.jsonl"
        await self.d.cdp.send("DOM.setFileInputFiles", files=[str(source)], nodeId=node["nodeId"])
        await asyncio.sleep(0.4)
        shown = await self.d.js(f"__qa.textPresent({js_str(source.name)})")
        mark = self.d.rec.mark()
        await self.d.click_text(lbl("datasets.validate"), sel="button", exact=True)
        await self.d.wait_for("/\\/app\\/datasets\\/[0-9a-f-]{36}/.test(location.pathname)", 20)
        await self.d.settle()
        await self.w.record("write-dataset-uploaded", mark, kind="action")
        api = self.apis["researcher"]
        dataset = next(
            (
                d
                for d in items(api.get("/v1/datasets", project_id=project, limit=50))
                if d["name"] == name
            ),
            None,
        )
        if not dataset:
            self.log("upload dataset", "FAIL", {"file_shown": shown})
            return
        self.result["created"]["dataset"] = dataset["id"]
        self.result["created"]["dataset_name"] = name
        status = None
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            latest = api.get(f"/v1/datasets/{dataset['id']}").get("latest_version") or {}
            status = latest.get("status")
            if status in ("ready", "invalid"):
                break
            await asyncio.sleep(3)
        mark = self.d.rec.mark()
        await self.d.goto(f"/app/datasets/{dataset['id']}")
        await self.w.record("write-dataset-detail", mark, kind="page")
        await self.w.walk_tabs("write-dataset-detail")
        self.log(
            "upload dataset + validate",
            "PASS" if status == "ready" else "FAIL",
            {"status": status, "file_shown": shown},
        )

    async def training_wizard(self) -> None:
        dataset = self.result["created"].get("dataset")
        if not dataset:
            self.log("training wizard", "SKIP", "no dataset")
            return
        await self.as_role("researcher")
        lbl = self.w.L
        await self.d.goto("/app/runs/new")
        name = f"qa-ui-tc-{self.sid}"
        await self.d.fill(lbl("training.jobName"), name)
        template_name = next(
            t["name"]
            for t in self.apis["researcher"].get("/v1/templates")
            if t["key"] == "text-classification"
        )
        template = await self.d.choose(lbl("training.template"), template_name)
        await self.d.settle()
        chosen_ds = await self.d.choose(
            lbl("datasets.title"), self.result["created"].get("dataset_name", "qa-ui-logs-")
        )
        await self.d.settle()
        base = await self.d.choose(lbl("training.baseModel"), "BERTurk Base (cased)")
        verified_filter_blocked = bool(base and base.startswith("no such option"))
        if verified_filter_blocked:
            # "Yalnizca dogrulanmis modeller" is on by default; with no verified model on
            # this machine the list stays empty. It is turned off, as a user would do.
            await self.d.click_js(
                f"__qa.pick(__qa.control({js_str(lbl('training.verifiedOnly'))}))"
            )
            await self.d.settle()
            base = await self.d.choose(lbl("training.baseModel"), "BERTurk Base (cased)")
        self.result["verified_only_empty"] = verified_filter_blocked
        await self.d.settle()
        await self.d.js(
            f"(() => {{ const s = __qa.find({js_str(lbl('training.advanced'))}, "
            "{sel: 'label,[role=switch]'}); s && s.click(); })()"
        )
        await asyncio.sleep(0.5)
        filled = {
            key: await self.d.fill(title, value)
            for key, title, value in (
                ("max_steps", "Max Steps", "5"),
                ("save_every_n_steps", "Save Every N Steps", "5"),
                ("eval_every_n_steps", "Eval Every N Steps", "5"),
            )
        }
        await asyncio.sleep(1.2)
        mark = self.d.rec.mark()
        await self.d.settle()
        submit = await self.d.js(f"__qa.buttonState({js_str(lbl('training.submit'))})")
        await self.w.record(
            "write-wizard-preflight",
            mark,
            kind="action",
            extra={
                "template": template,
                "dataset": chosen_ds,
                "base": base,
                "filled": filled,
                "submit": submit,
            },
        )
        self.log(
            "training wizard preflight",
            "PASS" if submit.get("found") and not submit.get("disabled") else "FAIL",
            {
                "submit": submit,
                "template": template,
                "base": base,
                "dataset": chosen_ds,
                "filled": filled,
                "verified_only_list_empty": verified_filter_blocked,
            },
        )
        if self.args.job:
            # Follow our own job started in an earlier run; no new training is started.
            job_id = self.args.job
        elif not self.args.train or submit.get("disabled"):
            return
        else:
            mark = self.d.rec.mark()
            await self.d.click_text(lbl("training.submit"), sel="button")
            await self.d.wait_for("/\\/app\\/runs\\/[0-9a-f-]{36}/.test(location.pathname)", 20)
            await self.d.settle()
            await self.w.record("write-run-queued", mark, kind="action")
            job_id = await self.d.js("location.pathname.split('/').pop()")
        self.result["created"]["job"] = job_id
        api = self.apis["researcher"]
        deadline = time.monotonic() + self.args.train_timeout
        job: dict[str, Any] = {}
        live_shot = False
        while time.monotonic() < deadline:
            try:
                job = api.get(f"/v1/training/jobs/{job_id}")
            except (ApiError, OSError) as exc:
                # The API may restart (shared stack); wait briefly and retry.
                print(f"  ! job query failed, will retry: {exc!r}"[:160])
                await asyncio.sleep(5)
                continue
            if job["status"] == "running" and not live_shot:
                mark = self.d.rec.mark()
                await self.d.goto(f"/app/runs/{job_id}")
                await self.w.record("write-run-live", mark, kind="page")
                live_shot = True
            if job["status"] in TERMINAL:
                break
            await asyncio.sleep(5)
        self.log(
            "real training (max_steps 5)",
            "PASS" if job.get("status") == "completed" else "FAIL",
            {"status": job.get("status"), "job": job_id},
        )
        mark = self.d.rec.mark()
        await self.d.goto(f"/app/runs/{job_id}")
        await self.w.record("write-run-done", mark, kind="page")
        await self.w.walk_tabs("write-run-done")
        run_id = (job.get("run") or {}).get("id") or job.get("run_id")
        self.result["created"]["run"] = run_id
        await self.protect_toggle(job_id)
        versions = items(
            api.get("/v1/model-versions", project_id=self.result["created"]["project"], limit=20)
        )
        if versions:
            self.result["created"]["version"] = versions[0]["id"]
            mark = self.d.rec.mark()
            await self.d.goto(f"/app/models/versions/{versions[0]['id']}")
            await self.w.record("write-version", mark, kind="page")
            await self.w.walk_tabs("write-version")

    async def protect_toggle(self, job_id: str) -> None:
        """Checkpoint protect button: does the badge update without a page reload?"""
        lbl = self.w.L
        await self.d.goto(f"/app/runs/{job_id}")
        await self.d.click_js("__qa.pick(__qa.moreEl(false))")
        await self.d.click_js(
            f"__qa.pick(__qa.tabEl({js_str(lbl('training.checkpoints'))}, false))"
        )
        await self.d.settle()
        protected = lbl("training.checkpointProtected")
        before = await self.d.js(f"__qa.textPresent({js_str(protected)})")
        clicked = await self.d.click_js(
            "__qa.pick([...document.querySelectorAll('tbody tr button')].find(__qa.visible))"
        )
        await asyncio.sleep(2.5)
        after = await self.d.js(f"__qa.textPresent({js_str(protected)})")
        await self.d.goto(f"/app/runs/{job_id}")
        await self.d.click_js("__qa.pick(__qa.moreEl(false))")
        await self.d.click_js(
            f"__qa.pick(__qa.tabEl({js_str(lbl('training.checkpoints'))}, false))"
        )
        await self.d.settle()
        reloaded = await self.d.js(f"__qa.textPresent({js_str(protected)})")
        self.log(
            "checkpoint protect button",
            "PASS" if after == reloaded else "FAIL",
            {
                "clicked": bool(clicked),
                "before": before,
                "after_2s": after,
                "after_reload": reloaded,
            },
        )
        # Undo the protection for cleanup (so it can be deleted).
        api = self.apis["researcher"]
        run = api.get(f"/v1/training/jobs/{job_id}").get("run") or {}
        for checkpoint in items(api.get(f"/v1/runs/{run.get('id')}/checkpoints")) if run else []:
            if checkpoint.get("is_protected"):
                with contextlib.suppress(ApiError):
                    api.call(
                        "POST",
                        f"/v1/checkpoints/{checkpoint['id']}/protect",
                        params={"protect": "false"},
                    )

    async def tokens(self) -> None:
        await self.as_role("researcher")
        lbl = self.w.L
        await self.d.goto("/app/settings")
        name = f"QA ui {self.sid}"
        await self.d.click_text(lbl("enterprise.tokens.create"), sel="button")
        await self.d.wait_for("__qa.dialogOpen()")
        await self.d.fill(lbl("enterprise.tokens.name"), name, "dialog")
        mark = self.d.rec.mark()
        await self.d.click_text(lbl("app.create"), within="dialog", sel="button", exact=True)
        await asyncio.sleep(1.0)
        await self.d.settle()
        shown_once = await self.d.js(
            f"__qa.textPresent({js_str(lbl('enterprise.tokens.shownOnce'))})"
        )
        await self.w.record("write-token-created", mark, kind="dialog", scope="dialog", full=False)
        await self.d.click_text(lbl("enterprise.tokens.savedIt"), within="dialog", sel="button")
        await self.d.wait_for("!__qa.dialogOpen()", 3)
        # Cancel: first a wrong name (the button must be disabled), then the right name.
        row_button_js = row_button(name, lbl("enterprise.tokens.revoke"))
        opened = await self.d.click_js(row_button_js)
        await self.d.wait_for("__qa.dialogOpen()", 3)
        mismatch = await self.d.js("__qa_confirm_mismatch()") if opened else None
        confirm_label = lbl("app.confirm")
        input_needed = await self.d.js("!!__qa.root().querySelector('input')")
        if input_needed:
            await self.d.js(f"__qa.setValue(__qa.root().querySelector('input'), {js_str(name)})")
        mark = self.d.rec.mark()
        await self.d.click_js(LAST_FOOTER_BUTTON)
        await self.d.wait_for("!__qa.dialogOpen()", 5)
        await self.d.settle()
        await self.w.record("write-token-revoked", mark, kind="action")
        api = self.apis["researcher"]
        token = next((t for t in items(api.get("/v1/api-tokens")) if t["name"] == name), None)
        revoked = bool(token and token.get("revoked_at"))
        self.log(
            "create token + revoke",
            "PASS" if shown_once and revoked else "FAIL",
            {
                "shown_once_warning": shown_once,
                "revoked": revoked,
                "mismatch_check": mismatch,
                "confirm_requires_name": input_needed,
                "confirm_label": confirm_label,
            },
        )

    async def webhook(self) -> None:
        project = self.result["created"].get("project")
        if not project:
            self.log("webhook", "SKIP", "no project")
            return
        await self.as_role("admin")
        lbl = self.w.L
        await self.d.goto("/app/settings")
        name = f"QA ui {self.sid}"
        await self.d.click_text(lbl("enterprise.webhooks.create"), sel="button")
        await self.d.wait_for("__qa.dialogOpen()")
        await self.d.fill(lbl("enterprise.webhooks.name"), name, "dialog")
        await self.d.choose(lbl("enterprise.webhooks.project"), f"QA ui {self.sid}", "dialog")
        await self.d.fill(
            lbl("enterprise.webhooks.url"), "http://127.0.0.1:9/qa-ui-webhook", "dialog"
        )
        await self.d.fill(lbl("enterprise.webhooks.secret"), "qa-ui-" + uuid.uuid4().hex, "dialog")
        state = await self.d.js(f"__qa.buttonState({js_str(lbl('app.create'))}, 'dialog')")
        # SSRF protection: a local address must be rejected and the error shown in the dialog.
        mark = self.d.rec.mark()
        await self.d.click_text(lbl("app.create"), within="dialog", sel="button", exact=True)
        await asyncio.sleep(1.0)
        await self.d.settle()
        blocked = await self.d.js(
            "[...__qa.root().querySelectorAll('[role=alert]')].map(a => __qa.norm(a.innerText))"
        )
        await self.w.record(
            "write-webhook-ssrf-blocked",
            mark,
            kind="dialog",
            scope="dialog",
            full=False,
            extra={"alerts": blocked},
        )
        self.log("webhook: local address rejected (SSRF)", "PASS" if blocked else "FAIL", blocked)
        await self.d.fill(
            lbl("enterprise.webhooks.url"), "https://example.com/akort-qa-ui", "dialog"
        )
        mark = self.d.rec.mark()
        await self.d.click_text(lbl("app.create"), within="dialog", sel="button", exact=True)
        await asyncio.sleep(1.0)
        await self.d.settle()
        await self.w.record(
            "write-webhook-created", mark, kind="action", extra={"create_state": state}
        )
        if await self.d.js("__qa.dialogOpen()"):
            await self.d.press("Escape")
        api = self.apis["admin"]
        hook = next((h for h in items(api.get("/v1/webhooks")) if h["name"] == name), None)
        self.result["created"]["webhook"] = hook["id"] if hook else None
        if not hook:
            self.log("create webhook", "FAIL", {"create_state": state})
            return
        delete = row_button(name, lbl("enterprise.webhooks.delete"))
        await self.d.click_js(delete)
        await self.d.wait_for("__qa.dialogOpen()", 3)
        mismatch = await self.d.js("__qa_confirm_mismatch()")
        await self.d.js(f"__qa.setValue(__qa.root().querySelector('input'), {js_str(name)})")
        mark = self.d.rec.mark()
        await self.d.click_js(LAST_FOOTER_BUTTON)
        await self.d.wait_for("!__qa.dialogOpen()", 5)
        await self.d.settle()
        await self.w.record("write-webhook-deleted", mark, kind="action")
        gone = all(h["name"] != name for h in items(api.get("/v1/webhooks")))
        self.log(
            "create webhook + delete with name confirmation",
            "PASS" if gone and mismatch and mismatch.get("confirmDisabled") else "FAIL",
            {"deleted": gone, "mismatch_check": mismatch},
        )

    async def governance_and_approval(self) -> None:
        project = self.result["created"].get("project")
        if not project:
            self.log("governance", "SKIP", "no project")
            return
        await self.as_role("admin")
        lbl = self.w.L
        await self.d.goto("/app/projects")
        governance = js_str(lbl("enterprise.governance.open"))
        opener = (
            "__qa.pick((() => { const card = [...document.querySelectorAll('h3')]"
            f".find(h => h.innerText.trim() === {js_str('QA ui ' + self.sid)});"
            " const panel = card && card.closest('div.space-y-3');"
            f" return panel && panel.querySelector('button[aria-label={governance}]'); }})())"
        )
        await self.d.click_js(opener)
        await self.d.wait_for("__qa.dialogOpen()", 3)
        already = await self.d.js(
            "(() => { const s = __qa.root().querySelector('[role=switch]');"
            " return s ? s.getAttribute('aria-checked') === 'true' : null; })()"
        )
        if not already:
            await self.d.click_js("__qa.pick(__qa.root().querySelector('[role=switch]'))")
        mark = self.d.rec.mark()
        await self.d.click_text(lbl("app.save"), within="dialog", sel="button", exact=True)
        await asyncio.sleep(1.0)
        await self.d.settle()
        await self.w.record(
            "write-governance-saved", mark, kind="dialog", scope="dialog", full=False
        )
        await self.d.press("Escape")
        detail = self.apis["admin"].get(f"/v1/projects/{project}")
        self.log(
            "turn on the two-person rule (governance)",
            "PASS" if detail.get("require_two_person") else "FAIL",
            {"require_two_person": detail.get("require_two_person")},
        )
        version = self.result["created"].get("version")
        if not version:
            self.log("promotion approval", "SKIP", "no own model version (--train required)")
            return
        await self.as_role("researcher")
        lbl = self.w.L
        await self.d.goto(f"/app/models/versions/{version}")
        await self.d.click_text(lbl("models.promote"), sel="button", exact=True)
        await self.d.wait_for("__qa.dialogOpen()", 3)
        await self.d.settle()
        reason = await self.d.js("!!__qa.root().querySelector('textarea')")
        if reason:
            await self.d.js(
                "__qa.setValue(__qa.root().querySelector('textarea'), 'UI QA promotion request')"
            )
        mark = self.d.rec.mark()
        await self.d.click_text(lbl("enterprise.approvals.request"), within="dialog", sel="button")
        await asyncio.sleep(1.5)
        await self.d.settle()
        await self.w.record("write-promotion-requested", mark, kind="action")
        await self.as_role("admin")
        mark = self.d.rec.mark()
        await self.d.goto("/app/approvals")
        await self.w.record("write-approvals-admin", mark, kind="page")
        requests = items(self.apis["admin"].get("/v1/approval-requests", project_id=project))
        pending = [r for r in requests if r.get("status") == "pending"]
        self.result["created"]["approval"] = pending[0]["id"] if pending else None
        self.log(
            "promotion -> approval request",
            "PASS" if pending else "FAIL",
            {"requests": [r.get("status") for r in requests]},
        )
        if not pending:
            return
        # The second person (admin) approves from the banner on the version page.
        await self.d.goto(f"/app/models/versions/{version}")
        lbl = self.w.L
        opened = await self.d.click_text(
            lbl("enterprise.approvals.approve"), sel="button", exact=True
        )
        await self.d.wait_for("__qa.dialogOpen()", 3)
        if await self.d.js("!!__qa.root().querySelector('textarea')"):
            await self.d.js(
                "__qa.setValue(__qa.root().querySelector('textarea'), 'UI QA: second approval')"
            )
        mark = self.d.rec.mark()
        await self.d.click_text(
            lbl("enterprise.approvals.approveAndRun"), within="dialog", sel="button"
        )
        await asyncio.sleep(2.0)
        await self.d.settle()
        await self.w.record("write-approval-approved", mark, kind="action")
        status = self.apis["admin"].get(f"/v1/model-versions/{version}").get("status")
        self.log(
            "second-person approval -> promotion",
            "PASS" if status == "promoted" else "FAIL",
            {"banner_button": bool(opened), "version_status": status},
        )

    async def cleanup(self) -> None:
        """Delete its own checkpoints (disk budget)."""
        run_id = self.result["created"].get("run")
        # Deleting checkpoints is open to admins only (RequireAdmin).
        api = self.apis["admin"]
        deleted = []
        if run_id:
            for checkpoint in items(api.get(f"/v1/runs/{run_id}/checkpoints")):
                if checkpoint.get("deleted_at"):
                    continue
                if checkpoint.get("is_protected"):
                    with contextlib.suppress(ApiError):
                        api.call(
                            "POST",
                            f"/v1/checkpoints/{checkpoint['id']}/protect",
                            params={"protect": "false"},
                        )
                try:
                    api.post(
                        f"/v1/checkpoints/{checkpoint['id']}/delete",
                        {"confirm_name": f"step-{checkpoint['step']}", "reason": "UI QA cleanup"},
                    )
                    deleted.append(checkpoint["step"])
                except ApiError as exc:
                    self.log("delete checkpoint", "FAIL", str(exc)[:200])
        self.result["cleanup"] = {"deleted_checkpoint_steps": deleted}
        if deleted:
            self.log("checkpoint cleanup", "PASS", deleted)
        # The QA project it opened is archived (as in the live tests); it used to stay
        # open, and every run added a "QA ui ..." to the project list.
        # A project given with `--qa-project` belongs to the user and is not touched.
        project_id = self.result["created"].get("project")
        if project_id and not self.args.qa_project:
            try:
                api.post(
                    f"/v1/projects/{project_id}/archive",
                    {"confirm_name": f"QA ui {self.sid}", "reason": "UI QA cleanup"},
                )
                self.result["cleanup"]["archived_project"] = project_id
                self.log("QA project archived", "PASS", f"QA ui {self.sid}")
            except ApiError as exc:
                self.log("archive QA project", "FAIL", str(exc)[:200])


# ----------------------------------------------------------------------------------------------
# Main flow
# ----------------------------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--web", default=os.environ.get("AKORT_WEB_URL", "http://localhost:8080"))
    parser.add_argument(
        "--api", default=os.environ.get("AKORT_API_URL", "http://localhost:8000/api")
    )
    parser.add_argument("--out", default="ui-walkthrough-out", help="report + screenshots")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="standard")
    parser.add_argument(
        "--roles", help="comma-separated: admin,researcher,viewer (Cartesian matrix)"
    )
    parser.add_argument("--themes", help="comma-separated: dark,light")
    parser.add_argument("--langs", help="comma-separated: tr,en")
    parser.add_argument("--widths", help="comma-separated: 1440,390")
    parser.add_argument(
        "--level",
        choices=["pages", "tabs", "full"],
        default="tabs",
        help="depth for the matrix combinations",
    )
    parser.add_argument("--only", help="only pages whose name matches this regex")
    parser.add_argument(
        "--project",
        help=f"project to read (default: the demo project, {' or '.join(DEMO_PROJECT_NAMES)})",
    )
    parser.add_argument("--write", action="store_true", help="write flow in its own QA project")
    parser.add_argument("--train", action="store_true", help="start a real training with --write")
    parser.add_argument("--train-timeout", type=int, default=900)
    parser.add_argument("--qa-project", help="use an existing 'QA ...' project for the write flow")
    parser.add_argument("--job", help="watch this (own) training job instead of starting a new one")
    parser.add_argument(
        "--write-only",
        help="only these write steps (comma-separated): training_wizard,tokens,webhook,"
        "governance_and_approval",
    )
    parser.add_argument(
        "--no-focus", dest="focus", action="store_false", help="skip the Tab focus walk"
    )
    parser.add_argument("--contrast-everywhere", action="store_true")
    parser.add_argument(
        "--poll-seconds", type=float, default=30.0, help="0 = no polling measurement"
    )
    parser.add_argument("--build", action="store_true", help="measure the vite build sizes")
    parser.add_argument(
        "--poll-only", action="store_true", help="only the polling (idle requests) measurement"
    )
    parser.add_argument("--no-cold", dest="cold", action="store_false")
    parser.add_argument(
        "--no-multitab",
        dest="multitab",
        action="store_false",
        help="skip the simultaneous token refresh test in two tabs (it can drop the viewer "
        "sessions)",
    )
    parser.add_argument("--settle-max-ms", type=int, default=15000)
    parser.add_argument("--max-shot-height", type=int, default=6000)
    parser.add_argument("--chrome", default=os.environ.get("CHROME_BIN", DEFAULT_CHROME))
    parser.add_argument(
        "--qa-accounts",
        action="store_true",
        help=(
            "If the demo accounts are off, open temporary qa-ui-researcher@/qa-ui-viewer@ "
            "and deactivate them at the end"
        ),
    )
    parser.add_argument("--headful", action="store_true")
    parser.add_argument(
        "--ca-file",
        default=os.environ.get("AKORT_CA_FILE"),
        help="internal CA (e.g. volumes/tls/ca/ca.crt on Spark); API requests are verified with it",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=3,
        help="number of Chromes for the combinations after the first",
    )
    return parser.parse_args()


def combos_from(args: argparse.Namespace) -> list[Combo]:
    if any((args.roles, args.themes, args.langs, args.widths)):
        roles = (args.roles or "admin").split(",")
        themes = (args.themes or "dark").split(",")
        langs = (args.langs or "tr").split(",")
        widths = [int(w) for w in (args.widths or "1440").split(",")]
        return [
            Combo(r, t, lang, w, args.level)
            for r, t, lang, w in itertools.product(roles, themes, langs, widths)
        ]
    return PROFILES[args.profile]


def aggregate(steps: list[dict[str, Any]]) -> dict[str, Any]:
    issue_counter: Counter[str] = Counter()
    for step in steps:
        for issue in step["issues"]:
            issue_counter[re.sub(r"\d+", "N", issue.split(":")[0])] += 1
    pages = [s for s in steps if s["kind"] == "page" and s.get("timing")]
    return {
        "steps": len(steps),
        "steps_with_issues": sum(1 for s in steps if s["issues"]),
        "issue_kinds": dict(issue_counter.most_common()),
        "console_errors": sum(
            1 for s in steps for c in s["console"] if c["kind"] in ("exception", "console.error")
        ),
        "http_errors": sum(len(s["network"]["http_errors"]) for s in steps),
        "failed_requests": sum(len(s["network"]["failed"]) for s in steps),
        "page_loads": [
            {
                "combo": s["combo"],
                "name": s["name"],
                "dcl": s["timing"].get("dcl"),
                "load": s["timing"].get("load"),
                "fcp": s["timing"].get("fcp"),
                "lcp": s["timing"].get("lcp"),
                "settled_ms": s["timing"].get("settled_ms"),
                "api": s["network"]["api"],
                "api_wait_ms": s["network"]["api_wait_ms_total"],
                "requests": s["network"]["total"],
            }
            for s in pages
        ],
    }


class BrowserHandle:
    """Driver with its own Chrome process; the browser restarts if the page locks up."""

    def __init__(self, args: argparse.Namespace, out: Path, name: str, qa_js: str) -> None:
        self.args, self.out, self.name, self.qa_js = args, out, name, qa_js
        self.chrome: Chrome | None = None
        self.ws: Any = None
        self.driver: Driver | None = None
        self.restarts = 0

    async def start(self) -> Driver:
        self.chrome = Chrome(self.args.chrome, self.out / f".chrome-{self.name}", self.args.headful)
        self.ws = await websockets.connect(self.chrome.page_ws(), max_size=200_000_000)
        cdp = Cdp(self.ws)
        rec = Recorder()
        cdp.listeners.append(rec)
        driver = Driver(cdp, rec, self.args, self.out / "shots")
        await driver.setup(self.qa_js)
        driver.browser_version = self.chrome.endpoint("/json/version").get("Browser")
        self.driver = driver
        return driver

    async def stop(self) -> None:
        with contextlib.suppress(Exception):
            await self.ws.close()
        if self.chrome:
            self.chrome.close()

    async def restart(self) -> Driver:
        old = self.driver
        await self.stop()
        self.restarts += 1
        driver = await self.start()
        if old:
            driver.counter, driver.combo = old.counter, old.combo
        return driver


@contextlib.asynccontextmanager
async def browser(args: argparse.Namespace, out: Path, name: str, qa_js: str) -> Any:
    handle = BrowserHandle(args, out, name, qa_js)
    try:
        await handle.start()
        yield handle
    finally:
        await handle.stop()


async def run_group(
    args: argparse.Namespace,
    out: Path,
    name: str,
    qa_js: str,
    i18n: dict[str, dict[str, str]],
    sessions: dict[str, dict[str, Any]],
    ids: dict[str, Any],
    combos: list[Combo],
) -> list[dict[str, Any]]:
    async with browser(args, out, name, qa_js) as handle:
        walker = Walker(handle.driver, args, i18n, sessions, ids, handle)
        for combo in combos:
            await walker.run_combo(combo, page_specs(ids, Labels(i18n, combo.lang)))
        return walker.steps


async def main_async(args: argparse.Namespace) -> int:
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"output: {out}")
    i18n = load_i18n(out / ".cache")
    qa_js = build_qa_js(i18n)

    apis = {role: Api(args.api, *credentials(role)) for role in DEFAULT_CREDENTIALS}
    sessions = {role: api.session for role, api in apis.items()}
    ids = discover(apis["admin"], args.project)
    print("ids:", json.dumps(ids, ensure_ascii=False))
    report: dict[str, Any] = {
        "meta": {
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "web": args.web,
            "api": args.api,
            "argv": sys.argv[1:],
            "ids": ids,
        }
    }
    if args.build:
        print("measuring the build...")
        report["build"] = build_stats(out)

    combos = combos_from(args)
    report["meta"]["route_coverage"] = route_coverage(page_specs(ids, Labels(i18n, "tr")))
    if report["meta"]["route_coverage"]["uncovered"]:
        print("WARNING: routes not visited:", report["meta"]["route_coverage"]["uncovered"])
    steps: list[dict[str, Any]] = []
    async with browser(args, out, "main", qa_js) as handle:
        driver = handle.driver
        report["meta"]["chrome"] = driver.browser_version
        walker = Walker(driver, args, i18n, sessions, ids, handle)
        if args.cold and not args.only:
            driver.combo = Combo("cold", "dark", "tr", 1440)
            await driver.set_viewport(1440, False)
            report["cold_load"] = await cold_load(driver, sessions["admin"], ids)
        # The first combination runs ALONE so that parallel load does not skew performance.
        first, rest = ([], []) if args.poll_only else (combos[:1], combos[1:])
        for combo in first:
            await walker.run_combo(combo, page_specs(ids, Labels(i18n, combo.lang)))
        driver = walker.d  # the browser may have been restarted in the first combination
        if args.poll_seconds > 0 and (not args.only or args.poll_only):
            walker.combo = driver.combo = Combo("admin", "dark", "tr", 1440, "full")
            await driver.set_viewport(1440, False)
            await driver.seed_storage(sessions["admin"], "dark", "tr", ids["project"])
            targets = [
                ("dashboard", "/app"),
                ("runs", "/app/runs"),
                ("run-detail-done", f"/app/runs/{ids['job_done']}"),
                ("infrastructure", "/app/infrastructure"),
                ("approvals", "/app/approvals"),
                ("exports", "/app/exports"),
                ("settings", "/app/settings"),
            ]
            if ids.get("version_draft"):
                targets.append(("model-version", f"/app/models/versions/{ids['version_draft']}"))
            report["polling"] = await polling_probe(driver, targets, args.poll_seconds)
        if rest and args.parallel > 1:
            await driver.cdp.send("Page.navigate", url="about:blank")
            groups = [rest[i :: args.parallel] for i in range(args.parallel)]
            results = await asyncio.gather(
                *(
                    run_group(args, out, f"w{i}", qa_js, i18n, dict(sessions), ids, group)
                    for i, group in enumerate(groups)
                    if group
                ),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    print(f"  ! parallel group error: {result!r}")
                    report.setdefault("errors", []).append(repr(result)[:500])
                else:
                    steps.extend(result)
        else:
            for combo in rest:
                await walker.run_combo(combo, page_specs(ids, Labels(i18n, combo.lang)))
        # The report is written even if the extra steps fail: a timeout in the multi-tab
        # step (Arch) once lost the results of 580 steps without writing a report.
        if args.multitab and not args.only:
            print("\n== multi-tab token refresh")
            try:
                report["multi_tab_refresh"] = await multi_tab_refresh(args, out, qa_js)
            except Exception as exc:  # the walkthrough's error is reported; the report is written
                print(f"  ! multi-tab step failed: {exc!r}")
                report.setdefault("errors", []).append(f"multi_tab_refresh: {exc!r}"[:500])
        if args.write:
            print("\n== write flow (own QA project)")
            try:
                report["write_flow"] = await WriteFlow(walker, apis, args).run()
            except Exception as exc:  # the walkthrough's error is reported; the report is written
                print(f"  ! write flow failed: {exc!r}")
                report.setdefault("errors", []).append(f"write_flow: {exc!r}"[:500])
        steps = walker.steps + steps
    report["steps"] = steps
    report["meta"]["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    report["summary"] = aggregate(steps)
    path = out / "report.json"
    path.write_text(redact(json.dumps(report, ensure_ascii=False, indent=1, default=str)))
    summary = report["summary"]
    print(
        f"\nreport: {path}\nsteps={summary['steps']} with_issues={summary['steps_with_issues']} "
        f"console_errors={summary['console_errors']} http_errors={summary['http_errors']} "
        f"failed_requests={summary['failed_requests']}"
    )
    for kind, count in list(summary["issue_kinds"].items())[:25]:
        print(f"  {count:>4}  {kind}")
    return 0


def main() -> int:
    sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    if args.train and not args.write:
        print("--train only makes sense together with --write")
        return 2
    if args.ca_file:
        import ssl

        context = ssl.create_default_context(cafile=args.ca_file)
        urllib.request.install_opener(
            urllib.request.build_opener(urllib.request.HTTPSHandler(context=context))
        )
        # Verify the server's certificate once: if the CA is wrong, Chrome ignoring
        # certificate errors must not hide it.
        urllib.request.urlopen(args.web, timeout=10).close()
        CHROME_EXTRA_ARGS.append("--ignore-certificate-errors")
    provisioned = provision_qa_accounts(args.api, args.project) if args.qa_accounts else None
    try:
        return asyncio.run(main_async(args))
    finally:
        if provisioned:
            retire_qa_accounts(args.api, provisioned)


if __name__ == "__main__":
    sys.exit(main())
