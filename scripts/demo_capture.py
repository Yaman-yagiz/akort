#!/usr/bin/env python3
"""Records the API responses the browser demo serves (frontend/src/demo/recording.json).

What it does
- Starts a throwaway Akort: PostgreSQL, Valkey and MinIO containers (the images the
  integration tests use), the Alembic migrations, the demo seed (`python -m app.cli seed`)
  and the API.
- Serves the frontend in record mode (VITE_DEMO_RECORD=true): the app talks to that API as
  usual and keeps every successful JSON GET it makes, and the answers of the endpoints that
  only calculate (preflight, capacity, previews) with their request bodies.
- Visits every page in headless Chrome, opens each page's tabs, and the detail page of every
  dataset, run, model version, evaluation and export the seed made. After each page the
  recorded responses are collected; at the end they are checked for anything secret and
  written to the recording, and the containers are removed.

Nothing is measured in a capture (there is no GPU worker): the hardware page says so and
shows the assumption it works from. Its calculator is recorded for every profile of the
catalog, so the demo answers whichever machine a visitor picks.

Nothing is read from another install: the recording shows the seeded sample data, one
real GGUF export kept in scripts/demo_showcase_export.json (configuration, files, log and
quality report of the Muse Glimmer 1.5 30B release) and two real training runs of a log
classifier on the sample data with their gold-set evaluations
(scripts/demo_showcase_runs.json), so it never carries user names, audit records or files of
a real installation. The capture machine's name and operating system
are replaced in the host panels, and the throwaway install's directories and storage
address with the standard install's (/data, /workspace, http://minio:9000).

Usage
    backend/.venv/bin/python scripts/demo_capture.py
    backend/.venv/bin/python scripts/demo_capture.py --out /tmp/recording.json --headful
    backend/.venv/bin/python scripts/demo_capture.py --data-dir /Volumes/akort-demo

Requirements: Docker, Google Chrome (CHROME_BIN), node with frontend/node_modules, and the
backend dependencies (testcontainers, uvicorn, websockets: requirements-dev).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import platform
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import websockets

REPO = Path(__file__).resolve().parents[1]
BACKEND = REPO / "backend"
FRONTEND = REPO / "frontend"
sys.path.insert(0, str(REPO / "scripts"))

from e2e.ui_walkthrough import Cdp, Chrome, free_port  # noqa: E402

DEFAULT_OUT = FRONTEND / "src" / "demo" / "recording.json"
DEFAULT_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
ADMIN_EMAIL = "demo@example.com"
ACCESS_KEY = "akort.access_token"
REFRESH_KEY = "akort.refresh_token"

# Pages without an id. Detail pages are added from what the seed created (detail_routes).
ROUTES = [
    "/app",
    "/app/projects",
    "/app/datasets",
    "/app/datasets/new",
    "/app/labeling",
    "/app/runs",
    "/app/runs/new",
    "/app/runs/compare",
    "/app/sweeps",
    "/app/sweeps/new",
    "/app/evaluations",
    "/app/rag",
    "/app/models",
    "/app/registry",
    "/app/inference",
    "/app/exports",
    "/app/hardware",
    "/app/infrastructure",
    "/app/approvals",
    "/app/audit",
    "/app/settings",
    "/app/docs",
]

# Clicks every tab of the page that is not selected yet, one after the other, and waits for
# the requests each one makes (the caller waits for the network to settle).
TAB_NAMES_JS = """
Array.from(document.querySelectorAll('main [role="tab"]'))
  .filter((tab) => tab.getAttribute('aria-selected') !== 'true' && !tab.disabled)
  .map((tab) => tab.textContent.trim())
  .filter(Boolean)
"""
ALL_TAB_NAMES_JS = """
Array.from(document.querySelectorAll('main [role="tab"]'))
  .filter((tab) => !tab.disabled)
  .map((tab) => tab.textContent.trim())
  .filter(Boolean)
"""
CLICK_TAB_JS = """
((name) => {
  const tab = Array.from(document.querySelectorAll('main [role="tab"]'))
    .find((element) => element.textContent.trim() === name)
  if (!tab) return false
  tab.click()
  return true
})(%s)
"""

# Hardware page: the machine picker (a listbox, not a native select). With a negative index
# it only counts the profiles; otherwise it picks the profile at that index. The trigger is
# found by the fallback profile's name the page starts on, and marked for the next calls.
PICK_PROFILE_JS = """
(async (index) => {
  let trigger = document.querySelector('[data-demo-profile]')
  if (!trigger) {
    trigger = Array.from(document.querySelectorAll('main button[aria-haspopup="listbox"]'))
      .find((button) => /Unmeasured hardware/.test(button.textContent))
    if (!trigger) return 0
    trigger.dataset.demoProfile = '1'
  }
  if (trigger.getAttribute('aria-expanded') !== 'true') trigger.click()
  await new Promise((resolve) => setTimeout(resolve, 150))
  const options = document.querySelectorAll('[role="listbox"] [role="option"]')
  if (index < 0 || !options[index]) {
    trigger.click()
    return options.length
  }
  options[index].click()
  return options.length
})(%s)
"""


def log(message: str) -> None:
    print(message, flush=True)


# ----------------------------------------------------------------------------------------------
# The throwaway install
# ----------------------------------------------------------------------------------------------


def compose_minio_image() -> str:
    compose = (REPO / "infra" / "docker-compose.yml").read_text(encoding="utf-8")
    match = re.search(r"\$\{MINIO_IMAGE:-([^}]+)\}", compose)
    if not match:
        raise SystemExit("MINIO_IMAGE default not found in infra/docker-compose.yml")
    return match.group(1)


@contextlib.contextmanager
def services() -> Iterator[dict[str, str]]:
    from testcontainers.minio import MinioContainer
    from testcontainers.postgres import PostgresContainer
    from testcontainers.redis import RedisContainer

    log("starting PostgreSQL, Valkey and MinIO")
    with (
        PostgresContainer("pgvector/pgvector:pg16") as postgres,
        RedisContainer("valkey/valkey:8.1-alpine") as redis,
        MinioContainer(compose_minio_image()) as minio,
    ):
        yield {
            "DATABASE_URL_OVERRIDE": postgres.get_connection_url().replace(
                "postgresql+psycopg2", "postgresql+asyncpg"
            ),
            "REDIS_HOST": redis.get_container_host_ip(),
            "REDIS_PORT": str(redis.get_exposed_port(6379)),
            "S3_ENDPOINT": f"http://{minio.get_config()['endpoint']}",
            "MINIO_ROOT_USER": minio.access_key,
            "MINIO_ROOT_PASSWORD": minio.secret_key,
        }


def platform_env(
    service_env: dict[str, str], password: str, workdir: Path, data_dir: Path
) -> dict[str, str]:
    """Settings of the throwaway API. The processes run in an empty directory, so no
    `.env` of this checkout is read; only these values and the defaults apply."""
    env = {
        key: value for key, value in os.environ.items() if key in {"PATH", "HOME", "LANG", "TMPDIR"}
    }
    env.update(service_env)
    env.update(
        {
            "PYTHONPATH": str(BACKEND),
            "S3_PUBLIC_ENDPOINT": service_env["S3_ENDPOINT"],
            "REDIS_PASSWORD": "",
            "ENVIRONMENT": "dev",
            "COMPUTE_PROVIDER": "mock",
            "SECRET_KEY": secrets.token_urlsafe(48),
            "SEED_ADMIN_EMAIL": ADMIN_EMAIL,
            "SEED_ADMIN_PASSWORD": password,
            "SEED_DEMO_USERS": "false",
            "MLFLOW_TRACKING_URI": "",
            # The demo is a static site: a link to this API's docs would lead nowhere.
            "API_DOCS_ENABLED": "false",
            "HF_HOME": str(workdir / "hf"),
            # The data disk: the sidebar and the host panels show how full it is.
            "CHECKPOINT_ROOT_PATH": str(data_dir),
        }
    )
    return env


def run_step(name: str, args: list[str], env: dict[str, str], cwd: Path) -> None:
    log(name)
    result = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise SystemExit(f"{name} failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}")


MIGRATE = f"""
from alembic import command
from alembic.config import Config
config = Config({str(BACKEND / "alembic.ini")!r})
config.set_main_option("script_location", {str(BACKEND / "alembic")!r})
command.upgrade(config, "head")
"""

BUCKETS = """
import asyncio
from app.services.storage import ensure_buckets
asyncio.run(ensure_buckets())
"""

# A real export (scripts/demo_showcase_export.json): the seed has no GGUF export, and the
# measured quality report is what the demo should show. Its rows are added to the demo
# project as the API returned them; only the ids and storage keys are new.
SHOWCASE_FILE = REPO / "scripts" / "demo_showcase_export.json"
SHOWCASE = """
import asyncio, json, sys
from datetime import datetime
from sqlalchemy import select
from app.db.session import get_sessionmaker
from app.models.identity import Project
from app.models.model import BaseModelCatalog
from app.models.outputs import Artifact, ExportJob
from app.seed.core import DEMO_PROJECT_NAME

data = json.load(open(sys.argv[1], encoding="utf-8"))


async def main():
    async with get_sessionmaker()() as session:
        project = (
            await session.execute(select(Project).where(Project.name == DEMO_PROJECT_NAME))
        ).scalar_one()
        base = BaseModelCatalog(**data["base_model"])
        session.add(base)
        await session.flush()
        fields = dict(data["export"])
        for key in ("queued_at", "started_at", "finished_at"):
            fields[key] = datetime.fromisoformat(fields[key].replace("Z", "+00:00"))
        job = ExportJob(project_id=project.id, base_model_id=base.id, **fields)
        job.created_at = fields["queued_at"]
        session.add(job)
        await session.flush()
        prefix = f"base-models/{base.id}/gguf/{job.id}"
        ids = []
        for item in data["files"]:
            artifact = Artifact(
                export_job_id=job.id,
                type=item["type"],
                name=item["name"],
                s3_key=f"{prefix}/{item['name']}",
                bucket="exports",
                size_bytes=item["size_bytes"],
                sha256=item["sha256"],
            )
            session.add(artifact)
            await session.flush()
            ids.append(str(artifact.id))
        job.output_artifact_ids = ids
        await session.commit()


asyncio.run(main())
"""

# Two real training runs of a log classifier and their evaluations on the gold set
# (scripts/demo_showcase_runs.json): the demo's evaluation pages show a real measurement,
# and the mock run of the seed cannot be evaluated. They are attached to the demo
# project's sample dataset and gold set, which hold the same data they were run on.
SHOWCASE_RUNS_FILE = REPO / "scripts" / "demo_showcase_runs.json"
SHOWCASE_RUNS = """
import asyncio, json, sys
from datetime import datetime
from sqlalchemy import DateTime, select
from app.db.session import get_sessionmaker
from app.models.dataset import Dataset, DatasetVersion
from app.models.evaluation import EvaluationMetric, EvaluationRun, EvaluationSuite
from app.models.identity import Project
from app.models.model import BaseModelCatalog, FineTunedModel, ModelVersion
from app.models.outputs import Checkpoint
from app.models.training import JobEvent, TrainingJob, TrainingLog, TrainingMetric, TrainingRun
from app.seed.core import DEMO_PROJECT_NAME
from app.seed.demo import GOLD_SUITE_NAME
from app.services import evidence as ev

data = json.load(open(sys.argv[1], encoding="utf-8"))


def when(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value


def build(model, fields, **links):
    dated = {c.name for c in model.__table__.columns if isinstance(c.type, DateTime)}
    return model(**{k: when(v) if k in dated else v for k, v in fields.items()}, **links)


async def one(session, query):
    return (await session.execute(query)).scalars().first()


async def main():
    async with get_sessionmaker()() as session:
        project = await one(session, select(Project).where(Project.name == DEMO_PROJECT_NAME))
        dataset = await one(session, select(Dataset).where(
            Dataset.project_id == project.id, Dataset.name == "Cybersecurity Log Classification"))
        version = await one(session, select(DatasetVersion).where(
            DatasetVersion.dataset_id == dataset.id).order_by(DatasetVersion.version_no.desc()))
        suite = await one(session, select(EvaluationSuite).where(
            EvaluationSuite.project_id == project.id, EvaluationSuite.name == GOLD_SUITE_NAME))
        base = await one(session, select(BaseModelCatalog).where(
            BaseModelCatalog.key == data["base_model_key"]))
        model = FineTunedModel(project_id=project.id, base_model_id=base.id, **data["model"])
        session.add(model)
        await session.flush()
        for item in data["runs"]:
            job = build(TrainingJob, item["job"], project_id=project.id,
                        dataset_version_id=version.id, base_model_id=base.id,
                        fine_tuned_model_id=model.id)
            session.add(job)
            await session.flush()
            run = build(TrainingRun, item["run"], job_id=job.id, project_id=project.id)
            session.add(run)
            await session.flush()
            for row in item["metrics"]:
                session.add(build(TrainingMetric, row, run_id=run.id))
            for row in item["logs"]:
                session.add(build(TrainingLog, row, run_id=run.id))
            for row in item["events"]:
                session.add(build(JobEvent, row, job_id=job.id, run_id=run.id))
            best = None
            for row in item["checkpoints"]:
                checkpoint = build(Checkpoint, row, run_id=run.id,
                                   s3_prefix=f"runs/{run.id}/checkpoints/step-{row['step']}")
                session.add(checkpoint)
                await session.flush()
                if row.get("is_best"):
                    best = checkpoint
            run.best_checkpoint_id = best.id if best else None
            model_version = build(ModelVersion, item["version"], fine_tuned_model_id=model.id,
                                  source_run_id=run.id,
                                  source_checkpoint_id=best.id if best else None)
            session.add(model_version)
            await session.flush()
            evaluation = build(EvaluationRun, item["evaluation"], suite_id=suite.id,
                               project_id=project.id, model_version_id=model_version.id)
            session.add(evaluation)
            await session.flush()
            # The same metric rows the evaluation service writes from these results.
            results = evaluation.results_json or {}
            for key in ev.metric_keys(results):
                session.add(EvaluationMetric(eval_run_id=evaluation.id, key=key,
                                             value=float(results[key])))
            for name, subgroup in (results.get("subgroups") or {}).items():
                for key, value in subgroup.items():
                    if isinstance(value, int | float):
                        session.add(EvaluationMetric(eval_run_id=evaluation.id, key=key,
                                                     value=float(value), subgroup=name))
        await session.commit()


asyncio.run(main())
"""


def wait_http(url: str, timeout: float, process: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"{url}: the server stopped (exit {process.returncode})")
        try:
            with urllib.request.urlopen(url, timeout=3):
                return
        except urllib.error.HTTPError:
            return
        except OSError:
            time.sleep(0.5)
    raise SystemExit(f"{url} did not answer in {timeout:.0f} s")


@contextlib.contextmanager
def background(
    args: list[str], env: dict[str, str], cwd: Path, log_file: Path
) -> Iterator[subprocess.Popen[bytes]]:
    with log_file.open("wb") as output:
        process = subprocess.Popen(args, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            yield process
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()


# ----------------------------------------------------------------------------------------------
# The API, for finding the detail pages
# ----------------------------------------------------------------------------------------------


class Api:
    """Small client of the throwaway API, signed in as the seeded admin."""

    def __init__(self, base: str, password: str) -> None:
        self.base = base
        self.password = password
        self.token = ""
        self.token = self.login()["access_token"]

    def login(self) -> dict[str, Any]:
        return self.call(
            "POST", "/v1/auth/login", {"email": ADMIN_EMAIL, "password": self.password}
        )

    def call(self, method: str, path: str, body: Any = None, **params: Any) -> Any:
        url = self.base + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        request = urllib.request.Request(
            url, data=json.dumps(body).encode() if body is not None else None, method=method
        )
        request.add_header("Content-Type", "application/json")
        if self.token:
            request.add_header("Authorization", f"Bearer {self.token}")
        with urllib.request.urlopen(request, timeout=60) as response:
            raw = response.read()
            return json.loads(raw) if raw else None

    def items(self, path: str, **params: Any) -> list[dict[str, Any]]:
        try:
            payload = self.call("GET", path, **params)
        except urllib.error.HTTPError as exc:
            log(f"  ! {path}: HTTP {exc.code}")
            return []
        if isinstance(payload, dict):
            return list(payload.get("items") or [])
        return list(payload or [])


def detail_routes(api: Api, project_id: str) -> list[str]:
    """Detail pages of everything the seed made in the demo project."""
    scope = {"project_id": project_id, "limit": 100}
    routes: list[str] = []
    for dataset in api.items("/v1/datasets", **scope):
        routes.append(f"/app/datasets/{dataset['id']}")
    for job in api.items("/v1/training/jobs", **scope):
        routes.append(f"/app/runs/{job['id']}")
        # The new-run form filled in from this run: its preflight and previews.
        routes.append(f"/app/runs/new?from={job['id']}")
    for model in api.items("/v1/models", **scope):
        for version in api.items(f"/v1/models/{model['id']}/versions"):
            routes.append(f"/app/models/versions/{version['id']}")
    for run in api.items("/v1/evaluation-runs", **scope):
        routes.append(f"/app/evaluations/{run['id']}")
    for project in api.items("/v1/labeling/projects", **scope):
        routes.append(f"/app/labeling/{project['id']}")
    for export in api.items("/v1/exports", **scope):
        routes.append(f"/app/exports?export={export['id']}")
    for slug in guide_slugs():
        routes.append(f"/app/docs/{slug}")
    return routes


def guide_slugs() -> list[str]:
    """Chapters of the in-app guide (the file names without the number)."""
    return [
        re.sub(r"^\d+-", "", path.stem)
        for path in sorted((FRONTEND / "src" / "content" / "guide-en").glob("*.md"))
    ]


# ----------------------------------------------------------------------------------------------
# Visiting the pages
# ----------------------------------------------------------------------------------------------


class Browser:
    def __init__(self, cdp: Cdp, web: str) -> None:
        self.cdp = cdp
        self.web = web
        self.inflight: set[str] = set()
        self.last_activity = time.monotonic()
        cdp.listeners.append(self._on_event)

    def _on_event(self, message: dict[str, Any]) -> None:
        method = message.get("method", "")
        params = message.get("params", {})
        url = params.get("request", {}).get("url", "")
        # An event stream stays open; it is not waited for.
        if (
            method == "Network.requestWillBeSent"
            and "/api/" in url
            and params.get("type") != "EventSource"
        ):
            self.inflight.add(params["requestId"])
            self.last_activity = time.monotonic()
        elif method in {"Network.loadingFinished", "Network.loadingFailed"} and (
            params.get("requestId") in self.inflight
        ):
            self.inflight.discard(params["requestId"])
            self.last_activity = time.monotonic()

    async def settle(self, quiet: float = 1.2, longest: float = 20.0) -> None:
        """Waits until no API request has been open or started for `quiet` seconds."""
        deadline = time.monotonic() + longest
        while time.monotonic() < deadline:
            if not self.inflight and time.monotonic() - self.last_activity >= quiet:
                return
            await asyncio.sleep(0.2)
        # Polling pages never go quiet for long; what they asked for so far is recorded.

    async def open(self, route: str) -> None:
        self.inflight.clear()
        self.last_activity = time.monotonic()
        await self.cdp.send("Page.navigate", url=self.web + route)
        await asyncio.sleep(0.5)
        await self.settle()

    async def open_tabs(self) -> int:
        """Clicks each tab of the page once (tabs fetch their own data)."""
        opened = 0
        seen: set[str] = set()
        for _ in range(12):
            names = [name for name in (await self.cdp.js(TAB_NAMES_JS) or []) if name not in seen]
            if not names:
                break
            for name in names:
                seen.add(name)
                if await self.cdp.js(CLICK_TAB_JS % json.dumps(name)):
                    opened += 1
                    await asyncio.sleep(0.3)
                    await self.settle(quiet=0.8)
        return opened

    async def sweep_profiles(self) -> int:
        """Hardware page: picks every profile under every tab (each tab calculates its own)."""
        count = int(await self.cdp.js(PICK_PROFILE_JS % -1) or 0)
        tabs = await self.cdp.js(ALL_TAB_NAMES_JS) or []
        for tab in tabs:
            await self.cdp.js(CLICK_TAB_JS % json.dumps(tab))
            await self.settle(quiet=0.6)
            for index in range(count):
                await self.cdp.js(PICK_PROFILE_JS % index)
                await asyncio.sleep(0.2)
                await self.settle(quiet=0.6)
        # Back to where the page starts: the first tab and the first profile.
        if tabs:
            await self.cdp.js(CLICK_TAB_JS % json.dumps(tabs[0]))
        if count:
            await self.cdp.js(PICK_PROFILE_JS % 0)
        return count

    async def collect(self) -> dict[str, Any]:
        return (
            await self.cdp.js("window.__akortDemoRecording ? window.__akortDemoRecording() : {}")
            or {}
        )


async def record(
    web: str, api: Api, project_id: str, chrome_bin: str, headful: bool, workdir: Path
) -> dict[str, Any]:
    chrome = Chrome(chrome_bin, workdir / "chrome", headful)
    recording: dict[str, Any] = {}
    try:
        async with websockets.connect(chrome.page_ws(), max_size=None) as ws:
            cdp = Cdp(ws)
            await cdp.send("Page.enable")
            await cdp.send("Network.enable")
            await cdp.send("Runtime.enable")
            browser = Browser(cdp, web)
            # Signed in as the seeded admin: the tokens go where the app keeps them.
            await browser.open("/login")
            session = api.login()
            await cdp.js(
                f"localStorage.setItem({ACCESS_KEY!r}, {json.dumps(session['access_token'])});"
                f"localStorage.setItem({REFRESH_KEY!r}, {json.dumps(session['refresh_token'])})"
            )
            routes = ROUTES + detail_routes(api, project_id)
            for index, route in enumerate(routes, 1):
                await browser.open(route)
                tabs = await browser.open_tabs()
                if route == "/app/hardware":
                    log(f"      {await browser.sweep_profiles()} hardware profiles calculated")
                page = await browser.collect()
                new = len(set(page) - set(recording))
                recording.update(page)
                log(f"  [{index}/{len(routes)}] {route}: {len(page)} responses, {new} new")
                if tabs:
                    log(f"      {tabs} tabs opened")
    finally:
        chrome.close()
    return recording


# ----------------------------------------------------------------------------------------------
# Checking and writing the recording
# ----------------------------------------------------------------------------------------------

PRESIGNED = re.compile(r"X-Amz-(Credential|Signature)=")


def anonymize(recording: dict[str, Any], local: list[tuple[str, str]]) -> dict[str, Any]:
    """The host panels and the run preview describe the capture: the machine's name and
    operating system, and the throwaway install's directories and storage address. They
    are replaced (the latter with the standard install's values), so the recording says
    nothing about the computer it was made on."""
    text = json.dumps(recording, ensure_ascii=False)
    replacements = [
        *local,
        (socket.gethostname(), "akort-demo"),
        (platform.platform(), "Linux"),
        (platform.node(), "akort-demo"),
    ]
    # Longest first: a directory inside another one is replaced whole.
    for value, neutral in sorted(replacements, key=lambda pair: len(pair[0]), reverse=True):
        if value:
            text = text.replace(json.dumps(value)[1:-1], neutral)
    return json.loads(text)


# Temporary and home directories of a macOS capture machine; none may be left in a
# recording. (The sample datasets hold Linux log lines with /tmp and /home paths, so the
# capture's own directories are checked by value instead.)
LOCAL_PATHS = re.compile(r"/private/(?:tmp|var)/|/var/folders/|/Users/")


def check(recording: dict[str, Any], forbidden: list[str]) -> None:
    """Refuses a recording that carries a secret or a local path of the capture, and drops
    responses with presigned storage links (they point at a server that is gone)."""
    text = json.dumps(recording)
    for value in forbidden:
        if value and value in text:
            raise SystemExit(
                "the recording contains a secret of the capture install; nothing was written"
            )
    found = LOCAL_PATHS.search(text)
    if found:
        raise SystemExit(
            f"the recording contains a local path ({text[found.start() : found.start() + 60]!r});"
            " nothing was written"
        )
    for key in [key for key, value in recording.items() if PRESIGNED.search(json.dumps(value))]:
        log(f"  - dropped {key}: presigned storage link")
        del recording[key]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--headful", action="store_true", help="show the browser window")
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="data disk of the throwaway install (default: a temporary directory); the demo"
        " shows how full its disk is, so use a dedicated volume rather than a full system disk",
    )
    args = parser.parse_args()
    chrome_bin = os.environ.get("CHROME_BIN", DEFAULT_CHROME)
    python = sys.executable
    password = secrets.token_urlsafe(18)

    with tempfile.TemporaryDirectory(prefix="akort-demo-") as tmp, services() as service_env:
        workdir = Path(tmp)
        data_dir = args.data_dir or workdir
        env = platform_env(service_env, password, workdir, data_dir)
        run_step("migrating the database", [python, "-c", MIGRATE], env, workdir)
        run_step("creating the storage buckets", [python, "-c", BUCKETS], env, workdir)
        run_step("seeding the demo data", [python, "-m", "app.cli", "seed"], env, workdir)
        run_step(
            "adding the showcase export", [python, "-c", SHOWCASE, str(SHOWCASE_FILE)], env, workdir
        )
        run_step(
            "adding the showcase runs",
            [python, "-c", SHOWCASE_RUNS, str(SHOWCASE_RUNS_FILE)],
            env,
            workdir,
        )

        api_port, web_port = free_port(), free_port()
        api_base = f"http://127.0.0.1:{api_port}/api"
        uvicorn = [
            python,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(api_port),
        ]
        web_env = {
            **{
                key: value
                for key, value in os.environ.items()
                if key in {"PATH", "HOME", "LANG", "TMPDIR"}
            },
            "VITE_DEMO_RECORD": "true",
            "VITE_API_PROXY_TARGET": f"http://127.0.0.1:{api_port}",
        }
        vite = ["npx", "vite", "--host", "127.0.0.1", "--port", str(web_port), "--strictPort"]
        with (
            background(uvicorn, env, workdir, workdir / "api.log") as api_process,
            background(vite, web_env, FRONTEND, workdir / "web.log") as web_process,
        ):
            log("starting the API and the frontend")
            wait_http(f"http://127.0.0.1:{api_port}/health", 90, api_process)
            web = f"http://127.0.0.1:{web_port}"
            wait_http(web, 90, web_process)

            api = Api(api_base, password)
            projects = api.items("/v1/projects", limit=100)
            if not projects:
                raise SystemExit("the seed made no project")
            project_id = str(projects[0]["id"])

            log("visiting the pages")
            recording = asyncio.run(record(web, api, project_id, chrome_bin, args.headful, workdir))

        recording = anonymize(
            recording,
            [
                (str(data_dir), "/data"),
                (os.path.realpath(data_dir), "/data"),
                (str(workdir), "/workspace"),
                (os.path.realpath(workdir), "/workspace"),
                (service_env["S3_ENDPOINT"], "http://minio:9000"),
            ],
        )
        check(
            recording,
            [
                password,
                env["SECRET_KEY"],
                env["MINIO_ROOT_PASSWORD"],
                str(data_dir),
                str(workdir),
                str(Path.home()),
            ],
        )
        ordered = {key: recording[key] for key in sorted(recording)}
        args.out.write_text(
            json.dumps(ordered, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
        )
        log(
            f"wrote {len(ordered)} responses to {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
