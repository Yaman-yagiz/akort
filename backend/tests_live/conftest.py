"""End-to-end tests against the live stack.

Why a separate directory: `tests/conftest.py` builds a fresh stack with
testcontainers in every session and points the settings at it. The tests here
instead talk over HTTP to the RUNNING install (API + host workers + real
training); they do real training, real downloads and real exports.

Running:
    make test-live                       # all live tests
    cd backend && .venv/bin/python -m pytest tests_live -k datasets -q

Environment:
    AKORT_API_URL   (default http://localhost:8000/api)
    AKORT_ADMIN     (email:password; if not given, SEED_ADMIN_EMAIL /
                       SEED_ADMIN_PASSWORD from the .env at the repo root, and
                       failing that admin@example.com:akort123!.)
    AKORT_RESEARCHER, AKORT_VIEWER, AKORT_CONTRIBUTOR (same format)

On an install with the demo accounts off (`SEED_DEMO_USERS=false` in `.env`: nvidia,
spark), if no researcher and viewer are given, the admin creates or re-enables the
`qa-live-researcher@` / `qa-live-viewer@` accounts at session start. The contributor
(`qa-live-contributor@`, a researcher who did not create the project) has no
counterpart among the demo accounts, so it is created this way on every install. The
password is generated randomly every session and written nowhere; the accounts are
deactivated at session end.

If the stack cannot be reached, all tests are SKIPPED (no error).

Two sessions are NOT run AT THE SAME TIME against the same stack: the QA accounts'
password is renewed every session (renewal closes the account's open sessions), the
accounts are deactivated at session end, and the end-of-session cleanup archives
every "QA ..." project created in that session. A second session stops at once on a lock.

Rules (for everyone writing tests):
- Each test creates its own project with `qa_project`; it does not touch others' data.
- It deletes the checkpoints it created at the end of the test (`cleanup_checkpoints`).
- It does NOT PUBLISH to the Hugging Face Hub: an export targeting `huggingface-hub` is
  only tried with a blocked (not ready) version.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import secrets
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

API_URL = os.environ.get("AKORT_API_URL", "http://localhost:8000/api").rstrip("/")
TERMINAL = {"completed", "failed", "cancelled", "orphaned"}
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
# Small models the tests look up in the catalog that are not in the seed catalog. On
# the Mac they were in the catalog as later additions; on a clean install (Arch, Spark)
# 46 of the training tests were skipped as "not in catalog".
CATALOG_TEST_MODELS = ("sentence-transformers/all-MiniLM-L6-v2",)
DEMO_DEFAULTS = {
    "AKORT_RESEARCHER": "researcher@example.com:researcher12345",
    "AKORT_VIEWER": "viewer@example.com:viewer12345",
}


def _credentials(var: str, default: str) -> tuple[str, str]:
    email, _, password = os.environ.get(var, default).partition(":")
    return email, password


def _dotenv() -> dict[str, str]:
    if not ENV_FILE.is_file():
        return {}
    values: dict[str, str] = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and not key.lstrip().startswith("#"):
            values[key.strip()] = value.strip().strip("'\"")
    return values


def compose_container(service: str) -> str:
    """Container name of a compose service in the install under test.

    It follows the install's project name (`COMPOSE_PROJECT_NAME` in `.env`, default
    `akort`). A fixed `akort-postgres-1` broke every database check against a second
    install on the same machine (`<project>-postgres-1`).
    """
    project = _dotenv().get("COMPOSE_PROJECT_NAME") or "akort"
    return f"{project}-{service}-1"


def _admin_credentials() -> tuple[str, str]:
    if "AKORT_ADMIN" in os.environ:
        return _credentials("AKORT_ADMIN", "")
    env = _dotenv()
    if env.get("SEED_ADMIN_PASSWORD"):
        return env.get("SEED_ADMIN_EMAIL") or "admin@example.com", env["SEED_ADMIN_PASSWORD"]
    return "admin@example.com", "akort123!."


PLATFORM_CA = Path(__file__).resolve().parents[2] / "volumes" / "tls" / "ca" / "ca.crt"


def _trust_platform_ca() -> None:
    """On an install with TLS on, the tests trust the platform's own CA.

    An install open to the network (`AKORT_TLS=1`, DGX Spark) signs the S3 proxy and
    the UI with an in-house CA; the signed upload/download URLs the platform
    hands out are `https://<server>:9443`. Live (2026-10-14, Spark): more than 20
    tests failed with `CERTIFICATE_VERIFY_FAILED`. Like an office client, the
    CA is merged with the public authorities. httpx reads `SSL_CERT_FILE`, boto3
    `AWS_CA_BUNDLE`, requests `REQUESTS_CA_BUNDLE`; an `SSL_CERT_FILE` set by hand
    is left alone.
    """
    if os.environ.get("SSL_CERT_FILE") or not PLATFORM_CA.is_file():
        return
    if _dotenv().get("AKORT_TLS", "0") != "1":
        return
    import certifi

    bundle = Path(tempfile.gettempdir()) / f"akort-live-ca-{os.getuid()}.pem"
    bundle.write_text(
        Path(certifi.where()).read_text(encoding="utf-8")
        + "\n"
        + PLATFORM_CA.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    for name in ("SSL_CERT_FILE", "AWS_CA_BUNDLE", "REQUESTS_CA_BUNDLE"):
        os.environ.setdefault(name, str(bundle))


_trust_platform_ca()


def _demo_users_seeded() -> bool:
    return _dotenv().get("SEED_DEMO_USERS", "true").lower() == "true"


def docker_image_exists(name: str) -> bool:
    """Whether the image exists in local Docker (the tests do not pull images)."""
    if shutil.which("docker") is None:
        return False
    command = ["docker", "image", "inspect", name]
    return subprocess.run(command, capture_output=True, check=False).returncode == 0  # noqa: S603


def job_hf_cache_mount() -> str:
    """HF cache of the job containers: the volume name or (in host-directory mode) the path.

    Platform-independent accounts (the host training environment on the Mac) read the
    same model files from this cache on the NVIDIA install, inside the training image,
    without network.
    """
    data_dir = _dotenv().get("AKORT_DATA_DIR")
    return os.environ.get("AKORT_HF_CACHE_VOLUME") or (
        f"{data_dir}/hf-cache" if data_dir else "akort_hf-cache"
    )


def _reachable() -> bool:
    try:
        return httpx.get(f"{API_URL}/v1/auth/oidc/config", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


_SESSION_LOCK: list[Any] = []


def pytest_sessionstart(session: pytest.Session) -> None:
    """A single session against the same stack (see the module note)."""
    digest = hashlib.sha1(API_URL.encode(), usedforsecurity=False).hexdigest()[:8]
    handle = (Path(tempfile.gettempdir()) / f"akort-tests-live-{digest}.lock").open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        pytest.exit(
            f"Another live test session is running against {API_URL}. Do not run them at "
            "the same time: the QA accounts and the end-of-session cleanup collide.",
            returncode=3,
        )
    _SESSION_LOCK.append(handle)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _reachable():
        return
    skip = pytest.mark.skip(reason=f"no live stack: {API_URL}")
    for item in items:
        item.add_marker(skip)


def _error_code(response: httpx.Response) -> str | None:
    try:
        body = response.json()
    except ValueError:
        return None
    return body.get("code") if isinstance(body, dict) else None


# Endpoints the live tests call: (method, concrete path) -> response codes.
LIVE_HITS: dict[tuple[str, str], set[int]] = {}


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Endpoint coverage records (AKORT_API_HITS) are written to a file at session end."""
    if not os.environ.get("AKORT_API_HITS", "").strip() or not LIVE_HITS:
        return
    from tests import api_hits

    api_hits.HITS.clear()
    api_hits.HITS.update(LIVE_HITS)
    api_hits.write("live")


class Api:
    """Thin HTTP client: paths have the form `/v1/...`."""

    def __init__(self, email: str, password: str) -> None:
        self.email = email
        self.password = password
        self.client = httpx.Client(base_url=API_URL, timeout=120)
        self._login()

    def _login(self) -> None:
        response = self.client.post(
            "/v1/auth/login", json={"email": self.email, "password": self.password}
        )
        if response.status_code == 401:
            raise RuntimeError(
                f"Login refused for {self.email} (401). If the password changed, pass the account "
                "with AKORT_ADMIN / AKORT_RESEARCHER / AKORT_VIEWER='email:password'."
            )
        response.raise_for_status()
        body = response.json()
        if body.get("mfa_required"):
            raise RuntimeError(
                f"Two-step verification is on (or required) for {self.email}; the live tests run "
                "with an account without MFA. Pass another account with "
                "AKORT_ADMIN/AKORT_RESEARCHER or have an admin reset this account's MFA."
            )
        self.user = body["user"]
        self.client.headers["Authorization"] = f"Bearer {body['access_token']}"

    def _send(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """If the access token (ACCESS_TOKEN_TTL_MINUTES, default 30) has expired, log in
        again once and repeat the request. On Arch the 30-minute RAG module failed midway
        with `token_expired`."""
        response = self.client.request(method, path, **kwargs)
        if response.status_code == 401 and _error_code(response) == "token_expired":
            self._login()
            response = self.client.request(method, path, **kwargs)
        # Endpoint coverage (AKORT_API_HITS): concrete path; the report maps it to its template.
        LIVE_HITS.setdefault((method, f"/api{path.split('?', 1)[0]}"), set()).add(
            response.status_code
        )
        return response

    def get(self, path: str, **kwargs: Any) -> httpx.Response:
        return self._send("GET", path, **kwargs)

    def post(self, path: str, json: Any = None, **kwargs: Any) -> httpx.Response:
        return self._send("POST", path, json=json, **kwargs)

    def put(self, path: str, json: Any = None, **kwargs: Any) -> httpx.Response:
        return self._send("PUT", path, json=json, **kwargs)

    def patch(self, path: str, json: Any = None, **kwargs: Any) -> httpx.Response:
        return self._send("PATCH", path, json=json, **kwargs)

    def delete(self, path: str, json: Any = None, **kwargs: Any) -> httpx.Response:
        return self._send("DELETE", path, json=json, **kwargs)

    def ok(self, response: httpx.Response, status: int | tuple[int, ...] = (200, 201, 202)) -> Any:
        expected = (status,) if isinstance(status, int) else status
        assert response.status_code in expected, (
            f"{response.request.method} {response.request.url} -> "
            f"{response.status_code}: {response.text[:800]}"
        )
        return response.json() if response.content else None


@pytest.fixture(scope="session")
def admin() -> Api:
    return Api(*_admin_credentials())


@pytest.fixture(scope="session", autouse=True)
def _catalog_has_test_models() -> None:
    """The admin adds missing test models to the catalog (metadata only; no weights download)."""
    if not _reachable():
        return
    admin = Api(*_admin_credentials())
    present = {row["hf_id"] for row in _pages(admin, "/v1/base-models")}
    for repo_id in CATALOG_TEST_MODELS:
        if repo_id not in present:
            admin.ok(
                admin.post(
                    "/v1/base-models",
                    json={
                        "repo_id": repo_id,
                        "notes": "Canli testlerin kucuk modeli (tests_live).",
                    },
                ),
                201,
            )


@pytest.fixture(scope="session")
def qa_accounts(admin: Api) -> Iterator[dict[str, tuple[str, str]]]:
    """Researcher and viewer identities: from the environment, the demo accounts or temporary QA."""
    found: dict[str, tuple[str, str]] = {}
    temporary: list[str] = []
    domain = admin.email.partition("@")[2] or "example.com"
    existing = {u["email"]: u for u in _pages(admin, "/v1/users")}
    for var, role, global_role in (
        ("AKORT_RESEARCHER", "researcher", "researcher"),
        ("AKORT_VIEWER", "viewer", "viewer"),
        # A researcher who did not create the project: added to it as a contributor. In RBAC the
        # creator is the owner (delete and archive included); "not allowed" checks use this account.
        ("AKORT_CONTRIBUTOR", "contributor", "researcher"),
    ):
        if var in os.environ or (var in DEMO_DEFAULTS and _demo_users_seeded()):
            found[role] = _credentials(var, DEMO_DEFAULTS.get(var, ""))
            continue
        email = f"qa-live-{role}@{domain}"
        password = secrets.token_urlsafe(24)
        if email in existing:
            user = admin.ok(
                admin.patch(
                    f"/v1/users/{existing[email]['id']}",
                    json={"password": password, "is_active": True, "roles": [global_role]},
                )
            )
        else:
            user = admin.ok(
                admin.post(
                    "/v1/users",
                    json={
                        "email": email,
                        "password": password,
                        "display_name": f"QA canli {role}",
                        "roles": [global_role],
                    },
                ),
                201,
            )
        temporary.append(user["id"])
        found[role] = (email, password)
    yield found
    for user_id in temporary:
        admin.patch(f"/v1/users/{user_id}", json={"is_active": False})


@pytest.fixture(scope="session")
def researcher(qa_accounts: dict[str, tuple[str, str]]) -> Api:
    return Api(*qa_accounts["researcher"])


@pytest.fixture(scope="session")
def viewer(qa_accounts: dict[str, tuple[str, str]]) -> Api:
    return Api(*qa_accounts["viewer"])


@pytest.fixture(scope="session")
def contributor(qa_accounts: dict[str, tuple[str, str]]) -> Api:
    """A researcher added to the project as a contributor (not owner): add with `add_member`."""
    return Api(*qa_accounts["contributor"])


def add_member(owner: Api, project_id: str, member: Api, role: str = "contributor") -> None:
    """Adds the member to the project with this role (an existing member keeps their role)."""
    owner.ok(
        owner.post(
            f"/v1/projects/{project_id}/members", json={"email": member.email, "role": role}
        ),
        201,
    )


@pytest.fixture(scope="session")
def qa_project(researcher: Api) -> Callable[[str], dict[str, Any]]:
    """`qa_project("rag")` -> a uniquely named project private to this session."""
    created: dict[str, dict[str, Any]] = {}

    def make(area: str, domain: str = "general") -> dict[str, Any]:
        if area not in created:
            suffix = uuid.uuid4().hex[:6]
            created[area] = researcher.ok(
                researcher.post(
                    "/v1/projects",
                    json={
                        "name": f"QA live {area} {suffix}",
                        "description": f"Canli uctan uca test ({area}).",
                        "domain": domain,
                    },
                ),
                201,
            )
        return created[area]

    return make


def node_hardware(api: Api, project_id: str) -> dict[str, Any]:
    """Hardware seen by the training pre-check: backend (cuda/mps/...), bitsandbytes support.

    /v1/infrastructure does not return the node's backend; the list may also start with
    the offline `mock-node-0` left over from the seed.
    """
    body = api.ok(
        api.post(
            "/v1/training/preflight",
            json={"project_id": project_id, "template_key": "tabular-classification", "config": {}},
        )
    )
    return dict(body.get("hardware") or {})


def skip_when_host_ram_short(error_code: str | None, message: str | None) -> None:
    """If free host RAM cannot carry the job, the platform says so plainly; the test is skipped.

    On a workstation with a desktop session open (Arch: 15 GB, editor and agents open) the
    automatic limit of the vLLM or training container stays small. The platform either
    refuses with a reason before starting (`... MB host RAM; free memory`) or the container stops
    at the limit (`host_oom`, limit written). Both are correct behaviour; the success path
    cannot be tested on this machine, so it is skipped with the reason. Any other error fails.
    """
    text = message or ""
    if error_code == "host_oom" or "MB host RAM; free memory" in text:
        pytest.skip(f"not enough host RAM, the platform said so: {text[:240]}")


def wait_until(
    probe: Callable[[], Any], *, timeout: float, interval: float = 3.0, what: str = "condition"
) -> Any:
    """Waits until `probe` returns a truthy value; returns the last value."""
    deadline = time.monotonic() + timeout
    last: Any = None
    while time.monotonic() < deadline:
        last = probe()
        if last:
            return last
        time.sleep(interval)
    raise AssertionError(f"{what} did not happen within {timeout:.0f} s; last value: {last!r}")


def wait_job(api: Api, job_id: str, *, timeout: float = 1800) -> dict[str, Any]:
    """Waits until the training job reaches a terminal state (real training)."""

    def probe() -> dict[str, Any] | None:
        job = api.ok(api.get(f"/v1/training/jobs/{job_id}"))
        return job if job["status"] in TERMINAL else None

    return wait_until(probe, timeout=timeout, interval=5, what=f"job {job_id}")


@pytest.fixture
def cleanup_checkpoints(admin: Api) -> Iterator[list[str]]:
    """Add run ids to the test; their checkpoints are deleted when the test ends.

    The Docker disk is limited and once the disk threshold is crossed new jobs are not
    queued: tests must clean up what they produce.
    """
    run_ids: list[str] = []
    yield run_ids
    for run_id in run_ids:
        response = admin.get(f"/v1/runs/{run_id}/checkpoints")
        if response.status_code != 200:
            continue
        body = response.json()
        items = body["items"] if isinstance(body, dict) else body
        for checkpoint in items:
            if checkpoint.get("deleted_at") or checkpoint.get("is_protected"):
                continue
            admin.post(
                f"/v1/checkpoints/{checkpoint['id']}/delete",
                json={
                    "confirm_name": f"step-{checkpoint['step']}",
                    "reason": "canli test temizligi",
                },
            )


# --- End-of-session cleanup -------------------------------------------------------


def _items(response: httpx.Response) -> list[dict[str, Any]]:
    if response.status_code != 200:
        return []
    body = response.json()
    return list(body["items"] if isinstance(body, dict) else body)


def _pages(api: Api, path: str, **params: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = _items(api.get(path, params={**params, "limit": 200, "offset": offset}))
        out += page
        if len(page) < 200:
            return out
        offset += 200


def purge_qa_project(admin: Api, project: dict[str, Any]) -> dict[str, int]:
    """Cleans up the disk-holding outputs of a QA project through the platform endpoints.

    Order matters: exports are deleted; model versions are archived (the weights of a
    live version cannot be deleted); checkpoints are deleted after their protection is
    removed, the best ones included, with EXPLICIT consent (`allow_best`); the project is
    archived. Datasets are small and may be tied to training records; they are left alone.
    """
    pid = project["id"]
    done = {"exports": 0, "versions": 0, "checkpoints": 0}
    for export in _pages(admin, "/v1/exports", project_id=pid):
        if export.get("status") in {"queued", "preparing", "running"}:
            continue
        response = admin.post(
            f"/v1/exports/{export['id']}/delete",
            json={"confirm_name": f"{export['target']}-{export['id'][:8]}", "reason": "QA"},
        )
        done["exports"] += int(response.status_code == 200)
    for model in _pages(admin, "/v1/models", project_id=pid):
        for version in _items(admin.get(f"/v1/models/{model['id']}/versions")):
            if version.get("archived_at") or version.get("status") == "archived":
                continue
            response = admin.post(
                f"/v1/model-versions/{version['id']}/archive",
                json={"confirm_name": f"{model['name']} v{version['version_no']}"},
            )
            done["versions"] += int(response.status_code == 200)
    for run in _pages(admin, "/v1/runs", project_id=pid):
        for checkpoint in _items(admin.get(f"/v1/runs/{run['id']}/checkpoints")):
            if checkpoint.get("deleted_at"):
                continue
            if checkpoint.get("is_protected"):
                admin.post(f"/v1/checkpoints/{checkpoint['id']}/protect", params={"protect": False})
            response = admin.post(
                f"/v1/checkpoints/{checkpoint['id']}/delete",
                params={"allow_best": "true"},
                json={"confirm_name": f"step-{checkpoint['step']}", "reason": "QA"},
            )
            done["checkpoints"] += int(response.status_code == 200)
    admin.post(
        f"/v1/projects/{pid}/archive", json={"confirm_name": project["name"], "reason": "QA"}
    )
    return done


@pytest.fixture(scope="session", autouse=True)
def _purge_session_projects() -> Iterator[None]:
    """Cleans up the "QA ..." projects created in the session at its end.

    Every full run left ~2.5 GB behind (exports, version-bound and best
    checkpoints); once the disk threshold was crossed, later runs got 507.
    Skipped with `AKORT_QA_KEEP=1` (to inspect the data while debugging).
    """
    started = time.time()
    yield
    if os.environ.get("AKORT_QA_KEEP") == "1" or not _reachable():
        return
    from datetime import datetime

    admin = Api(*_admin_credentials())
    for project in _pages(admin, "/v1/projects", include_archived="true"):
        created = datetime.fromisoformat(str(project.get("created_at")).replace("Z", "+00:00"))
        if project["name"].startswith("QA ") and created.timestamp() >= started - 5:
            purge_qa_project(admin, project)
