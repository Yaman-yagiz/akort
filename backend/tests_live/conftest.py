"""Canli yigina karsi uctan uca testler.

Neden ayri dizin: `tests/conftest.py` her oturumda testcontainers ile
sifir bir yigin kurar ve ayarlari ona yonlendirir. Buradaki testler ise
CALISAN kuruluma (API + host worker'lar + gercek egitim) HTTP ile konusur;
gercek egitim, gercek indirme ve gercek disa aktarma yapar.

Calistirma:
    make test-live                       # tum canli testler
    cd backend && .venv/bin/python -m pytest tests_live -k datasets -q

Ortam:
    AKORT_API_URL   (varsayilan http://localhost:8000/api)
    AKORT_ADMIN     (eposta:parola; verilmezse depo kokundeki .env'in
                       SEED_ADMIN_EMAIL / SEED_ADMIN_PASSWORD'u, o da yoksa
                       admin@example.com:akort123!.)
    AKORT_RESEARCHER, AKORT_VIEWER, AKORT_CONTRIBUTOR (ayni bicim)

Demo hesaplari kapali kurulumda (`.env`'de SEED_DEMO_USERS=false: nvidia,
spark) arastirmaci ve izleyici verilmezse oturum basinda yonetici
`qa-live-researcher@` / `qa-live-viewer@` hesaplarini acar ya da yeniden
etkinlestirir. Katkici (`qa-live-contributor@`, projeyi acmayan arastirmaci)
demo hesaplarinda karsiligi olmadigi icin her kurulumda boyle acilir. Parola
her oturumda rastgele uretilir, hicbir yere yazilmaz; oturum sonunda hesaplar
pasife alinir.

Yigina ulasilamazsa tum testler ATLANIR (hata vermez).

Ayni yigina karsi AYNI ANDA iki oturum kosulmaz: QA hesaplarinin parolasi
her oturumda yenilenir (yenileme hesabin acik oturumlarini kapatir), oturum
sonunda hesaplar pasife alinir ve oturum sonu temizligi o oturumda acilan
butun "QA ..." projelerini arsivler. Ikinci oturum bir kilitle hemen durur.

Kurallar (testleri yazan herkes icin):
- Her test kendi projesini `qa_project` ile acar; baskasinin verisine dokunmaz.
- Olusturdugu checkpoint'leri test sonunda siler (`cleanup_checkpoints`).
- Hugging Face Hub'a YAYIN yapmaz: `huggingface-hub` hedefli export yalnizca
  engelli (hazir olmayan) bir versiyonla denenir.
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
# Tohum katalogunda olmayan, testlerin katalogda aradigi kucuk modeller. Mac'te
# katalogda sonradan eklenmis olarak duruyordu; temiz kurulumda (Arch, Spark)
# egitim testlerinin 46'si "katalogda yok" diye atlaniyordu.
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
    """TLS acik kurulumda testler platformun kendi CA'sina guvenir.

    Ag icine acik kurulum (`AKORT_TLS=1`, DGX Spark) S3 vekilini ve arayuzu
    kurum ici CA ile imzalar; platformun verdigi imzali yukleme/indirme
    adresleri `https://<sunucu>:9443`'tur. Canli (2026-10-14, Spark): 20'den
    fazla test `CERTIFICATE_VERIFY_FAILED` ile dustu. Ofisteki bir istemci gibi
    CA genel otoritelerle birlestirilir. httpx `SSL_CERT_FILE`'i, boto3
    `AWS_CA_BUNDLE`'i, requests `REQUESTS_CA_BUNDLE`'i okur; elle verilmis bir
    `SSL_CERT_FILE`'a dokunulmaz.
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
    """Yerel Docker'da imaj var mi (testler imaj cekmez)."""
    if shutil.which("docker") is None:
        return False
    command = ["docker", "image", "inspect", name]
    return subprocess.run(command, capture_output=True, check=False).returncode == 0  # noqa: S603


def job_hf_cache_mount() -> str:
    """Is konteynerlerinin HF onbellegi: volume adi ya da (host dizini kipinde) yol.

    Platformdan bagimsiz hesaplar (Mac'te host egitim ortami) NVIDIA kurulumunda
    ayni model dosyalarini bu onbellekten, egitim imajinda, agsiz okur.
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
    """Ayni yigina karsi tek oturum (bkz. modul notu)."""
    digest = hashlib.sha1(API_URL.encode(), usedforsecurity=False).hexdigest()[:8]
    handle = (Path(tempfile.gettempdir()) / f"akort-tests-live-{digest}.lock").open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        pytest.exit(
            f"{API_URL} icin baska bir canli test oturumu kosuyor. Ayni anda kosmayin: "
            "QA hesaplari ve oturum sonu temizligi cakisir.",
            returncode=3,
        )
    _SESSION_LOCK.append(handle)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _reachable():
        return
    skip = pytest.mark.skip(reason=f"canli yigin yok: {API_URL}")
    for item in items:
        item.add_marker(skip)


def _error_code(response: httpx.Response) -> str | None:
    try:
        body = response.json()
    except ValueError:
        return None
    return body.get("code") if isinstance(body, dict) else None


# Canli testlerin cagirdigi uclar: (yontem, somut yol) -> yanit kodlari.
LIVE_HITS: dict[tuple[str, str], set[int]] = {}


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Uc kapsama kayitlari (AKORT_API_HITS) oturum sonunda dosyaya yazilir."""
    if not os.environ.get("AKORT_API_HITS", "").strip() or not LIVE_HITS:
        return
    from tests import api_hits

    api_hits.HITS.clear()
    api_hits.HITS.update(LIVE_HITS)
    api_hits.write("live")


class Api:
    """Ince HTTP istemcisi: yollar `/v1/...` bicimindedir."""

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
                f"{self.email} ile giris reddedildi (401). Parola degistiyse hesabi "
                "AKORT_ADMIN / AKORT_RESEARCHER / AKORT_VIEWER='eposta:parola' ile verin."
            )
        response.raise_for_status()
        body = response.json()
        if body.get("mfa_required"):
            raise RuntimeError(
                f"{self.email} hesabinda iki adimli dogrulama acik (ya da zorunlu); canli testler "
                "MFA'siz bir hesapla calisir. AKORT_ADMIN/AKORT_RESEARCHER ile baska hesap "
                "verin ya da bu hesabin MFA'sini yonetici sifirlasin."
            )
        self.user = body["user"]
        self.client.headers["Authorization"] = f"Bearer {body['access_token']}"

    def _send(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """Erisim belirteci (ACCESS_TOKEN_TTL_MINUTES, varsayilan 30) dolduysa bir kez
        yeniden giris yapip istegi tekrarlar. Arch'ta 30 dakikalik RAG modulu ortasinda
        `token_expired` ile dusuyordu."""
        response = self.client.request(method, path, **kwargs)
        if response.status_code == 401 and _error_code(response) == "token_expired":
            self._login()
            response = self.client.request(method, path, **kwargs)
        # Uc kapsama olcumu (AKORT_API_HITS): somut yol; sablona rapor eslestirir.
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
    """Eksik test modellerini yonetici kataloga ekler (yalnizca meta veri; agirlik inmez)."""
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
    """Arastirmaci ve izleyici kimlikleri: ortamdan, demo hesaplardan ya da gecici QA."""
    found: dict[str, tuple[str, str]] = {}
    temporary: list[str] = []
    domain = admin.email.partition("@")[2] or "example.com"
    existing = {u["email"]: u for u in _pages(admin, "/v1/users")}
    for var, role, global_role in (
        ("AKORT_RESEARCHER", "researcher", "researcher"),
        ("AKORT_VIEWER", "viewer", "viewer"),
        # Projeyi acmayan arastirmaci: projeye katkici olarak eklenir. RBAC'ta projeyi
        # acan sahiptir (silme, arsiv dahil); "yetkisi yok" sinamalari bu hesapla yapilir.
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
    """Projeye katkici olarak eklenen arastirmaci (sahip degil): `add_member` ile ekleyin."""
    return Api(*qa_accounts["contributor"])


def add_member(owner: Api, project_id: str, member: Api, role: str = "contributor") -> None:
    """Uyeyi projeye bu rolle ekler (zaten uyeyse rolune dokunmaz)."""
    owner.ok(
        owner.post(
            f"/v1/projects/{project_id}/members", json={"email": member.email, "role": role}
        ),
        201,
    )


@pytest.fixture(scope="session")
def qa_project(researcher: Api) -> Callable[[str], dict[str, Any]]:
    """`qa_project("rag")` -> bu oturuma ozel, benzersiz adli bir proje."""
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
    """Egitim on kontrolunun gordugu donanim: backend (cuda/mps/...), bitsandbytes destegi.

    /v1/infrastructure dugumun backend'ini vermez; liste tohumdan kalan cevrimdisi
    `mock-node-0` ile de baslayabilir.
    """
    body = api.ok(
        api.post(
            "/v1/training/preflight",
            json={"project_id": project_id, "template_key": "tabular-classification", "config": {}},
        )
    )
    return dict(body.get("hardware") or {})


def skip_when_host_ram_short(error_code: str | None, message: str | None) -> None:
    """Bos host RAM'i isi kaldirmiyorsa platform bunu acikca soyler; test atlanir.

    Masaustu acik is istasyonunda (Arch: 15 GB, editor ve ajanlar acik) vLLM ya
    da egitim konteynerinin otomatik siniri kucuk kalir. Platform ya baslatmadan
    nedeniyle reddeder (`... host RAM ister`) ya da konteyner sinirda durur
    (`host_oom`, sinir yazili). Ikisi de dogru davranistir; basari yolu bu
    makinede sinanamaz ve bu, nedeniyle atlanir. Baska her hata dusurur.
    """
    text = message or ""
    if error_code == "host_oom" or "host RAM ister" in text:
        pytest.skip(f"host RAM yetersiz, platform acikca soyledi: {text[:240]}")


def wait_until(
    probe: Callable[[], Any], *, timeout: float, interval: float = 3.0, what: str = "kosul"
) -> Any:
    """`probe` dogru bir deger dondurene kadar bekler; son degeri dondurur."""
    deadline = time.monotonic() + timeout
    last: Any = None
    while time.monotonic() < deadline:
        last = probe()
        if last:
            return last
        time.sleep(interval)
    raise AssertionError(f"{what} {timeout:.0f} sn icinde gerceklesmedi; son deger: {last!r}")


def wait_job(api: Api, job_id: str, *, timeout: float = 1800) -> dict[str, Any]:
    """Egitim isi terminal duruma gelene kadar bekler (gercek egitim)."""

    def probe() -> dict[str, Any] | None:
        job = api.ok(api.get(f"/v1/training/jobs/{job_id}"))
        return job if job["status"] in TERMINAL else None

    return wait_until(probe, timeout=timeout, interval=5, what=f"is {job_id}")


@pytest.fixture
def cleanup_checkpoints(admin: Api) -> Iterator[list[str]]:
    """Teste kosu kimliklerini ekleyin; test bitince checkpoint'leri silinir.

    Docker diski sinirlidir ve disk esigi asilinca yeni isler kuyruga
    alinmaz: testler kendi urettiklerini temizlemeli.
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


# --- Oturum sonu temizligi -------------------------------------------------------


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
    """Bir QA projesinin disk tutan ciktilarini platform uclariyla temizler.

    Sira onemli: export'lar silinir; model versiyonlari arsivlenir (canli
    versiyonun agirligi silinemez); checkpoint'ler, korumasi kaldirilip en
    iyi olanlar dahil ACIK onayla (`allow_best`) silinir; proje arsivlenir.
    Veri setleri kucuktur ve egitim kayitlarina bagli olabilir; dokunulmaz.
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
    """Oturumda acilan "QA ..." projelerini sonunda temizler.

    Her tam kosu ~2.5 GB birakiyordu (export'lar, versiyona bagli ve en iyi
    checkpoint'ler); disk esigi asilinca sonraki kosular 507 aliyordu.
    `AKORT_QA_KEEP=1` ile atlanir (hata ayiklarken veriyi incelemek icin).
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
