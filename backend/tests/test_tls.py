"""In-office TLS: the certificate script (scripts/make_certs.sh) and the nginx configuration.

Certificates are generated in a temporary directory (AKORT_TLS_DIR); the repo's
volumes/tls is not touched. The nginx configuration is checked with `nginx -t` in the
official image in two modes (HTTP, HTTPS); if the image is not available locally,
those tests are skipped.
"""

from __future__ import annotations

import datetime as dt
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MAKE_CERTS = REPO / "scripts" / "make_certs.sh"
NGINX = REPO / "infra" / "nginx"
NGINX_IMAGE = "nginx:1.30-alpine"

needs_openssl = pytest.mark.skipif(shutil.which("openssl") is None, reason="no openssl")


def _certs(tls_dir: Path, *args: str, host: str = "akort.ofis") -> subprocess.CompletedProcess[str]:
    env_file = tls_dir.parent / "cert.env"
    env_file.write_text(f"AKORT_PUBLIC_HOST={host}\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("AKORT_")}
    env.update({"AKORT_ENV_FILE": str(env_file), "AKORT_TLS_DIR": str(tls_dir)})
    return subprocess.run(
        ["bash", str(MAKE_CERTS), *args],  # noqa: S607
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=60,
    )


def _openssl(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["openssl", *args],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


# --- make_certs.sh ---------------------------------------------------------------


@needs_openssl
def test_make_certs_creates_a_constrained_ca_and_a_verified_server_certificate(
    tmp_path: Path,
) -> None:
    tls = tmp_path / "tls"
    result = _certs(tls)
    assert result.returncode == 0, result.stderr

    ca, server, key = (
        tls / "ca" / "ca.crt",
        tls / "server" / "server.crt",
        tls / "server" / "server.key",
    )
    assert _openssl("verify", "-CAfile", str(ca), str(server)).returncode == 0
    text = _openssl("x509", "-in", str(server), "-noout", "-text").stdout
    for name in ("DNS:akort.ofis", "DNS:localhost", "IP Address:127.0.0.1"):
        assert name in text, name
    assert "TLS Web Server Authentication" in text
    ca_text = _openssl("x509", "-in", str(ca), "-noout", "-text").stdout
    assert "Name Constraints: critical" in ca_text and "DNS:akort.ofis" in ca_text

    # Keys are for the owner only; the CA key is not in the directory mounted into nginx.
    assert (key.stat().st_mode & 0o077) == 0
    assert ((tls / "ca" / "ca.key").stat().st_mode & 0o077) == 0
    assert (tls / "ca").stat().st_mode & 0o077 == 0
    assert sorted(p.name for p in (tls / "server").iterdir()) == ["server.crt", "server.key"]
    # The lifetime the team's browser accepts (private CA: at most 825 days).
    end = _openssl("x509", "-in", str(server), "-noout", "-enddate").stdout.strip().split("=", 1)[1]
    expires = dt.datetime.strptime(end, "%b %d %H:%M:%S %Y %Z").replace(tzinfo=dt.UTC)
    assert (expires - dt.datetime.now(dt.UTC)).days <= 825


@needs_openssl
def test_the_ca_cannot_vouch_for_any_other_site(tmp_path: Path) -> None:
    """Even if the CA key is stolen, no certificate valid for another site can be
    issued in the team's browser (nameConstraints)."""
    tls = tmp_path / "tls"
    assert _certs(tls).returncode == 0
    ca_key, ca_crt = tls / "ca" / "ca.key", tls / "ca" / "ca.crt"
    ext = tmp_path / "evil.ext"
    ext.write_text(
        "basicConstraints=CA:FALSE\nextendedKeyUsage=serverAuth\nsubjectAltName=DNS:mail.google.com\n",
        encoding="utf-8",
    )
    key, csr, crt = tmp_path / "evil.key", tmp_path / "evil.csr", tmp_path / "evil.crt"
    assert (
        _openssl("ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", str(key)).returncode
        == 0
    )
    assert (
        _openssl(
            "req", "-new", "-key", str(key), "-subj", "/CN=mail.google.com", "-out", str(csr)
        ).returncode
        == 0
    )
    signed = _openssl(
        "x509",
        "-req",
        "-in",
        str(csr),
        "-CA",
        str(ca_crt),
        "-CAkey",
        str(ca_key),
        "-set_serial",
        "7",
        "-days",
        "30",
        "-extfile",
        str(ext),
        "-out",
        str(crt),
    )
    assert signed.returncode == 0, signed.stderr
    verified = _openssl("verify", "-CAfile", str(ca_crt), str(crt))
    assert verified.returncode != 0
    assert "subtree" in (verified.stdout + verified.stderr).lower()


@needs_openssl
def test_make_certs_is_idempotent_and_keeps_extra_names(tmp_path: Path) -> None:
    tls = tmp_path / "tls"
    assert _certs(tls, "--host", "gpu.akort.ofis").returncode == 0
    first = (tls / "server" / "server.crt").read_bytes()
    again = _certs(tls)
    assert again.returncode == 0
    assert "is valid" in again.stdout
    assert (tls / "server" / "server.crt").read_bytes() == first

    # Renewal does not drop a name added with --host; the CA stays the same.
    ca = (tls / "ca" / "ca.crt").read_bytes()
    assert _certs(tls, "--renew").returncode == 0
    assert (tls / "server" / "server.crt").read_bytes() != first
    assert (tls / "ca" / "ca.crt").read_bytes() == ca
    text = _openssl("x509", "-in", str(tls / "server" / "server.crt"), "-noout", "-text").stdout
    assert "DNS:gpu.akort.ofis" in text


@needs_openssl
def test_a_name_outside_the_ca_constraints_asks_for_a_new_ca(tmp_path: Path) -> None:
    tls = tmp_path / "tls"
    assert _certs(tls).returncode == 0
    result = _certs(tls, "--host", "baska.example")
    assert result.returncode == 1
    assert "--new-ca" in result.stderr
    renewed = _certs(tls, "--host", "baska.example", "--new-ca")
    assert renewed.returncode == 0, renewed.stderr


@needs_openssl
def test_the_organisations_own_certificate_is_never_overwritten(tmp_path: Path) -> None:
    tls = tmp_path / "tls"
    server = tls / "server"
    server.mkdir(parents=True)
    made = _openssl(
        "req",
        "-x509",
        "-newkey",
        "ec",
        "-pkeyopt",
        "ec_paramgen_curve:P-256",
        "-nodes",
        "-keyout",
        str(server / "server.key"),
        "-out",
        str(server / "server.crt"),
        "-subj",
        "/CN=kurum.example",
        "-days",
        "10",
    )
    if made.returncode != 0:  # LibreSSL: no -pkeyopt
        _openssl(
            "ecparam",
            "-name",
            "prime256v1",
            "-genkey",
            "-noout",
            "-out",
            str(server / "server.key"),
        )
        made = _openssl(
            "req",
            "-x509",
            "-new",
            "-key",
            str(server / "server.key"),
            "-out",
            str(server / "server.crt"),
            "-subj",
            "/CN=kurum.example",
            "-days",
            "10",
        )
    assert made.returncode == 0, made.stderr
    before = (server / "server.crt").read_bytes()
    result = _certs(tls)
    assert result.returncode == 1
    assert "own certificate" in result.stderr
    assert (server / "server.crt").read_bytes() == before


# --- nginx -------------------------------------------------------------------------


def _template(name: str) -> str:
    return (NGINX / "templates" / "akort" / f"{name}.conf.template").read_text(encoding="utf-8")


def _locations(conf: str) -> dict[str, str]:
    return {
        match.group(1).strip(): match.group(2)
        for match in re.finditer(r"location\s+([^{]+)\{(.*?)\n\}", conf, re.S)
    }


def test_every_location_that_adds_a_header_repeats_the_security_headers() -> None:
    """In nginx a location that contains `add_header` does NOT INHERIT the top-level
    headers. /assets/ used to lose nosniff and X-Frame-Options."""
    app = _template("app")
    assert "include /etc/nginx/conf.d/akort/security-headers.conf;" in app.split("\nlocation")[0]
    for location, body in _locations(app).items():
        if "add_header" in body and location != "= /nginx-health":
            assert "security-headers.conf" in body, location


def test_the_api_docs_get_their_own_headers_and_nothing_else_does() -> None:
    """The docs pages have their own header set (`worker-src` for the ReDoc worker);
    the other headers stay the same as the app's set."""
    app = _template("app")
    docs = [loc for loc, body in _locations(app).items() if "docs-headers.conf" in body]
    assert docs == ["~ ^/api/(docs|redoc)$"], docs

    def base(name: str) -> list[str]:
        return [
            line
            for line in _template(name).splitlines()
            if line.startswith("add_header") and "Content-Security-Policy" not in line
        ]

    # The other headers stay the same (nosniff, X-Frame-Options, Referrer-Policy...).
    assert base("docs-headers") == base("security-headers")
    # Doc files are in the image (2026-10-17): no broad CSP left, only ReDoc's worker.
    csp = re.search(r'Content-Security-Policy "([^"]+)"', _template("docs-headers"))
    assert csp is not None
    assert "script-src 'self';" in csp.group(1)
    assert "cdn." not in csp.group(1) and "unsafe-inline' https" not in csp.group(1)
    mode = (REPO / "infra/nginx/entrypoint.d/30-akort-mode.sh").read_text(encoding="utf-8")
    assert "docs-headers.conf" in mode, "over HTTPS, HSTS must reach the docs pages too"


def test_the_content_security_policy_forbids_inline_and_foreign_scripts() -> None:
    headers = _template("security-headers")
    csp = re.search(r'Content-Security-Policy "([^"]+)"', headers)
    assert csp is not None
    directives = {}
    for part in csp.group(1).split(";"):
        name, _, value = part.strip().partition(" ")
        if name:
            directives[name] = value
    assert directives["script-src"] == "'self'"
    assert directives["connect-src"] == "'self'"
    assert directives["object-src"] == "'none'"
    assert directives["frame-ancestors"] == "'none'"
    assert directives["base-uri"] == "'none'"
    # Signed S3 URLs of the preview and the player.
    assert "${AKORT_S3_ORIGIN}" in directives["media-src"]
    index = (REPO / "frontend" / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", index), (
        "an inline script is caught by the CSP"
    )


def test_the_proxy_overwrites_client_supplied_address_headers() -> None:
    proxy = _template("api-proxy")
    assert "proxy_set_header X-Real-IP $remote_addr;" in proxy
    assert "proxy_set_header X-Forwarded-For $remote_addr;" in proxy
    assert "$proxy_add_x_forwarded_for" not in proxy


def test_the_s3_proxy_keeps_the_signed_host_header() -> None:
    """The signature of a signed URL covers the Host header: if it changes, MinIO returns 403."""
    tls = (NGINX / "tls" / "tls-servers.conf").read_text(encoding="utf-8")
    s3 = tls[tls.index("listen 9443") :]
    assert "proxy_set_header Host $http_host;" in s3
    assert "set $akort_minio http://minio:9000;" in s3
    assert "proxy_pass $akort_minio;" in s3
    assert "client_max_body_size 0;" in s3


def test_the_web_image_ships_the_templates_and_mode_scripts() -> None:
    dockerfile = (REPO / "frontend" / "Dockerfile").read_text(encoding="utf-8")
    assert "infra/nginx/templates/ /etc/nginx/templates/" in dockerfile
    assert "/docker-entrypoint.d/" in dockerfile
    assert "NGINX_ENVSUBST_FILTER=^AKORT_" in dockerfile
    # In TLS mode / redirects; the health check uses a separate endpoint.
    assert "http://127.0.0.1/nginx-health" in dockerfile
    for script in (NGINX / "entrypoint.d").iterdir():
        assert os.access(script, os.X_OK), script


def _nginx_image_available() -> bool:
    if shutil.which("docker") is None:
        return False
    result = subprocess.run(
        ["docker", "image", "inspect", NGINX_IMAGE],  # noqa: S607
        capture_output=True,
        check=False,
        timeout=30,
    )
    return result.returncode == 0


needs_nginx = pytest.mark.skipif(
    not _nginx_image_available(), reason=f"{NGINX_IMAGE} not present locally"
)


def _nginx(
    *env: str, cert_dir: Path | None = None, script: str = "nginx -t"
) -> subprocess.CompletedProcess[str]:
    mounts = [
        "-v",
        f"{NGINX / 'templates'}:/etc/nginx/templates:ro",
        "-v",
        f"{NGINX / 'tls' / 'tls-servers.conf'}:/etc/nginx/akort-tls/tls-servers.conf:ro",
        "-v",
        f"{NGINX / 'entrypoint.d' / '15-akort.envsh'}:/docker-entrypoint.d/15-akort.envsh:ro",
        "-v",
        f"{NGINX / 'entrypoint.d' / '30-akort-mode.sh'}:/docker-entrypoint.d/30-akort-mode.sh:ro",
    ]
    if cert_dir is not None:
        mounts += ["-v", f"{cert_dir}:/etc/nginx/tls:ro"]
    args = [
        "docker",
        "run",
        "--rm",
        "--add-host",
        "api:127.0.0.1",
        "--add-host",
        "minio:127.0.0.1",
        "-e",
        "NGINX_ENVSUBST_FILTER=^AKORT_",
    ]
    for item in env:
        args += ["-e", item]
    return subprocess.run(
        [*args, *mounts, NGINX_IMAGE, "sh", "-c", f"/docker-entrypoint.sh {script}"],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


@needs_nginx
def test_nginx_accepts_the_http_mode_and_puts_the_s3_origin_in_the_csp() -> None:
    result = _nginx(
        "S3_PUBLIC_ENDPOINT=http://gpu-1:9000/",
        script="nginx -t && cat /etc/nginx/conf.d/akort/security-headers.conf",
    )
    assert result.returncode == 0, result.stderr
    assert "img-src 'self' data: blob: http://gpu-1:9000;" in result.stdout
    assert "Strict-Transport-Security" not in result.stdout


@needs_nginx
@needs_openssl
def test_nginx_accepts_the_https_mode_with_a_generated_certificate(tmp_path: Path) -> None:
    tls = tmp_path / "tls"
    assert _certs(tls).returncode == 0
    # Root in the container reads the key; the test user's file is 600.
    result = _nginx(
        "AKORT_TLS=1",
        "AKORT_WEB_TLS_PORT=8443",
        "S3_PUBLIC_ENDPOINT=https://akort.ofis:9443",
        cert_dir=tls / "server",
        script=(
            "nginx -t && cat /etc/nginx/conf.d/akort/http-mode.conf "
            "/etc/nginx/conf.d/akort/security-headers.conf "
            "/etc/nginx/conf.d/akort/docs-headers.conf"
        ),
    )
    assert result.returncode == 0, result.stderr
    assert "return 301 https://$host:8443$request_uri;" in result.stdout
    assert result.stdout.count("Strict-Transport-Security $akort_hsts") == 2
    assert "https://akort.ofis:9443" in result.stdout


@needs_nginx
def test_nginx_refuses_https_without_a_certificate() -> None:
    result = _nginx("AKORT_TLS=1")
    assert result.returncode != 0
    assert "make certs" in result.stderr


def test_upstream_names_are_resolved_per_request() -> None:
    """A static `proxy_pass http://api:8000` resolved the name at startup: when the API was
    recreated and got a new IP, nginx went to the old address and returned 502."""
    default = (NGINX / "templates" / "default.conf.template").read_text(encoding="utf-8")
    assert re.search(r"^resolver 127\.0\.0\.11 ", default, re.M)
    sources = [
        _template("api-proxy"),
        _template("app"),
        (NGINX / "tls" / "tls-servers.conf").read_text(encoding="utf-8"),
    ]
    for text in sources:
        for target in re.findall(r"^\s*proxy_pass\s+([^;]+);", text, re.M):
            assert target.startswith("$"), f"static proxy target: {target}"
