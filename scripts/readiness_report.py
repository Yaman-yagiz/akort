#!/usr/bin/env python3
"""`/health/ready` yanitini okunur bir teshise cevirir (run.sh kullanir).

Kullanim:
    readiness_report.py <http_kodu> <govde> [.env yolu]             # rapor
    readiness_report.py --services <http_kodu> <govde> [.env yolu]  # loguna bakilacak servisler

Eskiden run.sh `curl -f` ile 503'un govdesini atiyor, "Son yanit: <bos>"
yaziyordu: API ayakta olup bir bagimliligin (or. MLflow) hazir olmadigini
soyledigi halde hangisi oldugu gorunmuyordu (GitHub #1). Burada uc durum
ayri soylenir: API'ye hic ulasilamadi, API yanit verdi ama bir bagimlilik
hazir degil, API beklenmeyen bir yanit verdi.

Yalnizca standart kutuphane: host'ta Python 3 disinda bir sey gerekmez.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

# Denetim adi -> (compose servisi, mesaj). Servis None ise loguna bakilacak
# bir konteyner yoktur (or. disaridaki bir MLflow sunucusu).
CHECKS: dict[str, tuple[str | None, str]] = {
    "database": (
        "postgres",
        "Cannot connect to PostgreSQL (postgres container, POSTGRES_* settings).",
    ),
    "redis": (
        "redis",
        "Cannot connect to Valkey (redis container; is REDIS_PASSWORD the same on both sides?).",
    ),
    "minio": ("minio", "Cannot connect to MinIO (minio container, MINIO_ROOT_* and S3_ENDPOINT)."),
    "mlflow": ("mlflow", "Cannot connect to MLflow."),
}
# Konteynerler MLflow'a compose agindaki bu porttan baglanir; MLFLOW_PORT
# yalnizca host'ta yayinlanan porttur.
MLFLOW_CONTAINER_PORT = 5000


def read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and not key.lstrip().startswith("#"):
            values[key.strip()] = value.strip().strip("'\"")
    return values


def parse_checks(body: str) -> dict[str, bool] | None:
    try:
        payload = json.loads(body)
    except ValueError:
        return None
    checks = payload.get("checks") if isinstance(payload, dict) else None
    if not isinstance(checks, dict):
        return None
    return {str(name): bool(value) for name, value in checks.items()}


def mlflow_hint(env: dict[str, str]) -> str | None:
    uri = env.get("MLFLOW_TRACKING_URI", "")
    if not uri:
        return None
    parts = urlsplit(uri)
    if parts.hostname == "mlflow" and parts.port not in (None, MLFLOW_CONTAINER_PORT):
        return (
            f"MLFLOW_TRACKING_URI={uri}: containers reach MLflow on port "
            f"{MLFLOW_CONTAINER_PORT}; MLFLOW_PORT is only the port published on the host. Fix: "
            f"MLFLOW_TRACKING_URI=http://mlflow:{MLFLOW_CONTAINER_PORT}"
        )
    return f"Is MLFLOW_TRACKING_URI={uri} correct, and is the server up?"


def report(code: str, body: str, env: dict[str, str]) -> list[str]:
    status = int(code) if code.isdigit() else 0
    if status == 0:
        return [
            "Cannot reach the API: no connection "
            "(the container did not start, keeps crashing, or uses another port).",
        ]
    checks = parse_checks(body)
    if checks is None:
        excerpt = " ".join(body.split())[:300] or "<empty>"
        return [f"Unexpected API response: HTTP {status}, body: {excerpt}"]
    failing = [name for name, healthy in checks.items() if not healthy]
    if not failing:
        return [f"The API answered (HTTP {status}) but is not ready, although every check passed."]
    lines = [f"The API is up (HTTP {status}) but these dependencies are not ready:"]
    for name in failing:
        _service, message = CHECKS.get(name, (None, f"The '{name}' check failed."))
        lines.append(f"  ✗ {name}: {message}")
        if name == "mlflow" and (hint := mlflow_hint(env)):
            lines.append(f"    {hint}")
    return lines


def services(code: str, body: str, env: dict[str, str]) -> list[str]:
    """Loguna bakilacak compose servisleri: API'ye ulasilamazsa api, yoksa dusen bagimliliklar."""
    status = int(code) if code.isdigit() else 0
    checks = parse_checks(body) if status else None
    if checks is None:
        return ["api"]
    names: list[str] = []
    for name, healthy in checks.items():
        service = CHECKS.get(name, (None, ""))[0]
        if healthy or service is None:
            continue
        # Disaridaki bir MLflow'un compose'da konteyneri yoktur.
        if name == "mlflow" and urlsplit(env.get("MLFLOW_TRACKING_URI", "")).hostname != "mlflow":
            continue
        names.append(service)
    return names or ["api"]


def main(argv: list[str]) -> int:
    want_services = bool(argv) and argv[0] == "--services"
    args = argv[1:] if want_services else argv
    if len(args) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    code, body = args[0], args[1]
    env = read_env(Path(args[2]) if len(args) > 2 else Path(".env"))
    if want_services:
        print(" ".join(services(code, body, env)))
    else:
        print("\n".join(report(code, body, env)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
