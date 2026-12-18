"""run.sh readiness diagnosis (GitHub #1): it says which service is not ready.

`curl -f` used to drop the 503 body and the message became "Son yanit: <bos>";
on an install with a wrong MLflow address it was not visible where the problem was.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "readiness_report.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_readiness_report", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


report = _load()

# Without whitespace like the API response (run.sh looks for `"status":"ready"`).
COMPACT = (",", ":")
DEGRADED_MLFLOW = json.dumps(
    {
        "status": "degraded",
        "checks": {"database": True, "redis": True, "minio": True, "mlflow": False},
    },
    separators=COMPACT,
)


def test_wrong_mlflow_port_names_the_service_and_the_fix() -> None:
    env = {"MLFLOW_TRACKING_URI": "http://mlflow:5001", "MLFLOW_PORT": "5001"}

    lines = report.report("503", DEGRADED_MLFLOW, env)
    text = "\n".join(lines)

    assert "HTTP 503" in text
    assert "mlflow" in text
    assert "database" not in text, "a passing check is not listed like an error"
    assert "MLFLOW_TRACKING_URI=http://mlflow:5000" in text
    assert report.services("503", DEGRADED_MLFLOW, env) == ["mlflow"]


def test_unreachable_api_is_told_apart_from_a_degraded_one() -> None:
    lines = report.report("000", "", {})

    assert "Cannot reach the API" in lines[0]
    assert report.services("000", "", {}) == ["api"]


def test_external_mlflow_has_no_container_to_inspect() -> None:
    env = {"MLFLOW_TRACKING_URI": "https://mlflow.ofis:443"}

    text = "\n".join(report.report("503", DEGRADED_MLFLOW, env))

    assert "https://mlflow.ofis:443" in text
    assert "5000" not in text, "the compose port is not suggested for an external server"
    assert report.services("503", DEGRADED_MLFLOW, env) == ["api"]


def test_every_failing_dependency_is_listed_with_its_container() -> None:
    body = json.dumps(
        {"status": "degraded", "checks": {"database": False, "redis": False, "minio": True}}
    )

    text = "\n".join(report.report("503", body, {}))

    assert "PostgreSQL" in text and "Valkey" in text and "MinIO" not in text
    assert report.services("503", body, {}) == ["postgres", "redis"]


def test_unexpected_reply_shows_the_status_and_an_excerpt() -> None:
    text = "\n".join(report.report("502", "<html>Bad Gateway</html>", {}))

    assert "HTTP 502" in text and "Bad Gateway" in text


def test_cli_reads_the_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("MLFLOW_TRACKING_URI=http://mlflow:5001\n", encoding="utf-8")

    out = subprocess.run(
        [sys.executable, str(SCRIPT), "503", DEGRADED_MLFLOW, str(env_file)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    services = subprocess.run(
        [sys.executable, str(SCRIPT), "--services", "503", DEGRADED_MLFLOW, str(env_file)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    assert "http://mlflow:5000" in out
    assert services.strip() == "mlflow"


# --- run.sh: wait_for_health end to end (curl and compose faked) ---------------


def _wait_for_health(
    tmp_path: Path, *, curl: str, api_running: bool
) -> subprocess.CompletedProcess[str]:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash")
    function = subprocess.run(
        ["sed", "-n", "/^wait_for_health() {/,/^}/p", str(REPO / "run.sh")],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert function.strip(), "wait_for_health not found in run.sh"
    (tmp_path / "scripts").mkdir()
    shutil.copy(SCRIPT, tmp_path / "scripts" / "readiness_report.py")
    (tmp_path / ".env").write_text(
        "API_PORT=18000\nMLFLOW_TRACKING_URI=http://mlflow:5001\n", encoding="utf-8"
    )
    running = "echo abc123" if api_running else ":"
    harness = f"""
set -Eeuo pipefail
step()  {{ printf '==> %s\\n' "$*"; }}
info()  {{ printf '    %s\\n' "$*"; }}
ok()    {{ printf '    OK %s\\n' "$*"; }}
warn()  {{ printf '    ! %s\\n' "$*"; }}
fail()  {{ printf 'ERROR: %s\\n' "$*" >&2; exit 1; }}
env_value() {{ grep -E "^$1=" .env | tail -n 1 | cut -d= -f2- || true; }}
# Waiting costs no real time: every sleep moves the clock 10 s forward.
sleep() {{ SECONDS=$((SECONDS + 10)); }}
curl() {{ {curl}; }}
dc() {{
  case "$1" in
    ps) if [[ "${{2:-}}" == -q ]]; then {running}; else echo "$2 status-line"; fi ;;
    logs) echo "last-log-line ${{@: -1}}" ;;
  esac
}}
{function}
wait_for_health
"""
    return subprocess.run(
        [bash, "-c", harness], cwd=tmp_path, capture_output=True, text=True, check=False
    )


def test_run_sh_names_the_failing_service_and_shows_its_logs(tmp_path: Path) -> None:
    body = DEGRADED_MLFLOW.replace('"', '\\"')
    result = _wait_for_health(tmp_path, curl=f'printf "%s\\n%s" "{body}" 503', api_running=True)

    assert result.returncode == 1
    assert "<empty>" not in result.stdout
    assert "mlflow" in result.stdout
    assert "MLFLOW_TRACKING_URI=http://mlflow:5000" in result.stdout
    assert "last-log-line mlflow" in result.stdout, "the log of the failed service is shown"
    assert "Could not confirm that the install started" in result.stderr


def test_run_sh_stops_waiting_when_the_api_container_is_down(tmp_path: Path) -> None:
    result = _wait_for_health(tmp_path, curl='printf "\\n000"; return 7', api_running=False)

    assert result.returncode == 1
    assert "The API container is not running" in result.stdout
    assert "Cannot reach the API" in result.stdout
    assert "last-log-line api" in result.stdout


def test_run_sh_reports_ready_checks(tmp_path: Path) -> None:
    ready = json.dumps(
        {"status": "ready", "checks": {"database": True, "redis": True, "minio": True}},
        separators=COMPACT,
    ).replace('"', '\\"')
    result = _wait_for_health(tmp_path, curl=f'printf "%s\\n%s" "{ready}" 200', api_running=True)

    assert result.returncode == 0, result.stderr
    assert "OK API ready" in result.stdout
    assert "✓ database" in result.stdout
