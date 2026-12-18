"""Serving benchmark: a platform session vs plain vLLM and TensorRT-LLM, same model and load.

The platform arm does what a user does: opens a session from a model version (with a
weights and engine choice), runs the platform's capacity measurement and applies the
same load through the API proxy with `loadgen.py`. The plain arms start the engine
directly in the same images and apply the same load. Each arm's result is written to
`$BENCH/serving/<name>.json`.

  python serve_compare.py --backend backend --bench $BENCH platform --name p-q7b \\
      --version <version> [--weights adapter|merged] [--engine vllm|tensorrt-llm]
  python serve_compare.py ... pure-vllm --name v-q7b --model-dir $BENCH/models/merged-q7b \\
      [--extra "--kv-cache-memory-bytes 805306368"]
  python serve_compare.py ... pure-trtllm --name t-q7b --model-dir $BENCH/models/merged-q7b
"""

# ruff: noqa: S603, S607  docker commands with a fixed argument list, no shell
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))
import platform_arm

VLLM_IMAGE = os.environ.get("VLLM_IMAGE", "akort/inference-vllm:1")
TRTLLM_IMAGE = os.environ.get("TRTLLM_IMAGE", "akort/inference-trtllm:1")
CONTAINER = "bench-serve"
PORT = 8011
CACHE_ENV = {
    # Same compile cache conditions as a platform session: a separate, persistent volume.
    "VLLM_CACHE_ROOT": "/cache/engine/vllm",
    "TRITON_CACHE_DIR": "/cache/engine/triton",
    "TORCHINDUCTOR_CACHE_DIR": "/cache/engine/inductor",
    "FLASHINFER_WORKSPACE_BASE": "/cache/engine",
    "CUDA_CACHE_PATH": "/cache/engine/nv",
    "CUDA_CACHE_MAXSIZE": str(4 * 2**30),
}
CACHE_VOLUME = "akort-bench-engine-cache"


def loadgen(backend: Path, url: str, model: str, out: Path, bearer: str | None = None) -> dict:
    env = dict(os.environ)
    if bearer:
        env["LOADGEN_BEARER"] = bearer
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("loadgen.py")),
            "--backend",
            str(backend),
            "--url",
            url,
            "--model",
            model,
            "--out",
            str(out),
        ],
        check=True,
        env=env,
    )
    return json.loads(out.read_text())


def meminfo_mb(key: str = "MemAvailable") -> int:
    with open("/proc/meminfo") as handle:
        for line in handle:
            if line.startswith(key + ":"):
                return int(line.split()[1]) // 1024
    return -1


def platform(client: Any, args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    state = platform_arm.load(args.state)
    body: dict[str, Any] = {
        "project_id": state["project_id"],
        "name": f"kiyaslama-sunum-{args.name}",
    }
    if args.version:
        body["model_version_id"] = args.version
    else:
        models = platform_arm.items(client.ok(client.get("/v1/base-models", params={"limit": 200})))
        body["base_model_id"] = next(m["id"] for m in models if m["hf_id"] == args.base)
    if args.preset:
        body["preset"] = args.preset
    if args.config:
        body["config"] = json.loads(args.config)
    if args.weights:
        body["weights"] = args.weights
    if args.engine:
        body["engine"] = args.engine
    before = meminfo_mb()
    record = client.ok(client.post("/v1/inference/sessions", json=body), 201)
    sid = record["id"]
    requested = time.time()
    low = before

    def ready() -> dict[str, Any] | None:
        nonlocal low
        low = min(low, meminfo_mb())
        current = client.ok(client.get(f"/v1/inference/sessions/{sid}"))
        if current["status"] in {"failed", "stopped"}:
            raise RuntimeError(f"session {current['status']}: {current.get('error_message')}")
        return current if current["status"] == "ready" else None

    result: dict[str, Any] = {"arm": "platform", "session_id": sid, "request": body}
    try:
        session = platform_arm.wait(ready, timeout=2400, interval=3, what="session")
        result.update(
            ready_seconds=round(time.time() - requested, 1),
            load_seconds=session.get("load_seconds"),
            engine=session.get("engine"),
            memory_fraction=session.get("memory_fraction"),
            engine_decision=session["source_json"].get("engine_decision"),
            weights=session["source_json"].get("weights"),
            mem_available_drop_mb=before - meminfo_mb(),
            mem_available_low_mb=low,
        )
        report = client.get(f"/v1/inference/sessions/{sid}/report")
        if report.status_code == 200:
            import io
            import zipfile

            archive = zipfile.ZipFile(io.BytesIO(report.content))
            name = next((n for n in archive.namelist() if n.endswith("serve-command.txt")), None)
            if name:
                result["serve_command"] = archive.read(name).decode()
        if args.chat:
            # Chat probe: are the answer and (with a parser) the reasoning in separate fields?
            token = client.client.headers["Authorization"].split(" ", 1)[1]
            import httpx

            reply = httpx.post(
                f"http://localhost:8000/api/v1/inference/sessions/{sid}/v1/chat/completions",
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "model": session["served_model_name"],
                    "messages": [{"role": "user", "content": args.chat}],
                    "max_tokens": 512,
                    "temperature": 0,
                },
                timeout=600,
            )
            message = (reply.json().get("choices") or [{}])[0].get("message") or {}
            result["chat"] = {
                "status": reply.status_code,
                "content": (message.get("content") or "")[:1500],
                "reasoning_content": (
                    message.get("reasoning_content") or message.get("reasoning") or ""
                )[:1500],
                "content_starts_with_think": (message.get("content") or "")
                .lstrip()
                .startswith("<think>"),
            }
        bench = client.ok(client.post(f"/v1/inference/sessions/{sid}/benchmarks", json={}), 201)

        def measured() -> dict[str, Any] | None:
            current = client.ok(client.get(f"/v1/inference/benchmarks/{bench['id']}"))
            if current["status"] == "failed":
                raise RuntimeError(f"measurement: {current.get('error_message')}")
            return current if current["status"] == "completed" else None

        result["platform_benchmark"] = platform_arm.wait(
            measured, timeout=1800, interval=5, what="measurement"
        )["results_json"]
        token = client.client.headers["Authorization"].split(" ", 1)[1]
        result["proxy_loadgen"] = loadgen(
            args.backend,
            f"http://localhost:8000/api/v1/inference/sessions/{sid}",
            session["served_model_name"],
            out_dir / f"{args.name}-proxy.json",
            bearer=token,
        )
    finally:
        client.post(f"/v1/inference/sessions/{sid}/stop")

        # The share counts as reserved until the session closes; if the next arm opens
        # right away it hits the memory cap (inference_memory_cap).
        def closed() -> bool | None:
            current = client.ok(client.get(f"/v1/inference/sessions/{sid}"))
            return True if current["status"] in {"stopped", "failed"} else None

        platform_arm.wait(closed, timeout=600, interval=3, what="session close")
    return result


def export(client: Any, args: argparse.Namespace) -> dict[str, Any]:
    """The platform's merged export (vllm-ready): the session's `merged` weights."""
    started = time.time()
    job = client.ok(
        client.post("/v1/exports", json={"model_version_id": args.version, "target": "vllm-ready"}),
        201,
    )

    def done() -> dict[str, Any] | None:
        current = client.ok(client.get(f"/v1/exports/{job['id']}"))
        return current if current["status"] in {"completed", "failed", "cancelled"} else None

    final = platform_arm.wait(done, timeout=7200, interval=10, what="export")
    return {
        "arm": "platform-export",
        "export_id": job["id"],
        "export_status": final["status"],
        "wall_seconds": round(time.time() - started),
        "duration_seconds": final.get("duration_seconds"),
        "error": (final.get("error_message") or "")[:2000] or None,
    }


def wait_health(url: str, timeout: float) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", CONTAINER],
            capture_output=True,
            text=True,
        ).stdout.strip()
        if state != "true":
            logs = subprocess.run(
                ["docker", "logs", "--tail", "40", CONTAINER], capture_output=True, text=True
            )
            raise RuntimeError("engine stopped:\n" + (logs.stdout + logs.stderr)[-3000:])
        try:
            with urllib.request.urlopen(url, timeout=5) as response:  # noqa: S310
                if response.status == 200:
                    return
        except Exception:  # noqa: S110  engine not up yet
            pass
        time.sleep(2)
    raise TimeoutError("engine did not become ready")


def pure(args: argparse.Namespace, out_dir: Path, engine: str) -> dict[str, Any]:
    model_dir = Path(args.model_dir).resolve()
    env_flags: list[str] = []
    for key, value in CACHE_ENV.items():
        env_flags += ["-e", f"{key}={value}"]
    if engine == "vllm":
        command = [
            "--entrypoint",
            "vllm",
            VLLM_IMAGE,
            "serve",
            "/model",
            "--served-model-name",
            "bench",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--max-model-len",
            "4096",
            "--max-num-seqs",
            "8",
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
            *shlex.split(args.extra or "--gpu-memory-utilization 0.3"),
        ]
    else:
        command = [
            "--entrypoint",
            "trtllm-serve",
            TRTLLM_IMAGE,
            "/model",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--backend",
            "pytorch",
            "--max_batch_size",
            "8",
            "--max_num_tokens",
            "4096",
            "--max_seq_len",
            "4096",
            *shlex.split(args.extra or "--kv_cache_free_gpu_memory_fraction 0.3"),
        ]
    subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)
    subprocess.run(["docker", "volume", "create", CACHE_VOLUME], capture_output=True, check=True)
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{CACHE_VOLUME}:/c",
            "alpine:3",
            "chown",
            "1000:1000",
            "/c",
        ],
        check=True,
        capture_output=True,
    )
    before = meminfo_mb()
    started = time.time()
    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            CONTAINER,
            "--gpus",
            "all",
            "--shm-size",
            "2g",
            "-u",
            "1000:1000",
            "-p",
            f"127.0.0.1:{PORT}:8000",
            "-v",
            f"{model_dir}:/model:ro",
            "-v",
            f"{CACHE_VOLUME}:/cache/engine",
            *env_flags,
            *command,
        ],
        check=True,
        capture_output=True,
    )
    result: dict[str, Any] = {"arm": f"pure-{engine}", "command": command[2:]}
    try:
        wait_health(f"http://127.0.0.1:{PORT}/health", timeout=2400)
        result["ready_seconds"] = round(time.time() - started, 1)
        result["mem_available_drop_mb"] = before - meminfo_mb()
        model = "bench" if engine == "vllm" else "/model"
        result["loadgen"] = loadgen(
            args.backend, f"http://127.0.0.1:{PORT}", model, out_dir / f"{args.name}-load.json"
        )
    finally:
        logs = subprocess.run(
            ["docker", "logs", "--tail", "60", CONTAINER], capture_output=True, text=True
        )
        result["log_tail"] = (logs.stdout + logs.stderr)[-4000:]
        subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", type=Path, required=True)
    parser.add_argument("--bench", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("platform")
    p.add_argument("--name", required=True)
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--version")
    target.add_argument("--base", help="hf id of the base model in the catalog")
    p.add_argument("--preset")
    p.add_argument("--config", help="SessionConfig JSON")
    p.add_argument("--chat", help="a single question to ask once ready (chat probe)")
    p.add_argument("--weights", choices=["adapter", "merged"])
    p.add_argument("--engine", choices=["vllm", "tensorrt-llm"])
    p = sub.add_parser("export")
    p.add_argument("--name", required=True)
    p.add_argument("--version", required=True)
    for name in ("pure-vllm", "pure-trtllm"):
        p = sub.add_parser(name)
        p.add_argument("--name", required=True)
        p.add_argument("--model-dir", required=True)
        p.add_argument("--extra")
    args = parser.parse_args()
    args.state = args.bench / "state.json"
    out_dir = args.bench / "serving"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        if args.command == "platform":
            result = platform(platform_arm.api(args.backend), args, out_dir)
        elif args.command == "export":
            result = export(platform_arm.api(args.backend), args)
            if result["export_status"] != "completed":
                raise RuntimeError(result["error"] or result["export_status"])
        else:
            result = pure(args, out_dir, "vllm" if args.command == "pure-vllm" else "trtllm")
        result["status"] = "ok"
    except Exception as exc:
        result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:4000]}
    (out_dir / f"{args.name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(
        json.dumps({k: v for k, v in result.items() if k not in {"log_tail"}}, ensure_ascii=False)[
            :3000
        ]
    )
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
