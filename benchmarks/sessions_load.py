"""Parallel session and load tests (via the platform).

  doldur: sessions from the given models are opened one by one until the cap
          (inference_memory_cap) is full; then all of them get load AT THE SAME
          TIME (8 concurrent requests each). Recorded: each session's share, time
          to ready, the drop in free memory; per-session and total tokens/s.
  egri:   concurrency 1 -> 64 on a single session (max_num_seqs 64): tokens/s and TTFT.
  bekle:  a new session is requested while a training runs; how long it waits in the queue.

  python sessions_load.py --backend backend --bench $BENCH doldur --name a \\
      --models Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-0.5B-Instruct,...
  python sessions_load.py ... egri --name b --model Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))
import platform_arm

TERMINAL = {"ready", "failed", "stopped"}


def mem_available_mb() -> int:
    with open("/proc/meminfo") as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return -1


def base_id(client: Any, hf_id: str) -> str:
    models = platform_arm.items(client.ok(client.get("/v1/base-models", params={"limit": 200})))
    return next(m["id"] for m in models if m["hf_id"] == hf_id)


def open_session(
    client: Any, project_id: str, hf_id: str, name: str, config: dict | None = None
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "project_id": project_id,
        "name": name,
        "base_model_id": base_id(client, hf_id),
    }
    if config:
        body["config"] = config
    before = mem_available_mb()
    requested = time.time()
    response = client.post("/v1/inference/sessions", json=body)
    if response.status_code != 201:
        return {"model": hf_id, "refused": response.status_code, "detail": response.json()}
    sid = response.json()["id"]

    def ready() -> dict[str, Any] | None:
        current = client.ok(client.get(f"/v1/inference/sessions/{sid}"))
        return current if current["status"] in TERMINAL else None

    current = platform_arm.wait(ready, timeout=2400, interval=3, what="oturum")
    return {
        "model": hf_id,
        "session_id": sid,
        "status": current["status"],
        "served_model_name": current.get("served_model_name"),
        "memory_fraction": current.get("memory_fraction"),
        "ready_seconds": round(time.time() - requested, 1),
        "mem_drop_mb": before - mem_available_mb(),
        "error": (current.get("error_message") or "")[:300] or None,
    }


def stop_sessions(client: Any, sessions: list[dict[str, Any]]) -> None:
    for entry in sessions:
        if entry.get("session_id"):
            client.post(f"/v1/inference/sessions/{entry['session_id']}/stop")
    for entry in sessions:
        if not entry.get("session_id"):
            continue

        def closed(sid: str = entry["session_id"]) -> bool | None:
            current = client.ok(client.get(f"/v1/inference/sessions/{sid}"))
            return True if current["status"] in {"stopped", "failed"} else None

        platform_arm.wait(closed, timeout=600, interval=3, what="oturum kapanisi")


def loadgen_process(
    args: argparse.Namespace,
    client: Any,
    entry: dict[str, Any],
    out: Path,
    levels: list[int],
    requests: int,
) -> subprocess.Popen:
    token = client.client.headers["Authorization"].split(" ", 1)[1]
    return subprocess.Popen(  # noqa: S603  fixed argument list, no shell
        [
            sys.executable,
            str(Path(__file__).with_name("loadgen.py")),
            "--backend",
            str(args.backend),
            "--url",
            f"http://localhost:8000/api/v1/inference/sessions/{entry['session_id']}",
            "--model",
            entry["served_model_name"],
            "--out",
            str(out),
            "--levels",
            *[str(level) for level in levels],
            "--requests",
            str(requests),
        ],
        env={**os.environ, "LOADGEN_BEARER": token},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )


def levels_of(path: Path) -> dict[int, tuple]:
    data = json.loads(path.read_text())
    return {
        lv["concurrency"]: (
            round(lv.get("output_tok_s_total") or 0, 1),
            (lv.get("ttft_ms") or {}).get("p50"),
            (lv.get("ttft_ms") or {}).get("p95"),
            lv.get("failed"),
        )
        for lv in data.get("levels") or []
    }


def fill(client: Any, args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    state = platform_arm.load(args.bench / "state.json")
    sessions: list[dict[str, Any]] = []
    result: dict[str, Any] = {"mode": "doldur", "start_mem_available_mb": mem_available_mb()}
    try:
        for index, hf_id in enumerate(args.models.split(",")):
            entry = open_session(client, state["project_id"], hf_id, f"yuk-{args.name}-{index}")
            print(json.dumps(entry, ensure_ascii=False)[:400], flush=True)
            sessions.append(entry)
            if entry.get("refused") or entry.get("status") != "ready":
                break
        ready = [s for s in sessions if s.get("status") == "ready"]
        result["after_open_mem_available_mb"] = mem_available_mb()
        low = mem_available_mb()
        started = time.time()
        processes = [(s, out_dir / f"{args.name}-{i}.json", None) for i, s in enumerate(ready)]
        running = [
            (s, path, loadgen_process(args, client, s, path, [8], 16)) for s, path, _ in processes
        ]
        while any(p.poll() is None for _, _, p in running):
            low = min(low, mem_available_mb())
            time.sleep(1)
        result["parallel_wall_seconds"] = round(time.time() - started, 1)
        result["min_mem_available_mb"] = low
        per = []
        for s, path, p in running:
            per.append(
                {
                    "model": s["model"],
                    "memory_fraction": s["memory_fraction"],
                    "levels": levels_of(path) if path.exists() else None,
                    "stderr": (p.stderr.read() if p.stderr else "")[-300:] or None,
                }
            )
        result["sessions"] = sessions
        result["parallel_load"] = per
        result["total_tok_s"] = round(
            sum((x["levels"] or {}).get(8, (0,))[0] for x in per if x["levels"]), 1
        )
    finally:
        stop_sessions(client, sessions)
    return result


def curve(client: Any, args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    state = platform_arm.load(args.bench / "state.json")
    config = {"max_num_seqs": 64, "max_model_len": 4096}
    entry = open_session(client, state["project_id"], args.model, f"egri-{args.name}", config)
    result: dict[str, Any] = {"mode": "egri", "session": entry}
    try:
        if entry.get("status") == "ready":
            path = out_dir / f"{args.name}-curve.json"
            process = loadgen_process(args, client, entry, path, [1, 2, 4, 8, 16, 32, 64], 64)
            process.wait()
            result["levels"] = levels_of(path) if path.exists() else None
    finally:
        stop_sessions(client, [entry])
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", type=Path, required=True)
    parser.add_argument("--bench", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("doldur")
    p.add_argument("--name", required=True)
    p.add_argument("--models", required=True)
    p = sub.add_parser("egri")
    p.add_argument("--name", required=True)
    p.add_argument("--model", required=True)
    args = parser.parse_args()
    client = platform_arm.api(args.backend)
    out_dir = args.bench / "load"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = (
        fill(client, args, out_dir) if args.command == "doldur" else curve(client, args, out_dir)
    )
    (out_dir / f"{args.name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, ensure_ascii=False)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
