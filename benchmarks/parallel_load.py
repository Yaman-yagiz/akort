"""Parallel GPU jobs: how many trainings at once, how many sessions beside training (via platform).

Each scenario submits its jobs AT THE SAME TIME; the memory ledger (services/admission)
decides which one starts right away and which one waits. Recorded for each job: the
preflight's estimate and notes, memory wait time, status, steps/s and tokens/s, peak
memory (with several slots, the process's own report), duration. Over the scenario:
the most jobs running at once, the ledger at its fullest, the lowest free memory. In
scenarios with sessions, the sessions get load while training runs (8 concurrent
requests each).

The training setting is the same as the limits matrix (limits.py): packing on, every
block exactly `max_seq_length` tokens; solo speeds come from the `solo-*` scenarios.
The scaled-down retry the platform opens after an OOM is cancelled: the scenario
measures itself. Results are written to `parallel.json` after every scenario; an
interrupted run continues where it left off.

  python parallel_load.py --backend backend --bench $BENCH [--only 7b-x3] [--list]
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))
import platform_arm
import sessions_load

MODELS = {
    "1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "3b": "Qwen/Qwen2.5-3B-Instruct",
    "7b": "Qwen/Qwen2.5-7B-Instruct",
    "14b": "Qwen/Qwen2.5-14B-Instruct",
    "32b": "Qwen/Qwen2.5-32B-Instruct",
}
SESSION_MODELS = {
    "0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "7b": "Qwen/Qwen2.5-7B-Instruct",
}


def train(
    model: str,
    quant: str = "none",
    seq: int = 4096,
    batch: int = 1,
    steps: int = 40,
    backend: str = "hf",
):
    return {
        "kind": "train",
        "model": model,
        "quant": quant,
        "seq": seq,
        "batch": batch,
        "steps": steps,
        "backend": backend,
    }


# Scenario: trainings submitted at the same time and (if any) sessions that are opened
# and loaded while training runs. `solo-*` measures solo speeds.
SCENARIOS: dict[str, dict[str, Any]] = {
    "solo-1.5b": {"train": [train("1.5b")]},
    "1.5b-x2": {"train": [train("1.5b")] * 2},
    "1.5b-x4": {"train": [train("1.5b")] * 4},
    "1.5b-x6": {"train": [train("1.5b")] * 6},
    "solo-7b": {"train": [train("7b", steps=25)]},
    "7b-x2": {"train": [train("7b", steps=25)] * 2},
    "7b-x3": {"train": [train("7b", steps=25)] * 3},
    "7b-x4": {"train": [train("7b", steps=25)] * 4},
    "solo-14b": {"train": [train("14b", steps=15)]},
    "14b+7b+1.5b": {"train": [train("14b", steps=15), train("7b", steps=25), train("1.5b")]},
    "solo-32b": {"train": [train("32b", steps=10)]},
    # 32B bf16 takes most of the budget: what fits next to it, what waits.
    "32b+7b+1.5b": {"train": [train("32b", steps=10), train("7b", steps=25), train("1.5b")]},
    "solo-32b-4bit": {"train": [train("32b", "4bit-nf4", steps=10)]},
    "32b-4bit-x3": {"train": [train("32b", "4bit-nf4", steps=10)] * 3},
    "7b-8bit+7b-4bit+7b": {
        "train": [
            train("7b", "8bit", steps=25),
            train("7b", "4bit-nf4", steps=25),
            train("7b", steps=25),
        ]
    },
    # Long sequence: activation memory is where the estimate is least certain.
    "7b-16k-x2": {"train": [train("7b", seq=16384, steps=10)] * 2},
    # Sessions while training runs: how much training slows down and the session speed.
    "7b+oturumlar": {"train": [train("7b", steps=60)], "sessions": ["0.5b", "1.5b", "7b"]},
    # Unsloth backend: a separate estimate formula (layer boundaries move to the host).
    "solo-1.5b-unsloth": {"train": [train("1.5b", backend="unsloth")]},
    "1.5b-unsloth-x3": {"train": [train("1.5b", backend="unsloth")] * 3},
    "1.5b-unsloth-16k-x2": {"train": [train("1.5b", seq=16384, steps=15, backend="unsloth")] * 2},
    "solo-7b-unsloth": {"train": [train("7b", steps=25, backend="unsloth")]},
    "7b-unsloth-x2": {"train": [train("7b", steps=25, backend="unsloth")] * 2},
    "7b-unsloth-4bit+7b-unsloth": {
        "train": [
            train("7b", "4bit-nf4", steps=25, backend="unsloth"),
            train("7b", steps=25, backend="unsloth"),
        ]
    },
    "1.5b-x2+oturumlar": {
        "train": [train("1.5b", steps=120)] * 2,
        "sessions": ["0.5b", "1.5b"],
    },
}
TERMINAL = {"completed", "failed", "cancelled", "orphaned"}


def body(state: dict[str, Any], base_ids: dict[str, str], spec: dict[str, Any]) -> dict:
    config = {
        "num_epochs": 1,
        "max_steps": spec["steps"],
        "quantization": spec["quant"],
        "max_seq_length": spec["seq"],
        "per_device_batch_size": spec["batch"],
        "gradient_accumulation_steps": 1,
        "packing": True,
        "train_on_completions_only": False,
        "sample_every_n_steps": 0,
        "eval_every_n_steps": 1000,
        "training_backend": spec.get("backend", "hf"),
    }
    return {
        "template_key": "llm-sft-lora",
        "config": config,
        "dataset_version_id": state["version_id"],
        "base_model_id": base_ids[spec["model"]],
        "project_id": state["project_id"],
    }


def submit(client: Any, state: dict[str, Any], base_ids: dict[str, str], spec: dict, name: str):
    payload = body(state, base_ids, spec)
    preflight = client.ok(client.post("/v1/training/preflight", json=payload))
    vram = preflight.get("vram") or {}
    entry: dict[str, Any] = {
        "name": name,
        **spec,
        "preflight": {
            "can_queue": preflight["can_queue"],
            "estimate_mb": vram.get("total_mb"),
            "issues": [(i["code"], i["severity"]) for i in preflight.get("issues", [])],
        },
    }
    if not preflight["can_queue"]:
        entry["status"] = "refused_by_preflight"
        return entry
    preview = client.ok(client.post("/v1/training/tokenization-preview", json=payload))
    job = client.ok(
        client.post(
            "/v1/training/jobs",
            json={
                **payload,
                "name": name,
                "tags": ["spark-parallel"],
                "tokenization_preview_fingerprint": preview["fingerprint"],
            },
        ),
        201,
    )
    entry["job_id"] = job["id"]
    entry["submitted_at"] = time.time()
    return entry


def run_scenario(
    client: Any,
    args: argparse.Namespace,
    state: dict[str, Any],
    base_ids: dict[str, str],
    key: str,
    scenario: dict[str, Any],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "scenario": key,
        "start_mem_available_mb": sessions_load.mem_available_mb(),
    }
    low = {"mb": result["start_mem_available_mb"]}
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            low["mb"] = min(low["mb"], sessions_load.mem_available_mb())
            time.sleep(1)

    threading.Thread(target=sample, daemon=True).start()
    started = time.time()
    jobs = [
        submit(client, state, base_ids, spec, f"paralel-{key}-{index}")
        for index, spec in enumerate(scenario["train"])
    ]
    live = [job for job in jobs if job.get("job_id")]
    track: dict[str, dict[str, Any]] = {job["job_id"]: {} for job in live}
    peak = {"running": 0, "held_mb": 0, "sessions_mb": 0, "waiting": 0}
    sessions: list[dict[str, Any]] = []
    session_load: list[dict[str, Any]] = []
    try:
        loaders: list[tuple[dict[str, Any], Path, Any]] = []
        sessions_opened = not scenario.get("sessions")
        while True:
            now = time.time()
            running = 0
            for job in live:
                detail = client.ok(client.get(f"/v1/training/jobs/{job['job_id']}"))
                seen = track[job["job_id"]]
                seen["last"] = detail
                stage, status = detail.get("stage"), detail["status"]
                if stage == "waiting_for_memory":
                    seen.setdefault("wait_start", now)
                elif "wait_start" in seen and "wait_end" not in seen:
                    seen["wait_end"] = now
                if status == "running":
                    running += 1
                    seen.setdefault("running_at", now)
            overview = client.ok(client.get("/v1/infrastructure"))
            ledger = overview.get("memory_ledger") or {}
            peak["running"] = max(peak["running"], running)
            peak["held_mb"] = max(peak["held_mb"], int(ledger.get("held_mb") or 0))
            peak["sessions_mb"] = max(peak["sessions_mb"], int(ledger.get("sessions_mb") or 0))
            peak["waiting"] = max(peak["waiting"], len(ledger.get("waiting") or []))
            # Sessions are opened and put under load once training starts running.
            if not sessions_opened and running:
                sessions_opened = True
                for index, size in enumerate(scenario["sessions"]):
                    entry = sessions_load.open_session(
                        client, state["project_id"], SESSION_MODELS[size], f"paralel-{key}-o{index}"
                    )
                    print(json.dumps(entry, ensure_ascii=False)[:300], flush=True)
                    sessions.append(entry)
                ready = [s for s in sessions if s.get("status") == "ready"]
                for index, entry in enumerate(ready):
                    path = args.bench / "load" / f"paralel-{key}-{index}.json"
                    loaders.append(
                        (
                            entry,
                            path,
                            sessions_load.loadgen_process(args, client, entry, path, [8], 32),
                        )
                    )
            if all(track[j["job_id"]]["last"]["status"] in TERMINAL for j in live):
                break
            if now - started > args.timeout:
                for job in live:
                    client.post(
                        f"/v1/training/jobs/{job['job_id']}/cancel",
                        json={"reason": "paralel yuk testi zaman asimi"},
                    )
            time.sleep(5)
        for entry, path, process in loaders:
            process.wait(timeout=1800)
            session_load.append(
                {
                    "model": entry["model"],
                    "memory_fraction": entry.get("memory_fraction"),
                    "ready_seconds": entry.get("ready_seconds"),
                    "levels": sessions_load.levels_of(path) if path.exists() else None,
                }
            )
    finally:
        stop.set()
        sessions_load.stop_sessions(client, sessions)
    result["wall_seconds"] = round(time.time() - started)
    result["min_mem_available_mb"] = low["mb"]
    result["peak"] = peak
    result["sessions"] = sessions
    result["session_load"] = session_load
    for job in jobs:
        if not job.get("job_id"):
            continue
        seen = track[job["job_id"]]
        detail = seen["last"]
        run = detail.get("run") or {}
        tput = run.get("throughput_json") or {}
        waited = None
        if "wait_start" in seen:
            waited = round(seen.get("wait_end", time.time()) - seen["wait_start"])
        job.update(
            status=detail["status"],
            error_code=detail.get("error_code"),
            error=(detail.get("error_message") or "")[:300] or None,
            waited_for_memory_seconds=waited,
            started_running_after_seconds=(
                round(seen["running_at"] - job["submitted_at"]) if "running_at" in seen else None
            ),
            run_seconds=run.get("duration_seconds"),
            steps=run.get("current_step"),
            tokens_per_sec=tput.get("tokens_per_sec"),
            steps_per_sec=tput.get("steps_per_sec"),
            peak_mb=run.get("peak_vram_mb"),
            peak_host_mb=run.get("peak_host_ram_mb"),
            estimate_mb=(detail.get("vram_estimate_json") or {}).get("total_mb"),
        )
        job.pop("submitted_at", None)
        # The scaled-down retry the platform opens after an OOM is not part of the scenario.
        for other in platform_arm.items(
            client.ok(
                client.get(
                    "/v1/training/jobs", params={"project_id": state["project_id"], "limit": 20}
                )
            )
        ):
            if (
                other["name"] == f"{job['name']} (auto-downscaled)"
                and other["status"] not in TERMINAL
            ):
                client.post(
                    f"/v1/training/jobs/{other['id']}/cancel", json={"reason": "paralel yuk testi"}
                )
                job["downscaled_retry_cancelled"] = other["id"]
    result["jobs"] = jobs
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", type=Path, required=True)
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--only", help="virgulle ayrilmis senaryo adlari")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--timeout", type=int, default=3 * 3600)
    args = parser.parse_args()
    if args.list:
        for key, scenario in SCENARIOS.items():
            print(
                key,
                [f"{t['model']}/{t['quant']}" for t in scenario["train"]],
                scenario.get("sessions", []),
            )
        return 0
    client = platform_arm.api(args.backend)
    state = platform_arm.load(args.bench / "state.json")
    (args.bench / "load").mkdir(parents=True, exist_ok=True)
    out = args.bench / "parallel.json"
    results = json.loads(out.read_text()) if out.exists() else {}
    models = platform_arm.items(client.ok(client.get("/v1/base-models", params={"limit": 200})))
    base_ids = {
        key: next(m["id"] for m in models if m["hf_id"] == hf_id and "llm-sft" in m["task_types"])
        for key, hf_id in MODELS.items()
    }
    wanted = args.only.split(",") if args.only else list(SCENARIOS)
    for key in wanted:
        if key in results:
            continue
        print(f"== {key} {time.strftime('%H:%M')}", flush=True)
        result = run_scenario(client, args, state, base_ids, key, SCENARIOS[key])
        results[key] = result
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(json.dumps(result, ensure_ascii=False)[:1500], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
