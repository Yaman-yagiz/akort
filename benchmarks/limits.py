"""Limits matrix: model size x quantization x sequence length x batch, through the platform.

Each cell is a short training job (packing on: every block is exactly `max_seq_length`
tokens, so the worst-case memory is measured). Recorded: the preflight's decision and
estimate, the job status, peak memory (including the training process on unified
memory), host peak, tokens/s, duration and the lowest free memory during the cell.
The retry that the platform automatically scales down after an OOM is cancelled: the
matrix measures the cell itself. Results are written to `limits.json` after every
cell; an interrupted run continues where it left off.

  python limits.py --backend backend --state $BENCH/state.json [--only 7b]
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

MODELS = {
    "1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "7b": "Qwen/Qwen2.5-7B-Instruct",
    "14b": "Qwen/Qwen2.5-14B-Instruct",
    "32b": "Qwen/Qwen2.5-32B-Instruct",
}
# (model, quantization, sequence length, batch)
CELLS = [
    ("1.5b", "none", 4096, 1),
    ("1.5b", "none", 4096, 4),
    ("1.5b", "none", 16384, 1),
    ("1.5b", "none", 32768, 1),
    ("7b", "none", 4096, 1),
    ("7b", "none", 4096, 4),
    ("7b", "none", 16384, 1),
    ("7b", "none", 32768, 1),
    ("7b", "8bit", 4096, 1),
    ("7b", "4bit-nf4", 16384, 1),
    ("7b", "4bit-nf4", 32768, 1),
    ("14b", "none", 4096, 1),
    ("14b", "none", 4096, 4),
    ("14b", "none", 16384, 1),
    ("14b", "none", 32768, 1),
    ("14b", "4bit-nf4", 32768, 1),
    ("32b", "none", 4096, 1),
    ("32b", "none", 4096, 4),
    ("32b", "none", 16384, 1),
    ("32b", "4bit-nf4", 4096, 4),
    ("32b", "4bit-nf4", 16384, 1),
    ("32b", "4bit-nf4", 32768, 1),
]
STEPS = 8
TERMINAL = {"completed", "failed", "cancelled"}


def mem_available_mb() -> int:
    with open("/proc/meminfo") as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return -1


def cell_key(model: str, quant: str, seq: int, batch: int) -> str:
    return f"{model}|{quant}|{seq}|{batch}"


def run_cell(client: Any, state: dict[str, Any], base_ids: dict[str, str], cell: tuple) -> dict:
    model, quant, seq, batch = cell
    config = {
        "num_epochs": 1,
        "max_steps": STEPS,
        "quantization": quant,
        "max_seq_length": seq,
        "per_device_batch_size": batch,
        "gradient_accumulation_steps": 1,
        "packing": True,
        "train_on_completions_only": False,
        "sample_every_n_steps": 0,
        "eval_every_n_steps": 1000,
        # Comparability: all cells use the same backend (the Unsloth image is installed).
        "training_backend": "hf",
    }
    body = {
        "template_key": "llm-sft-lora",
        "config": config,
        "dataset_version_id": state["version_id"],
        "base_model_id": base_ids[model],
        "project_id": state["project_id"],
    }
    entry: dict[str, Any] = {
        "model": MODELS[model],
        "quantization": quant,
        "seq": seq,
        "batch": batch,
    }
    preflight = client.ok(client.post("/v1/training/preflight", json=body))
    vram = preflight.get("vram") or {}
    entry["preflight"] = {
        "ok": preflight["ok"],
        "can_queue": preflight["can_queue"],
        "estimate_mb": vram.get("estimated_mb") or vram.get("total_mb"),
        "issues": [(i["code"], i["severity"]) for i in preflight.get("issues", [])],
    }
    if not preflight["can_queue"]:
        entry["status"] = "refused_by_preflight"
        return entry
    preview = client.ok(client.post("/v1/training/tokenization-preview", json=body))
    name = f"sinir-{model}-{quant}-{seq}x{batch}"
    job = client.ok(
        client.post(
            "/v1/training/jobs",
            json={
                **body,
                "name": name,
                "tags": ["spark-limits"],
                "tokenization_preview_fingerprint": preview["fingerprint"],
            },
        ),
        201,
    )
    low = {"mb": mem_available_mb()}
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            low["mb"] = min(low["mb"], mem_available_mb())
            time.sleep(1)

    threading.Thread(target=sample, daemon=True).start()
    started = time.time()
    try:
        while True:
            detail = client.ok(client.get(f"/v1/training/jobs/{job['id']}"))
            if detail["status"] in TERMINAL:
                break
            if time.time() - started > 3 * 3600:
                client.post(
                    f"/v1/training/jobs/{job['id']}/cancel",
                    json={"reason": "sinir testi zaman asimi"},
                )
            time.sleep(10)
    finally:
        stop.set()
    run = detail.get("run") or {}
    tput = run.get("throughput_json") or {}
    entry.update(
        job_id=job["id"],
        status=detail["status"],
        error_code=detail.get("error_code"),
        error=(detail.get("error_message") or "")[:400] or None,
        wall_seconds=round(time.time() - started),
        run_seconds=run.get("duration_seconds"),
        steps=run.get("current_step"),
        tokens_per_sec=tput.get("tokens_per_sec"),
        peak_mb=run.get("peak_vram_mb"),
        peak_host_mb=run.get("peak_host_ram_mb"),
        estimate_mb=(detail.get("vram_estimate_json") or {}).get("total_mb"),
        min_mem_available_mb=low["mb"],
    )
    # The scaled-down retry the platform opens after an OOM is not part of the matrix.
    jobs = platform_arm.items(
        client.ok(
            client.get("/v1/training/jobs", params={"project_id": state["project_id"], "limit": 10})
        )
    )
    for other in jobs:
        if other["name"] == f"{name} (auto-downscaled)" and other["status"] not in TERMINAL:
            client.post(f"/v1/training/jobs/{other['id']}/cancel", json={"reason": "sinir matrisi"})
            entry["downscaled_retry_cancelled"] = other["id"]
    return entry


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--only", help="yalnizca bu model (1.5b, 7b, 14b, 32b)")
    args = parser.parse_args()
    client = platform_arm.api(args.backend)
    state = platform_arm.load(args.state)
    out = args.state.with_name("limits.json")
    results = json.loads(out.read_text()) if out.exists() else {}
    models = platform_arm.items(client.ok(client.get("/v1/base-models", params={"limit": 200})))
    base_ids = {
        key: next(m["id"] for m in models if m["hf_id"] == hf_id and "llm-sft" in m["task_types"])
        for key, hf_id in MODELS.items()
    }
    for cell in CELLS:
        if args.only and cell[0] != args.only:
            continue
        key = cell_key(*cell)
        if key in results:
            continue
        entry = run_cell(client, state, base_ids, cell)
        results[key] = entry
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(
            json.dumps(
                {
                    k: entry.get(k)
                    for k in (
                        "model",
                        "quantization",
                        "seq",
                        "batch",
                        "status",
                        "error_code",
                        "tokens_per_sec",
                        "peak_mb",
                        "estimate_mb",
                        "min_mem_available_mb",
                        "wall_seconds",
                    )
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
