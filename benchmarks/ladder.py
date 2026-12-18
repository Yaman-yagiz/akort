"""Model size ladder: trains models of different sizes on the platform, same data and recipe.

The benchmark data (`run.sh data`) and project are used; each rung does what a user
does in the UI: the model is added from the Hub if it is not in the catalog, preflight
(VRAM estimate, resolved configuration), tokenization preview, training job. Each rung's
summary is written to `ladder.json` right away; the full records are in `state.json`.

  python ladder.py --backend <backend/> --data <data> --state state.json catalog --models a,b
  python ladder.py ... preflight --models a,b [--config JSON]
  python ladder.py ... train --model Qwen/Qwen2.5-7B-Instruct --name q7b [--config JSON]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))
import platform_arm

TEMPLATE = "llm-sft-lora"


def catalog_ids(client: Any) -> dict[str, str]:
    models = platform_arm.items(client.ok(client.get("/v1/base-models", params={"limit": 200})))
    return {m["hf_id"]: m["id"] for m in models if "llm-sft" in (m.get("task_types") or [])}


def ensure_catalog(client: Any, models: list[str]) -> dict[str, str]:
    known = catalog_ids(client)
    for repo in models:
        if repo in known:
            continue
        preview = client.ok(client.post("/v1/base-models/inspect", json={"repo_id": repo}))
        print("katalog onizleme:", repo, preview.get("param_count"), preview.get("license"))
        created = client.ok(client.post("/v1/base-models", json={"repo_id": repo}), 201)
        known[repo] = created["id"]
    return known


def body(state: dict[str, Any], base_id: str, config: dict[str, Any]) -> dict[str, Any]:
    return {
        "template_key": TEMPLATE,
        "config": config,
        "dataset_version_id": state["version_id"],
        "base_model_id": base_id,
        "project_id": state["project_id"],
    }


def preflight(client: Any, state: dict[str, Any], models: list[str], config: dict[str, Any]):
    known = ensure_catalog(client, models)
    rows = []
    for repo in models:
        result = client.ok(
            client.post("/v1/training/preflight", json=body(state, known[repo], config))
        )
        vram = result.get("vram") or {}
        resolved = result.get("resolved_config") or {}
        rows.append(
            {
                "model": repo,
                "ok": result["ok"],
                "can_queue": result["can_queue"],
                "estimate_mb": vram.get("estimated_mb") or vram.get("total_mb"),
                "available_mb": vram.get("available_mb"),
                "quantization": resolved.get("quantization"),
                "batch": resolved.get("per_device_batch_size"),
                "grad_accum": resolved.get("gradient_accumulation_steps"),
                "steps": result.get("estimated_total_steps"),
                "issues": [(i["code"], i["severity"]) for i in result.get("issues", [])],
            }
        )
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    return rows


def summarize(entry: dict[str, Any]) -> dict[str, Any]:
    job, run = entry["job"], entry["run"]
    config = job.get("config_json") or {}
    return {
        "status": job["status"],
        "error": (job.get("error_message") or "")[:600] or None,
        "wall_seconds": round(entry["returned_wall"] - entry["submitted_wall"]),
        "run_seconds": run.get("duration_seconds"),
        "steps": run.get("current_step"),
        "throughput": run.get("throughput_json"),
        "peak_vram_mb": run.get("peak_vram_mb"),
        "peak_host_ram_mb": run.get("peak_host_ram_mb"),
        "gpu_util": run.get("avg_gpu_utilization"),
        "final_metrics": run.get("final_metrics_json"),
        "resource_usage": run.get("resource_usage"),
        "auto_downscaled": run.get("auto_downscaled"),
        "downscale_note": run.get("downscale_note"),
        "vram_estimate": job.get("vram_estimate_json"),
        "config": {
            key: config.get(key)
            for key in (
                "quantization",
                "per_device_batch_size",
                "gradient_accumulation_steps",
                "max_seq_length",
                "lora_r",
                "learning_rate",
                "num_epochs",
                "gradient_checkpointing",
                "training_backend",
            )
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("catalog", "preflight"):
        p = sub.add_parser(name)
        p.add_argument("--models", required=True)
        p.add_argument("--config", default="{}")
    p = sub.add_parser("train")
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--config", default='{"num_epochs": 1}')
    args = parser.parse_args()

    client = platform_arm.api(args.backend)
    state = platform_arm.load(args.state)
    ladder_path = args.state.with_name("ladder.json")
    ladder = json.loads(ladder_path.read_text()) if ladder_path.exists() else {}
    try:
        if args.command == "catalog":
            print(json.dumps(ensure_catalog(client, args.models.split(",")), indent=1))
        elif args.command == "preflight":
            rows = preflight(client, state, args.models.split(","), json.loads(args.config))
            ladder.setdefault("preflight", []).extend(rows)
        else:
            known = ensure_catalog(client, [args.model])
            state["base_model_id"] = known[args.model]
            platform_arm.train(client, state, name=args.name, config=json.loads(args.config))
            ladder[args.name] = {"model": args.model, **summarize(state["jobs"][args.name])}
            print(json.dumps(ladder[args.name], ensure_ascii=False)[:1500])
    finally:
        platform_arm.save(args.state, state)
        ladder_path.write_text(json.dumps(ladder, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
