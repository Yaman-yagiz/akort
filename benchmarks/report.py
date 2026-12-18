"""Collects the benchmark outputs into a single JSON summary and Markdown tables.

python report.py --bench <dir> --out summary.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any


def _seconds(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    a = datetime.fromisoformat(start.replace("Z", "+00:00"))
    b = datetime.fromisoformat(end.replace("Z", "+00:00"))
    return round((b - a).total_seconds(), 1)


def _final(metrics: list[dict[str, Any]], key: str) -> float | None:
    for series in metrics:
        if series.get("key") == key and series.get("points"):
            return round(float(series["points"][-1]["value"]), 4)
    return None


def _round(value: Any, digits: int = 1) -> float | None:
    return round(float(value), digits) if isinstance(value, int | float) else None


def platform_arm(entry: dict[str, Any]) -> dict[str, Any]:
    job, run = entry["job"], entry["run"]
    final = run.get("final_metrics_json") or {}
    return {
        "status": job["status"],
        "training_backend": job.get("training_backend"),
        "submit_to_done_seconds": round(entry["returned_wall"] - entry["submitted_wall"], 1),
        "queue_seconds": _seconds(job.get("created_at"), job.get("started_at")),
        "run_seconds": _seconds(job.get("started_at"), job.get("finished_at")),
        # The Trainer's summary: mean loss over all steps (same as TRL's `train_loss`).
        "train_runtime": _round(final.get("train/train_runtime")),
        "train_loss": _round(final.get("train/train_loss"), 4),
        "eval_loss": _round(final.get("eval/loss"), 4),
        "peak_vram_mb": run.get("peak_vram_mb"),
        "peak_host_ram_mb": run.get("peak_host_ram_mb"),
        "steps": run.get("current_step"),
        "estimate_mb": (entry.get("preflight") or {}).get("vram", {}).get("total_mb"),
        "resolved": {
            key: job["config_json"].get(key)
            for key in (
                "quantization",
                "optim",
                "per_device_batch_size",
                "gradient_accumulation_steps",
                "lora_dropout",
                "max_seq_length",
            )
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    state = json.loads((args.bench / "state.json").read_text())
    summary: dict[str, Any] = {"data": json.loads((args.bench / "data/manifest.json").read_text())}
    summary["split_matches_platform"] = state.get("split_matches")
    summary["training"] = {
        f"platform-{name}": platform_arm(entry) for name, entry in state.get("jobs", {}).items()
    }
    for arm in ("pure-trl", "pure-unsloth"):
        path = args.bench / "runs" / arm / "metrics.json"
        if path.exists():
            metrics = json.loads(path.read_text())
            metrics.pop("log_history", None)
            summary["training"][arm] = metrics
    scores = args.bench / "scores.json"
    if scores.exists():
        summary["quality"] = {
            name: {k: v for k, v in value.items() if k not in {"examples", "per_example"}}
            for name, value in json.loads(scores.read_text()).items()
        }
    serving = {}
    for path in sorted((args.bench / "serving").glob("*.json")):
        serving[path.stem] = json.loads(path.read_text())
    summary["serving"] = serving
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary["training"], indent=1, ensure_ascii=False)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
