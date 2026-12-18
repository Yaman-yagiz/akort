"""Mixed GPU jobs at the same time: training + evaluation + GGUF + vllm-ready + RAG.

The memory ledger (services/admission) also admits job types other than training:
evaluation (memory of the model and of the local judge), GPU export (merge and vLLM
validation), GGUF (on unified memory a CPU job also takes from the same pool) and
RAG embedding. This script submits five jobs AT THE SAME TIME and every 5 seconds
records the ledger, the job states and free memory: which job was admitted when, how
many jobs ran at once, the lowest free memory. Setup creates a temporary raw text
dataset, a corpus and a metric suite in the benchmark project; `temizle` deletes all
of them plus the exports and training it produced.

  python mixed_load.py --backend backend --bench $BENCH kur
  python mixed_load.py --backend backend --bench $BENCH kostur
  python mixed_load.py --backend backend --bench $BENCH temizle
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
import parallel_load
import platform_arm
import sessions_load

EMBED_MODEL = "intfloat/multilingual-e5-base"
RAG_DOCS = 3000
TERMINAL = {"completed", "failed", "cancelled", "orphaned", "ready"}


def setup(client: Any, args: argparse.Namespace, state: dict[str, Any]) -> dict[str, Any]:
    mixed = state.setdefault("mixed", {})
    project_id = state["project_id"]
    if not mixed.get("rag_version_id"):
        seen: set[str] = set()
        rows: list[dict[str, Any]] = []
        with (args.bench / "data" / "source.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    # The source has lines where two records are glued together; they are skipped.
                    continue
                context = (record.get("context") or "").strip()
                if len(context) > 200 and context not in seen:
                    seen.add(context)
                    rows.append({"text": context})
                if len(rows) >= RAG_DOCS:
                    break
        dataset = client.ok(
            client.post(
                "/v1/datasets",
                json={
                    "project_id": project_id,
                    "name": "karisik-yuk-rag-metinleri",
                    "modality": "text",
                    "task_type": "llm-pretrain",
                    "dataset_format": "raw-text",
                    "description": "Karisik yuk testi icin gecici: Dolly baglam metinleri.",
                },
            ),
            201,
        )
        version_id = dataset["latest_version"]["id"]
        content = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows).encode("utf-8")
        client.ok(
            client.post(
                f"/v1/dataset-versions/{version_id}/files",
                files={"file": ("metinler.jsonl", content, "application/x-ndjson")},
                data={"role": "raw"},
            ),
            201,
        )
        client.ok(client.post(f"/v1/dataset-versions/{version_id}/validate", json={}))

        def ready() -> dict[str, Any] | None:
            version = client.ok(client.get(f"/v1/dataset-versions/{version_id}"))
            if version["status"] == "invalid":
                raise RuntimeError(f"veri seti gecersiz: {version.get('validation_errors_json')}")
            return version if version["status"] == "ready" else None

        platform_arm.wait(ready, timeout=900, interval=3, what="ham metin veri seti")
        mixed.update(rag_dataset_id=dataset["id"], rag_dataset_name=dataset["name"])
        mixed["rag_version_id"] = version_id
    if not mixed.get("corpus_id"):
        corpus = client.ok(
            client.post(
                "/v1/rag/corpora",
                json={
                    "project_id": project_id,
                    "name": "karisik-yuk-korpus",
                    "dataset_version_id": mixed["rag_version_id"],
                    "text_field": "text",
                    "chunk_size": 512,
                    "chunk_overlap": 64,
                },
            ),
            201,
        )
        mixed.update(corpus_id=corpus["id"], corpus_name=corpus["name"])
        mixed["chunk_count"] = corpus.get("chunk_count")
    if not mixed.get("suite_id"):
        suite = client.ok(
            client.post(
                "/v1/evaluation-suites",
                json={
                    "project_id": project_id,
                    "name": "karisik-yuk-metrik",
                    "task_type": "llm-sft",
                    "dataset_version_id": state["version_id"],
                    "metric_config": {
                        "split": "test",
                        "max_samples": 60,
                        "generation_max_new_tokens": 256,
                    },
                },
            ),
            201,
        )
        mixed.update(suite_id=suite["id"], suite_name=suite["name"])
    if not mixed.get("version_id"):
        run_id = state["jobs"]["q1_5b"]["run_id"]
        versions = platform_arm.items(
            client.ok(
                client.get(
                    "/v1/model-versions",
                    params={"project_id": project_id, "source_run_id": run_id},
                )
            )
        )
        mixed["version_id"] = versions[0]["id"]
    return mixed


def run(client: Any, args: argparse.Namespace, state: dict[str, Any]) -> dict[str, Any]:
    mixed = state["mixed"]
    models = platform_arm.items(client.ok(client.get("/v1/base-models", params={"limit": 200})))
    base_ids = {
        key: next(m["id"] for m in models if m["hf_id"] == hf_id and "llm-sft" in m["task_types"])
        for key, hf_id in parallel_load.MODELS.items()
        if any(m["hf_id"] == hf_id for m in models)
    }
    low = {"mb": sessions_load.mem_available_mb()}
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            low["mb"] = min(low["mb"], sessions_load.mem_available_mb())
            time.sleep(1)

    threading.Thread(target=sample, daemon=True).start()
    started = time.time()
    jobs: dict[str, dict[str, Any]] = {}
    training = parallel_load.submit(
        client, state, base_ids, parallel_load.train("1.5b", steps=200), "karisik-egitim-1.5b"
    )
    jobs["egitim"] = {"kind": "training", "id": training["job_id"], "submitted": time.time()}
    evaluation = client.ok(
        client.post(
            "/v1/evaluation-runs",
            json={
                "suite_id": mixed["suite_id"],
                "model_version_id": mixed["version_id"],
                "baseline": "none",
            },
        ),
        201,
    )
    jobs["degerlendirme"] = {"kind": "evaluation", "id": evaluation["id"], "submitted": time.time()}
    for target in ("gguf", "vllm-ready"):
        export = client.ok(
            client.post(
                "/v1/exports", json={"model_version_id": mixed["version_id"], "target": target}
            ),
            201,
        )
        jobs[target] = {"kind": "export", "id": export["id"], "submitted": time.time()}
    index = client.ok(
        client.post(
            f"/v1/rag/corpora/{mixed['corpus_id']}/indexes",
            json={"label": f"karisik-{int(started)}", "model_ref": EMBED_MODEL},
        ),
        201,
    )
    jobs["rag"] = {"kind": "rag", "id": index["id"], "submitted": time.time()}

    def status(name: str, job: dict[str, Any]) -> dict[str, Any]:
        if job["kind"] == "training":
            return client.ok(client.get(f"/v1/training/jobs/{job['id']}"))
        if job["kind"] == "evaluation":
            return client.ok(client.get(f"/v1/evaluation-runs/{job['id']}"))
        if job["kind"] == "export":
            return client.ok(client.get(f"/v1/exports/{job['id']}"))
        rows = client.ok(client.get(f"/v1/rag/corpora/{mixed['corpus_id']}/indexes"))
        return next(r for r in rows if r["id"] == job["id"])

    timeline: list[dict[str, Any]] = []
    peak_running = 0
    try:
        while True:
            now = time.time()
            for name, job in jobs.items():
                detail = status(name, job)
                job["last"] = detail
                # Left the queue (running, preparing, waiting for memory or finished).
                if detail["status"] not in {"queued", "pending"}:
                    job.setdefault("active_at", now)
                if detail["status"] in TERMINAL:
                    job.setdefault("done_at", now)
            ledger = client.ok(client.get("/v1/infrastructure")).get("memory_ledger") or {}
            held = [(e["kind"], e["memory_mb"]) for e in ledger.get("held", [])]
            waiting = [(e["kind"], e["memory_mb"]) for e in ledger.get("waiting", [])]
            timeline.append(
                {
                    "t": round(now - started),
                    "held": held,
                    "waiting": waiting,
                    "held_mb": ledger.get("held_mb"),
                    "mem_available_mb": sessions_load.mem_available_mb(),
                }
            )
            peak_running = max(peak_running, len(held))
            if all(j["last"]["status"] in TERMINAL for j in jobs.values()):
                break
            if now - started > args.timeout:
                break
            time.sleep(5)
    finally:
        stop.set()
    summary: dict[str, Any] = {
        "wall_seconds": round(time.time() - started),
        "min_mem_available_mb": low["mb"],
        "max_held_reservations": peak_running,
        "max_held_mb": max((t["held_mb"] or 0) for t in timeline),
        "max_waiting": max(len(t["waiting"]) for t in timeline),
        "kinds_held_together": sorted(
            {tuple(sorted({k for k, _ in t["held"]})) for t in timeline if t["held"]},
            key=len,
        )[-1:],
        "jobs": {},
        "timeline": timeline,
    }
    for name, job in jobs.items():
        detail = job["last"]
        summary["jobs"][name] = {
            "id": job["id"],
            "status": detail["status"],
            "error": (detail.get("error_message") or "")[:400] or None,
            "started_after_seconds": (
                round(job["active_at"] - job["submitted"]) if "active_at" in job else None
            ),
            "finished_after_seconds": (
                round(job["done_at"] - job["submitted"]) if "done_at" in job else None
            ),
            "duration_seconds": detail.get("duration_seconds"),
        }
    mixed.setdefault("created", {}).update(
        {name: {"kind": job["kind"], "id": job["id"]} for name, job in jobs.items()}
    )
    return summary


def cleanup(client: Any, state: dict[str, Any]) -> None:
    mixed = state.get("mixed") or {}
    for name, job in (mixed.get("created") or {}).items():
        if job["kind"] == "export":
            detail = client.ok(client.get(f"/v1/exports/{job['id']}"))
            response = client.post(
                f"/v1/exports/{job['id']}/delete",
                json={
                    "confirm_name": f"{detail['target']}-{job['id'][:8]}",
                    "reason": "karisik yuk testi",
                },
            )
            print("disa aktarim", name, response.status_code)
        elif job["kind"] == "training":
            detail = client.ok(client.get(f"/v1/training/jobs/{job['id']}"))
            response = client.post(
                f"/v1/training/jobs/{job['id']}/delete",
                json={"confirm_name": detail["name"], "reason": "karisik yuk testi"},
            )
            print("egitim", response.status_code)
    if mixed.get("corpus_id"):
        response = client.delete(
            f"/v1/rag/corpora/{mixed['corpus_id']}",
            json={"confirm_name": mixed["corpus_name"], "reason": "karisik yuk testi"},
        )
        print("korpus", response.status_code)
    if mixed.get("suite_id"):
        response = client.post(
            f"/v1/evaluation-suites/{mixed['suite_id']}/delete",
            json={"confirm_name": mixed["suite_name"], "reason": "karisik yuk testi"},
        )
        print("metrik seti", response.status_code)
    if mixed.get("rag_dataset_id"):
        response = client.post(
            f"/v1/datasets/{mixed['rag_dataset_id']}/delete",
            json={"confirm_name": mixed["rag_dataset_name"], "reason": "karisik yuk testi"},
        )
        print("veri seti", response.status_code)
    state.pop("mixed", None)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", type=Path, required=True)
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=2 * 3600)
    parser.add_argument("command", choices=["kur", "kostur", "temizle"])
    args = parser.parse_args()
    client = platform_arm.api(args.backend)
    state_path = args.bench / "state.json"
    state = platform_arm.load(state_path)
    try:
        if args.command == "kur":
            print(json.dumps(setup(client, args, state), ensure_ascii=False))
        elif args.command == "kostur":
            result = run(client, args, state)
            (args.bench / "mixed.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
            print(
                json.dumps({k: v for k, v in result.items() if k != "timeline"}, ensure_ascii=False)
            )
        else:
            cleanup(client, state)
    finally:
        platform_arm.save(state_path, state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
