"""Platform arm: runs training through the Akort API with the same data and recipe.

The same as what a user does in the UI: project, dataset upload and validation,
tokenization preview, training job; then the files of the registered version are
downloaded with an expiring URL (for the independent scorer).

  python platform_arm.py --backend <backend/> --data <data> --state state.json setup
  python platform_arm.py ... train --training-backend hf --name hf
  python platform_arm.py ... download --name hf --dest <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_NAME = "Kiyaslama: Akort ve saf kutuphaneler"
BASE_MODEL = "qwen2.5-1.5b-instruct"


def api(backend: Path) -> Any:
    sys.path.insert(0, str(backend))
    from tests_live.conftest import Api, _admin_credentials

    return Api(*_admin_credentials())


def load(state: Path) -> dict[str, Any]:
    return json.loads(state.read_text()) if state.exists() else {}


def save(state: Path, data: dict[str, Any]) -> None:
    state.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def items(body: Any) -> list[dict[str, Any]]:
    return body["items"] if isinstance(body, dict) and "items" in body else body


def wait(probe: Any, *, timeout: float, interval: float = 5.0, what: str) -> Any:
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = probe()
        if value is not None:
            return value
        time.sleep(interval)
    raise TimeoutError(what)


def setup(client: Any, data_dir: Path, state: dict[str, Any]) -> None:
    projects = items(client.ok(client.get("/v1/projects", params={"limit": 200})))
    project = next((p for p in projects if p["name"] == PROJECT_NAME), None)
    if project is None:
        project = client.ok(
            client.post(
                "/v1/projects",
                json={
                    "name": PROJECT_NAME,
                    "description": (
                        "Platform training vs plain TRL/Unsloth scripts, and a platform session "
                        "vs plain vLLM/TensorRT-LLM serving, with the same data and recipe."
                    ),
                    "domain": "general",
                },
            ),
            201,
        )
    state["project_id"] = project["id"]
    manifest = json.loads((data_dir / "manifest.json").read_text())
    if not state.get("version_id"):
        dataset = client.ok(
            client.post(
                "/v1/datasets",
                json={
                    "project_id": project["id"],
                    "name": "Turkce Dolly baglamli 2500",
                    "task_type": "llm-sft",
                    "dataset_format": "messages",
                    "license": "cc-by-sa-3.0",
                    "modality": "text",
                    "description": (
                        "atasoglu/databricks-dolly-15k-tr: closed_qa, information_extraction, "
                        "summarization; 2,500 rows chosen with seed 42."
                    ),
                },
            ),
            201,
        )
        version_id = dataset["latest_version"]["id"]
        payload = (data_dir / "dataset.jsonl").read_bytes()
        client.ok(
            client.post(
                f"/v1/dataset-versions/{version_id}/files",
                files={"file": ("dataset.jsonl", payload, "application/json")},
                data={"role": "raw"},
            ),
            201,
        )
        client.ok(
            client.post(
                f"/v1/dataset-versions/{version_id}/validate",
                json={
                    "split_config": {
                        "train_ratio": 0.8,
                        "validation_ratio": 0.1,
                        "test_ratio": 0.1,
                        "seed": 42,
                    },
                    "leakage_threshold": 0.8,
                },
            )
        )
        state["dataset_id"] = dataset["id"]
        state["version_id"] = version_id

    def ready() -> dict[str, Any] | None:
        version = client.ok(client.get(f"/v1/dataset-versions/{state['version_id']}"))
        if version["status"] == "invalid":
            raise RuntimeError(json.dumps(version.get("validation_errors_json"))[:800])
        return version if version["status"] == "ready" else None

    version = wait(ready, timeout=900, what="dataset")
    state["platform_split_hash"] = version.get("split_hash")
    state["platform_content_hash"] = version.get("content_hash")
    state["split_matches"] = version.get("split_hash") == manifest["split_hash"]
    models = items(client.ok(client.get("/v1/base-models", params={"limit": 200})))
    state["base_model_id"] = next(m["id"] for m in models if m["key"] == BASE_MODEL)
    print(json.dumps({k: state[k] for k in ("project_id", "version_id", "split_matches")}))


def train(client: Any, state: dict[str, Any], *, name: str, config: dict[str, Any]) -> None:
    body = {
        "template_key": "llm-sft-lora",
        "config": config,
        "dataset_version_id": state["version_id"],
        "base_model_id": state["base_model_id"],
    }
    preview = client.ok(client.post("/v1/training/tokenization-preview", json=body))
    preflight = client.ok(
        client.post("/v1/training/preflight", json={**body, "project_id": state["project_id"]})
    )
    submitted = time.time()
    job = client.ok(
        client.post(
            "/v1/training/jobs",
            json={
                **body,
                "project_id": state["project_id"],
                "name": f"kiyaslama-{name}",
                "fine_tuned_model_name": f"kiyaslama-{name}",
                "tokenization_preview_fingerprint": preview["fingerprint"],
                "tags": ["kiyaslama"],
            },
        ),
        201,
    )
    print("job:", job["id"], "backend:", job.get("training_backend"), flush=True)

    def finished() -> dict[str, Any] | None:
        current = client.ok(client.get(f"/v1/training/jobs/{job['id']}"))
        return current if current["status"] in {"completed", "failed", "cancelled"} else None

    final = wait(finished, timeout=4 * 3600, interval=10, what="training")
    returned = time.time()
    run = (final.get("run") or {}) if isinstance(final.get("run"), dict) else {}
    run_id = run.get("id")
    if not run_id:
        runs = items(client.ok(client.get("/v1/runs", params={"job_id": job["id"]})))
        run_id = runs[0]["id"]
    state.setdefault("jobs", {})[name] = {
        "job_id": job["id"],
        "run_id": run_id,
        "submitted_wall": submitted,
        "returned_wall": returned,
        "preflight": preflight,
        "job": final,
        "run": client.ok(client.get(f"/v1/runs/{run_id}")),
        "metrics": client.ok(client.get(f"/v1/runs/{run_id}/metrics")),
        "logs": client.ok(client.get(f"/v1/runs/{run_id}/logs", params={"limit": 5000})),
    }
    print(
        name, final["status"], final.get("error_message"), "duration", round(returned - submitted)
    )


# What serving and scoring need: adapter and tokenizer (not the optimizer state).
ADAPTER_FILES = {
    "adapter_config.json",
    "adapter_model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
}


def download(client: Any, state: dict[str, Any], *, name: str, dest: Path) -> None:
    entry = state["jobs"][name]
    versions = items(
        client.ok(
            client.get(
                "/v1/model-versions",
                params={"project_id": state["project_id"], "source_run_id": entry["run_id"]},
            )
        )
    )
    version = versions[0]
    tree = client.ok(client.get(f"/v1/model-versions/{version['id']}/files"))
    dest.mkdir(parents=True, exist_ok=True)
    for node in tree["files"]:
        if node["name"] not in ADAPTER_FILES:
            continue
        link = client.ok(
            client.get(
                f"/v1/model-versions/{version['id']}/download-url",
                params={"path": node["path"], "bucket": node.get("bucket") or ""},
            )
        )
        # The expiring S3 URL the platform hands out (http/https).
        urllib.request.urlretrieve(link["url"], dest / node["name"])  # noqa: S310
    entry["model_version_id"] = version["id"]
    print("downloaded:", sorted(p.name for p in dest.iterdir()))


def serve(client: Any, state: dict[str, Any], *, name: str, out: Path, backend: Path) -> None:
    """Platform session: open it, platform capacity measurement, same load via the API proxy."""
    import os
    import subprocess

    version_id = state["jobs"][name]["step254_version_id"]
    record = client.ok(
        client.post(
            "/v1/inference/sessions",
            json={
                "project_id": state["project_id"],
                "name": f"kiyaslama-{name}",
                "model_version_id": version_id,
            },
        ),
        201,
    )
    requested = time.time()

    def ready() -> dict[str, Any] | None:
        current = client.ok(client.get(f"/v1/inference/sessions/{record['id']}"))
        if current["status"] in {"failed", "stopped"}:
            raise RuntimeError(f"session {current['status']}: {current.get('error_message')}")
        return current if current["status"] == "ready" else None

    session = wait(ready, timeout=1200, interval=3, what="session")
    result: dict[str, Any] = {
        "session_id": record["id"],
        "ready_seconds": round(time.time() - requested, 1),
        "load_seconds": session.get("load_seconds"),
        "config": session.get("config_json"),
        "served_model_name": session["served_model_name"],
    }
    try:
        bench = client.ok(
            client.post(f"/v1/inference/sessions/{record['id']}/benchmarks", json={}), 201
        )

        def measured() -> dict[str, Any] | None:
            current = client.ok(client.get(f"/v1/inference/benchmarks/{bench['id']}"))
            if current["status"] == "failed":
                raise RuntimeError(f"measurement: {current.get('error_message')}")
            return current if current["status"] == "completed" else None

        result["platform_benchmark"] = wait(measured, timeout=1800, interval=5, what="measurement")[
            "results_json"
        ]
        token = client.client.headers["Authorization"].split(" ", 1)[1]
        proxy = out.parent / f"{out.stem}-proxy.json"
        subprocess.run(  # noqa: S603  fixed argument list, no shell
            [
                sys.executable,
                str(Path(__file__).with_name("loadgen.py")),
                "--backend",
                str(backend),
                "--url",
                f"http://localhost:8000/api/v1/inference/sessions/{record['id']}",
                "--model",
                session["served_model_name"],
                "--out",
                str(proxy),
            ],
            check=True,
            env={**os.environ, "LOADGEN_BEARER": token},
        )
        result["proxy_loadgen"] = json.loads(proxy.read_text())
    finally:
        client.post(f"/v1/inference/sessions/{record['id']}/stop")
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in result.items() if k in {"ready_seconds", "load_seconds"}}))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup")
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--name", required=True)
    train_parser.add_argument("--config", required=True, help="JSON")
    download_parser = sub.add_parser("download")
    download_parser.add_argument("--name", required=True)
    download_parser.add_argument("--dest", type=Path, required=True)
    serve_parser = sub.add_parser("serve")
    serve_parser.add_argument("--name", required=True)
    serve_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    client = api(args.backend)
    state = load(args.state)
    try:
        if args.command == "setup":
            setup(client, args.data, state)
        elif args.command == "train":
            train(client, state, name=args.name, config=json.loads(args.config))
        elif args.command == "download":
            download(client, state, name=args.name, dest=args.dest)
        elif args.command == "serve":
            serve(client, state, name=args.name, out=args.out, backend=args.backend)
    finally:
        save(args.state, state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
