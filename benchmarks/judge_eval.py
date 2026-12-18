"""Evaluating small models with a large judge model (the platform's LLM-as-a-judge).

Sets up an evaluation suite with a judge in the benchmark project (test split, fixed
sample count) and measures the given model versions or inference sessions one after
another. Each result's summary is written to `judge.json` right away: word metrics,
judge score and confidence interval, the judge's validity verdict and checks, duration.

  python judge_eval.py --backend <backend/> --state state.json suite --judge <hf_id>
  python judge_eval.py ... run --name q7b [--version <id> | --session <id>]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))
import platform_arm

RUBRIC = [
    {
        "key": "dogruluk",
        "description": "Yanit, sorudaki baglama ve beklenen cevaba gore dogru mu?",
    },
    {"key": "aciklik", "description": "Yanit eksiksiz, kisa ve anlasilir Turkce mi?"},
]
TERMINAL = {"completed", "failed", "cancelled"}


def suite(client: Any, state: dict[str, Any], *, judge: str, samples: int, name: str) -> None:
    models = platform_arm.items(client.ok(client.get("/v1/base-models", params={"limit": 200})))
    # The production model is preferred; a judge cataloged for inference only (NVFP4)
    # can also be chosen, in which case the evaluation needs a judge session.
    candidates = [m for m in models if m["hf_id"] == judge]
    judge_id = next(
        (m["id"] for m in candidates if "llm-sft" in m["task_types"]), candidates[0]["id"]
    )
    created = client.ok(
        client.post(
            "/v1/evaluation-suites",
            json={
                "project_id": state["project_id"],
                "name": name,
                "task_type": "llm-sft",
                "dataset_version_id": state["version_id"],
                "metric_config": {
                    "split": "test",
                    "max_samples": samples,
                    "generation_max_new_tokens": 256,
                    "judge": {
                        "enabled": True,
                        "base_model_id": judge_id,
                        "rubric": RUBRIC,
                        "scale": [1, 5],
                        "reference_probe": 20,
                        "position_probe": 20,
                    },
                },
            },
        ),
        201,
    )
    state.setdefault("judge_suites", {})[name] = {"id": created["id"], "judge": judge}
    print("set:", created["id"], judge)


def summarize(detail: dict[str, Any]) -> dict[str, Any]:
    results = detail.get("results_json") or {}
    return {
        "status": detail["status"],
        "error": (detail.get("error_message") or "")[:800] or None,
        "wall_seconds": detail.get("_wall_seconds"),
        "metrics": results.get("metrics"),
        "judge": results.get("judge"),
    }


def run(
    client: Any,
    state: dict[str, Any],
    *,
    suite_name: str,
    name: str,
    version: str | None,
    session: str | None,
    judge_session: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {"suite_id": state["judge_suites"][suite_name]["id"], "baseline": "none"}
    if judge_session:
        body["judge_session_id"] = judge_session
    if session:
        body["inference_session_id"] = session
    else:
        body["model_version_id"] = version
    started = time.monotonic()
    created = client.ok(client.post("/v1/evaluation-runs", json=body), 201)
    print("evaluation:", created["id"], flush=True)

    def done() -> dict[str, Any] | None:
        detail = client.ok(client.get(f"/v1/evaluation-runs/{created['id']}"))
        return detail if detail["status"] in TERMINAL else None

    detail = platform_arm.wait(done, timeout=6 * 3600, interval=15, what="evaluation")
    detail["_wall_seconds"] = round(time.monotonic() - started)
    entry = {"eval_run_id": created["id"], "target": body, **summarize(detail)}
    state.setdefault("judge_runs", {})[f"{suite_name}:{name}"] = {
        "summary": entry,
        "results": detail.get("results_json"),
    }
    return entry


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("suite")
    p.add_argument("--judge", required=True)
    p.add_argument("--samples", type=int, default=60)
    p.add_argument("--name", default="yargic-32b")
    p = sub.add_parser("run")
    p.add_argument("--suite", default="yargic-32b")
    p.add_argument("--name", required=True)
    p.add_argument("--version")
    p.add_argument(
        "--job", help="name of the training job in state.json; the version is found from it"
    )
    p.add_argument("--session")
    p.add_argument("--judge-session", help="a ready inference session for the judge to run on")
    args = parser.parse_args()

    client = platform_arm.api(args.backend)
    state = platform_arm.load(args.state)
    out = args.state.with_name("judge.json")
    summary = json.loads(out.read_text()) if out.exists() else {}
    try:
        if args.command == "suite":
            suite(client, state, judge=args.judge, samples=args.samples, name=args.name)
        else:
            if args.job and not args.version:
                run_id = state["jobs"][args.job]["run_id"]
                versions = platform_arm.items(
                    client.ok(
                        client.get(
                            "/v1/model-versions",
                            params={"project_id": state["project_id"], "source_run_id": run_id},
                        )
                    )
                )
                args.version = versions[0]["id"]
            entry = run(
                client,
                state,
                suite_name=args.suite,
                name=args.name,
                version=args.version,
                session=args.session,
                judge_session=args.judge_session,
            )
            summary[f"{args.suite}:{args.name}"] = entry
            print(json.dumps(entry, ensure_ascii=False)[:2000])
    finally:
        platform_arm.save(args.state, state)
        out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
