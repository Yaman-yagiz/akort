"""Independent scorer: measures each arm's adapter the same way on the same test set.

It is independent of the platform's evaluator: generation with vLLM (greedy, at most
256 tokens, the model's chat template), scores with the rules written here:

  rougeL     word-level LCS F1 (Unicode lowercase, punctuation split off)
  token_f1   SQuAD-style word overlap F1
  exact      normalized exact match

  python score.py --model Qwen/Qwen2.5-1.5B-Instruct --test test.jsonl \
      --adapter platform=/x/platform --adapter trl=/x/trl --out scores.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).replace("I", "ı").replace("İ", "i").lower()
    return _TOKEN.findall(text)


def lcs(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(b, 1):
            current.append(previous[j - 1] + 1 if x == y else max(previous[j], current[-1]))
        previous = current
    return previous[-1]


def rouge_l(prediction: str, reference: str) -> float:
    p, r = tokens(prediction), tokens(reference)
    common = lcs(p, r)
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


def token_f1(prediction: str, reference: str) -> float:
    p, r = Counter(tokens(prediction)), Counter(tokens(reference))
    overlap = sum((p & r).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / sum(p.values()), overlap / sum(r.values())
    return 2 * precision * recall / (precision + recall)


def summarize(rows: list[dict]) -> dict:
    count = len(rows)
    return {
        "count": count,
        "rougeL": round(sum(r["rougeL"] for r in rows) / count, 4),
        "token_f1": round(sum(r["token_f1"] for r in rows) / count, 4),
        "exact": round(sum(r["exact"] for r in rows) / count, 4),
        "mean_output_words": round(sum(len(tokens(r["prediction"])) for r in rows) / count, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--adapter", action="append", default=[], help="name=path")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.7)
    # On unified memory (DGX Spark) vLLM's memory profile is unreliable; the KV size
    # is given in bytes and the ratio is kept only for the startup check.
    parser.add_argument("--kv-cache-memory-bytes", type=int, default=None)
    args = parser.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    rows = [json.loads(line) for line in args.test.read_text(encoding="utf-8").splitlines() if line]
    conversations = [row["messages"][:-1] for row in rows]
    references = [row["messages"][-1]["content"] for row in rows]
    llm = LLM(
        model=args.model,
        enable_lora=bool(args.adapter),
        max_lora_rank=64,
        max_model_len=2048,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=42,
        **(
            {"kv_cache_memory_bytes": args.kv_cache_memory_bytes}
            if args.kv_cache_memory_bytes
            else {}
        ),
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    arms = [("base", None)] + [tuple(item.split("=", 1)) for item in args.adapter]
    missing = [
        path for _name, path in arms if path and not Path(path, "adapter_config.json").exists()
    ]
    if missing:
        raise SystemExit(f"adapter not found: {missing}")
    results: dict[str, dict] = {}
    for number, (name, path) in enumerate(arms, 1):
        request = LoRARequest(name, number, str(path)) if path else None
        started = time.time()
        outputs = llm.chat(conversations, sampling, lora_request=request, use_tqdm=False)
        seconds = time.time() - started
        scored = []
        for output, reference in zip(outputs, references, strict=True):
            prediction = output.outputs[0].text.strip()
            scored.append(
                {
                    "prediction": prediction,
                    "reference": reference,
                    "rougeL": rouge_l(prediction, reference),
                    "token_f1": token_f1(prediction, reference),
                    "exact": float(tokens(prediction) == tokens(reference)),
                }
            )
        results[name] = {
            **summarize(scored),
            "generation_seconds": round(seconds, 1),
            "examples": scored[:5],
            "per_example": [round(r["rougeL"], 4) for r in scored],
        }
        print(
            name,
            json.dumps(
                {k: v for k, v in results[name].items() if k not in {"examples", "per_example"}}
            ),
        )
        # Written after every arm: if a later arm fails the measured ones remain.
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
