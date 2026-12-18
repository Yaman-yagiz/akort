"""Benchmark data: 2,500 examples with context from Turkish Dolly (messages format).

Source: atasoglu/databricks-dolly-15k-tr (CC BY-SA 3.0; the Turkish translation of
databricks-dolly-15k). Only categories that have a context and whose answer comes
from the context are taken (closed_qa, information_extraction, summarization), so
that the quality measured with ROUGE-L is meaningful. Selection and splitting are
deterministic; the platform puts the same rows in the same split
(`app.services.dataset_split`, seed 42).

Output (under `--out`):
  dataset.jsonl            the file uploaded to the platform
  train.jsonl / validation.jsonl / test.jsonl   the splits the plain scripts read
  manifest.json            counts, content and split summaries
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import urllib.request
from pathlib import Path

SOURCE = (
    "https://huggingface.co/datasets/atasoglu/databricks-dolly-15k-tr/resolve/main/"
    "databricks-dolly-15k-tr.jsonl"
)
CATEGORIES = {"closed_qa", "information_extraction", "summarization"}
# With the Qwen2.5 tokenizer Turkish is ~3.5 characters/token: 2,800 characters fit
# in 1,024 tokens (prompt + answer + chat template).
MAX_CHARS = 2800
ROWS = 2500
SEED = 42


def read_objects(text: str) -> list[dict[str, str]]:
    """In the source file, about every 1,000 lines two objects are glued on one line (`}{`)."""
    decoder = json.JSONDecoder()
    items: list[dict[str, str]] = []
    position = 0
    while True:
        while position < len(text) and text[position] in " \r\n\t":
            position += 1
        if position >= len(text):
            return items
        item, position = decoder.raw_decode(text, position)
        items.append(item)


def to_messages(item: dict[str, str]) -> dict[str, object]:
    prompt = f"{item['instruction'].strip()}\n\nMetin:\n{item['context'].strip()}"
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": item["response"].strip()},
        ]
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", type=Path, required=True, help="the backend/ directory")
    args = parser.parse_args()
    sys.path.insert(0, str(args.backend))
    from app.services.dataset_split import (
        SplitConfig,
        assign_splits,
        compute_content_hash,
        compute_split_hash,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    raw_path = args.out / "source.jsonl"
    if not raw_path.exists():
        urllib.request.urlretrieve(SOURCE, raw_path)  # noqa: S310  fixed https URL
    source_sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    items = read_objects(raw_path.read_text(encoding="utf-8"))
    eligible = [
        item
        for item in items
        if item.get("category") in CATEGORIES
        and (item.get("context") or "").strip()
        and (item.get("response") or "").strip()
        and len(item["instruction"]) + len(item["context"]) + len(item["response"]) <= MAX_CHARS
    ]
    random.Random(SEED).shuffle(eligible)
    rows = [to_messages(item) for item in eligible[:ROWS]]

    with (args.out / "dataset.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    config = SplitConfig()
    assignments, summary = assign_splits(rows, config)
    by_split: dict[str, list[dict[str, object]]] = {"train": [], "validation": [], "test": []}
    for row, split in zip(rows, assignments, strict=True):
        by_split[split].append(row)
    for split, split_rows in by_split.items():
        with (args.out / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in split_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "source": SOURCE,
        "source_sha256": source_sha,
        "license": "CC BY-SA 3.0",
        "categories": sorted(CATEGORIES),
        "eligible": len(eligible),
        "rows": len(rows),
        "splits": {name: len(value) for name, value in by_split.items()},
        "content_hash": compute_content_hash(rows),
        "split_hash": compute_split_hash(rows, assignments, config),
        "split_summary": summary,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["splits"]), manifest["split_hash"][:12])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
