"""Leakage (near-duplicate) scan between train/validation/test (Section 6.5).

Method: MinHash + LSH over normalised 5-gram shingles.
If `datasketch` is installed LSH is used; otherwise it falls back to an exact
Jaccard comparison over the same shingle set (enough for small datasets).
"""

from __future__ import annotations

import json
from typing import Any

from app.core.logging import get_logger
from app.services import metrics_compute as mc

log = get_logger(__name__)

SHINGLE_SIZE = 5
NUM_PERM = 128
DEFAULT_THRESHOLD = 0.8
MAX_REPORTED_PAIRS = 50
# Limit the scan cost on very large datasets.
MAX_ROWS_FOR_EXACT_FALLBACK = 5000


def normalize_text(text: str) -> str:
    """The SAME folding as the normalized answer metrics (`mc.normalize_text`).

    This scan used to fold with its own `casefold()`. In Python, `"İ".casefold()`
    is "i" followed by a combining dot (U+0307); the punctuation filter then
    turned that dot into a space, so "İSTANBUL" became "i stanbul" and no longer
    matched "istanbul", and "IRMAK" ("irmak") did not match "ırmak". A Turkish
    test row that differed from a training row only in letter case slipped past
    the scan. The metric side folds I/İ/ı correctly; two definitions had drifted
    apart, so there is now one.
    """
    return mc.normalize_text(text)


def shingles(text: str, size: int = SHINGLE_SIZE) -> set[str]:
    tokens = normalize_text(text).split()
    if len(tokens) < size:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    intersection = len(a & b)
    if intersection == 0:
        return 0.0
    return intersection / len(a | b)


def _join(*parts: Any) -> str:
    return " ".join(str(part) for part in parts if part not in (None, ""))


def _messages_text(row: dict[str, Any]) -> str:
    return " ".join(str(m.get("content", "")) for m in row.get("messages") or [])


def _tabular_text(row: dict[str, Any]) -> str:
    """Fingerprint of a table row: feature name + value (label excluded).

    If the same feature vector is in both train and test, the model has seen it
    in training whatever its label; that is leakage.
    """
    features = sorted(
        (key, value) for key, value in row.items() if not key.startswith("__") and key != "label"
    )
    return " ".join(f"{key} {value}" for key, value in features)


# Format -> MEANINGFUL text representation of the row. There used to be a single
# key chain and preference, rerank-pair, token-classification, tabular and
# image-classification rows fell back to EMPTY text: the leakage scan was
# effectively off for these formats and 39 of 40 rows counted as "duplicates".
_FORMAT_TEXT: dict[str, Any] = {
    "text-classification": lambda r: _join(r.get("text")),
    "raw-text": lambda r: _join(r.get("text")),
    "instruction": lambda r: _join(r.get("instruction"), r.get("input"), r.get("output")),
    "messages": _messages_text,
    "sharegpt": _messages_text,
    "preference": lambda r: _join(r.get("prompt"), r.get("chosen"), r.get("rejected")),
    "embedding-triplet": lambda r: _join(r.get("anchor"), r.get("positive")),
    "rerank-pair": lambda r: _join(r.get("query"), r.get("document")),
    "token-classification": lambda r: " ".join(str(t) for t in r.get("tokens") or []),
    "asr-manifest": lambda r: _join(r.get("text")),
    "audio-classification": lambda r: _join(r.get("audio_path")),
    "image-classification": lambda r: _join(r.get("image_path")),
    "tabular": _tabular_text,
}


def _fallback_text(row: dict[str, Any]) -> str:
    """Row of unknown format: known fields, otherwise the whole content."""
    if "text" in row:
        return str(row["text"])
    if "messages" in row:
        return _messages_text(row)
    if "instruction" in row:
        return _join(row.get("instruction"), row.get("input"), row.get("output"))
    if "prompt" in row:
        return _join(row.get("prompt"), row.get("chosen"), row.get("rejected"))
    if "anchor" in row:
        return _join(row.get("anchor"), row.get("positive"))
    if "query" in row:
        return _join(row.get("query"), row.get("document"))
    if "tokens" in row:
        return " ".join(str(t) for t in row.get("tokens") or [])
    if "transcript" in row:
        return str(row["transcript"])
    for field in ("image_path", "audio_path"):
        if row.get(field):
            return str(row[field])
    # If there is no familiar field, the row itself: empty text is NEVER produced,
    # because empty text makes every row a "duplicate" of the others.
    payload = {k: v for k, v in row.items() if not k.startswith("__")}
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def row_text(row: dict[str, Any], dataset_format: str | None = None) -> str:
    """Text representation of a row used in the leakage and duplicate scans."""
    render = _FORMAT_TEXT.get(str(dataset_format)) if dataset_format else None
    text = render(row) if render is not None else ""
    return text if text.strip() else _fallback_text(row)


def scan_leakage(
    rows: list[dict[str, Any]],
    assignments: list[str],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    dataset_format: str | None = None,
) -> dict[str, Any]:
    """Finds near-duplicates between train and validation/test."""
    train_indices = [i for i, s in enumerate(assignments) if s == "train"]
    eval_indices = [i for i, s in enumerate(assignments) if s in {"validation", "test"}]
    if not train_indices or not eval_indices:
        return {
            "threshold": threshold,
            "method": "none",
            "pair_count": 0,
            "pairs": [],
            "leaked_eval_ratio": 0.0,
        }

    shingle_cache = {
        i: shingles(row_text(rows[i], dataset_format)) for i in train_indices + eval_indices
    }
    pairs: list[dict[str, Any]] = []
    method = "minhash-lsh"

    try:
        from datasketch import MinHash, MinHashLSH

        lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
        signatures: dict[int, Any] = {}
        for index in train_indices:
            signature = MinHash(num_perm=NUM_PERM)
            for shingle in shingle_cache[index]:
                signature.update(shingle.encode("utf-8"))
            signatures[index] = signature
            lsh.insert(str(index), signature)

        for index in eval_indices:
            signature = MinHash(num_perm=NUM_PERM)
            for shingle in shingle_cache[index]:
                signature.update(shingle.encode("utf-8"))
            for candidate in lsh.query(signature):
                train_index = int(candidate)
                score = jaccard(shingle_cache[train_index], shingle_cache[index])
                if score >= threshold:
                    pairs.append(
                        {
                            "train_index": train_index,
                            "eval_index": index,
                            "eval_split": assignments[index],
                            "similarity": round(score, 4),
                            "preview": row_text(rows[index], dataset_format)[:200],
                        }
                    )
    except ImportError:  # pragma: no cover - datasketch is always installed
        method = "exact-jaccard"
        log.warning("leakage.datasketch_missing_fallback")
        if len(train_indices) * len(eval_indices) > MAX_ROWS_FOR_EXACT_FALLBACK**2:
            return {
                "threshold": threshold,
                "method": "skipped_too_large",
                "pair_count": 0,
                "pairs": [],
                "leaked_eval_ratio": 0.0,
            }
        for eval_index in eval_indices:
            for train_index in train_indices:
                score = jaccard(shingle_cache[train_index], shingle_cache[eval_index])
                if score >= threshold:
                    pairs.append(
                        {
                            "train_index": train_index,
                            "eval_index": eval_index,
                            "eval_split": assignments[eval_index],
                            "similarity": round(score, 4),
                            "preview": row_text(rows[eval_index], dataset_format)[:200],
                        }
                    )

    leaked_eval = {p["eval_index"] for p in pairs}
    pairs.sort(key=lambda p: p["similarity"], reverse=True)
    return {
        "threshold": threshold,
        "method": method,
        "pair_count": len(pairs),
        "pairs": pairs[:MAX_REPORTED_PAIRS],
        "truncated": len(pairs) > MAX_REPORTED_PAIRS,
        "leaked_eval_count": len(leaked_eval),
        "leaked_eval_ratio": round(len(leaked_eval) / max(1, len(eval_indices)), 4),
    }


def scan_internal_duplicates(
    rows: list[dict[str, Any]],
    *,
    threshold: float = 0.95,
    dataset_format: str | None = None,
) -> dict[str, Any]:
    """Counts exact duplicates within the dataset itself."""
    seen: dict[str, int] = {}
    duplicates = 0
    for row in rows:
        normalized = normalize_text(row_text(row, dataset_format))
        if normalized in seen:
            duplicates += 1
        else:
            seen[normalized] = 1
    return {
        "exact_duplicate_count": duplicates,
        "unique_ratio": round(len(seen) / max(1, len(rows)), 4),
        "threshold": threshold,
    }
