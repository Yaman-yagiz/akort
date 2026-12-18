"""Retrieval indexing container (ADR-0012).

Why a separate container: the API and the workers share the same 1.4 GB
image. Adding `sentence-transformers` + `torch` would grow it to ~4 GB,
paid on every deployment. Embedding generation is a heavy compute job
like training; it takes the same path as the rest of the platform.

It has two modes:

  `embed`  : /workspace/data/chunks.jsonl -> output/embeddings.jsonl
             ({"ordinal": int, "text": str}) -> ({"ordinal": int, "vector": [...]})
  `rerank` : /workspace/data/pairs.jsonl  -> output/scores.jsonl
             ({"id": int, "query": str, "document": str}) -> ({"id": int, "score": float})

Both modes write /workspace/output/meta.json.

In `embed` mode two measurements are written to meta.json; both are stored
in the index record so a later reader knows HOW the vectors were produced:

  - Prefix policy: the e5 family expects the prefix "passage: " for
    documents and "query: " for queries (the format the model was trained
    on). The previous version added no prefix and under-measured e5 models
    (e5-base recall@10 0.888 -> 0.912 with prefix; BUG-rag-7). Configured
    by `text_role` (passage | query) and `prefix_policy` (auto | none | e5).
  - Truncation: texts longer than the model's `max_seq_length` are
    SILENTLY truncated. MiniLM (128 tokens) truncated 79% of 4000-character
    chunks and nothing said so. Truncated texts are counted with the
    model's own tokenizer.

Exit codes follow the same contract as the training container:
0 success, 1 general error, 2 out of memory, 3 cancelled.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, "/app")

from common.reporter import (
    DATA_DIR,
    EXIT_CANCELLED,
    EXIT_ERROR,
    EXIT_OOM,
    EXIT_SUCCESS,
    OUTPUT_DIR,
    WORKSPACE,
    Reporter,
    ReporterConfig,
    is_oom_error,
    load_config,
    set_seed,
)

BATCH = 64

# --- Prefix policy -----------------------------------------------------------

TEXT_ROLES = ("passage", "query")

# Prefix added to the text, by model family. Only families whose format is
# known FOR CERTAIN are listed; others get no prefix (previous behaviour).
PREFIX_POLICIES: dict[str, dict[str, str]] = {
    "none": {"passage": "", "query": ""},
    # intfloat/e5-*, intfloat/multilingual-e5-*: required by the model card.
    "e5": {"passage": "passage: ", "query": "query: "},
}

_E5_NAME = re.compile(r"(?:^|[-_.])e5(?:$|[-_.])")


def resolve_prefix_policy(model_ref: str) -> str:
    """Derive the prefix policy from the model reference.

    A repo name (or last part of a local path) with an "e5" segment means
    the e5 family: "intfloat/multilingual-e5-small", "intfloat/e5-base-v2".
    "-instruct" versions need a different format (query "Instruct: ...\\nQuery: ",
    document without prefix); that format needs a task description, so it
    is not invented here and gets no prefix.
    """
    name = model_ref.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].lower()
    if "instruct" in name:
        return "none"
    if _E5_NAME.search(name):
        return "e5"
    return "none"


def prefix_for(policy: str, role: str) -> str:
    """Prefix to add for a policy and text role; an unknown value is an error."""
    if policy not in PREFIX_POLICIES:
        raise ValueError(f"Unknown prefix policy: {policy!r}")
    if role not in TEXT_ROLES:
        raise ValueError(f"Unknown text role: {role!r}")
    return PREFIX_POLICIES[policy][role]


# --- Truncation measurement --------------------------------------------------


def count_tokens(tokenizer: Callable[..., Any], texts: Sequence[str]) -> list[int]:
    """Token count of each text with the model's OWN tokenizer, without truncation.

    Special tokens (CLS/SEP) are included; `max_seq_length` counts them too.
    """
    encoded = tokenizer(list(texts), add_special_tokens=True, truncation=False, verbose=False)
    return [len(ids) for ids in encoded["input_ids"]]


def truncation_stats(token_counts: Sequence[int], max_seq_length: int | None) -> dict[str, Any]:
    """How many texts exceed the model's max sequence length and how much is seen.

    `seen_fraction_mean`: mean over texts of the share of tokens the model
    sees (`min(1, max_seq_length / token_count)`).
    """
    counts = [int(n) for n in token_counts]
    if not max_seq_length or not counts:
        return {
            "max_seq_length": int(max_seq_length) if max_seq_length else None,
            "text_count": len(counts),
            "truncated_count": None,
            "truncated_ratio": None,
            "token_count_max": max(counts) if counts else None,
            "seen_fraction_mean": None,
        }
    limit = int(max_seq_length)
    truncated = sum(1 for n in counts if n > limit)
    return {
        "max_seq_length": limit,
        "text_count": len(counts),
        "truncated_count": truncated,
        "truncated_ratio": round(truncated / len(counts), 4),
        "token_count_max": max(counts),
        "seen_fraction_mean": round(
            sum(min(1.0, limit / n) if n else 1.0 for n in counts) / len(counts), 4
        ),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def assert_hub_reference(model_ref: str, source: str) -> None:
    """A hub-sourced reference must not resolve to a LOCAL path (defence in depth).

    `SentenceTransformer`/`CrossEncoder` try the given string as a local path
    first: an `org/name` string (for example `volumes/workspaces`) is loaded
    as a directory if it exists in the working directory. The API checks
    the format but cannot see the file system; the final decision is made in
    the process that loads. A local path from the catalog
    (`source="catalog"`, defined by an admin) is exempt.
    """
    if source == "catalog":
        return
    expanded = os.path.expanduser(model_ref)
    if os.path.isabs(expanded) or os.path.exists(expanded):
        raise ValueError(
            f"The model reference resolves to a local path ({model_ref!r}); hub "
            "references are loaded only from a Hugging Face repository."
        )


def resolve_model_reference(model_ref: str, source: str, *, workspace: Path = WORKSPACE) -> str:
    """Return the model reference to load; check it according to its source.

    `model-version`: a fine-tuned model produced by the platform. The worker
    downloads the weights into the workspace and passes the RELATIVE
    directory name; only an existing directory inside the workspace is
    accepted (absolute paths and escaping with `..` are rejected). Other
    sources use `assert_hub_reference`.
    """
    if source == "model-version":
        root = workspace.resolve()
        candidate = (workspace / model_ref).resolve()
        if os.path.isabs(model_ref) or not candidate.is_relative_to(root):
            raise ValueError(
                f"The model version reference points outside the workspace ({model_ref!r})."
            )
        if not candidate.is_dir():
            raise ValueError(f"Model version weights not found ({model_ref!r}).")
        return str(candidate)
    assert_hub_reference(model_ref, source)
    return model_ref


def device_name(model: Any) -> str:
    """Device the model runs on (`cuda:0` -> `cuda`); written to meta.json."""
    return str(getattr(model, "device", "cpu")).split(":", 1)[0]


def main() -> int:
    spec = load_config()
    config = spec.get("config") or {}
    reporter = Reporter(ReporterConfig(artifact_prefix=spec.get("artifact_prefix", "")))
    reporter.stage("loading_model")

    try:
        set_seed(int(config.get("seed", 42)))

        requested_ref = str(spec["model_ref"])
        mode = str(spec.get("mode", "embed"))
        try:
            model_ref = resolve_model_reference(
                requested_ref, str(config.get("model_source", "hub"))
            )
        except ValueError as exc:
            reporter.error("config_error", {"message": str(exc)})
            return EXIT_ERROR
        if mode not in {"embed", "rerank"}:
            reporter.error("config_error", {"message": f"Unknown mode: {mode}"})
            return EXIT_ERROR

        normalize = bool(config.get("normalize", True))
        batch_size = int(config.get("batch_size", BATCH))
        token = os.environ.get("HF_TOKEN") or None
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        reporter.stage("training")  # the stage that means "running" in the contract

        if mode == "rerank":
            pairs = _read_jsonl(DATA_DIR / "pairs.jsonl")
            if not pairs:
                reporter.error("data_error", {"message": "The pairs file is empty."})
                return EXIT_ERROR
            reporter.log(f"Reranking {len(pairs)} pairs, model: {model_ref}")

            from sentence_transformers import CrossEncoder

            # `CrossEncoder.__init__` does NOT ACCEPT a `token`
            # parameter (sentence-transformers 3.x). The sibling class
            # `SentenceTransformer` does - this difference was missed and
            # the reranker path never worked (TypeError).
            # Authentication is passed to the sub-models via
            # `automodel_args` and `tokenizer_args`.
            auth = {"token": token} if token else {}
            cross = CrossEncoder(model_ref, automodel_args=auth, tokenizer_args=auth)
            device = device_name(cross)
            reporter.log(f"device: {device}")
            written = 0
            with (OUTPUT_DIR / "scores.jsonl").open("w", encoding="utf-8") as handle:
                for start in range(0, len(pairs), batch_size):
                    if reporter.should_stop():
                        return EXIT_CANCELLED
                    window = pairs[start : start + batch_size]
                    scores = cross.predict(
                        [(str(p["query"]), str(p["document"])) for p in window],
                        show_progress_bar=False,
                    )
                    for item, score in zip(window, scores, strict=True):
                        handle.write(
                            json.dumps({"id": int(item["id"]), "score": float(score)}) + "\n"
                        )
                    written += len(window)
                    reporter.progress(step=written, epoch=0.0, total_steps=len(pairs))

            (OUTPUT_DIR / "meta.json").write_text(
                json.dumps(
                    {
                        "model_ref": requested_ref,
                        "mode": "rerank",
                        "count": written,
                        "device": device,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            reporter.stage("done")
            reporter.log(f"Wrote {written} scores.")
            return EXIT_SUCCESS

        chunks = _read_jsonl(DATA_DIR / "chunks.jsonl")
        if not chunks:
            reporter.error("data_error", {"message": "The chunks file is empty."})
            return EXIT_ERROR
        reporter.log(f"{len(chunks)} chunks, model: {model_ref}")

        text_role = str(config.get("text_role", "passage"))
        requested_policy = str(config.get("prefix_policy", "auto"))
        # For a fine-tuned version the directory name does not tell the model
        # family; the policy is derived from the base model's name (the
        # worker passes `prefix_model_ref`).
        policy_source = str(config.get("prefix_model_ref") or model_ref)
        policy = (
            resolve_prefix_policy(policy_source) if requested_policy == "auto" else requested_policy
        )
        text_prefix = prefix_for(policy, text_role)
        reporter.log(f"prefix policy: {policy} ({text_role}: {text_prefix!r})")
        texts = [f"{text_prefix}{item['text']}" for item in chunks]

        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_ref, token=token)
        dimensions = int(model.get_sentence_embedding_dimension())
        device = device_name(model)
        reporter.log(f"embedding size: {dimensions}, device: {device}")

        # Truncation is counted BEFORE embedding, on the exact text sent to
        # the embedder (prefix included). If it cannot be counted (model
        # without a tokenizer) None is written: "no truncation" would be made up.
        max_seq_length = getattr(model, "max_seq_length", None)
        try:
            counts = count_tokens(model.tokenizer, texts)
            truncation = truncation_stats(counts, max_seq_length)
        except Exception as exc:
            reporter.log(f"could not count tokens: {type(exc).__name__}: {exc}", level="WARNING")
            truncation = truncation_stats([], max_seq_length)
        if truncation["truncated_count"]:
            reporter.log(
                f"{truncation['truncated_count']}/{truncation['text_count']} texts exceed the "
                f"model's maximum length ({truncation['max_seq_length']} tokens) and are "
                "TRUNCATED; "
                f"on average {round(100 * truncation['seen_fraction_mean'])}% of a text is seen.",
                level="WARNING",
            )
        else:
            reporter.log(f"truncation: {truncation}")

        written = 0
        with (OUTPUT_DIR / "embeddings.jsonl").open("w", encoding="utf-8") as handle:
            for start in range(0, len(chunks), batch_size):
                if reporter.should_stop():
                    reporter.log("cancellation requested; keeping the partial output.")
                    return EXIT_CANCELLED

                window = chunks[start : start + batch_size]
                vectors = model.encode(
                    texts[start : start + batch_size],
                    batch_size=batch_size,
                    normalize_embeddings=normalize,
                    show_progress_bar=False,
                )
                for item, vector in zip(window, vectors, strict=True):
                    handle.write(
                        json.dumps(
                            {
                                "ordinal": int(item["ordinal"]),
                                "vector": [round(float(v), 7) for v in vector],
                            }
                        )
                        + "\n"
                    )
                written += len(window)
                reporter.progress(
                    step=written,
                    epoch=written / max(1, len(chunks)),
                    total_steps=len(chunks),
                )

        (OUTPUT_DIR / "meta.json").write_text(
            json.dumps(
                {
                    # The requested reference: for a model version the workspace
                    # path (host path) does not leak into the response or record.
                    "model_ref": requested_ref,
                    "mode": "embed",
                    "dimensions": dimensions,
                    "count": written,
                    "normalized": normalize,
                    "text_role": text_role,
                    "prefix_policy": policy,
                    "prefixes": PREFIX_POLICIES[policy],
                    "truncation": truncation,
                    "device": device,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        reporter.stage("done")
        reporter.log(f"Wrote {written} vectors ({dimensions} dimensions).")
        return EXIT_SUCCESS

    except Exception as exc:
        if is_oom_error(exc):
            reporter.error("oom", {"message": str(exc)[:1000]})
            return EXIT_OOM
        import traceback

        reporter.error("runtime", {"message": f"{type(exc).__name__}: {exc}"[:1000]})
        reporter.log(traceback.format_exc(), level="ERROR")
        return EXIT_ERROR
    finally:
        reporter.close()


if __name__ == "__main__":
    sys.exit(main())
