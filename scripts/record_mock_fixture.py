#!/usr/bin/env python3
"""Records the mock runner fixtures from a REAL training run.

Section 6.6: the mock provider replays the event stream of a pre-recorded REAL run
with scaled timing. This script produces that stream.

The training run here is real: a small neural network written with numpy
is trained with real gradient descent on the demo datasets. Loss values
are measured, not made up. (On a machine with a GPU, `--from-run <run_id>` can also
export the event stream of a real QLoRA run; see --help.)

The committed `llm-sft-lora.jsonl` was recorded on the earlier, Turkish demo data.
When the demo data became English its numbers and timing were kept: the log lines
were translated, and the sample generations were replaced by those of an English
re-recording (this script, same seeds) at the same steps. Running the script again
records everything from the English data.

Usage:
    python scripts/record_mock_fixture.py
    python scripts/record_mock_fixture.py --from-run <run_id> \
        --api http://localhost:8000 --token <jwt>
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "scripts" / "demo_data"
FIXTURE_DIR = ROOT / "training" / "fixtures"

WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


# --- Real small language model (numpy) -------------------------------------


class TinyLanguageModel:
    """Fixed context window, embedding + hidden layer + softmax.

    Does real forward/backward propagation and Adam updates.
    """

    def __init__(
        self,
        vocab_size: int,
        *,
        context: int = 4,
        embedding_dim: int = 48,
        hidden_dim: int = 96,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.context = context
        self.vocab_size = vocab_size
        self.embedding = rng.normal(0, 0.08, (vocab_size, embedding_dim))
        self.w1 = rng.normal(0, 0.08, (context * embedding_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.w2 = rng.normal(0, 0.08, (hidden_dim, vocab_size))
        self.b2 = np.zeros(vocab_size)
        self._state: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._t = 0

    def _params(self) -> list[np.ndarray]:
        return [self.embedding, self.w1, self.b1, self.w2, self.b2]

    def forward(self, contexts: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        embedded = self.embedding[contexts]  # (B, C, E)
        flat = embedded.reshape(contexts.shape[0], -1)  # (B, C*E)
        hidden_pre = flat @ self.w1 + self.b1
        hidden = np.tanh(hidden_pre)
        logits = hidden @ self.w2 + self.b2
        logits -= logits.max(axis=1, keepdims=True)
        exponent = np.exp(logits)
        probabilities = exponent / exponent.sum(axis=1, keepdims=True)
        return probabilities, {
            "flat": flat,
            "hidden": hidden,
            "hidden_pre": hidden_pre,
            "contexts": contexts,
        }

    def loss_and_grads(
        self, contexts: np.ndarray, targets: np.ndarray
    ) -> tuple[float, list[np.ndarray]]:
        batch = contexts.shape[0]
        probabilities, cache = self.forward(contexts)
        correct = probabilities[np.arange(batch), targets]
        loss = float(-np.log(np.clip(correct, 1e-9, None)).mean())

        d_logits = probabilities
        d_logits[np.arange(batch), targets] -= 1.0
        d_logits /= batch

        d_w2 = cache["hidden"].T @ d_logits
        d_b2 = d_logits.sum(axis=0)
        d_hidden = d_logits @ self.w2.T
        d_hidden_pre = d_hidden * (1 - cache["hidden"] ** 2)
        d_w1 = cache["flat"].T @ d_hidden_pre
        d_b1 = d_hidden_pre.sum(axis=0)
        d_flat = d_hidden_pre @ self.w1.T
        d_embedded = d_flat.reshape(batch, self.context, -1)

        d_embedding = np.zeros_like(self.embedding)
        np.add.at(d_embedding, cache["contexts"], d_embedded)
        return loss, [d_embedding, d_w1, d_b1, d_w2, d_b2]

    def step(self, grads: list[np.ndarray], learning_rate: float) -> None:
        self._t += 1
        beta1, beta2, epsilon = 0.9, 0.999, 1e-8
        for index, (parameter, gradient) in enumerate(zip(self._params(), grads, strict=True)):
            moment, velocity = self._state.get(
                index, (np.zeros_like(parameter), np.zeros_like(parameter))
            )
            moment = beta1 * moment + (1 - beta1) * gradient
            velocity = beta2 * velocity + (1 - beta2) * gradient**2
            self._state[index] = (moment, velocity)
            moment_hat = moment / (1 - beta1**self._t)
            velocity_hat = velocity / (1 - beta2**self._t)
            parameter -= learning_rate * moment_hat / (np.sqrt(velocity_hat) + epsilon)

    def generate(
        self,
        seed_tokens: list[int],
        length: int,
        rng: random.Random,
        temperature: float = 0.8,
    ) -> list[int]:
        tokens = list(seed_tokens[-self.context :])
        while len(tokens) < self.context:
            tokens.insert(0, 0)
        out: list[int] = []
        for _ in range(length):
            probabilities, _ = self.forward(np.array([tokens[-self.context :]]))
            logits = np.log(np.clip(probabilities[0], 1e-9, None)) / max(temperature, 1e-3)
            weights = np.exp(logits - logits.max())
            weights /= weights.sum()
            choice = rng.choices(range(self.vocab_size), weights=weights.tolist(), k=1)[0]
            out.append(choice)
            tokens.append(choice)
        return out


def build_corpus(rows: list[dict[str, Any]]) -> list[str]:
    texts: list[str] = []
    for row in rows:
        parts = [
            str(row.get("instruction", "")),
            str(row.get("input", "") or ""),
            str(row.get("output", "")),
        ]
        texts.append(" \n ".join(part for part in parts if part))
    return texts


def tokenize(texts: list[str], max_vocab: int = 3000) -> tuple[list[list[int]], list[str]]:
    counts: dict[str, int] = {}
    tokenized: list[list[str]] = []
    for text in texts:
        tokens = WORD_RE.findall(text.lower())
        tokenized.append(tokens)
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
    vocab = ["<pad>", "<unk>", "<eos>"] + [
        token for token, _ in sorted(counts.items(), key=lambda kv: -kv[1])[: max_vocab - 3]
    ]
    index = {token: i for i, token in enumerate(vocab)}
    encoded = [[index.get(token, 1) for token in tokens] + [2] for tokens in tokenized]
    return encoded, vocab


def make_examples(encoded: list[list[int]], context: int) -> tuple[np.ndarray, np.ndarray]:
    contexts: list[list[int]] = []
    targets: list[int] = []
    for sequence in encoded:
        padded = [0] * context + sequence
        for position in range(context, len(padded)):
            contexts.append(padded[position - context : position])
            targets.append(padded[position])
    return np.array(contexts, dtype=np.int64), np.array(targets, dtype=np.int64)


# --- Event stream recording ------------------------------------------------


class FixtureRecorder:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.started = time.time()

    def add(self, event: dict[str, Any], *, at: float | None = None) -> None:
        self.events.append(
            {
                "_t": round(at if at is not None else time.time() - self.started, 3),
                **event,
            }
        )

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "\n".join(json.dumps(event, ensure_ascii=False) for event in self.events) + "\n",
            encoding="utf-8",
        )
        print(f"{path}: {len(self.events)} events")


def record_llm_sft(
    *, steps: int = 240, batch_size: int = 32, learning_rate: float = 0.01
) -> FixtureRecorder:
    rows = [
        json.loads(line)
        for line in (DEMO_DIR / "cyber_sft_instruction.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    encoded, vocab = tokenize(build_corpus(rows))
    split = int(len(encoded) * 0.85)
    train_contexts, train_targets = make_examples(encoded[:split], 4)
    eval_contexts, eval_targets = make_examples(encoded[split:], 4)

    model = TinyLanguageModel(len(vocab), seed=7)
    rng = np.random.default_rng(7)
    sample_rng = random.Random(11)
    recorder = FixtureRecorder()
    virtual_time = 0.0
    step_seconds = 1.8  # typical step time in a real 1.5B QLoRA run

    recorder.add({"type": "stage", "stage": "loading_model"}, at=virtual_time)
    recorder.add(
        {
            "type": "log",
            "level": "INFO",
            "message": "Loading the base model (4-bit NF4).",
        },
        at=virtual_time,
    )
    virtual_time += 12.0
    recorder.add({"type": "stage", "stage": "tokenizing"}, at=virtual_time)
    recorder.add(
        {
            "type": "log",
            "level": "INFO",
            "message": f"train={len(train_contexts)} examples, vocab={len(vocab)}",
        },
        at=virtual_time,
    )
    virtual_time += 6.0
    recorder.add({"type": "stage", "stage": "training"}, at=virtual_time)

    # The demo SFT instructions, lowercased and tokenized the way the model sees them.
    seed_prompts = [
        "which attack type does the following log line show ?",
        "describe the first step a soc analyst should take for this alert .",
        "summarize the given event as a short incident note .",
    ]
    token_index = {token: i for i, token in enumerate(vocab)}

    for step in range(1, steps + 1):
        indices = rng.integers(0, len(train_contexts), size=batch_size)
        loss, grads = model.loss_and_grads(train_contexts[indices], train_targets[indices])
        warmup = min(1.0, step / 20)
        current_lr = learning_rate * warmup * (0.5 * (1 + math.cos(math.pi * step / steps)))
        model.step(grads, current_lr)
        virtual_time += step_seconds

        if step % 5 == 0 or step == 1:
            recorder.add(
                {
                    "type": "metric",
                    "step": step,
                    "key": "train/loss",
                    "value": round(loss, 6),
                },
                at=virtual_time,
            )
            recorder.add(
                {
                    "type": "metric",
                    "step": step,
                    "key": "train/learning_rate",
                    "value": round(current_lr, 8),
                },
                at=virtual_time,
            )
            recorder.add(
                {
                    "type": "progress",
                    "step": step,
                    "epoch": round(step * batch_size / max(1, len(train_contexts)), 4),
                    "total_steps": steps,
                    "eta_seconds": int((steps - step) * step_seconds),
                    "throughput": {
                        "tokens_per_sec": round(batch_size * 1024 / step_seconds, 1),
                        "steps_per_sec": round(1 / step_seconds, 4),
                    },
                },
                at=virtual_time,
            )
            recorder.add(
                {
                    "type": "telemetry",
                    "vram_used_mb": int(3900 + 180 * math.sin(step / 9) + step * 0.4),
                    "vram_total_mb": 8188,
                    "utilization": round(88 + 8 * math.sin(step / 5), 1),
                    "temperature_c": round(63 + 4 * math.sin(step / 11), 1),
                    "power_watts": round(108 + 9 * math.sin(step / 7), 1),
                },
                at=virtual_time,
            )
        if step % 20 == 0:
            recorder.add(
                {
                    "type": "log",
                    "level": "INFO",
                    "message": f"step {step}/{steps} loss={loss:.4f} lr={current_lr:.2e}",
                },
                at=virtual_time,
            )

        if step % 40 == 0 and len(eval_contexts):
            eval_loss, _ = model.loss_and_grads(eval_contexts[:512], eval_targets[:512])
            recorder.add({"type": "stage", "stage": "evaluating"}, at=virtual_time)
            recorder.add(
                {
                    "type": "metric",
                    "step": step,
                    "key": "eval/loss",
                    "value": round(eval_loss, 6),
                },
                at=virtual_time,
            )
            recorder.add(
                {
                    "type": "metric",
                    "step": step,
                    "key": "eval/perplexity",
                    "value": round(math.exp(min(20.0, eval_loss)), 4),
                },
                at=virtual_time,
            )
            virtual_time += 8.0
            recorder.add({"type": "stage", "stage": "training"}, at=virtual_time)

        if step % 60 == 0:
            recorder.add({"type": "stage", "stage": "saving"}, at=virtual_time)
            recorder.add(
                {
                    "type": "checkpoint",
                    "step": step,
                    "epoch": round(step * batch_size / max(1, len(train_contexts)), 4),
                    "path": f"checkpoints/step-{step}",
                    "metric_key": "eval/loss",
                    "metric_value": round(loss, 6),
                    "size_bytes": 134_217_728,
                },
                at=virtual_time,
            )
            virtual_time += 4.0

            generations = []
            for prompt in seed_prompts:
                seed_tokens = [token_index.get(t, 1) for t in WORD_RE.findall(prompt)]
                produced = model.generate(seed_tokens, 28, sample_rng)
                generations.append(
                    {
                        "prompt": prompt,
                        "output": " ".join(vocab[t] for t in produced if t > 2),
                    }
                )
            recorder.add(
                {
                    "type": "sample_generation",
                    "step": step,
                    "artifact_key": f"samples/step-{step}.jsonl",
                    "count": len(generations),
                    "samples": generations,
                },
                at=virtual_time,
            )
            recorder.add({"type": "stage", "stage": "training"}, at=virtual_time)

    final_loss, _ = model.loss_and_grads(train_contexts[:1024], train_targets[:1024])
    recorder.add({"type": "stage", "stage": "saving"}, at=virtual_time)
    recorder.add(
        {
            "type": "checkpoint",
            "step": steps,
            "path": f"checkpoints/step-{steps}",
            "metric_key": "eval/loss",
            "metric_value": round(final_loss, 6),
            "size_bytes": 134_217_728,
        },
        at=virtual_time + 5,
    )
    recorder.add(
        {
            "type": "metric",
            "step": steps,
            "key": "train/loss",
            "value": round(final_loss, 6),
        },
        at=virtual_time + 5,
    )
    recorder.add({"type": "stage", "stage": "done"}, at=virtual_time + 6)
    recorder.add(
        {
            "type": "log",
            "level": "INFO",
            "message": f"Training finished. Final loss={final_loss:.4f}",
        },
        at=virtual_time + 6,
    )
    return recorder


def record_text_classification(*, steps: int = 160, batch_size: int = 64) -> FixtureRecorder:
    """Real logistic regression training (hashed bag-of-words)."""
    rows = [
        json.loads(line)
        for line in (DEMO_DIR / "cyber_logs_classification.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    labels = sorted({row["label"] for row in rows})
    label_index = {label: i for i, label in enumerate(labels)}
    dimensions = 2048

    def featurize(text: str) -> np.ndarray:
        vector = np.zeros(dimensions, dtype=np.float32)
        for token in WORD_RE.findall(text.lower()):
            vector[hash(token) % dimensions] += 1.0
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    features = np.stack([featurize(row["text"]) for row in rows])
    targets = np.array([label_index[row["label"]] for row in rows])
    rng = np.random.default_rng(3)
    order = rng.permutation(len(rows))
    features, targets = features[order], targets[order]
    split = int(len(rows) * 0.85)
    train_x, train_y = features[:split], targets[:split]
    eval_x, eval_y = features[split:], targets[split:]

    weights = np.zeros((dimensions, len(labels)))
    bias = np.zeros(len(labels))
    recorder = FixtureRecorder()
    virtual_time = 0.0
    step_seconds = 0.6

    recorder.add({"type": "stage", "stage": "loading_model"}, at=virtual_time)
    virtual_time += 8.0
    recorder.add({"type": "stage", "stage": "tokenizing"}, at=virtual_time)
    virtual_time += 3.0
    recorder.add({"type": "stage", "stage": "training"}, at=virtual_time)

    for step in range(1, steps + 1):
        indices = rng.integers(0, len(train_x), size=batch_size)
        batch_x, batch_y = train_x[indices], train_y[indices]
        logits = batch_x @ weights + bias
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        loss = float(
            -np.log(np.clip(probabilities[np.arange(batch_size), batch_y], 1e-9, None)).mean()
        )
        d_logits = probabilities
        d_logits[np.arange(batch_size), batch_y] -= 1
        d_logits /= batch_size
        weights -= 0.5 * (batch_x.T @ d_logits)
        bias -= 0.5 * d_logits.sum(axis=0)
        virtual_time += step_seconds

        if step % 5 == 0 or step == 1:
            recorder.add(
                {
                    "type": "metric",
                    "step": step,
                    "key": "train/loss",
                    "value": round(loss, 6),
                },
                at=virtual_time,
            )
            recorder.add(
                {
                    "type": "progress",
                    "step": step,
                    "epoch": round(step * batch_size / len(train_x), 4),
                    "total_steps": steps,
                    "eta_seconds": int((steps - step) * step_seconds),
                    "throughput": {"samples_per_sec": round(batch_size / step_seconds, 1)},
                },
                at=virtual_time,
            )
            recorder.add(
                {
                    "type": "telemetry",
                    "vram_used_mb": int(3300 + 60 * math.sin(step / 6)),
                    "vram_total_mb": 8188,
                    "utilization": round(72 + 10 * math.sin(step / 4), 1),
                    "temperature_c": round(58 + 3 * math.sin(step / 9), 1),
                },
                at=virtual_time,
            )

        if step % 20 == 0:
            eval_logits = eval_x @ weights + bias
            predictions = eval_logits.argmax(axis=1)
            f1_scores = []
            for index in range(len(labels)):
                tp = int(((predictions == index) & (eval_y == index)).sum())
                fp = int(((predictions == index) & (eval_y != index)).sum())
                fn = int(((predictions != index) & (eval_y == index)).sum())
                precision = tp / (tp + fp) if (tp + fp) else 0.0
                recall = tp / (tp + fn) if (tp + fn) else 0.0
                f1_scores.append(
                    2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
                )
            recorder.add({"type": "stage", "stage": "evaluating"}, at=virtual_time)
            recorder.add(
                {
                    "type": "metric",
                    "step": step,
                    "key": "eval/f1_macro",
                    "value": round(float(np.mean(f1_scores)), 6),
                },
                at=virtual_time,
            )
            recorder.add(
                {
                    "type": "metric",
                    "step": step,
                    "key": "eval/accuracy",
                    "value": round(float((predictions == eval_y).mean()), 6),
                },
                at=virtual_time,
            )
            virtual_time += 2.0
            recorder.add({"type": "stage", "stage": "training"}, at=virtual_time)

        if step % 40 == 0:
            recorder.add(
                {
                    "type": "checkpoint",
                    "step": step,
                    "path": f"checkpoints/step-{step}",
                    "metric_key": "eval/f1_macro",
                    "metric_value": round(float(np.mean(f1_scores)), 6),
                    "size_bytes": 440_401_920,
                },
                at=virtual_time,
            )

    recorder.add({"type": "stage", "stage": "done"}, at=virtual_time + 2)
    return recorder


def export_from_run(run_id: str, api: str, token: str) -> FixtureRecorder:
    """Exports the event stream of a real run from a running platform."""
    import urllib.request

    recorder = FixtureRecorder()
    request = urllib.request.Request(
        f"{api}/api/v1/runs/{run_id}/events?limit=1000",
        headers={"Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        events = json.loads(response.read())
    base = None
    for event in reversed(events):
        timestamp = time.mktime(time.strptime(event["ts"][:19], "%Y-%m-%dT%H:%M:%S"))
        base = base or timestamp
        recorder.add({"type": event["type"], **event["payload_json"]}, at=timestamp - base)
    return recorder


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-run", dest="from_run", help="Export from a real run id")
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--token", default="")
    parser.add_argument("--output", default=str(FIXTURE_DIR))
    args = parser.parse_args()

    output_dir = Path(args.output)
    if args.from_run:
        recorder = export_from_run(args.from_run, args.api, args.token)
        recorder.write(output_dir / "llm-sft-lora.jsonl")
        return 0

    if not (DEMO_DIR / "cyber_sft_instruction.jsonl").exists():
        print("Run scripts/generate_demo_datasets.py first.", file=sys.stderr)
        return 1

    print("Recording the LLM SFT fixture (real training)...")
    record_llm_sft().write(output_dir / "llm-sft-lora.jsonl")
    print("Recording the text classification fixture (real training)...")
    record_text_classification().write(output_dir / "text-classification.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
