"""Token-level classification (NER) training.

It differs from text classification in two ways:

1. Labels are word-level, while the model sees subword tokens.
   When a word is split into several pieces, only the first piece is
   labelled; the rest are masked with -100 (`label_all_subtokens=False`).
2. Success is not measured by token accuracy. Finding the first piece of
   "Ankara'da" and missing the second does not count as finding the entity;
   so metrics are computed at entity level (seqeval behaviour).
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

sys.path.insert(0, "/app")

from common import early_stop
from common.callbacks import PlatformCallback
from common.data import load_dataset_rows
from common.device import full_precision_kwarg
from common.reporter import (
    EXIT_CANCELLED,
    EXIT_ERROR,
    EXIT_OOM,
    EXIT_SUCCESS,
    OUTPUT_DIR,
    Reporter,
    ReporterConfig,
    is_oom_error,
    load_config,
    set_seed,
    write_versions,
)
from common.resume import prepare_resume

IGNORE_INDEX = -100

# Metrics PRODUCED during evaluation (see `build_metrics`; `loss` is always present).
EVAL_METRICS = ("f1_micro", "f1_macro", "precision", "recall", "accuracy")

_SCHEME_PREFIXES = {"B", "I", "E", "S"}


def detect_label_scheme(tags: set[str]) -> str:
    """Scheme of the labels in the data: `flat`, `BIO` or `BIOES`.

    `label_scheme` used not to be compared with the data (S4): when flat-labelled
    data (`IP`, `URL`) was trained with the default BIO, entity extraction found no
    entities at all and F1 was ALWAYS reported as 0 - even if the model learned.
    """
    prefixes = set()
    for tag in tags:
        if tag == "O":
            continue
        prefix, separator, entity = tag.partition("-")
        if not separator or prefix not in _SCHEME_PREFIXES or not entity:
            return "flat"
        prefixes.add(prefix)
    if prefixes & {"E", "S"}:
        return "BIOES"
    return "BIO"


def assert_scheme_matches(configured: str, detected: str) -> None:
    """Check that the label scheme chosen in the schema matches the data; STOP if not."""
    compatible = {
        "flat": {"flat"},
        "BIO": {"BIO"},
        # The BIOES decoder also reads BIO labels correctly.
        "BIOES": {"BIO", "BIOES"},
    }
    if detected not in compatible.get(configured, {configured}):
        raise ValueError(
            f"label_scheme='{configured}' secildi ama veri '{detected}' "
            f"etiketleri tasiyor. label_scheme='{detected}' secin; aksi halde "
            "varlik duzeyindeki F1 anlamsiz (cogunlukla 0) olur."
        )


class TokenClassificationDataset(TorchDataset):
    """Converts word lists to subword tokens and aligns the labels."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        label_to_id: dict[str, int],
        max_seq_length: int,
        label_all_subtokens: bool,
    ) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.label_to_id = label_to_id
        self.max_seq_length = max_seq_length
        self.label_all_subtokens = label_all_subtokens

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        tokens = [str(token) for token in row["tokens"]]
        tags = [str(tag) for tag in row["tags"]]
        encoded = self.tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_seq_length,
        )
        word_ids = encoded.word_ids()
        labels: list[int] = []
        previous_word: int | None = None
        for word_id in word_ids:
            if word_id is None:
                # [CLS] / [SEP] / padding: not part of the loss.
                labels.append(IGNORE_INDEX)
            elif word_id != previous_word:
                labels.append(self.label_to_id[tags[word_id]])
            elif self.label_all_subtokens:
                # Continuation piece: a B- label becomes I-, otherwise
                # the model learns to start a new entity at every subword token.
                tag = tags[word_id]
                continuation = f"I-{tag[2:]}" if tag.startswith("B-") else tag
                labels.append(self.label_to_id.get(continuation, self.label_to_id[tag]))
            else:
                labels.append(IGNORE_INDEX)
            previous_word = word_id
        encoded["labels"] = labels
        return dict(encoded)


def extract_entities(tags: list[str], scheme: str) -> set[tuple[str, int, int]]:
    """Extracts the set of (type, start, end) entities from a label sequence."""
    entities: set[tuple[str, int, int]] = set()
    if scheme == "flat":
        return entities

    current_type: str | None = None
    start = 0
    for index, tag in enumerate([*tags, "O"]):
        prefix, _, entity = tag.partition("-")
        closes = prefix in {"B", "S", "O"} or (prefix == "I" and entity != current_type)
        if closes and current_type is not None:
            entities.add((current_type, start, index))
            current_type = None
        if prefix in {"B", "I"} and current_type is None:
            current_type, start = entity, index
        elif prefix == "S":
            entities.add((entity, index, index + 1))
        elif prefix == "E" and current_type is not None:
            entities.add((current_type, start, index + 1))
            current_type = None
    return entities


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def build_metrics(label_names: list[str], scheme: str, ignore_outside: bool) -> Any:
    """F1 at entity level (when possible) or at token level."""

    def compute(eval_prediction: Any) -> dict[str, float]:
        logits, labels = eval_prediction
        predictions = np.argmax(logits, axis=-1)
        true_sequences: list[list[str]] = []
        predicted_sequences: list[list[str]] = []
        for row_predictions, row_labels in zip(predictions, labels, strict=True):
            true_row: list[str] = []
            predicted_row: list[str] = []
            for prediction, label in zip(row_predictions, row_labels, strict=True):
                if int(label) == IGNORE_INDEX:
                    continue
                true_row.append(label_names[int(label)])
                predicted_row.append(label_names[int(prediction)])
            true_sequences.append(true_row)
            predicted_sequences.append(predicted_row)

        flat_true = [tag for row in true_sequences for tag in row]
        flat_predicted = [tag for row in predicted_sequences for tag in row]
        accuracy = (
            float(np.mean([t == p for t, p in zip(flat_true, flat_predicted, strict=True)]))
            if flat_true
            else 0.0
        )

        if scheme == "flat":
            # Entity boundaries are undefined; computed at token level.
            considered = [n for n in label_names if not (ignore_outside and n == "O")]
            per_type: dict[str, tuple[int, int, int]] = {}
            for name in considered:
                tp = sum(
                    1 for t, p in zip(flat_true, flat_predicted, strict=True) if t == p == name
                )
                fp = sum(
                    1
                    for t, p in zip(flat_true, flat_predicted, strict=True)
                    if p == name and t != name
                )
                fn = sum(
                    1
                    for t, p in zip(flat_true, flat_predicted, strict=True)
                    if t == name and p != name
                )
                per_type[name] = (tp, fp, fn)
        else:
            true_entities = [extract_entities(row, scheme) for row in true_sequences]
            predicted_entities = [extract_entities(row, scheme) for row in predicted_sequences]
            types = {entity[0] for row in true_entities for entity in row}
            types |= {entity[0] for row in predicted_entities for entity in row}
            per_type = {}
            for entity_type in sorted(types):
                tp = fp = fn = 0
                for truth, guess in zip(true_entities, predicted_entities, strict=True):
                    truth_set = {e for e in truth if e[0] == entity_type}
                    guess_set = {e for e in guess if e[0] == entity_type}
                    tp += len(truth_set & guess_set)
                    fp += len(guess_set - truth_set)
                    fn += len(truth_set - guess_set)
                per_type[entity_type] = (tp, fp, fn)

        if not per_type:
            return {
                "f1_micro": 0.0,
                "f1_macro": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "accuracy": accuracy,
            }

        total_tp = sum(v[0] for v in per_type.values())
        total_fp = sum(v[1] for v in per_type.values())
        total_fn = sum(v[2] for v in per_type.values())
        micro_precision, micro_recall, micro_f1 = _prf(total_tp, total_fp, total_fn)
        macro_f1 = float(np.mean([_prf(*v)[2] for v in per_type.values()]))
        return {
            "f1_micro": micro_f1,
            "f1_macro": macro_f1,
            "precision": micro_precision,
            "recall": micro_recall,
            "accuracy": accuracy,
        }

    return compute


class WeightedTokenTrainer(Trainer):
    """Weighted loss for the overwhelming majority of the 'O' label (Section 12.2)."""

    def __init__(self, *args: Any, class_weights: torch.Tensor | None = None, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        **kwargs: Any,
    ) -> Any:
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        weights = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            weight=weights,
            ignore_index=IGNORE_INDEX,
        )
        inputs["labels"] = labels
        return (loss, outputs) if return_outputs else loss


def main() -> int:
    spec = load_config()
    config = spec["config"]
    artifact_prefix = spec.get("artifact_prefix", f"runs/{spec['run_id']}")
    reporter = Reporter(ReporterConfig(artifact_prefix=artifact_prefix))
    reporter.stage("loading_model")
    reporter.params(config)

    try:
        set_seed(int(config.get("seed", 42)), deterministic=bool(config.get("deterministic")))
        metric_key = early_stop.resolve_metric(config, produced=EVAL_METRICS, default="f1_micro")
        splits = load_dataset_rows(spec)
        scheme = str(config.get("label_scheme", "BIO"))

        tag_counter: Counter[str] = Counter()
        for rows in splits.values():
            for row in rows:
                for tag in row.get("tags", []):
                    tag_counter[str(tag)] += 1
        if not tag_counter:
            reporter.error("data_error", {"message": "Veri setinde etiket bulunamadi."})
            return EXIT_ERROR
        detected_scheme = detect_label_scheme(set(tag_counter))
        try:
            assert_scheme_matches(scheme, detected_scheme)
        except ValueError as exc:
            reporter.error("data_error", {"message": str(exc)})
            return EXIT_ERROR

        # 'O' is always at index 0; the rest is alphabetical.
        label_names = ["O", *sorted(name for name in tag_counter if name != "O")]
        label_to_id = {name: index for index, name in enumerate(label_names)}
        if len(label_names) < 2:
            reporter.error(
                "data_error",
                {"message": "'O' disinda en az bir etiket turu gerekir."},
            )
            return EXIT_ERROR
        reporter.log(f"{len(label_names)} etiket: {', '.join(label_names[:30])}")

        base_model = spec["base_model"]
        model_ref = base_model.get("local_path") or base_model.get("hf_id")
        token = os.environ.get("HF_TOKEN") or None
        tokenizer = AutoTokenizer.from_pretrained(model_ref, token=token)
        if not tokenizer.is_fast:
            # word_ids() exists only on fast tokenizers; alignment is impossible without it.
            reporter.error(
                "config_error",
                {
                    "message": (
                        "Bu model icin hizli (fast) tokenizer yok; token hizalamasi "
                        "yapilamaz. Baska bir encoder modeli secin."
                    )
                },
            )
            return EXIT_ERROR

        model = AutoModelForTokenClassification.from_pretrained(
            model_ref,
            **full_precision_kwarg(),
            num_labels=len(label_names),
            id2label=dict(enumerate(label_names)),
            label2id=label_to_id,
            token=token,
        )

        max_seq_length = int(config.get("max_seq_length", 256))
        label_all_subtokens = bool(config.get("label_all_subtokens", False))
        train_dataset = TokenClassificationDataset(
            splits["train"], tokenizer, label_to_id, max_seq_length, label_all_subtokens
        )
        eval_dataset = (
            TokenClassificationDataset(
                splits["validation"], tokenizer, label_to_id, max_seq_length, label_all_subtokens
            )
            if splits.get("validation")
            else None
        )

        class_weights = None
        if config.get("class_weighting") == "balanced":
            counts = np.array(
                [max(1, tag_counter.get(name, 0)) for name in label_names], dtype=np.float64
            )
            class_weights = torch.tensor(
                counts.sum() / (len(label_names) * counts), dtype=torch.float32
            )
            reporter.log(f"Dengeli etiket agirliklari: {[round(w, 3) for w in class_weights]}")

        resume_checkpoint = prepare_resume(spec, reporter)

        checkpoints_dir = OUTPUT_DIR / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        batch_size = int(config.get("per_device_batch_size", 16))
        accumulation = int(config.get("gradient_accumulation_steps", 1))
        # Early stopping uses the SAME metric as best-checkpoint
        # tracking; if they diverged, the model we call "best" and the
        # stopping decision would look at different things.
        early_stop.assert_available(config, has_eval_dataset=eval_dataset is not None)
        arguments = TrainingArguments(
            output_dir=str(checkpoints_dir),
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=accumulation,
            num_train_epochs=float(config.get("num_epochs", 3)),
            max_steps=int(config["max_steps"]) if config.get("max_steps") else -1,
            learning_rate=float(config.get("learning_rate", 3e-5)),
            lr_scheduler_type=config.get("lr_scheduler", "linear"),
            # transformers 5: warmup_ratio was removed; a float in [0, 1) is a ratio.
            warmup_steps=float(config.get("warmup_ratio", 0.03)),
            weight_decay=float(config.get("weight_decay", 0.0)),
            max_grad_norm=float(config.get("max_grad_norm", 1.0)),
            gradient_checkpointing=bool(config.get("gradient_checkpointing", False)),
            gradient_checkpointing_kwargs={"use_reentrant": False},
            bf16=bool(config.get("bf16", True)) and torch.cuda.is_available(),
            logging_steps=int(config.get("logging_every_n_steps", 5)),
            save_steps=early_stop.aligned_save_steps(config),
            save_strategy="steps",
            report_to=[],
            seed=int(config.get("seed", 42)),
            **early_stop.evaluation_arguments(config, has_eval_dataset=eval_dataset is not None),
            **early_stop.training_argument_overrides(config, metric_key=metric_key),
        )

        effective_batch = batch_size * accumulation
        total_steps = (
            int(config["max_steps"])
            if config.get("max_steps")
            else int(
                max(1, len(train_dataset) // max(1, effective_batch))
                * float(config.get("num_epochs", 3))
            )
        )
        callback = PlatformCallback(
            reporter,
            artifact_prefix=artifact_prefix,
            total_steps=total_steps,
            metric_key=metric_key,
            throughput_unit="samples_per_sec",
            tokens_per_step=effective_batch,
        )

        trainer = WeightedTokenTrainer(
            model=model,
            args=arguments,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=DataCollatorForTokenClassification(
                tokenizer, label_pad_token_id=IGNORE_INDEX
            ),
            compute_metrics=build_metrics(
                label_names, scheme, bool(config.get("ignore_outside_in_metrics", True))
            ),
            callbacks=[callback, *early_stop.callbacks(config)],
            class_weights=class_weights,
        )

        write_versions({"model_ref": model_ref, "label_count": len(label_names), "scheme": scheme})
        trainer.train(resume_from_checkpoint=resume_checkpoint)

        reporter.stage("saving")
        final_dir = OUTPUT_DIR / "final"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        (final_dir / "labels.json").write_text(
            json.dumps(label_names, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Final evaluation; metrics are written through ONE path, `PlatformCallback.on_log`.
        if eval_dataset and not callback.cancelled:
            early_stop.final_evaluation(trainer)
        reporter.stage("done")
        return EXIT_CANCELLED if callback.cancelled else EXIT_SUCCESS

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
