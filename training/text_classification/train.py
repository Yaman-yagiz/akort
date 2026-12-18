"""Text classification training (BERT/DeBERTa family)."""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

sys.path.insert(0, "/app")

from common import early_stop
from common.callbacks import PlatformCallback
from common.data import load_dataset_rows
from common.device import full_precision_kwarg
from common.metrics import average_precision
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

# Metrics PRODUCED during evaluation (without prefix; `loss` is always present).
# The `metric_for_best_model` options in the schema MUST be a subset of this
# set - `backend/tests/test_template_script_contract.py` checks this.
EVAL_METRICS = ("f1_macro", "f1_micro", "accuracy", "pr_auc")


class ClassificationDataset(TorchDataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        label_to_id: dict[str, int],
        max_seq_length: int,
        multi_label: bool,
    ) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.label_to_id = label_to_id
        self.max_seq_length = max_seq_length
        self.multi_label = multi_label

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        encoded = self.tokenizer(str(row["text"]), truncation=True, max_length=self.max_seq_length)
        raw_label = row["label"]
        if self.multi_label:
            targets = raw_label if isinstance(raw_label, list) else [raw_label]
            vector = [0.0] * len(self.label_to_id)
            for label in targets:
                vector[self.label_to_id[str(label)]] = 1.0
            encoded["labels"] = vector
        else:
            encoded["labels"] = self.label_to_id[str(raw_label)]
        return encoded


def _f1(tp: int, fp: int, fn: int) -> float:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0


def _macro_average_precision(truth: np.ndarray, scores: np.ndarray) -> float | None:
    """Per-class (one-vs-rest) average precision; a class with no positives is skipped."""
    values = [
        average_precision(truth[:, column].astype(int).tolist(), scores[:, column].tolist())
        for column in range(truth.shape[1])
        if truth[:, column].any()
    ]
    return float(np.mean(values)) if values else None


def build_metrics(label_names: list[str], multi_label: bool) -> Any:
    """Produces all of `EVAL_METRICS`; a PR-AUC that cannot be computed is omitted (not faked)."""

    def compute(eval_prediction: Any) -> dict[str, float]:
        logits, labels = eval_prediction
        logits = np.asarray(logits, dtype=np.float64)
        if multi_label:
            probabilities = 1 / (1 + np.exp(-logits))
            predictions = (probabilities >= 0.5).astype(int)
            true = np.asarray(labels).astype(int)
            per_class = []
            total_tp = total_fp = total_fn = 0
            for column in range(predictions.shape[1]):
                tp = int(((predictions[:, column] == 1) & (true[:, column] == 1)).sum())
                fp = int(((predictions[:, column] == 1) & (true[:, column] == 0)).sum())
                fn = int(((predictions[:, column] == 0) & (true[:, column] == 1)).sum())
                per_class.append(_f1(tp, fp, fn))
                total_tp, total_fp, total_fn = total_tp + tp, total_fp + fp, total_fn + fn
            result = {
                "f1_macro": float(np.mean(per_class)),
                "f1_micro": _f1(total_tp, total_fp, total_fn),
                # In multi-label, accuracy = share of samples where all labels are correct at once.
                "accuracy": float((predictions == true).all(axis=1).mean()),
            }
            pr_auc = _macro_average_precision(true, probabilities)
        else:
            predictions = np.argmax(logits, axis=-1)
            true = np.asarray(labels).astype(int)
            f1_scores = []
            for index in range(len(label_names)):
                tp = int(((predictions == index) & (true == index)).sum())
                fp = int(((predictions == index) & (true != index)).sum())
                fn = int(((predictions != index) & (true == index)).sum())
                f1_scores.append(_f1(tp, fp, fn))
            accuracy = float((predictions == true).mean())
            result = {
                "f1_macro": float(np.mean(f1_scores)),
                # In single-label classification, micro F1 equals accuracy.
                "f1_micro": accuracy,
                "accuracy": accuracy,
            }
            shifted = logits - logits.max(axis=-1, keepdims=True)
            probabilities = np.exp(shifted) / np.exp(shifted).sum(axis=-1, keepdims=True)
            one_hot = np.eye(len(label_names))[true]
            if len(label_names) == 2:
                # Binary: positive class = last of the sorted labels
                # (same rule as the backend evaluation).
                positives = one_hot[:, 1].astype(int)
                pr_auc = (
                    average_precision(positives.tolist(), probabilities[:, 1].tolist())
                    if positives.any()
                    else None
                )
            else:
                pr_auc = _macro_average_precision(one_hot, probabilities)
        if pr_auc is not None:
            result["pr_auc"] = float(pr_auc)
        return result

    return compute


class WeightedTrainer(Trainer):
    """Class weighting, label smoothing and multi-label loss.

    `compute_loss` used to override the HF loss but never used the
    `label_smoothing` field (S1): the field was in the form but had no effect on training.
    In multi-label mode the loss was also softmax CE (S2); the correct one is an
    independent sigmoid + BCE per label.
    """

    def __init__(
        self,
        *args: Any,
        class_weights: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
        multi_label: bool = False,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.label_smoothing = float(label_smoothing)
        self.multi_label = multi_label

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
        if self.multi_label:
            targets = labels.to(logits.dtype)
            if self.label_smoothing:
                targets = targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
        else:
            weights = (
                self.class_weights.to(logits.device) if self.class_weights is not None else None
            )
            loss = torch.nn.functional.cross_entropy(
                logits, labels, weight=weights, label_smoothing=self.label_smoothing
            )
        inputs["labels"] = labels
        return (loss, outputs) if return_outputs else loss


def encoder_layers(model: Any) -> Any | None:
    """Encoder layer list (BERT, RoBERTa/XLM-R, DeBERTa, ELECTRA, DistilBERT...).

    Only `model.bert` and `model.deberta` used to be tried; for models such as
    XLM-R (e5) and DistilBERT, `freeze_encoder_layers` was SILENTLY
    ineffective (S3).
    """
    base = getattr(model, getattr(model, "base_model_prefix", ""), None) or getattr(
        model, "base_model", None
    )
    paths = (("encoder", "layer"), ("transformer", "layer"), ("encoder", "layers"), ("layers",))
    for path in paths:
        node = base
        for attribute in path:
            node = getattr(node, attribute, None) if node is not None else None
        if node is not None:
            return node
    return None


def main() -> int:
    spec = load_config()
    config = spec["config"]
    artifact_prefix = spec.get("artifact_prefix", f"runs/{spec['run_id']}")
    reporter = Reporter(ReporterConfig(artifact_prefix=artifact_prefix))
    reporter.stage("loading_model")
    reporter.params(config)

    try:
        set_seed(int(config.get("seed", 42)), deterministic=bool(config.get("deterministic")))
        # Does this script produce the chosen "best" metric - checked at the START of the run.
        metric_key = early_stop.resolve_metric(config, produced=EVAL_METRICS, default="f1_macro")
        splits = load_dataset_rows(spec)
        multi_label = config.get("problem_type") == "multi_label"

        labels: set[str] = set()
        for rows in splits.values():
            for row in rows:
                raw = row.get("label")
                if isinstance(raw, list):
                    labels.update(str(item) for item in raw)
                elif raw is not None:
                    labels.add(str(raw))
        label_names = sorted(labels)
        label_to_id = {name: index for index, name in enumerate(label_names)}
        if len(label_names) < 2:
            reporter.error("data_error", {"message": "At least two classes are required."})
            return EXIT_ERROR
        reporter.log(f"{len(label_names)} classes: {', '.join(label_names[:20])}")

        base_model = spec["base_model"]
        model_ref = base_model.get("local_path") or base_model.get("hf_id")
        tokenizer = AutoTokenizer.from_pretrained(
            model_ref, token=os.environ.get("HF_TOKEN") or None
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            model_ref,
            **full_precision_kwarg(),
            num_labels=len(label_names),
            id2label={i: n for n, i in label_to_id.items()},
            label2id=label_to_id,
            problem_type="multi_label_classification"
            if multi_label
            else "single_label_classification",
            token=os.environ.get("HF_TOKEN") or None,
        )

        freeze_layers = int(config.get("freeze_encoder_layers", 0))
        if freeze_layers:
            layers = encoder_layers(model)
            if layers is None:
                reporter.warning(
                    "freeze_unsupported",
                    {
                        "message": (
                            "No encoder layer list found in this architecture; "
                            "freeze_encoder_layers could not be applied."
                        ),
                        "model": model_ref,
                    },
                )
            else:
                frozen = list(layers)[:freeze_layers]
                for layer in frozen:
                    for parameter in layer.parameters():
                        parameter.requires_grad = False
                reporter.log(f"Froze {len(frozen)} encoder layers.")

        max_seq_length = int(config.get("max_seq_length", 256))
        train_dataset = ClassificationDataset(
            splits["train"], tokenizer, label_to_id, max_seq_length, multi_label
        )
        eval_dataset = (
            ClassificationDataset(
                splits["validation"],
                tokenizer,
                label_to_id,
                max_seq_length,
                multi_label,
            )
            if splits.get("validation")
            else None
        )

        class_weights = None
        if config.get("class_weighting") == "balanced":
            if multi_label:
                reporter.warning(
                    "class_weighting_unsupported",
                    {"message": "Balanced class weighting does not apply in multi-label mode."},
                )
            else:
                counts = np.zeros(len(label_names))
                for row in splits["train"]:
                    counts[label_to_id[str(row["label"])]] += 1
                counts = np.maximum(counts, 1)
                class_weights = torch.tensor(
                    (counts.sum() / (len(label_names) * counts)), dtype=torch.float32
                )
                reporter.log(f"Balanced class weights: {class_weights.tolist()}")

        resume_checkpoint = prepare_resume(spec, reporter)

        checkpoints_dir = OUTPUT_DIR / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        batch_size = int(config.get("per_device_batch_size", 16))
        # Early stopping uses the SAME metric as best-checkpoint
        # tracking; if they diverged, the model we call "best" and the
        # stopping decision would look at different things.
        early_stop.assert_available(config, has_eval_dataset=eval_dataset is not None)
        arguments = TrainingArguments(
            output_dir=str(checkpoints_dir),
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=int(config.get("gradient_accumulation_steps", 1)),
            num_train_epochs=float(config.get("num_epochs", 3)),
            max_steps=int(config["max_steps"]) if config.get("max_steps") else -1,
            learning_rate=float(config.get("learning_rate", 2e-5)),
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

        effective_batch = batch_size * int(config.get("gradient_accumulation_steps", 1))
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

        trainer = WeightedTrainer(
            model=model,
            args=arguments,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=DataCollatorWithPadding(tokenizer),
            compute_metrics=build_metrics(label_names, multi_label),
            callbacks=[callback, *early_stop.callbacks(config)],
            class_weights=class_weights,
            label_smoothing=float(config.get("label_smoothing", 0.0)),
            multi_label=multi_label,
        )

        write_versions({"model_ref": model_ref, "label_count": len(label_names)})
        trainer.train(resume_from_checkpoint=resume_checkpoint)

        reporter.stage("saving")
        final_dir = OUTPUT_DIR / "final"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        (final_dir / "labels.json").write_text(
            json.dumps(label_names, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Final evaluation: metrics are reported through ONE path,
        # `PlatformCallback.on_log` (writing them again by hand produced duplicates).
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
