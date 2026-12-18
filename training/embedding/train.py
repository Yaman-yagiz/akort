"""Embedding fine-tuning (sentence-transformers, contrastive).

This script used to use `SentenceTransformer.fit()`. In sentence-transformers 3.x
`fit()` is just a compatibility layer built on `SentenceTransformerTrainer` and
exposes ONLY `callback(score, epoch, steps)` - and that is called not at
every step but at every EVALUATION. Without an evaluator it is never called.

The result showed up in the end-to-end test: the step counter stayed at 0, no
log line appeared (20 in the others), there was no per-step loss. Had an error
happened mid-run, nothing would have been left to diagnose.

Now the trainer is used directly and hooked to the SAME contract as the
rest of the platform: `PlatformCallback`. Progress, loss, checkpoints,
cancellation and `max_steps` - all come from one place. Writing a second,
template-specific progress path has given the same result many times in this
project: one gets updated, the other is forgotten.
"""

from __future__ import annotations

import sys

import torch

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
    directory_size,
    is_oom_error,
    load_config,
    set_seed,
    upload_directory,
    write_versions,
)
from common.resume import prepare_resume

# Values of the labelled pair derived from a triplet. Cosine loss expects a NUMERIC
# similarity; a triplet (anchor, positive, negative) does not carry one.
SIMILAR = 1.0
DISSIMILAR = 0.0


def build_dataset(rows: list[dict], loss_name: str):
    """Builds the COLUMN layout the loss function expects.

    sentence-transformers looks at column ORDER, not column NAMES; but it
    keeps a `label` column apart if there is one. The three losses need three different
    layouts, and a wrong layout silently leads to a model that does not learn.
    """
    from datasets import Dataset

    if loss_name == "cosine":
        # (anchor, positive) are similar, (anchor, negative) are not.
        first: list[str] = []
        second: list[str] = []
        labels: list[float] = []
        for row in rows:
            first.append(row["anchor"])
            second.append(row["positive"])
            labels.append(SIMILAR)
            if row.get("negative"):
                first.append(row["anchor"])
                second.append(row["negative"])
                labels.append(DISSIMILAR)
        return Dataset.from_dict({"sentence_a": first, "sentence_b": second, "label": labels})

    has_negative = all(row.get("negative") for row in rows)
    if loss_name == "triplet" and not has_negative:
        raise ValueError(
            "triplet loss needs a `negative` field in every row; the dataset has rows without it."
        )
    columns = {
        "anchor": [row["anchor"] for row in rows],
        "positive": [row["positive"] for row in rows],
    }
    if has_negative:
        columns["negative"] = [row["negative"] for row in rows]
    return Dataset.from_dict(columns)


def main() -> int:
    spec = load_config()
    config = spec["config"]
    artifact_prefix = spec.get("artifact_prefix", f"runs/{spec['run_id']}")
    reporter = Reporter(ReporterConfig(artifact_prefix=artifact_prefix))
    reporter.stage("loading_model")
    reporter.params(config)

    try:
        from sentence_transformers import (
            SentenceTransformer,
            SentenceTransformerTrainer,
            SentenceTransformerTrainingArguments,
            losses,
            models,
        )

        set_seed(int(config.get("seed", 42)), deterministic=bool(config.get("deterministic")))

        base_model = spec["base_model"]
        model_ref = base_model.get("local_path") or base_model.get("hf_id")
        word_embedding = models.Transformer(
            model_ref,
            max_seq_length=int(config.get("max_seq_length", 256)),
            model_kwargs=full_precision_kwarg(),
        )
        pooling = models.Pooling(
            word_embedding.get_word_embedding_dimension(),
            pooling_mode=config.get("pooling", "mean"),
        )
        modules = [word_embedding, pooling]
        if config.get("normalize_embeddings", True):
            modules.append(models.Normalize())
        model = SentenceTransformer(modules=modules)

        reporter.stage("tokenizing")
        splits = load_dataset_rows(spec)
        loss_name = config.get("loss", "multiple_negatives_ranking")
        train_rows = list(splits["train"])
        if not train_rows:
            reporter.error("data_error", {"message": "The training split is empty."})
            return EXIT_ERROR
        train_dataset = build_dataset(train_rows, loss_name)
        # Validation loss DURING training. The retrieval measurement below
        # runs at the END of the run and gives a single number; there is no curve.
        # `eval_every_n_steps` was offered in the schema but wired
        # to nothing: the user could not see overfitting before the run
        # finished.
        eval_rows = list(splits.get("validation") or [])
        eval_dataset = build_dataset(eval_rows, loss_name) if eval_rows else None
        eval_steps = int(config.get("eval_every_n_steps", 0) or 0)

        if loss_name == "triplet":
            loss = losses.TripletLoss(
                model, triplet_margin=float(config.get("triplet_margin", 0.5))
            )
        elif loss_name == "cosine":
            loss = losses.CosineSimilarityLoss(model)
        else:
            loss = losses.MultipleNegativesRankingLoss(model)

        batch_size = int(config.get("per_device_batch_size", 16))
        epochs = float(config.get("num_epochs", 3))
        max_steps = int(config["max_steps"]) if config.get("max_steps") else -1
        steps_per_epoch = max(1, len(train_dataset) // max(1, batch_size))
        total_steps = max_steps if max_steps > 0 else int(steps_per_epoch * epochs)

        checkpoints_dir = OUTPUT_DIR / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

        # bf16 is safe only on CUDA; it stays off on MPS and CPU.
        use_bf16 = bool(config.get("bf16", True)) and torch.cuda.is_available()
        # Early stopping uses the SAME metric as best-checkpoint
        # tracking; if they diverged, the model we call "best" and the
        # stopping decision would look at different things.
        early_stop_metric = "eval_loss"
        if not early_stop_metric.startswith("eval_"):
            early_stop_metric = f"eval_{early_stop_metric}"
        early_stop.assert_available(config, has_eval_dataset=eval_dataset is not None)
        args = SentenceTransformerTrainingArguments(
            output_dir=str(checkpoints_dir),
            num_train_epochs=epochs,
            max_steps=max_steps,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=int(config.get("gradient_accumulation_steps", 1)),
            learning_rate=float(config.get("learning_rate", 2e-5)),
            lr_scheduler_type=config.get("lr_scheduler", "cosine"),
            # transformers 5: warmup_ratio was removed; a float in [0, 1) is a ratio.
            warmup_steps=float(config.get("warmup_ratio", 0.03)),
            weight_decay=float(config.get("weight_decay", 0.0)),
            max_grad_norm=float(config.get("max_grad_norm", 1.0)),
            gradient_checkpointing=bool(config.get("gradient_checkpointing", False)),
            gradient_checkpointing_kwargs={"use_reentrant": False},
            bf16=use_bf16,
            logging_steps=int(config.get("logging_every_n_steps", 5)),
            **early_stop.evaluation_arguments(config, has_eval_dataset=eval_dataset is not None),
            save_strategy="steps",
            save_steps=early_stop.aligned_save_steps(config),
            save_total_limit=None,
            seed=int(config.get("seed", 42)),
            report_to=[],
            disable_tqdm=True,
            **early_stop.training_argument_overrides(config, metric_key=early_stop_metric),
        )

        # The checkpoint metric must be a key produced during EVALUATION.
        # "train/loss" used to be written here; since it never appears in the
        # evaluation results, every checkpoint's metric stayed empty and
        # `keep_best_n` became meaningless (S11).
        callback = PlatformCallback(
            reporter,
            artifact_prefix=artifact_prefix,
            total_steps=total_steps,
            metric_key=early_stop_metric,
            throughput_unit="samples_per_sec",
        )
        resume_checkpoint = prepare_resume(spec, reporter)
        trainer = SentenceTransformerTrainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset if eval_steps else None,
            loss=loss,
            callbacks=[callback, *early_stop.callbacks(config)],
        )

        reporter.stage("training")
        write_versions({"model_ref": model_ref})
        trainer.train(resume_from_checkpoint=resume_checkpoint)

        if callback.cancelled or reporter.should_stop():
            reporter.stage("done")
            return EXIT_CANCELLED

        reporter.stage("saving")
        final_dir = OUTPUT_DIR / "final"
        model.save(str(final_dir))
        final_step = int(trainer.state.global_step or total_steps)
        prefix = f"{artifact_prefix}/checkpoints/step-{final_step}"
        uploaded = upload_directory(final_dir, prefix)
        reporter.checkpoint(
            step=final_step,
            path=prefix,
            size_bytes=uploaded or directory_size(final_dir),
            # No separate evaluation metric was measured for the final model; the value is empty.
            metric_key=early_stop_metric,
            manifest={
                "step": final_step,
                "files": [p.name for p in final_dir.iterdir()],
            },
        )

        # Simple retrieval evaluation: validation anchor/positive pairs.
        validation = splits.get("validation") or []
        if validation:
            reporter.stage("evaluating")
            anchors = [row["anchor"] for row in validation]
            positives = [row["positive"] for row in validation]
            anchor_vectors = model.encode(anchors, convert_to_tensor=True, batch_size=batch_size)
            positive_vectors = model.encode(
                positives, convert_to_tensor=True, batch_size=batch_size
            )
            similarity = torch.matmul(anchor_vectors, positive_vectors.T)
            ranking = similarity.argsort(dim=1, descending=True)
            correct = torch.arange(len(validation), device=ranking.device).unsqueeze(1)
            positions = (ranking == correct).nonzero()[:, 1] + 1
            for k in config.get("eval_k_values", [1, 5, 10]):
                recall = float((positions <= int(k)).float().mean())
                reporter.metric(f"eval/recall@{k}", recall, step=final_step)
            reporter.metric("eval/mrr", float((1.0 / positions.float()).mean()), step=final_step)

        reporter.stage("done")
        return EXIT_CANCELLED if reporter.should_stop() else EXIT_SUCCESS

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
